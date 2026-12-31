"""混合 SFT 训练脚本：通用对话 60%–70% + 工具调用 20%–30%。

支持：
- Dense / MoE（--model dense|moe）
- 从预训练 checkpoint 初始化（--init-from outputs/pretrain_dense.pt）
- 可选 LoRA（--lora 8），冻结底座，只训练低秩适配器，保存前自动合并
- 因果 LM 或简单 assistant-only loss mask（默认开启，--no-loss-mask 关闭）
- 通用/工具按比例混合采样（--general-ratio，默认 0.65）
- OOM 自动降级并提示
- 默认输出到 outputs_sft/；长上下文 RoPE 模型建议输出到 outputs_sft_rope/，CLI 会优先加载该目录

用法：
    python train_sft.py --model dense --init-from outputs/pretrain_dense.pt --steps 200
    python train_sft.py --model dense --init-from outputs/pretrain_dense.pt --lora 8
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.tiny import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    PAD_ID,
    ByteTokenizer,
    TinyConfig,
    TinyLM,
)
from model.tokenizer_bpe import ByteBPETokenizer  # noqa: E402

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_SYSTEM = "你是一个有用的助手。"
LORA_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3", "router"}


class LoRALinear(nn.Module):
    """不依赖 peft 的简单 LoRA 线性层包装：冻结 base，训练 A/B。"""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.normal_(self.A, mean=0.0, std=0.02)
        nn.init.zeros_(self.B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lora_out = (x @ self.A.t()) @ self.B.t()
        return self.base(x) + lora_out * self.scale


def apply_lora(model: nn.Module, rank: int, alpha: float, targets: set[str]) -> None:
    for p in model.parameters():
        p.requires_grad = False
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(model, name, LoRALinear(child, rank, alpha))
        else:
            apply_lora(child, rank, alpha, targets)


def merged_state_dict(model: nn.Module) -> dict:
    """导出合并 LoRA 后的 state_dict（键名与 TinyLM 一致，张量在 CPU）。"""
    out: dict[str, torch.Tensor] = {}

    def walk(module: nn.Module, prefix: str) -> None:
        for name, child in module.named_children():
            full = f"{prefix}{name}"
            if isinstance(child, LoRALinear):
                weight = (
                    child.base.weight.detach()
                    + (child.B.detach() @ child.A.detach()) * child.scale
                )
                out[f"{full}.weight"] = weight.cpu()
                if child.base.bias is not None:
                    out[f"{full}.bias"] = child.base.bias.detach().cpu()
                continue
            direct = list(child.named_parameters(recurse=False))
            if direct:
                for pname, p in direct:
                    out[f"{full}.{pname}"] = p.detach().cpu()
            if any(True for _ in child.children()):
                walk(child, full + ".")
        direct = list(module.named_parameters(recurse=False))
        for pname, p in direct:
            key = f"{prefix}{pname}" if prefix else pname
            out[key] = p.detach().cpu()

    walk(model, "")
    return out


def load_tokenizer(tokenizer_dir: Path):
    tok_path = tokenizer_dir / "tokenizer.json"
    if not tok_path.exists():
        return ByteTokenizer(), "byte"
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    tok_type = data.get("type", "byte")
    if tok_type == "byte_bpe":
        return ByteBPETokenizer.load(tok_path), "bpe"
    return ByteTokenizer(), "byte"


def compact_tools_schema(tools: list[dict]) -> list[dict]:
    """把工具定义压缩为短格式（name + args 类型），避免长 JSON 挤占 512 上下文。"""
    out = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        params = (t.get("parameters") or {}).get("properties") or {}
        args = {
            k: (v.get("type", "string") if isinstance(v, dict) else "string")
            for k, v in params.items()
        }
        out.append({"name": t.get("name", ""), "args": args})
    return out


def render_full(
    rec: dict,
    tokenizer,
    loss_mask: bool,
) -> tuple[list[int], list[int]] | None:
    """把一条样本渲染为完整的 (input_ids, labels)，不做截断。"""
    if "text" in rec and not rec.get("messages"):
        text = str(rec.get("text") or "")
        ids = [BOS_ID] + tokenizer.encode(text) + [EOS_ID]
        labels = list(ids) if not loss_mask else [BOS_ID] + ids[1:]
        if loss_mask:
            labels[0] = -100
    else:
        msgs = rec.get("messages") or []
        tools = rec.get("tools") or []
        system_content = None
        rest = []
        for m in msgs:
            if m.get("role") == "system" and system_content is None:
                system_content = str(m.get("content") or "")
            else:
                rest.append(m)
        if system_content is None:
            system_content = DEFAULT_SYSTEM
        if tools:
            tools_json = json.dumps(
                compact_tools_schema(tools), ensure_ascii=False, separators=(",", ":")
            )
            system_content = (system_content + "\n可用工具（JSON）：" + tools_json).strip()
        if not rest:
            return None

        ids: list[int] = [BOS_ID]
        labels: list[int] = [-100]

        def add(text: str, trainable: bool) -> None:
            toks = tokenizer.encode(text)
            if not toks:
                return
            ids.extend(toks)
            if loss_mask:
                labels.extend(toks if trainable else [-100] * len(toks))
            else:
                labels.extend(toks)

        add(f"{IM_START}system\n{system_content}{IM_END}\n", False)
        for m in rest:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if role == "tool":
                name = m.get("name") or ""
                prefix = f"{name}\n" if name else ""
                add(f"{IM_START}tool\n{prefix}{content}{IM_END}\n", False)
            else:
                trainable = role == "assistant"
                add(f"{IM_START}{role}\n", False)
                add(content, trainable)
                add(f"{IM_END}\n", trainable)
        if rest[-1].get("role", "user") == "assistant":
            ids.append(EOS_ID)
            labels.append(EOS_ID)

    if len(ids) < 2:
        return None
    return ids, labels


def chunk_examples(
    ids: list[int],
    labels: list[int],
    seq_len: int,
    loss_mask: bool,
) -> list[tuple[list[int], list[int]]]:
    """把一条长样本切成多个 seq_len 窗口，保证尾部内容也进入训练而不被丢弃。"""
    windows: list[tuple[list[int], list[int]]] = []
    n = len(ids)
    if n < 2:
        return windows
    for start in range(0, n - 1, seq_len):
        x = ids[start:start + seq_len]
        y = labels[start + 1:start + seq_len + 1]
        if len(x) < 2:
            continue
        if loss_mask and all(v == -100 for v in y):
            continue
        if len(x) < seq_len:
            x = x + [PAD_ID] * (seq_len - len(x))
        if len(y) < seq_len:
            y = y + [-100] * (seq_len - len(y))
        windows.append((x[:seq_len], y[:seq_len]))
    return windows


def render_examples(
    rec: dict,
    tokenizer,
    seq_len: int,
    loss_mask: bool,
) -> list[tuple[list[int], list[int]]]:
    full = render_full(rec, tokenizer, loss_mask)
    if full is None:
        return []
    ids, labels = full
    return chunk_examples(ids, labels, seq_len, loss_mask)


def render_example(
    rec: dict,
    tokenizer,
    seq_len: int,
    loss_mask: bool,
) -> tuple[list[int], list[int]] | None:
    """兼容旧接口：返回第一条窗口 (input_ids, labels)。"""
    windows = render_examples(rec, tokenizer, seq_len, loss_mask)
    return windows[0] if windows else None


def resolve_data_paths(data_args: list[str] | None) -> list[Path]:
    if data_args:
        paths: list[Path] = []
        for item in data_args:
            p = Path(item)
            if p.is_dir():
                paths.extend(sorted(q for q in p.rglob("*.jsonl") if q.is_file()))
            elif p.exists():
                paths.append(p)
            else:
                raise FileNotFoundError(f"找不到 SFT 数据: {item}")
        if not paths:
            raise FileNotFoundError("SFT 数据目录中没有 jsonl 文件")
        return paths
    processed = Path("data/processed")
    if processed.exists():
        all_files = sorted(q for q in processed.rglob("*.jsonl") if q.is_file())
        if all_files:
            return all_files
    fallback = [
        p for p in (
            Path("data/processed/sft_mixed.jsonl"),
            Path("data/processed/sft_general.jsonl"),
            Path("data/processed/sft_tools.jsonl"),
        ) if p.exists()
    ]
    if fallback:
        return fallback
    raise FileNotFoundError(
        "找不到 SFT 数据：请先运行 scripts/clean_filter.py 生成 data/processed/*.jsonl，"
        "或通过 --data 指定 jsonl 路径"
    )


def load_examples(
    files: list[Path], tokenizer, seq_len: int, loss_mask: bool
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """返回 (general_in, general_out, tools_in, tools_out)，张量为 int16。"""
    g_in: list[torch.Tensor] = []
    g_out: list[torch.Tensor] = []
    t_in: list[torch.Tensor] = []
    t_out: list[torch.Tensor] = []
    skipped = 0
    docs_used = 0
    windows = 0
    for path in files:
        name = path.name.lower()
        is_tools_file = "tool" in name
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    skipped += 1
                    continue
                if not isinstance(rec, dict):
                    skipped += 1
                    continue
                examples = render_examples(rec, tokenizer, seq_len, loss_mask)
                if not examples:
                    skipped += 1
                    continue
                is_tools = is_tools_file or bool(rec.get("tools")) or any(
                    isinstance(m, dict) and (
                        m.get("role") == "tool" or "<tool_call>" in str(m.get("content") or "")
                    )
                    for m in (rec.get("messages") or [])
                )
                docs_used += 1
                for ids, labels in examples:
                    inp = torch.tensor(ids, dtype=torch.int16)
                    out = torch.tensor(labels, dtype=torch.int16)
                    windows += 1
                    if is_tools:
                        t_in.append(inp)
                        t_out.append(out)
                    else:
                        g_in.append(inp)
                        g_out.append(out)
    print(
        f"SFT 样本: general={len(g_in)} tools={len(t_in)} "
        f"docs={docs_used} windows={windows} skipped={skipped} "
        f"loss_mask={loss_mask}"
    )
    if not g_in and not t_in:
        raise ValueError("SFT 数据清洗后没有可用样本")
    return g_in, g_out, t_in, t_out


class EpochSampler:
    """按打乱后的顺序遍历全部样本，遍历完一轮再重新打乱，避免有放回随机采样长期漏样本。"""

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = random.Random(seed)
        self.order: list[int] = []
        self.pos = 0
        self.epochs = 0

    def _refill(self) -> None:
        self.order = list(range(self.n))
        self.rng.shuffle(self.order)
        self.pos = 0
        self.epochs += 1

    def next_index(self) -> int:
        if self.pos >= len(self.order):
            self._refill()
        idx = self.order[self.pos]
        self.pos += 1
        return idx


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def degrade(
    cfg: TinyConfig, seq_len: int, batch_size: int
) -> tuple[TinyConfig, int, int, bool]:
    if seq_len > 64:
        new_seq = max(64, seq_len // 2)
        print(f"[OOM] 降级 seq_len: {seq_len} -> {new_seq}")
        return cfg, new_seq, batch_size, True
    if batch_size > 1:
        print(f"[OOM] 降级 batch_size: {batch_size} -> 1")
        return cfg, seq_len, 1, True
    return cfg, seq_len, batch_size, False


def save_sft_checkpoint(
    path: Path,
    model: TinyLM,
    cfg: TinyConfig,
    step: int,
    kind: str,
    loss: float,
    tokenizer_type: str,
    lora_rank: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": merged_state_dict(model),
        "config": cfg.to_dict(),
        "tokenizer": tokenizer_type,
        "vocab_size": cfg.vocab_size,
        "stage": "sft",
        "kind": kind,
        "step": step,
        "loss": loss,
        "lora_rank": lora_rank,
    }
    torch.save(ckpt, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="agent-lab 混合 SFT 训练")
    parser.add_argument("--model", choices=["dense", "moe"], default="dense")
    parser.add_argument(
        "--data",
        nargs="+",
        default=None,
        help="SFT jsonl 路径或目录，默认读取 data/processed 下全部 jsonl"
        "（含 pretrain.jsonl、sft_general.jsonl、sft_tools.jsonl）",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--general-ratio", type=float, default=0.65)
    parser.add_argument("--lora", type=int, default=0, help="LoRA rank，0 表示全量微调")
    parser.add_argument("--lora-alpha", type=float, default=None)
    parser.add_argument(
        "--no-loss-mask",
        action="store_true",
        help="关闭 assistant-only loss mask，退化为全序列因果 LM",
    )
    parser.add_argument("--init-from", default=None, help="预训练 checkpoint，如 outputs/pretrain_dense.pt")
    parser.add_argument("--tokenizer-dir", default="data/packed")
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--ffn-hidden", type=int, default=1024)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--n-shared-experts", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--aux-loss-coef", type=float, default=0.01)
    parser.add_argument("--use-rope", action="store_true", help="使用 RoPE（仅从头训练时生效）")
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs_sft")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    print(f"device={device} torch={torch.__version__}")

    tokenizer, tokenizer_type = load_tokenizer(Path(args.tokenizer_dir))
    vocab_size = tokenizer.vocab_size
    seq_len = args.seq_len
    batch_size = args.batch_size
    loss_mask = not args.no_loss_mask

    files = resolve_data_paths(args.data)
    print(f"SFT 数据: {[str(p) for p in files]}")
    g_in, g_out, t_in, t_out = load_examples(files, tokenizer, seq_len, loss_mask)

    kind = args.model
    if args.init_from:
        init_path = Path(args.init_from)
        if not init_path.exists():
            raise FileNotFoundError(f"找不到初始化 checkpoint: {args.init_from}")
        ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        cfg = TinyConfig.from_dict(ckpt["config"])
        if cfg.vocab_size != vocab_size:
            raise ValueError(
                f"checkpoint vocab_size={cfg.vocab_size} 与 tokenizer vocab_size={vocab_size} 不一致；"
                "请确认 --tokenizer-dir 指向预训练打包时的 tokenizer.json"
            )
        cfg.seq_len = max(cfg.seq_len, seq_len)
        model = TinyLM(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        kind = ckpt.get("kind", kind)
        if (kind == "moe") != bool(cfg.use_moe):
            kind = "moe" if cfg.use_moe else "dense"
        print(f"已从 {init_path} 初始化模型（kind={kind}）")
    else:
        cfg = TinyConfig(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            seq_len=seq_len,
            ffn_hidden=args.ffn_hidden,
            use_moe=(kind == "moe"),
            n_experts=args.n_experts,
            n_shared_experts=args.n_shared_experts,
            top_k=args.top_k,
            aux_loss_coef=args.aux_loss_coef,
            use_rope=bool(args.use_rope),
            rope_theta=float(args.rope_theta),
        )
        model = TinyLM(cfg).to(device)

    lora_rank = int(args.lora)
    if lora_rank > 0:
        alpha = args.lora_alpha if args.lora_alpha is not None else float(lora_rank * 2)
        apply_lora(model, lora_rank, alpha, LORA_TARGETS)
        print(f"LoRA 已启用: rank={lora_rank} alpha={alpha} targets={sorted(LORA_TARGETS)}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in trainable)
    print(
        f"模型: kind={kind} total_params={total_params:,} trainable={trainable_params:,} "
        f"seq={seq_len} batch={batch_size} grad_accum={args.grad_accum} lr={args.lr}"
    )

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    has_general = len(g_in) > 0
    has_tools = len(t_in) > 0
    if has_general and has_tools:
        general_prob = min(max(args.general_ratio, 0.0), 1.0)
    elif has_general:
        general_prob = 1.0
    else:
        general_prob = 0.0
    print(f"采样比例: general={general_prob:.2f} tools={1.0 - general_prob:.2f}")

    out_dir = Path(args.output_dir)
    latest_path = out_dir / f"sft_{kind}_latest.pt"
    final_path = out_dir / f"sft_{kind}.pt"

    g_sampler = EpochSampler(len(g_in), args.seed) if has_general else None
    t_sampler = EpochSampler(len(t_in), args.seed + 1) if has_tools else None

    def pick_example(rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
        use_general = (rng.random() < general_prob) if has_general else False
        if use_general:
            i = g_sampler.next_index()
            return g_in[i], g_out[i]
        i = t_sampler.next_index()
        return t_in[i], t_out[i]

    use_checkpoint = bool(args.grad_checkpoint)
    step = 0
    last_loss = float("nan")
    tokens_seen = 0
    t0 = time.time()

    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        try:
            step_loss_sum = 0.0
            bad_step = False
            for micro in range(args.grad_accum):
                rng = random.Random(args.seed + step * 100003 + micro * 7919)
                xs = []
                ys = []
                for _ in range(batch_size):
                    inp, out = pick_example(rng)
                    xs.append(inp)
                    ys.append(out)
                x = torch.stack(xs).to(device).long()
                y = torch.stack(ys).to(device).long()
                if x.size(1) > seq_len:
                    x = x[:, :seq_len]
                    y = y[:, :seq_len]

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    logits, loss, aux = model(
                        x, targets=y, ignore_index=-100, use_checkpoint=use_checkpoint
                    )
                    total = loss + cfg.aux_loss_coef * aux
                    scaled = total / args.grad_accum

                if not bool(torch.isfinite(total)):
                    bad_step = True
                    break
                scaled.backward()
                step_loss_sum += float(total.detach().item())
                tokens_seen += batch_size * seq_len

            if not bad_step and not all(
                bool(torch.isfinite(p.grad).all()) for p in trainable if p.grad is not None
            ):
                bad_step = True

            if bad_step:
                optimizer.zero_grad(set_to_none=True)
                step += 1
                print(f"[warn] step {step} 出现非有限 loss/梯度，已跳过更新")
                continue

            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()

            step += 1
            last_loss = step_loss_sum / args.grad_accum
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                mem = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                tps = tokens_seen / max(time.time() - t0, 1e-6)
                print(
                    f"[sft-{kind}] step {step}/{args.steps} loss={last_loss:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"seq={seq_len} batch={batch_size} peak_mem={mem:.2f}GB "
                    f"tokens/s={tps:.0f}"
                )

            if step % args.save_every == 0 and step < args.steps:
                save_sft_checkpoint(
                    latest_path, model, cfg, step, kind, last_loss, tokenizer_type, lora_rank
                )
                print(f"  [保存] {latest_path}")
        except Exception as exc:  # noqa: BLE001
            if not is_oom(exc):
                raise
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            new_cfg, new_seq, new_batch, changed = degrade(cfg, seq_len, batch_size)
            if not changed:
                raise RuntimeError(
                    "多次降级后仍 OOM：请关闭后台程序、减小 --ffn-hidden / --seq-len / --batch-size，"
                    "或改用 --lora 8 冻结底座后重试。"
                ) from exc
            seq_len = new_seq
            batch_size = new_batch
            print(f"[OOM] 已降级为 seq={seq_len} batch={batch_size}，继续训练")
            tokens_seen = 0
            t0 = time.time()

    save_sft_checkpoint(final_path, model, cfg, step, kind, last_loss, tokenizer_type, lora_rank)
    save_sft_checkpoint(latest_path, model, cfg, step, kind, last_loss, tokenizer_type, lora_rank)
    print(f"[sft-{kind}] 完成: step={step} final_loss={last_loss:.4f} 保存={final_path}")


if __name__ == "__main__":
    main()
