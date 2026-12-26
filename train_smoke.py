"""30 步烟测：验证前向、反向、loss、显存与 checkpoint。

- 读取 data/sft_sample.jsonl（缺失时回退到 data/processed 下的 jsonl）
- ByteTokenizer（vocab 260）
- Dense 与 MoE 分别保存 outputs/smoke_dense.pt 与 outputs/smoke_moe.pt
- 打印 loss、参数量、显存峰值、tokens/s

用法：
    python train_smoke.py --model dense --steps 30
    python train_smoke.py --model moe --steps 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.tiny import ByteTokenizer, TinyConfig, TinyLM  # noqa: E402

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_SYSTEM = "你是一个有用的助手。"


def render_chat(rec: dict) -> str:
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
        tools_json = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
        system_content = (system_content + "\n可用工具（JSON）：" + tools_json).strip()

    parts = [f"{IM_START}system\n{system_content}{IM_END}\n"]
    for m in rest:
        role = m.get("role", "user")
        content = str(m.get("content") or "")
        if role == "tool":
            name = m.get("name") or ""
            prefix = f"{name}\n" if name else ""
            parts.append(f"{IM_START}tool\n{prefix}{content}{IM_END}\n")
        else:
            parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    return "".join(parts)


def find_smoke_data(explicit: str | None) -> list[Path]:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"找不到烟测数据: {explicit}")
        return [p]
    candidates = [
        Path("data/sft_sample.jsonl"),
        Path("data/processed/sft_general.jsonl"),
        Path("data/processed/sft_tools.jsonl"),
        Path("data/processed/pretrain.jsonl"),
    ]
    files = [p for p in candidates if p.exists()]
    if not files:
        raise FileNotFoundError(
            "找不到烟测数据：请先生成 data/sft_sample.jsonl，"
            "或运行数据管线生成 data/processed/*.jsonl"
        )
    return files


def build_stream(files: list[Path], tokenizer: ByteTokenizer, min_tokens: int) -> torch.Tensor:
    ids: list[int] = []
    for path in files:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                text = rec.get("text") if isinstance(rec, dict) and "text" in rec else render_chat(rec)
                if not text:
                    continue
                toks = tokenizer.encode(str(text))
                if not toks:
                    continue
                ids.append(tokenizer.bos_id)
                ids.extend(toks)
                ids.append(tokenizer.eos_id)
    if not ids:
        raise ValueError("烟测数据为空，无法构造 token 流")
    while len(ids) < min_tokens:
        ids.extend(ids)
    return torch.tensor(ids, dtype=torch.long)


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def degrade(
    cfg: TinyConfig, seq_len: int, batch_size: int
) -> tuple[TinyConfig, int, int, bool]:
    """OOM 降级顺序：seq_len 减半 → batch 降 1 → ffn_hidden 缩小。"""
    if seq_len > 64:
        new_seq = max(64, seq_len // 2)
        print(f"[OOM] 降级 seq_len: {seq_len} -> {new_seq}")
        return cfg, new_seq, batch_size, True
    if batch_size > 1:
        print(f"[OOM] 降级 batch_size: {batch_size} -> 1")
        return cfg, seq_len, 1, True
    if cfg.ffn_hidden > 256:
        new_cfg = TinyConfig.from_dict(cfg.to_dict())
        new_cfg.ffn_hidden = max(256, cfg.ffn_hidden * 3 // 4)
        print(f"[OOM] 降级 ffn_hidden: {cfg.ffn_hidden} -> {new_cfg.ffn_hidden}")
        return new_cfg, seq_len, batch_size, True
    return cfg, seq_len, batch_size, False


def run_one(kind: str, args: argparse.Namespace, device: torch.device) -> dict:
    use_moe = kind == "moe"
    cfg = TinyConfig(
        vocab_size=ByteTokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        seq_len=args.seq_len,
        ffn_hidden=args.ffn_hidden,
        use_moe=use_moe,
        n_experts=4,
        n_shared_experts=1,
        top_k=1,
        aux_loss_coef=0.01,
    )
    seq_len = args.seq_len
    batch_size = args.batch_size
    grad_accum = args.grad_accum

    files = find_smoke_data(args.data)
    tokenizer = ByteTokenizer()
    stream = build_stream(files, tokenizer, min_tokens=seq_len * 4)
    print(f"[{kind}] 数据: {[str(p) for p in files]}，token 流长度={len(stream)}")

    model = TinyLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    use_checkpoint = bool(args.grad_checkpoint)
    step = 0
    last_loss = float("nan")
    t0 = time.time()
    tokens_seen = 0

    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        try:
            step_loss_sum = 0.0
            for micro in range(grad_accum):
                gen = torch.Generator()
                gen.manual_seed(args.seed + step * 100003 + micro)
                starts = torch.randint(0, len(stream) - seq_len - 1, (batch_size,), generator=gen)
                batch = torch.stack([stream[s:s + seq_len + 1] for s in starts.tolist()])
                x = batch[:, :-1].to(device)
                y = batch[:, 1:].to(device)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    logits, loss, aux = model(x, targets=y, use_checkpoint=use_checkpoint)
                    total = loss + cfg.aux_loss_coef * aux
                    scaled = total / grad_accum

                scaled.backward()
                step_loss_sum += float(total.detach().item())
                tokens_seen += batch_size * seq_len

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step += 1
            last_loss = step_loss_sum / grad_accum
            if step == 1 or step % 5 == 0 or step == args.steps:
                mem = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                tps = tokens_seen / max(time.time() - t0, 1e-6)
                print(
                    f"[{kind}] step {step}/{args.steps} loss={last_loss:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"seq={seq_len} batch={batch_size} peak_mem={mem:.2f}GB "
                    f"tokens/s={tps:.0f}"
                )
        except Exception as exc:  # noqa: BLE001
            if not is_oom(exc):
                raise
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            new_cfg, new_seq, new_batch, changed = degrade(cfg, seq_len, batch_size)
            if not changed:
                raise RuntimeError(
                    "多次降级后仍 OOM：请关闭后台程序、减小模型配置，"
                    "或调大页面文件后重试。"
                ) from exc
            cfg = new_cfg
            seq_len = new_seq
            batch_size = new_batch
            cfg.seq_len = max(cfg.seq_len, seq_len)
            # 重建模型与优化器（配置可能已变）
            model = TinyLM(cfg).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            print(f"[{kind}] 已按降级配置重建模型，继续第 {step + 1} 步")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"smoke_{kind}.pt"
    ckpt = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": cfg.to_dict(),
        "tokenizer": "byte",
        "vocab_size": ByteTokenizer.vocab_size,
        "stage": "smoke",
        "kind": kind,
        "step": step,
        "loss": last_loss,
    }
    torch.save(ckpt, ckpt_path)

    peak_mem = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"[{kind}] 完成: step={step} params={n_params:,} final_loss={last_loss:.4f} "
        f"peak_mem={peak_mem:.2f}GB 保存={ckpt_path}"
    )
    return {"kind": kind, "params": n_params, "final_loss": last_loss, "path": str(ckpt_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="agent-lab 30 步烟测（Dense / MoE）")
    parser.add_argument("--model", choices=["dense", "moe", "both"], default="both")
    parser.add_argument("--data", default=None, help="烟测 JSONL，默认 data/sft_sample.jsonl")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--ffn-hidden", type=int, default=768)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device={device} torch={torch.__version__}")

    kinds = ["dense", "moe"] if args.model == "both" else [args.model]
    for kind in kinds:
        run_one(kind, args, device)


if __name__ == "__main__":
    main()
