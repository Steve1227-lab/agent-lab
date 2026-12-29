"""预训练脚本：从 data/packed 的 memmap token 流流式采样训练。

支持：
- Dense / MoE 开关（--model dense|moe）
- 断点续训（--resume）
- 默认 epoch 顺序采样（--data-order epoch），完整覆盖所有已打包数据
- BF16 autocast、SDPA、AdamW、梯度累积、梯度裁剪、激活检查点
- 定期保存 latest 与最终 checkpoint
- OOM 自动降级（seq_len → batch_size → ffn_hidden → n_layers）并给出清晰提示

用法：
    python train_pretrain.py --model dense --data-dir data/packed --steps 1000
    python train_pretrain.py --model moe --data-dir data/packed --resume outputs/pretrain_moe_latest.pt
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import mmap
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.tiny import ByteTokenizer, TinyConfig, TinyLM  # noqa: E402


class PackedTokens:
    """只读 memmap token 流 + 按文档边界采样的流式读取器。"""

    def __init__(self, data_dir: Path, split: str = "train"):
        self.data_dir = data_dir
        meta_path = data_dir / "meta.json"
        tokens_path = data_dir / "tokens.bin"
        index_path = data_dir / "index.idx"
        if not meta_path.exists() or not tokens_path.exists() or not index_path.exists():
            raise FileNotFoundError(
                f"{data_dir} 缺少 meta.json / tokens.bin / index.idx，"
                "请先运行 scripts/tokenize_pack.py 打包数据"
            )
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.dtype_name = self.meta.get("dtype", "uint16")
        if self.dtype_name == "uint16":
            self.torch_dtype = torch.int16  # 词表 <= 32767，位模式与 uint16 一致
            self.item_size = 2
        elif self.dtype_name == "uint32":
            self.torch_dtype = torch.int32
            self.item_size = 4
        else:
            raise ValueError(f"不支持的 dtype: {self.dtype_name}")

        self.vocab_size = int(self.meta.get("vocab_size", ByteTokenizer.vocab_size))
        self.total_tokens = int(self.meta.get("total_tokens", 0))
        self.eos_id = int(self.meta.get("eos_id", 259))

        self.docs: list[tuple[int, int]] = []
        self.kind_counts: dict[str, int] = {}
        self.source_counts: dict[str, int] = {}
        with open(index_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("split", "train") != split:
                    continue
                offset = int(rec.get("offset", 0))
                length = int(rec.get("length", 0))
                if length > 0:
                    self.docs.append((offset, length))
                    kind = str(rec.get("kind") or "unknown")
                    self.kind_counts[kind] = self.kind_counts.get(kind, 0) + 1
                    src = str(rec.get("source") or "unknown")
                    self.source_counts[src] = self.source_counts.get(src, 0) + 1
        if not self.docs:
            raise ValueError(f"{index_path} 中没有 split={split} 的文档")
        self.cum_lengths: list[int] = []
        total = 0
        for _, length in self.docs:
            total += length
            self.cum_lengths.append(total)
        self.total_doc_tokens = total

        self._file = open(tokens_path, "rb")
        file_size = self._file.seek(0, 2)
        self._file.seek(0)
        expected = self.total_tokens * self.item_size
        if file_size < expected:
            raise ValueError(
                f"tokens.bin 大小 {file_size} 小于 meta 记录的 {expected} 字节，文件可能不完整"
            )
        # 使用 COPY 模式：写时复制，避免 torch.frombuffer 对只读 buffer 的警告
        self._mm = mmap.mmap(self._file.fileno(), length=0, access=mmap.ACCESS_COPY)
        # epoch 顺序采样状态：按打乱后的文档顺序完整消费每个 token
        self._epoch_rng = random.Random(0)
        self._epoch_order: list[int] = []
        self._epoch_pos = 0
        self._epoch_buf = torch.empty(0, dtype=torch.long)
        self._epoch_buf_pos = 0

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self._file.close()

    def _read_tokens(self, start: int, n: int) -> torch.Tensor:
        return torch.frombuffer(
            self._mm, dtype=self.torch_dtype, count=n, offset=start * self.item_size
        ).to(torch.long)

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: random.Random,
        cross_doc: bool = False,
    ) -> torch.Tensor:
        """返回 (B, seq_len + 1) 的 long 张量。

        cross_doc=False：按文档边界截断并用 EOS 补齐；
        cross_doc=True：跨文档拼接填满 seq_len+1，适合长上下文训练避免大量 padding。
        """
        rows = []
        for _ in range(batch_size):
            if not cross_doc:
                r = rng.randrange(self.total_doc_tokens)
                doc_i = bisect.bisect_right(self.cum_lengths, r)
                doc_offset, doc_len = self.docs[doc_i]
                start = doc_offset + rng.randrange(doc_len)
                remaining = doc_offset + doc_len - start
                n = min(seq_len + 1, remaining)
                chunk = self._read_tokens(start, n)
                if n < seq_len + 1:
                    pad = torch.full((seq_len + 1 - n,), self.eos_id, dtype=torch.long)
                    chunk = torch.cat([chunk, pad], dim=0)
                rows.append(chunk)
            else:
                need = seq_len + 1
                parts = []
                doc_i = rng.randrange(len(self.docs))
                doc_offset, doc_len = self.docs[doc_i]
                rel = rng.randrange(doc_len)
                take = min(need, doc_len - rel)
                parts.append(self._read_tokens(doc_offset + rel, take))
                need -= take
                while need > 0:
                    doc_i = (doc_i + 1) % len(self.docs)
                    doc_offset, doc_len = self.docs[doc_i]
                    take = min(need, doc_len)
                    parts.append(self._read_tokens(doc_offset, take))
                    need -= take
                rows.append(torch.cat(parts) if len(parts) > 1 else parts[0])
        return torch.stack(rows, dim=0)

    def reset_epoch(self, seed: int) -> None:
        """重置 epoch 顺序采样：每个 epoch 内按打乱后的文档顺序消费全部 token。"""
        self._epoch_rng = random.Random(seed)
        self._epoch_order = []
        self._epoch_pos = 0
        self._epoch_buf = torch.empty(0, dtype=torch.long)
        self._epoch_buf_pos = 0

    def skip_epoch_tokens(self, n: int) -> None:
        """快进 epoch 采样器 n 个 token，用于断点续训时接上原来的数据位置。"""
        while n > 0:
            if self._epoch_buf_pos < len(self._epoch_buf):
                take = min(n, len(self._epoch_buf) - self._epoch_buf_pos)
                self._epoch_buf_pos += take
                n -= take
                continue
            if self._epoch_pos >= len(self._epoch_order):
                self._epoch_order = list(range(len(self.docs)))
                self._epoch_rng.shuffle(self._epoch_order)
                self._epoch_pos = 0
            doc_offset, doc_len = self.docs[self._epoch_order[self._epoch_pos]]
            self._epoch_pos += 1
            if n >= doc_len:
                n -= doc_len
                continue
            self._epoch_buf = self._read_tokens(doc_offset + n, doc_len - n)
            self._epoch_buf_pos = 0
            n = 0

    def next_epoch_batch(self, batch_size: int, seq_len: int) -> torch.Tensor:
        """从打乱后的文档流中顺序取 (B, seq_len + 1)，跨文档拼接且不重复丢弃 token。"""
        need = seq_len + 1
        rows = []
        for _ in range(batch_size):
            while len(self._epoch_buf) - self._epoch_buf_pos < need:
                pieces = []
                if self._epoch_buf_pos < len(self._epoch_buf):
                    pieces.append(self._epoch_buf[self._epoch_buf_pos:])
                have = sum(len(p) for p in pieces)
                while have < need:
                    if self._epoch_pos >= len(self._epoch_order):
                        self._epoch_order = list(range(len(self.docs)))
                        self._epoch_rng.shuffle(self._epoch_order)
                        self._epoch_pos = 0
                    doc_offset, doc_len = self.docs[self._epoch_order[self._epoch_pos]]
                    self._epoch_pos += 1
                    chunk = self._read_tokens(doc_offset, doc_len)
                    pieces.append(chunk)
                    have += len(chunk)
                self._epoch_buf = torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.long)
                self._epoch_buf_pos = 0
            row = self._epoch_buf[self._epoch_buf_pos:self._epoch_buf_pos + need].clone()
            self._epoch_buf_pos += need
            rows.append(row)
        return torch.stack(rows, dim=0)


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def degrade(
    cfg: TinyConfig, seq_len: int, batch_size: int
) -> tuple[TinyConfig, int, int, bool]:
    """OOM 降级阶梯：seq_len 减半 → batch 降 1 → ffn_hidden 缩小 → n_layers 减少。"""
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
    if cfg.n_layers > 2:
        new_cfg = TinyConfig.from_dict(cfg.to_dict())
        new_cfg.n_layers = cfg.n_layers - 1
        print(f"[OOM] 降级 n_layers: {cfg.n_layers} -> {new_cfg.n_layers}")
        return new_cfg, seq_len, batch_size, True
    return cfg, seq_len, batch_size, False


def lr_at_step(step: int, total_steps: int, base_lr: float, warmup: int,
                schedule: str, min_ratio: float) -> float:
    """按步数返回学习率。

    - warmup：从 base_lr * (step+1)/warmup 线性升到 base_lr。
    - cosine：从 base_lr 余弦衰减到 base_lr * min_ratio。
    - constant：恒定 base_lr。
    step 为 0-based（即将执行的步）。
    """
    if schedule == "constant":
        return base_lr
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    denom = max(total_steps - warmup, 1)
    progress = min(max((step - warmup) / denom, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


def save_checkpoint(
    path: Path,
    model: TinyLM,
    optimizer: torch.optim.Optimizer,
    cfg: TinyConfig,
    step: int,
    seed: int,
    kind: str,
    loss: float,
    tokenizer_type: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "config": cfg.to_dict(),
        "tokenizer": tokenizer_type,
        "vocab_size": cfg.vocab_size,
        "stage": "pretrain",
        "kind": kind,
        "step": step,
        "seed": seed,
        "loss": loss,
    }
    torch.save(ckpt, path)


@torch.no_grad()
def evaluate_val(
    model: TinyLM,
    val_packed: "PackedTokens",
    batch_size: int,
    seq_len: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    val_batches: int,
    seed: int = 20240101,
    cross_doc: bool = False,
) -> float:
    """在固定验证集抽样上计算平均 loss，用于判断是否过拟合。"""
    was_training = model.training
    model.eval()
    rng = random.Random(seed)
    total = 0.0
    for _ in range(val_batches):
        batch = val_packed.sample_batch(batch_size, seq_len, rng, cross_doc=cross_doc)
        x = batch[:, :-1].to(device)
        y = batch[:, 1:].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            _, loss, _ = model(x, targets=y)
        total += float(loss.detach().item())
    if was_training:
        model.train()
    return total / max(val_batches, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="agent-lab 预训练（memmap 流式采样）")
    parser.add_argument("--model", choices=["dense", "moe"], default="dense")
    parser.add_argument("--data-dir", default="data/packed")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-min-ratio", type=float, default=0.1,
                        help="cosine 衰减的最小学习率比例（相对 --lr）")
    parser.add_argument("--warmup-steps", type=int, default=500,
                        help="线性 warmup 步数；0 表示关闭")
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                        help="constant=恒定学习率（旧行为）；cosine=warmup 后余弦衰减"
                             "（长训练推荐）")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--ffn-hidden", type=int, default=1024)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--n-shared-experts", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--aux-loss-coef", type=float, default=0.01)
    parser.add_argument("--use-rope", action="store_true", help="使用 RoPE 位置编码（新模型，支持长上下文）")
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--pack-cross-doc", action="store_true", help="跨文档拼接采样，长上下文训练避免 padding")
    parser.add_argument(
        "--data-order",
        choices=["epoch", "random"],
        default="epoch",
        help="epoch=按打乱后的文档顺序完整覆盖所有数据（默认）；random=旧的有放回随机采样",
    )
    parser.add_argument("--resume", default=None, help="断点 checkpoint 路径")
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=500, help="每多少步算一次验证集 loss，0 表示关闭")
    parser.add_argument("--val-batches", type=int, default=20, help="验证集抽样 batch 数")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    print(f"device={device} torch={torch.__version__}")

    packed = PackedTokens(Path(args.data_dir), split="train")
    if packed.vocab_size > 32767 and args.model:
        if packed.dtype_name == "uint16":
            raise ValueError("uint16 打包的词表大小不应超过 32767")
    print(
        f"数据: {args.data_dir} docs={len(packed.docs)} "
        f"tokens={packed.total_doc_tokens:,} vocab={packed.vocab_size} dtype={packed.dtype_name}"
    )
    print(f"  数据类型分布: {packed.kind_counts}")

    val_packed: PackedTokens | None = None
    if args.val_every > 0:
        try:
            val_packed = PackedTokens(Path(args.data_dir), split="val")
            print(
                f"验证集: docs={len(val_packed.docs)} tokens={val_packed.total_doc_tokens:,} "
                f"每 {args.val_every} 步评估 {args.val_batches} 个 batch"
            )
        except ValueError:
            print("[提示] data/packed 没有 val 划分，跳过验证集评估")

    kind = args.model
    use_moe = kind == "moe"
    seq_len = args.seq_len
    batch_size = args.batch_size

    start_step = 0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"找不到断点文件: {args.resume}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        cfg = TinyConfig.from_dict(ckpt["config"])
        saved_kind = ckpt.get("kind", "dense")
        if saved_kind != kind:
            print(f"[警告] 断点 kind={saved_kind} 与 --model={kind} 不一致，以断点配置为准")
            kind = saved_kind
            use_moe = bool(cfg.use_moe)
        model = TinyLM(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        seed = int(ckpt.get("seed", args.seed))
        tokenizer_type = ckpt.get("tokenizer", "byte")
        if cfg.use_rope:
            # RoPE 可在续训时提升上下文长度
            cfg.seq_len = max(cfg.seq_len, seq_len)
        else:
            seq_len = min(seq_len, cfg.seq_len)
        print(f"已恢复断点: {resume_path} step={start_step}")
    else:
        cfg = TinyConfig(
            vocab_size=packed.vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            seq_len=seq_len,
            ffn_hidden=args.ffn_hidden,
            use_moe=use_moe,
            n_experts=args.n_experts,
            n_shared_experts=args.n_shared_experts,
            top_k=args.top_k,
            aux_loss_coef=args.aux_loss_coef,
            use_rope=bool(args.use_rope),
            rope_theta=float(args.rope_theta),
        )
        model = TinyLM(cfg).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        seed = args.seed
        tokenizer_type = "byte" if packed.vocab_size <= ByteTokenizer.vocab_size else "bpe"
        cfg.seq_len = max(cfg.seq_len, seq_len)

    packed.reset_epoch(seed)
    if args.data_order == "epoch":
        if start_step > 0:
            skipped = start_step * args.grad_accum * batch_size * (seq_len + 1)
            packed.skip_epoch_tokens(skipped)
            print(
                f"采样顺序: epoch（已快进 {skipped:,} token，接续 step={start_step} 的位置）"
            )
        else:
            print("采样顺序: epoch（按打乱后的文档顺序完整覆盖所有已打包数据）")
    else:
        print("采样顺序: random（有放回随机采样）")

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"模型: kind={kind} params={n_params:,} d_model={cfg.d_model} "
        f"n_layers={cfg.n_layers} n_heads={cfg.n_heads} ffn={cfg.ffn_hidden} "
        f"experts={cfg.n_experts}+{cfg.n_shared_experts} rope={cfg.use_rope} "
        f"seq={seq_len} batch={batch_size} grad_accum={args.grad_accum} lr={args.lr}"
    )

    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    out_dir = Path(args.output_dir)
    latest_path = out_dir / f"pretrain_{kind}_latest.pt"
    final_path = out_dir / f"pretrain_{kind}.pt"

    step = start_step
    last_loss = float("nan")
    tokens_seen = 0
    t0 = time.time()
    use_checkpoint = bool(args.grad_checkpoint)

    while step < args.steps:
        # 每步设置学习率（warmup -> cosine 衰减）
        cur_lr = lr_at_step(
            step, args.steps, args.lr, args.warmup_steps,
            args.lr_schedule, args.lr_min_ratio,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)
        try:
            step_loss_sum = 0.0
            step_aux_sum = 0.0
            for micro in range(args.grad_accum):
                if args.data_order == "epoch":
                    batch = packed.next_epoch_batch(batch_size, seq_len)
                else:
                    rng = random.Random(seed + step * 100003 + micro * 7919)
                    batch = packed.sample_batch(
                        batch_size, seq_len, rng, cross_doc=bool(args.pack_cross_doc)
                    )
                x = batch[:, :-1].to(device)
                y = batch[:, 1:].to(device)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    logits, loss, aux = model(x, targets=y, use_checkpoint=use_checkpoint)
                    total = loss + cfg.aux_loss_coef * aux
                    scaled = total / args.grad_accum

                scaled.backward()
                step_loss_sum += float(total.detach().item())
                step_aux_sum += float(aux.detach().item())
                tokens_seen += batch_size * seq_len

            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

            step += 1
            last_loss = step_loss_sum / args.grad_accum
            if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
                mem = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                tps = tokens_seen / max(time.time() - t0, 1e-6)
                print(
                    f"[pretrain-{kind}] step {step}/{args.steps} "
                    f"loss={last_loss:.4f} aux={step_aux_sum / args.grad_accum:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"seq={seq_len} batch={batch_size} peak_mem={mem:.2f}GB "
                    f"tokens/s={tps:.0f}"
                )

            if val_packed is not None and step % args.val_every == 0:
                val_loss = evaluate_val(
                    model, val_packed, batch_size, seq_len, device,
                    amp_enabled, amp_dtype, args.val_batches,
                    cross_doc=bool(args.pack_cross_doc),
                )
                print(
                    f"  [val] step {step} val_loss={val_loss:.4f} "
                    f"gap={val_loss - last_loss:+.4f}"
                )

            if step % args.save_every == 0 and step < args.steps:
                save_checkpoint(
                    latest_path, model, optimizer, cfg, step, seed, kind, last_loss, tokenizer_type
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
                    "多次降级后仍 OOM：请关闭后台程序、减小 batch/模型配置、"
                    "调大页面文件，或改用更小配置后重试。"
                ) from exc
            cfg = new_cfg
            seq_len = new_seq
            batch_size = new_batch
            cfg.seq_len = max(cfg.seq_len, seq_len)
            print(
                f"[OOM] 已降级为 seq={seq_len} batch={batch_size} "
                f"ffn={cfg.ffn_hidden} layers={cfg.n_layers}；模型将重建，"
                f"从当前步 {step} 继续"
            )
            model = TinyLM(cfg).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            tokens_seen = 0
            t0 = time.time()

    save_checkpoint(
        latest_path, model, optimizer, cfg, step, seed, kind, last_loss, tokenizer_type
    )
    save_checkpoint(
        final_path, model, optimizer, cfg, step, seed, kind, last_loss, tokenizer_type
    )
    packed.close()
    if val_packed is not None:
        val_packed.close()
    print(f"[pretrain-{kind}] 完成: step={step} final_loss={last_loss:.4f} 保存={final_path}")


if __name__ == "__main__":
    main()
