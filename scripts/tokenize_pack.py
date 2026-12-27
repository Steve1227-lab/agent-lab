"""Tokenizer 训练/加载与 memmap 数据打包。

- --tokenizer byte：字节级 tokenizer（vocab 260），用于烟测与最小闭环。
- --tokenizer bpe ：纯 Python byte-level BPE（vocab 4096–8192），从语料抽样训练。
- 输出 tokens.bin（uint16/uint32 连续 token 流）+ index.idx（每篇文档的 offset/length/split）
  + meta.json + tokenizer.json（bpe 时）。

用法：
    python scripts/tokenize_pack.py --input data/processed --tokenizer bpe --vocab-size 8192 --seq-len 512
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.tokenizer_bpe import (  # noqa: E402
    BASE_VOCAB, BOS_ID, EOS_ID, PAD_ID, UNK_ID, ByteBPETokenizer, train_bpe,
)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_SYSTEM = "你是一个有用的助手。"


class ByteTokenizer:
    """字节级 UTF-8 tokenizer，vocab 260。"""

    vocab_size = BASE_VOCAB
    bos_id = BOS_ID
    eos_id = EOS_ID

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="ignore"))

    def decode(self, ids) -> str:
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        data = {
            "type": "byte",
            "vocab_size": BASE_VOCAB,
            "special_tokens": {"<pad>": PAD_ID, "<unk>": UNK_ID,
                               "<bos>": BOS_ID, "<eos>": EOS_ID},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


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


def render_record(rec: dict, kind: str) -> str:
    if "text" in rec:
        return str(rec.get("text") or "")
    return render_chat(rec)


def infer_kind(stem: str, rec: dict) -> str:
    """按文件名与内容判断样本类型；无法从文件名判断时按内容归类。"""
    low = stem.lower()
    if "pretrain" in low:
        return "pretrain"
    if "general" in low or "chat" in low:
        return "general"
    if "tool" in low:
        return "tools"
    if "text" in rec and not rec.get("messages"):
        return "pretrain"
    msgs = rec.get("messages") or []
    if rec.get("tools") or any(isinstance(m, dict) and m.get("role") == "tool" for m in msgs):
        return "tools"
    return "general"


def collect_input_files(inputs: list[str]) -> list[Path]:
    """收集输入目录/文件下的全部 JSONL（递归），确保所有已下载并清洗的数据都被打包。"""
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*.jsonl") if q.is_file()))
        elif p.exists():
            files.append(p)
    # 去重并保持顺序
    seen = set()
    out = []
    for f in files:
        key = str(f.resolve())
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def gather_training_sample(files: list[Path], max_chars: int) -> list[str]:
    """从所有输入文件均匀抽样文本训练 tokenizer，避免只看到第一个大文件。"""
    if not files or max_chars <= 0:
        return []
    per_file = max(1, max_chars // len(files))
    texts: list[str] = []
    total = 0
    consumed_lines: dict[Path, int] = {}

    def scan(path: Path, quota: int, skip_lines: int) -> int:
        nonlocal total
        read = 0
        added_chars = 0
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line_idx, line in enumerate(f):
                if line_idx < skip_lines:
                    continue
                read += 1
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                text = render_record(rec, path.stem)
                if not text:
                    continue
                texts.append(text)
                added_chars += len(text)
                total += len(text)
                if added_chars >= quota or total >= max_chars:
                    break
        consumed_lines[path] = skip_lines + read
        return added_chars

    for path in files:
        if total >= max_chars:
            break
        scan(path, per_file, 0)
    # 若各文件配额未凑满 max_chars，再从各文件已读位置之后补足
    if total < max_chars:
        for path in files:
            if total >= max_chars:
                break
            scan(path, max_chars - total, consumed_lines.get(path, 0))
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Tokenizer 训练/加载与 memmap 打包")
    parser.add_argument("--input", nargs="+", default=["data/processed"])
    parser.add_argument("--tokenizer", choices=["byte", "bpe"], default="bpe")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--output-dir", default="data/packed")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--train-sample-chars", type=int, default=4_000_000)
    parser.add_argument("--max-docs", type=int, default=0, help="调试用：最多打包多少条文档，0 表示不限")
    args = parser.parse_args()

    files = collect_input_files(args.input)
    if not files:
        print("没有找到输入 JSONL。请先运行 scripts/clean_filter.py。")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"

    t0 = time.time()
    if args.tokenizer == "byte":
        tokenizer = ByteTokenizer()
        tokenizer.save(tok_path)
        tok_type = "byte"
    else:
        if tok_path.exists():
            tokenizer = ByteBPETokenizer.load(tok_path)
            if tokenizer.vocab_size != args.vocab_size:
                print(f"已存在 tokenizer.json（vocab={tokenizer.vocab_size}），"
                      f"与 --vocab-size={args.vocab_size} 不一致，将重新训练")
                tokenizer = None
        else:
            tokenizer = None
        if tokenizer is None:
            print(f"[tokenizer] 从语料抽样 {args.train_sample_chars:,} 字符训练 BPE（vocab={args.vocab_size}）")
            sample_texts = gather_training_sample(files, args.train_sample_chars)
            sample_chars = sum(len(t) for t in sample_texts)
            print(f"[tokenizer] 抽样 {len(sample_texts)} 篇，{sample_chars:,} 字符")
            tokenizer = train_bpe(sample_texts, vocab_size=args.vocab_size,
                                  max_chars=args.train_sample_chars, verbose=True)
            tokenizer.save(tok_path)
        tok_type = "bpe"

    vocab_size = tokenizer.vocab_size
    dtype = "uint16" if vocab_size <= 65535 else "uint32"
    arr_code = "H" if dtype == "uint16" else "I"
    arr_bytes = 2 if dtype == "uint16" else 4

    tokens_path = out_dir / "tokens.bin"
    index_path = out_dir / "index.idx"
    meta_path = out_dir / "meta.json"

    total_tokens = 0
    total_docs = 0
    kept_docs = 0
    skipped_docs = 0
    split_counts = {"train": 0, "val": 0}
    kind_counts = {"pretrain": 0, "general": 0, "tools": 0}
    source_counts: dict[str, int] = {}
    buf = array.array(arr_code)
    buf_limit = 200000

    val_threshold = int(args.val_ratio * (1 << 32))

    with open(tokens_path, "wb") as tok_f, open(index_path, "w", encoding="utf-8") as idx_f:
        for path in files:
            stem = path.stem
            print(f"[打包] {path}")
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    total_docs += 1
                    try:
                        rec = json.loads(line)
                    except Exception:
                        skipped_docs += 1
                        continue
                    if not isinstance(rec, dict):
                        skipped_docs += 1
                        continue
                    kind = infer_kind(stem, rec)
                    text = render_record(rec, kind)
                    if not text:
                        skipped_docs += 1
                        continue
                    ids = [BOS_ID] + tokenizer.encode(text) + [EOS_ID]
                    if len(ids) < 3:
                        skipped_docs += 1
                        continue
                    doc_id = str(rec.get("id") or f"{stem}-{total_docs}")
                    source = str((rec.get("meta") or {}).get("source") or stem)
                    digest = hashlib.md5(doc_id.encode("utf-8")).digest()
                    val_bucket = int.from_bytes(digest[:4], "little")
                    split = "val" if val_bucket < val_threshold else "train"

                    start = total_tokens
                    buf.extend(ids)
                    total_tokens += len(ids)
                    if len(buf) >= buf_limit:
                        if sys.byteorder == "big":
                            buf.byteswap()
                        tok_f.write(buf.tobytes())
                        if sys.byteorder == "big":
                            buf.byteswap()
                        buf = array.array(arr_code)

                    idx_f.write(json.dumps({
                        "id": doc_id,
                        "source": source,
                        "kind": kind,
                        "offset": start,
                        "length": len(ids),
                        "split": split,
                    }, ensure_ascii=False) + "\n")
                    kept_docs += 1
                    split_counts[split] += 1
                    kind_counts[kind] = kind_counts.get(kind, 0) + 1
                    source_counts[source] = source_counts.get(source, 0) + 1
                    if args.max_docs and kept_docs >= args.max_docs:
                        break
            if args.max_docs and kept_docs >= args.max_docs:
                break

        if len(buf) > 0:
            if sys.byteorder == "big":
                buf.byteswap()
            tok_f.write(buf.tobytes())

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": tok_type,
        "vocab_size": vocab_size,
        "dtype": dtype,
        "seq_len": args.seq_len,
        "total_tokens": total_tokens,
        "total_docs": kept_docs,
        "seen_docs": total_docs,
        "skipped_docs": skipped_docs,
        "splits": split_counts,
        "kinds": kind_counts,
        "sources": source_counts,
        "tokens_file": "tokens.bin",
        "index_file": "index.idx",
        "tokens_bytes": total_tokens * arr_bytes,
        "val_ratio": args.val_ratio,
        "loss_mask": False,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[完成] docs={kept_docs} tokens={total_tokens:,} dtype={dtype} "
          f"tokens.bin={meta['tokens_bytes'] / (1 << 20):.1f} MB")
    print(f"  splits={split_counts} kinds={kind_counts}")
    print(f"  用时 {meta['elapsed_sec']}s，输出目录 {out_dir}")


if __name__ == "__main__":
    main()
