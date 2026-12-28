#!/usr/bin/env python3
"""按 catalog 配额裁剪 processed 数据，并清理 raw/interim 等重复中间层。

用法：
    python scripts/cleanup_data.py --trim --delete-raw --yes
    python scripts/cleanup_data.py --trim --delete-raw            # 只预览，不执行

目标：保留 processed + packed 后，data/ 总大小尽量 <= 8GB。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

_CJK_RE = re.compile(r"[\u3400-\u9fff]")

KIND_BY_FILE = {
    "pretrain.jsonl": "pretrain_text",
    "sft_general.jsonl": "general_chat",
    "sft_tools.jsonl": "tool_chat",
}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return cjk + max(1, other // 4)


def record_tokens(rec: dict) -> int:
    if "text" in rec:
        return estimate_tokens(str(rec.get("text") or ""))
    total = 0
    for m in rec.get("messages") or []:
        total += estimate_tokens(str(m.get("content") or ""))
    return total


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def human(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f}GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f}MB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.1f}KB"
    return f"{n}B"


def load_quotas(catalog_path: Path) -> dict[str, int]:
    if not catalog_path.exists():
        print(f"[警告] 找不到 catalog: {catalog_path}，跳过裁剪")
        return {}
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    quotas: dict[str, int] = {}
    for s in data.get("sources", []):
        if not s.get("enabled", True):
            continue
        quotas[str(s["name"])] = int(s.get("quota_tokens") or 0)
    return quotas


def trim_file(path: Path, quotas: dict[str, int], yes: bool) -> None:
    if not path.exists():
        return
    kind = KIND_BY_FILE.get(path.name)
    if kind is None:
        print(f"[跳过] 未识别的 processed 文件: {path.name}")
        return

    before_size = path.stat().st_size
    totals: dict[str, int] = {}
    line_count = 0
    bad = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line_count += 1
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                bad += 1
                continue
            source = str((rec.get("meta") or {}).get("source") or "_unknown")
            totals[source] = totals.get(source, 0) + record_tokens(rec)

    total_tokens = sum(totals.values())
    over = {s: t for s, t in totals.items() if quotas.get(s) is not None and t > quotas[s]}
    print(
        f"\n[文件] {path.name}  kind={kind}  {line_count} 行  "
        f"约 {total_tokens / 1e6:.1f}M token  {human(before_size)}"
    )
    if bad:
        print(f"  [警告] 发现 {bad} 行无法解析 JSON，裁剪时会丢弃")
    if not over:
        print("  已符合配额，无需裁剪")
        return

    ratios: dict[str, float] = {}
    for source, tokens in totals.items():
        quota = quotas.get(source)
        if quota is None:
            print(f"  [保留] 未登记来源 {source}: {tokens / 1e6:.1f}M token")
            continue
        ratios[source] = min(1.0, quota / tokens) if tokens > 0 else 1.0

    print("  需要裁剪的来源:")
    for source in sorted(over, key=lambda s: totals[s], reverse=True):
        print(
            f"    {source:24s} {totals[source] / 1e6:7.1f}M -> "
            f"{quotas[source] / 1e6:7.1f}M"
        )

    if not yes:
        print("  [预览] 未加 --yes，不修改文件")
        return

    tmp = path.with_suffix(path.suffix + ".tmp")
    kept = 0
    kept_tokens = 0
    used: dict[str, int] = {}
    seen: dict[str, int] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fin, \
            tmp.open("w", encoding="utf-8") as fout:
        for line in fin:
            raw = line.rstrip("\n")
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            source = str((rec.get("meta") or {}).get("source") or "_unknown")
            tok = record_tokens(rec)
            ratio = ratios.get(source)
            idx = seen.get(source, 0)
            seen[source] = idx + 1
            if ratio is None or ratio >= 1.0:
                keep = True
            else:
                # 均匀抽取：ratio=0.5 时每隔一条保留一条，ratio=0.75 时保留 3/4
                keep = int((idx + 1) * ratio) > int(idx * ratio)
                quota = quotas.get(source, 0)
                if keep and used.get(source, 0) + tok > quota:
                    keep = False
            if not keep:
                continue
            fout.write(raw + "\n")
            kept += 1
            kept_tokens += tok
            used[source] = used.get(source, 0) + tok

    os.replace(tmp, path)
    after_size = path.stat().st_size
    print(
        f"  [完成] 保留 {kept}/{line_count} 行，约 {kept_tokens / 1e6:.1f}M token，"
        f"大小 {human(before_size)} -> {human(after_size)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="裁剪 processed 数据并清理中间层")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--interim-dir", default="data/interim")
    parser.add_argument("--meta-dir", default="data/meta")
    parser.add_argument("--catalog", default="data/meta/catalog.json")
    parser.add_argument("--max-gb", type=float, default=8.0)
    parser.add_argument("--trim", action="store_true", help="按 catalog 配额裁剪 processed")
    parser.add_argument("--delete-raw", action="store_true", help="删除 data/raw 与 data/interim")
    parser.add_argument("--reset-progress", action="store_true", help="删除 data/meta/progress_*.json")
    parser.add_argument("--delete-pycache", action="store_true", help="删除项目内 __pycache__")
    parser.add_argument("--yes", action="store_true", help="真正执行；不加则只预览")
    args = parser.parse_args()

    processed = Path(args.processed_dir)
    raw = Path(args.raw_dir)
    interim = Path(args.interim_dir)
    meta = Path(args.meta_dir)
    catalog = Path(args.catalog)

    print("=== 当前数据占用 ===")
    for p in sorted(Path("data").iterdir()) if Path("data").exists() else []:
        if p.is_dir():
            print(f"  {p}: {human(dir_size(p))}")
        else:
            print(f"  {p}: {human(dir_size(p))}")
    print(f"  data 合计: {human(dir_size(Path('data')))}")
    if Path("outputs").exists():
        print(f"  outputs: {human(dir_size(Path('outputs')))}")

    if args.trim:
        quotas = load_quotas(catalog)
        if quotas:
            for name in ("pretrain.jsonl", "sft_general.jsonl", "sft_tools.jsonl"):
                trim_file(processed / name, quotas, yes=args.yes)

    if args.delete_raw:
        for d in (raw, interim):
            if d.exists():
                size = dir_size(d)
                if args.yes:
                    shutil.rmtree(d)
                    print(f"[删除] {d} 释放 {human(size)}")
                else:
                    print(f"[预览] 将删除 {d}（可释放 {human(size)}）")
        # 原始文件删掉后，旧的断点偏移已失效；一并重置，避免以后 --resume 只抓尾部
        files = sorted(meta.glob("progress_*.json")) if meta.exists() else []
        if files:
            if args.yes:
                for p in files:
                    p.unlink()
                print(f"[删除] {len(files)} 个 progress_*.json（原始文件已删，断点失效）")
            else:
                print(f"[预览] 将同时删除 {len(files)} 个 progress_*.json")

    if args.reset_progress:
        files = sorted(meta.glob("progress_*.json")) if meta.exists() else []
        if files:
            if args.yes:
                for p in files:
                    p.unlink()
                print(f"[删除] {len(files)} 个 progress_*.json")
            else:
                print(f"[预览] 将删除 {len(files)} 个 progress_*.json")

    if args.delete_pycache:
        removed = 0
        for p in Path(".").rglob("__pycache__"):
            if ".git" in p.parts:
                continue
            if args.yes:
                shutil.rmtree(p, ignore_errors=True)
            removed += 1
        print(f"[{'删除' if args.yes else '预览'}] {removed} 个 __pycache__")

    if not args.yes:
        print("\n[提示] 当前是预览模式，确认无误后加 --yes 执行。")
        return

    data_size = dir_size(Path("data"))
    print(f"\n=== 清理后 data 合计: {human(data_size)} ===")
    limit = args.max_gb * (1 << 30)
    if data_size > limit:
        print(f"[警告] 仍超过 {args.max_gb:g}GB 目标，可继续降低 catalog 配额后重新裁剪。")
    else:
        print(f"[完成] 已控制在 {args.max_gb:g}GB 以内。")


if __name__ == "__main__":
    main()
