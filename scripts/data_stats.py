"""数据统计：样本数、token 数、长度分布、去重率、来源分布。

读取 data/processed/*.jsonl 与 data/packed/meta.json、index.idx，
结合 data/meta/report.json，输出 data/meta/stats.json 并打印摘要。

用法：
    python scripts/data_stats.py
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

_CJK_RE = re.compile(r"[\u3400-\u9fff]")

BUCKETS = [
    ("<100", 0, 100),
    ("100-500", 100, 500),
    ("500-2000", 500, 2000),
    ("2000-10000", 2000, 10000),
    (">=10000", 10000, 10 ** 12),
]


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return cjk + max(1, other // 4)


def record_text(rec: dict) -> str:
    if "text" in rec:
        return str(rec.get("text") or "")
    return "\n".join(str(m.get("content") or "") for m in rec.get("messages") or [])


def stats_for_processed(processed_dir: Path) -> dict:
    out = {}
    for path in sorted(processed_dir.glob("*.jsonl")):
        samples = 0
        tokens = 0
        chars = 0
        sources = Counter()
        buckets = Counter()
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                samples += 1
                text = record_text(rec)
                n = len(text)
                chars += n
                tokens += estimate_tokens(text)
                src = str((rec.get("meta") or {}).get("source") or path.stem)
                sources[src] += 1
                for name, lo, hi in BUCKETS:
                    if lo <= n < hi:
                        buckets[name] += 1
                        break
        out[path.name] = {
            "samples": samples,
            "est_tokens": tokens,
            "total_chars": chars,
            "avg_chars": round(chars / samples, 1) if samples else 0,
            "length_buckets": {name: buckets.get(name, 0) for name, _, _ in BUCKETS},
            "sources": dict(sources.most_common()),
        }
    return out


def stats_for_packed(packed_dir: Path) -> dict:
    meta_path = packed_dir / "meta.json"
    index_path = packed_dir / "index.idx"
    tokens_path = packed_dir / "tokens.bin"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    doc_lengths = []
    sources = Counter()
    splits = Counter()
    kinds = Counter()
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                doc_lengths.append(int(item.get("length") or 0))
                sources[str(item.get("source") or "")] += 1
                splits[str(item.get("split") or "")] += 1
                kinds[str(item.get("kind") or "")] += 1
    avg_len = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0
    out = {
        "meta": meta,
        "tokens_bin_exists": tokens_path.exists(),
        "tokens_bin_bytes": tokens_path.stat().st_size if tokens_path.exists() else 0,
        "docs": len(doc_lengths),
        "avg_tokens_per_doc": round(avg_len, 1),
        "min_doc_tokens": min(doc_lengths) if doc_lengths else 0,
        "max_doc_tokens": max(doc_lengths) if doc_lengths else 0,
        "splits": dict(splits),
        "kinds": dict(kinds),
        "sources": dict(sources.most_common()),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="数据统计报告")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--packed-dir", default="data/packed")
    parser.add_argument("--meta-dir", default="data/meta")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    packed_dir = Path(args.packed_dir)
    meta_dir = Path(args.meta_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)

    report_path = meta_dir / "report.json"
    clean_report = {}
    if report_path.exists():
        try:
            clean_report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            clean_report = {}

    result = {
        "processed": stats_for_processed(processed_dir),
        "packed": stats_for_packed(packed_dir),
        "clean_report": {
            "total_seen": clean_report.get("total_seen"),
            "total_kept": clean_report.get("total_kept"),
            "dedup_rate": clean_report.get("dedup_rate"),
            "drop_reasons": clean_report.get("drop_reasons"),
        },
    }
    out_path = meta_dir / "stats.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== 清洗后数据 ===")
    for name, st in result["processed"].items():
        print(f"  {name}: samples={st['samples']} est_tokens={st['est_tokens']:,} "
              f"avg_chars={st['avg_chars']}")
        print(f"    来源: {st['sources']}")
        print(f"    长度分布: {st['length_buckets']}")
    print("=== 打包数据 ===")
    pk = result["packed"]
    if pk:
        print(f"  tokens={pk['meta'].get('total_tokens', 0):,} docs={pk['docs']} "
              f"dtype={pk['meta'].get('dtype')} vocab={pk['meta'].get('vocab_size')} "
              f"tokens.bin={pk['tokens_bin_bytes'] / (1 << 20):.1f} MB")
        print(f"  splits={pk['splits']} kinds={pk['kinds']}")
        print(f"  平均每篇 token={pk['avg_tokens_per_doc']}")
    else:
        print("  （尚未打包）")
    if clean_report:
        print("=== 去重与丢弃 ===")
        print(f"  seen={clean_report.get('total_seen')} kept={clean_report.get('total_kept')} "
              f"dedup_rate={clean_report.get('dedup_rate')}")
        print(f"  drop_reasons={clean_report.get('drop_reasons')}")
    print(f"统计已写入 {out_path}")


if __name__ == "__main__":
    main()
