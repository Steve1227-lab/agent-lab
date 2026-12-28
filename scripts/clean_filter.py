"""清洗、去重、安全与质量过滤。

读取 data/interim 与 data/raw 下的统一 JSONL，执行：
- 格式归一化（instruction/input/output、ShareGPT、dialog 等直接转 messages）
- JSON 与 schema 校验（截断、空消息、角色错序丢弃）
- 长度过滤、重复字符/重复行过滤、AI 模板套话过滤
- 安全过滤（隐私号码、成人、违法、有害关键词）
- 精确 sha256 去重 + SimHash 近似去重
- 工具参数合法性检查（绝对路径、越界路径、非法表达式）

输出：
- data/processed/pretrain.jsonl
- data/processed/sft_general.jsonl
- data/processed/sft_tools.jsonl
- data/meta/report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}
MIN_TEXT_CHARS = 20
MAX_TEXT_CHARS = 200000
MIN_CHAT_CHARS = 8
MAX_CHAT_CHARS = 120000

PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD_RE = re.compile(
    r"(?<![0-9A-Za-z])[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?![0-9A-Za-z])"
)
DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)

SAFETY_KEYWORDS = [
    "儿童色情", "色情网站", "裸聊", "成人视频", "制毒", "毒品交易", "贩卖毒品",
    "制作炸弹", "爆炸物制作", "恐怖袭击", "自杀方法", "怎么自杀", "如何自杀",
    "child porn", "csam", "how to make a bomb", "make a bomb", "buy drugs",
    "sell drugs", "terrorist attack",
]
SAFETY_KEYWORDS_LOWER = [k.lower() for k in SAFETY_KEYWORDS]

PATH_ARG_KEYS = ("path", "file_path", "filename", "dir", "directory", "target", "root")
TOOL_SOURCES = {
    "agenttrove", "ultradata_sft_agent", "apigen_mt_5k",
    "tool_use_dpo_100k", "whiteswan_agentic_a1",
}
GENERAL_CHAT_SOURCES = {
    "smoltalk_chinese",
    # 真实生活 / 社区 / 多轮对话源：强制归入通用 SFT，避免被误判为工具数据
    "coig_cqia", "sharegpt_zh", "lccc", "zhihu_kol", "moss_003_general",
    "tiger_sft_zh", "olcc", "oasst1_zh", "dolly_15k", "alpaca_zh", "coig_leetcode",
}

_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_CJK_GAP_RE = re.compile(
    r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff，。！？、；：）】》])"
    r"|(?<=[，。！？、；：（【《])\s+(?=[\u3400-\u9fff])"
)
BOILERPLATE_RE = re.compile(
    r"(作为(一个|一名)?(AI|人工智能)(语言)?模型|as an ai language model)",
    re.IGNORECASE,
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return cjk + max(1, other // 4)


def record_tokens(rec: dict) -> int:
    if "text" in rec:
        return estimate_tokens(rec.get("text") or "")
    return sum(estimate_tokens(str(m.get("content") or "")) for m in rec.get("messages") or [])


def canonical_text(rec: dict) -> str:
    if "text" in rec:
        return str(rec.get("text") or "")
    parts = []
    for m in rec.get("messages") or []:
        parts.append(f"{m.get('role', '')}:{m.get('content', '')}")
    return "\n".join(parts)


def is_repetitive(text: str) -> bool:
    sample = re.sub(r"\s+", "", text[:2000])
    if len(sample) < 80:
        return False
    return len(set(sample)) < 8


def has_safety_issue(text: str) -> bool:
    if PHONE_RE.search(text) or ID_CARD_RE.search(text):
        return True
    low = text.lower()
    for kw in SAFETY_KEYWORDS_LOWER:
        if kw in low:
            return True
    return False


MINHASH_NUM_HASHES = 8
MINHASH_MAX_SHINGLES = 64
MINHASH_SEEDS = [
    0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F,
    0x165667B1, 0xD3A2646C, 0xFD7046C5, 0xB55A4F09,
]


def minhash_signature(text: str) -> tuple:
    """字符 5-gram 的 MinHash 签名（用于近似去重）。

    长文本从开头、中间、结尾各取一段，避免被公共 system prompt 主导。
    """
    n = len(text)
    if n < 5:
        return ()
    if n <= 4000:
        sample = text
    else:
        w = 1300
        mid = n // 2
        sample = text[:w] + text[max(0, mid - w // 2):mid + w // 2] + text[-w:]
    m = len(sample)
    step = max(1, (m - 4) // MINHASH_MAX_SHINGLES)
    sig = [0xFFFFFFFF] * MINHASH_NUM_HASHES
    seeds = MINHASH_SEEDS
    for i in range(0, m - 4, step):
        h = zlib.crc32(sample[i:i + 5].encode("utf-8", errors="ignore")) & 0xFFFFFFFF
        for k in range(MINHASH_NUM_HASHES):
            v = h ^ seeds[k]
            if v < sig[k]:
                sig[k] = v
    return tuple(sig)


class NearDeduper:
    """基于 MinHash 分桶（LSH）的近似去重。"""

    def __init__(self, bands: int = 4, min_match: int = 7, max_bucket: int = 64):
        self.bands = bands
        self.per_band = MINHASH_NUM_HASHES // bands
        self.min_match = min_match
        self.max_bucket = max_bucket
        self.buckets: dict[tuple[int, tuple], list[tuple]] = defaultdict(list)

    def _band_keys(self, sig: tuple):
        for b in range(self.bands):
            lo = b * self.per_band
            yield b, sig[lo:lo + self.per_band]

    def is_duplicate(self, sig: tuple) -> bool:
        if not sig:
            return False
        for key in self._band_keys(sig):
            for other in self.buckets.get(key, ()):
                matches = sum(1 for a, b in zip(sig, other) if a == b)
                if matches >= self.min_match:
                    return True
        return False

    def add(self, sig: tuple) -> None:
        if not sig:
            return
        for key in self._band_keys(sig):
            bucket = self.buckets[key]
            if len(bucket) < self.max_bucket:
                bucket.append(sig)


def _role_norm(role) -> str | None:
    if not isinstance(role, str):
        return None
    r = role.strip().lower()
    if r in ("system",):
        return "system"
    if r in ("user", "human", "prompter"):
        return "user"
    if r in ("assistant", "model", "gpt", "ai"):
        return "assistant"
    if r in ("tool", "function", "observation"):
        return "tool"
    return None


def despace_cjk(text: str) -> str:
    """去掉中文词之间的空格（LCCC 等分词后数据常见）。"""
    if not isinstance(text, str):
        return ""
    prev = None
    cur = text
    while cur != prev:
        prev = cur
        cur = _CJK_GAP_RE.sub("", cur)
    return cur.strip()


def _msgs_from_sharegpt(items: list) -> list[dict]:
    msgs: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if "human" in item or "assistant" in item:
            human = item.get("human")
            assistant = item.get("assistant")
            if isinstance(human, str) and human.strip():
                msgs.append({"role": "user", "content": human.strip()})
            if isinstance(assistant, str) and assistant.strip():
                msgs.append({"role": "assistant", "content": assistant.strip()})
            continue
        role = _role_norm(item.get("from") or item.get("role"))
        val = item.get("value") if "value" in item else item.get("content")
        if role is None or val is None:
            continue
        content = str(val).strip()
        if content:
            msgs.append({"role": role, "content": content})
    return msgs


def normalize_record(rec: dict) -> dict:
    """把 instruction / ShareGPT / dialog 等原始格式统一成 messages。"""
    if not isinstance(rec, dict):
        return rec
    if "text" in rec or "messages" in rec:
        return rec

    msgs: list[dict] | None = None
    if any(k in rec for k in ("instruction", "question", "prompt")) and any(
        k in rec for k in ("output", "response", "answer", "target")
    ):
        instr = rec.get("instruction") or rec.get("question") or rec.get("prompt") or ""
        extra = rec.get("input") or rec.get("context") or ""
        out = rec.get("output") or rec.get("response") or rec.get("answer") or rec.get("target") or ""
        if isinstance(instr, str) and isinstance(out, str):
            user = instr.strip()
            if isinstance(extra, str) and extra.strip():
                user = (user + "\n" + extra.strip()).strip()
            if user and out.strip():
                msgs = [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": out.strip()},
                ]
                meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
                for k in ("category", "answer_from", "human_verified"):
                    if rec.get(k) is not None:
                        meta.setdefault(k, rec[k])
                rec["meta"] = meta

    if msgs is None and isinstance(rec.get("conversation"), list):
        msgs = _msgs_from_sharegpt(rec["conversation"])
    if msgs is None and isinstance(rec.get("conversations"), list):
        msgs = _msgs_from_sharegpt(rec["conversations"])
    if msgs is None and isinstance(rec.get("dialog"), list):
        msgs = []
        for i, utt in enumerate(rec["dialog"]):
            if not isinstance(utt, str):
                continue
            content = despace_cjk(utt)
            if not content:
                continue
            role = "user" if i % 2 == 0 else "assistant"
            if msgs and msgs[-1]["role"] == role:
                msgs[-1]["content"] += "\n" + content
            else:
                msgs.append({"role": role, "content": content})

    if msgs:
        rec["messages"] = msgs
        # 原始格式字段已转换为 messages，移除以免输出冗余
        for k in ("instruction", "input", "output", "response", "answer", "target",
                  "question", "prompt", "context", "conversation", "conversations", "dialog"):
            rec.pop(k, None)
    return rec


def has_repeated_lines(text: str, max_repeat: int = 3) -> bool:
    """检测大量重复行（模板/复读垃圾数据的常见特征）。"""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) < max_repeat + 1:
        return False
    counts = Counter(lines)
    return any(c > max_repeat for c in counts.values())


def validate_and_route(rec: dict, source: str):
    """返回 (kind, reason)。kind 为 pretrain/general/tools/None。"""
    if not isinstance(rec, dict):
        return None, "invalid_schema"
    rec = normalize_record(rec)

    if "text" in rec:
        text = rec.get("text")
        if not isinstance(text, str) or not text.strip():
            return None, "empty_text"
        text = text.strip()
        if len(text) < MIN_TEXT_CHARS:
            return None, "too_short"
        if len(text) > MAX_TEXT_CHARS:
            return None, "too_long"
        if is_repetitive(text):
            return None, "repetitive"
        if has_repeated_lines(text):
            return None, "repetitive_lines"
        if BOILERPLATE_RE.search(text):
            return None, "boilerplate"
        if has_safety_issue(text):
            return None, "safety"
        rec["text"] = text
        return "pretrain", None

    msgs = rec.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None, "empty_messages"

    total_chars = 0
    seen_assistant = False
    clean_msgs = []
    for m in msgs:
        if not isinstance(m, dict):
            return None, "invalid_schema"
        role = m.get("role")
        if role not in ALLOWED_ROLES:
            return None, "invalid_role"
        content = m.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = str(content)
        content = content.strip()
        if not content:
            if role == "tool":
                content = "(empty result)"
            elif role == "system":
                continue
            else:
                return None, "empty_message"
        if role == "tool" and not seen_assistant:
            return None, "role_order"
        if role == "assistant":
            seen_assistant = True
        item = {"role": role, "content": content}
        if role == "tool" and m.get("name"):
            item["name"] = str(m.get("name"))
        clean_msgs.append(item)
        total_chars += len(content)

    if total_chars < MIN_CHAT_CHARS:
        return None, "too_short"
    if total_chars > MAX_CHAT_CHARS:
        return None, "too_long"

    full_text = "\n".join(m["content"] for m in clean_msgs)
    if is_repetitive(full_text):
        return None, "repetitive"
    if has_repeated_lines(full_text):
        return None, "repetitive_lines"
    if BOILERPLATE_RE.search(full_text):
        return None, "boilerplate"
    if has_safety_issue(full_text):
        return None, "safety"

    tools = rec.get("tools")
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        return None, "invalid_tools"
    clean_tools = []
    for t in tools:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"].strip():
            return None, "invalid_tools"
        clean_tools.append(t)

    rec["messages"] = clean_msgs
    rec["tools"] = clean_tools
    rec["_full_text"] = full_text

    # 工具调用格式与参数合法性检查
    for m in clean_msgs:
        if m["role"] != "assistant":
            continue
        for match in TOOL_CALL_RE.finditer(m["content"]):
            raw = match.group(1).strip()
            try:
                payload = json.loads(raw)
            except Exception:
                return None, "invalid_tool_call"
            if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
                return None, "invalid_tool_call"
            args = payload.get("arguments")
            if args is None:
                args = {}
            if not isinstance(args, dict):
                return None, "invalid_tool_call"
            if source == "synth_tools":
                # 合成数据中的越界/非法表达式是刻意保留的错误示例
                continue
            for k, v in args.items():
                if k in PATH_ARG_KEYS and isinstance(v, str):
                    s = v.strip()
                    if s.startswith("/") or s.startswith("~") or DRIVE_RE.match(s) or ".." in s.replace("\\", "/").split("/"):
                        return None, "unsafe_tool_arg"
                if payload.get("name") == "calculator" and isinstance(v, str):
                    low = v.lower()
                    if any(tok in low for tok in ("__", "import", "eval", "exec", "open(")):
                        return None, "unsafe_tool_arg"

    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    meta["source"] = meta.get("source") or source
    meta.setdefault("split", "train")
    rec["meta"] = meta

    cat = str(meta.get("category") or "")
    if source in GENERAL_CHAT_SOURCES:
        kind = "general"
    elif source == "synth_tools" and cat.startswith("general"):
        kind = "general"
    elif source in TOOL_SOURCES:
        kind = "tools"
    elif source == "synth_tools":
        kind = "tools"
    else:
        has_tool = any(m["role"] == "tool" for m in clean_msgs) or bool(clean_tools) or "<tool_call>" in full_text
        kind = "tools" if has_tool else "general"
    return kind, None


def iter_input_files(interim_dir: Path, raw_dir: Path, extra_inputs: list[str]):
    """收集所有已下载/已适配的 JSONL。

    递归扫描目录，避免下载脚本或手工整理后数据落在子目录时被漏掉；
    同时若 raw 目录下存在与 interim 同名的文件，以 interim 为准，避免重复处理。
    """
    files: list[Path] = []
    interim_stems = set()
    if interim_dir.exists():
        for p in sorted(interim_dir.rglob("*.jsonl")):
            if p.is_file():
                files.append(p)
                interim_stems.add(p.stem)
    if raw_dir.exists():
        for p in sorted(raw_dir.rglob("*.jsonl")):
            if p.is_file() and p.stem not in interim_stems:
                files.append(p)
    for item in extra_inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*.jsonl") if q.is_file()))
        elif p.exists():
            files.append(p)
    seen = set()
    out = []
    for p in files:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="清洗、去重、安全与质量过滤")
    parser.add_argument("--interim-dir", default="data/interim")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--meta-dir", default="data/meta")
    parser.add_argument("--inputs", nargs="*", default=[], help="额外输入文件或目录")
    args = parser.parse_args()

    interim_dir = Path(args.interim_dir)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.output_dir)
    meta_dir = Path(args.meta_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    files = iter_input_files(interim_dir, raw_dir, args.inputs)
    if not files:
        print("没有找到可清洗的 JSONL 输入文件。请先运行 fetch_stream.py 或 gen_synth_tools.py。")
        return

    outputs = {
        "pretrain": out_dir / "pretrain.jsonl",
        "general": out_dir / "sft_general.jsonl",
        "tools": out_dir / "sft_tools.jsonl",
    }
    handles = {k: open(p, "w", encoding="utf-8") for k, p in outputs.items()}

    exact_seen: set[str] = set()
    near_deduper = NearDeduper()
    total_seen = 0
    total_kept = 0
    kept_by_kind = Counter()
    drop_reasons = Counter()
    source_stats: dict[str, dict] = {}
    t0 = time.time()

    def get_source(path: Path, rec: dict | None) -> str:
        if isinstance(rec, dict):
            meta = rec.get("meta")
            if isinstance(meta, dict) and meta.get("source"):
                return str(meta["source"])
        return path.stem

    for path in files:
        print(f"[清洗] {path}")
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total_seen += 1
                try:
                    rec = json.loads(line)
                except Exception:
                    drop_reasons["invalid_json"] += 1
                    continue
                source = get_source(path, rec)
                st = source_stats.setdefault(source, {
                    "seen": 0, "kept": 0, "dropped": 0,
                    "drop_reasons": Counter(), "est_tokens": 0,
                })
                st["seen"] += 1

                kind, reason = validate_and_route(rec, source)
                if kind is None:
                    drop_reasons[reason] += 1
                    st["dropped"] += 1
                    st["drop_reasons"][reason] += 1
                    continue

                ctext = rec.pop("_full_text", None) or canonical_text(rec)
                h = hashlib.sha256(ctext.encode("utf-8", errors="ignore")).hexdigest()
                if h in exact_seen:
                    drop_reasons["duplicate_exact"] += 1
                    st["dropped"] += 1
                    st["drop_reasons"]["duplicate_exact"] += 1
                    continue

                near_sig = ()
                if len(ctext) >= 300:
                    near_sig = minhash_signature(ctext)
                    if near_deduper.is_duplicate(near_sig):
                        drop_reasons["duplicate_near"] += 1
                        st["dropped"] += 1
                        st["drop_reasons"]["duplicate_near"] += 1
                        continue

                exact_seen.add(h)
                if near_sig:
                    near_deduper.add(near_sig)

                rec.setdefault("id", f"{source}-{total_seen}")
                handles[kind].write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_kept += 1
                kept_by_kind[kind] += 1
                st["kept"] += 1
                st["est_tokens"] += record_tokens(rec)

    for h in handles.values():
        h.close()

    dedup_count = drop_reasons.get("duplicate_exact", 0) + drop_reasons.get("duplicate_near", 0)
    report = {
        "updated_at": now_iso(),
        "inputs": [str(p) for p in files],
        "total_seen": total_seen,
        "total_kept": total_kept,
        "kept_pretrain": kept_by_kind.get("pretrain", 0),
        "kept_sft_general": kept_by_kind.get("general", 0),
        "kept_sft_tools": kept_by_kind.get("tools", 0),
        "dedup_rate": round(dedup_count / total_seen, 6) if total_seen else 0.0,
        "drop_reasons": dict(drop_reasons),
        "sources": {
            src: {
                "seen": st["seen"],
                "kept": st["kept"],
                "dropped": st["dropped"],
                "drop_reasons": dict(st["drop_reasons"]),
                "est_tokens": st["est_tokens"],
            }
            for src, st in sorted(source_stats.items())
        },
        "outputs": {k: str(p) for k, p in outputs.items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    report_path = meta_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[完成] 共读取 {total_seen}，保留 {total_kept}，丢弃 {total_seen - total_kept}")
    print(f"  pretrain={kept_by_kind.get('pretrain', 0)} "
          f"sft_general={kept_by_kind.get('general', 0)} "
          f"sft_tools={kept_by_kind.get('tools', 0)}")
    print(f"  去重率={report['dedup_rate']:.4%}")
    print(f"  丢弃原因: {dict(drop_reasons)}")
    print(f"  报告已写入 {report_path}")


if __name__ == "__main__":
    main()
