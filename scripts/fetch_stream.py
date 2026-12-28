"""流式下载 / 抽样 / 断点续传。

特性：
- 读取 data/meta/catalog.json 中登记的源，按配额（token / 样本）流式抽样。
- 支持 HTTP 流式读取（jsonl / txt / JSON 数组 / gzip / zip）与本地 parquet 分批读取。
- 新增 instruction_jsonl、sharegpt_jsonl、lccc_gz、zhihu_kol_parquet、
  moss_zip_jsonl、oasst_parquet 等适配器，覆盖真实生活/社区/多轮数据。
- 每个源保存进度文件 data/meta/progress_<source>.json，可断点续传。
- 同时写出原始抽样 data/raw/<source>.jsonl 与统一格式 data/interim/<source>.jsonl。
- 缺少可选依赖（pyarrow / requests）或无法联网时给出清晰提示，并退回读取
  data/raw/files/<source>/ 下的本地 JSONL 文件。

用法：
    python scripts/fetch_stream.py --source tinybrain --resume
    python scripts/fetch_stream.py --source all --resume
"""

from __future__ import annotations

import argparse
import ast
import codecs
import gzip
import json
import os
import re
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import requests
except ImportError:  # pragma: no cover - 环境缺依赖时走本地回退
    requests = None

try:
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pq = None

_CJK_RE = re.compile(r"[\u3400-\u9fff]")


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
    total = 0
    for m in rec.get("messages") or []:
        total += estimate_tokens(str(m.get("content") or ""))
    return total


_CJK_GAP_RE = re.compile(
    r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff，。！？、；：）】》])"
    r"|(?<=[，。！？、；：（【《])\s+(?=[\u3400-\u9fff])"
)


def despace_cjk(text: str) -> str:
    """去掉中文词之间的空格（LCCC 等分词后数据常见）。"""
    if not text:
        return ""
    prev = None
    cur = text
    while cur != prev:
        prev = cur
        cur = _CJK_GAP_RE.sub("", cur)
    return cur


_MOSS_MARK_RE = re.compile(r"^<\|[^|]+\|>\s*[:：]\s*")
_MOSS_TAG_RE = re.compile(r"<e[ohcmr]+>\s*")


def strip_moss_markers(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = _MOSS_MARK_RE.sub("", text.strip())
    s = _MOSS_TAG_RE.sub("", s)
    return s.strip()


def build_oasst_conversations(rows: list[dict], lang: str = "zh") -> list[dict]:
    """把 OASST1 消息树还原成多轮对话，每个树选一条最优根到叶路径。"""
    trees: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r.get("lang") != lang or r.get("deleted"):
            continue
        text = str(r.get("text") or "").strip()
        mid = r.get("message_id")
        tree_id = r.get("message_tree_id")
        if not text or not mid or not tree_id:
            continue
        trees[str(tree_id)][str(mid)] = r

    conversations: list[dict] = []
    for tree_id, nodes in trees.items():
        children: dict[str, list[str]] = defaultdict(list)
        roots: list[str] = []
        for mid, r in nodes.items():
            pid = r.get("parent_id")
            if pid and str(pid) in nodes:
                children[str(pid)].append(mid)
            else:
                roots.append(mid)

        best_path: list[str] | None = None
        best_key: tuple[int, int] | None = None

        def dfs(mid: str, path: list[str]) -> None:
            nonlocal best_path, best_key
            path = path + [mid]
            kids = children.get(mid) or []
            if kids:
                for k in kids:
                    dfs(k, path)
                return
            roles = {nodes[m].get("role") for m in path}
            if "assistant" not in roles or not (roles & {"prompter", "user"}):
                return
            score = sum(int(nodes[m].get("rank") or 0) for m in path)
            key = (score, -len(path))
            if best_key is None or key < best_key:
                best_key = key
                best_path = path

        for root in roots:
            dfs(root, [])

        if not best_path:
            continue
        msgs: list[dict] = []
        for mid in best_path:
            r = nodes[mid]
            role = "assistant" if r.get("role") == "assistant" else "user"
            content = str(r.get("text") or "").strip()
            if not content:
                continue
            if msgs and msgs[-1]["role"] == role:
                msgs[-1]["content"] = msgs[-1]["content"] + "\n" + content
            else:
                msgs.append({"role": role, "content": content})
        if not any(m["role"] == "assistant" for m in msgs):
            continue
        conversations.append(_mk_chat("oasst1_zh", len(conversations) + 1, msgs, [], {"lang": lang}))
    return conversations


# ---------------- HTTP 流式读取 ----------------

def _require_requests() -> None:
    if requests is None:
        raise RuntimeError(
            "缺少可选依赖 requests。请安装 requirements-data.txt 中的依赖，"
            "或把原始文件放到 data/raw/files/<source>/ 下后使用本地回退。"
        )


def _http_get(url: str, headers: dict, timeout: int, stream: bool = True, retries: int = 6):
    """带退避重试的 GET，遇到 429/5xx 时等待后重试。"""
    _require_requests()
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout, stream=stream)
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(30, 4 * (attempt + 1))
                r.close()
                print(f"  HTTP {r.status_code}，{wait:.0f}s 后重试（第 {attempt + 1}/{retries} 次）")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r
        except Exception as e:
            last_err = e
            wait = min(30, 4 * (attempt + 1))
            print(f"  请求失败（{e}），{wait:.0f}s 后重试（第 {attempt + 1}/{retries} 次）")
            time.sleep(wait)
    raise RuntimeError(f"请求多次失败: {last_err}")


def iter_http_lines(url: str, start_offset: int = 0, chunk_size: int = 1 << 16, timeout: int = 60):
    """逐行读取 HTTP 文本，产出 (line_bytes, next_offset)。支持 Range 断点续传。"""
    _require_requests()
    headers = {"Range": f"bytes={start_offset}-"} if start_offset > 0 else {}
    r = _http_get(url, headers, timeout, stream=True)
    try:
        skip = start_offset if (start_offset > 0 and r.status_code == 200) else 0
        buf = b""
        pos = 0 if skip > 0 else start_offset
        for chunk in r.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            if skip > 0:
                if len(chunk) <= skip:
                    skip -= len(chunk)
                    pos += len(chunk)
                    continue
                chunk = chunk[skip:]
                pos += skip
                skip = 0
            buf += chunk
            while True:
                idx = buf.find(b"\n")
                if idx < 0:
                    break
                line = buf[:idx]
                buf = buf[idx + 1:]
                pos += len(line) + 1
                yield line, pos
        if buf:
            yield buf, pos + len(buf)
    finally:
        r.close()


def iter_http_docs(url: str, start_offset: int = 0, sep: bytes = b"<|endoftext|>",
                   chunk_size: int = 1 << 16, timeout: int = 60):
    """按分隔符切分文档流，产出 (doc_bytes, next_offset)。"""
    _require_requests()
    headers = {"Range": f"bytes={start_offset}-"} if start_offset > 0 else {}
    r = _http_get(url, headers, timeout, stream=True)
    try:
        skip = start_offset if (start_offset > 0 and r.status_code == 200) else 0
        buf = b""
        pos = 0 if skip > 0 else start_offset
        for chunk in r.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            if skip > 0:
                if len(chunk) <= skip:
                    skip -= len(chunk)
                    pos += len(chunk)
                    continue
                chunk = chunk[skip:]
                pos += skip
                skip = 0
            buf += chunk
            while True:
                idx = buf.find(sep)
                if idx < 0:
                    break
                doc = buf[:idx]
                buf = buf[idx + len(sep):]
                pos += idx + len(sep)
                yield doc, pos
        if buf.strip():
            yield buf, pos + len(buf)
    finally:
        r.close()


def iter_http_json_array(url: str, skip_items: int = 0, chunk_size: int = 1 << 16, timeout: int = 60):
    """流式解析顶层 JSON 数组，产出 (item_index, obj)。"""
    _require_requests()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    json_dec = json.JSONDecoder()
    buf = ""
    started = False
    item_idx = 0
    r = _http_get(url, {}, timeout, stream=True)
    try:
        for chunk in r.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            buf += decoder.decode(chunk)
            if not started:
                i = buf.find("[")
                if i < 0:
                    continue
                buf = buf[i + 1:]
                started = True
            while True:
                buf = buf.lstrip()
                while buf.startswith(","):
                    buf = buf[1:].lstrip()
                if not buf:
                    break
                if buf.startswith("]"):
                    return
                try:
                    obj, end = json_dec.raw_decode(buf)
                except json.JSONDecodeError:
                    break
                buf = buf[end:]
                item_idx += 1
                if item_idx <= skip_items:
                    continue
                yield item_idx, obj
    finally:
        r.close()


def iter_local_lines(path: Path, start_offset: int = 0):
    with open(path, "rb") as f:
        f.seek(start_offset)
        pos = start_offset
        for line in f:
            pos += len(line)
            yield line.rstrip(b"\r\n"), pos


def iter_local_docs(path: Path, start_offset: int = 0, sep: bytes = b"<|endoftext|>"):
    with open(path, "rb") as f:
        f.seek(start_offset)
        pos = start_offset
        buf = b""
        while True:
            chunk = f.read(1 << 16)
            if not chunk:
                break
            buf += chunk
            while True:
                idx = buf.find(sep)
                if idx < 0:
                    break
                doc = buf[:idx]
                buf = buf[idx + len(sep):]
                pos += idx + len(sep)
                yield doc, pos
        if buf.strip():
            yield buf, pos + len(buf)


def iter_local_json_array(path: Path, skip_items: int = 0):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = f.read()
    arr = json.loads(data)
    if not isinstance(arr, list):
        raise ValueError("JSON 数组文件顶层不是 list")
    for i, obj in enumerate(arr, start=1):
        if i <= skip_items:
            continue
        yield i, obj


# ---------------- parquet 分批读取 ----------------

def iter_parquet_batches(path: Path, columns: list[str] | None, batch_size: int = 128):
    if pq is None:
        raise RuntimeError(
            "缺少可选依赖 pyarrow，无法读取 parquet。请安装 requirements-data.txt 中的依赖，"
            "或改用本地 JSONL 文件回退。"
        )
    pf = pq.ParquetFile(str(path))
    names = set(pf.schema_arrow.names)
    use_cols = [c for c in (columns or []) if c in names] or None
    row_start = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=use_cols, use_threads=False):
        rows = batch.to_pylist()
        yield row_start, rows
        row_start += len(rows)


def remote_size(url: str, timeout: int = 60) -> int | None:
    """查询远端文件大小（字节）；失败返回 None。用于判断本地缓存是否已完整。"""
    _require_requests()
    try:
        r = requests.head(url, headers={"User-Agent": "agent-lab/1.0"}, timeout=timeout,
                          allow_redirects=True)
        if r.status_code == 200:
            length = r.headers.get("Content-Length")
            return int(length) if length is not None else None
    except Exception:  # noqa: BLE001
        return None
    return None


def download_file(url: str, dest: Path, timeout: int = 120) -> None:
    """流式下载到本地缓存，支持断点续传。

    处理三种情况：
    - 本地不存在：整体下载。
    - 本地已存在且小于远端大小：用 Range 续传（服务端需支持 206）。
    - 本地已存在且不小于远端大小（上次已下完）：直接跳过，避免 Range 请求
      触发 416 Range Not Satisfiable 而让整个数据源失败。
    """
    _require_requests()
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0

    total = remote_size(url, timeout=timeout)
    if total is not None and existing >= total and total > 0:
        print(f"  已缓存 {dest.name}: {existing / (1 << 20):.1f} MB（与远端一致，跳过下载）")
        return

    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    r = _http_get(url, headers, timeout, stream=True)
    try:
        if r.status_code == 416:
            # 服务端认为请求范围非法，通常意味着本地文件已完整或超出远端大小。
            if total is not None and existing >= total:
                print(f"  已缓存 {dest.name}: {existing / (1 << 20):.1f} MB（跳过）")
                return
            raise RuntimeError(f"Range 请求被拒绝（416），本地 {existing} 字节与远端 {total} 不一致")
        mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
        if mode == "wb":
            existing = 0
        written = existing
        next_log = existing + (100 << 20)
        with open(dest, mode) as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                written += len(chunk)
                if written >= next_log:
                    print(f"  下载 {dest.name}: {written / (1 << 20):.0f} MB")
                    next_log += 100 << 20
    finally:
        r.close()
    print(f"  下载完成 {dest.name}: {written / (1 << 20):.1f} MB")


# ---------------- 数据格式适配 ----------------

def _role_norm(role: str) -> str | None:
    if role in ("system",):
        return "system"
    if role in ("user", "human"):
        return "user"
    if role in ("assistant", "model", "gpt"):
        return "assistant"
    if role in ("tool", "function", "observation"):
        return "tool"
    return None


def normalize_tools(tools) -> list[dict]:
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except Exception:
            return []
    if not isinstance(tools, list):
        return []
    out = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if isinstance(t.get("function"), dict):
            fn = t["function"]
            args = fn.get("arguments") or fn.get("parameters") or {}
            if isinstance(args, dict) and args.get("type") == "object" and "properties" in args:
                params = args
            else:
                params = {"type": "object", "properties": args if isinstance(args, dict) else {}}
            if fn.get("name"):
                out.append({
                    "name": fn.get("name"),
                    "description": fn.get("description") or "",
                    "parameters": params,
                })
        elif t.get("name"):
            params = t.get("parameters") or {"type": "object", "properties": {}}
            out.append({
                "name": t.get("name"),
                "description": t.get("description") or "",
                "parameters": params,
            })
    return out


_BRACKET_CALL_RE = re.compile(r"\[tool_call:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*?)\)\]", re.DOTALL)


def convert_bracket_calls(text: str) -> str:
    def repl(m):
        name = m.group(1)
        argstr = m.group(2).strip()
        args = {}
        if argstr:
            try:
                node = ast.parse(f"f({argstr})", mode="eval").body
                if not isinstance(node, ast.Call):
                    return m.group(0)
                for kw in node.keywords:
                    if kw.arg is None:
                        return m.group(0)
                    args[kw.arg] = ast.literal_eval(kw.value)
                for pos in node.args:
                    args[f"arg{len(args)}"] = ast.literal_eval(pos)
            except Exception:
                return m.group(0)
        payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False,
                             separators=(",", ":"))
        return f"<tool_call>{payload}</tool_call>"

    return _BRACKET_CALL_RE.sub(repl, text)


def convert_whiteswan_content(content) -> str:
    if isinstance(content, str):
        s = content.strip()
        if s.startswith("[") and '"name"' in s:
            try:
                calls = json.loads(s)
                if isinstance(calls, list) and calls and all(isinstance(c, dict) and "name" in c for c in calls):
                    tags = []
                    for c in calls:
                        payload = json.dumps(
                            {"name": c["name"], "arguments": c.get("arguments", {})},
                            ensure_ascii=False, separators=(",", ":"),
                        )
                        tags.append(f"<tool_call>{payload}</tool_call>")
                    return "\n".join(tags)
            except Exception:
                pass
        return content
    return str(content)


def _mk_chat(source: str, idx: int, messages: list, tools: list, meta_extra: dict | None = None) -> dict:
    meta = {"source": source, "split": "train"}
    if meta_extra:
        meta.update({k: v for k, v in meta_extra.items() if v is not None})
    return {"id": f"{source}-{idx:07d}", "messages": messages, "tools": tools or [], "meta": meta}


def adapt_obj(adapter: str, obj: dict, source: str, idx: int) -> dict | None:
    if not isinstance(obj, dict):
        return None

    if adapter in ("instruction_jsonl", "instruction_json_array"):
        instr = obj.get("instruction")
        if instr is None:
            instr = obj.get("question") or obj.get("prompt") or ""
        extra_input = obj.get("input")
        if extra_input is None:
            extra_input = obj.get("context") or ""
        output = obj.get("output")
        if output is None:
            output = obj.get("response") or obj.get("answer") or obj.get("target")
        if not isinstance(instr, str):
            instr = str(instr or "")
        if not isinstance(extra_input, str):
            extra_input = str(extra_input or "")
        if not isinstance(output, str):
            output = str(output or "")
        user_text = instr.strip()
        if extra_input.strip():
            user_text = (user_text + "\n" + extra_input.strip()).strip()
        if not user_text or not output.strip():
            return None
        extra = {}
        for k in ("category", "answer_from", "human_verified", "kind"):
            if obj.get(k) is not None:
                extra[k] = obj.get(k)
        if isinstance(obj.get("domain"), list) and obj["domain"]:
            extra["domain"] = str(obj["domain"][0])
        if isinstance(obj.get("task_type"), dict):
            major = obj["task_type"].get("major")
            if isinstance(major, list) and major:
                extra["task_type"] = str(major[0])
        msgs = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": output.strip()},
        ]
        return _mk_chat(source, idx, msgs, [], extra)

    if adapter == "sharegpt_jsonl":
        raw = obj.get("conversation")
        if raw is None:
            raw = obj.get("conversations")
        if raw is None:
            raw = obj.get("messages")
        if not isinstance(raw, list) or not raw:
            return None
        msgs = []
        for item in raw:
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
            role = _role_norm(item.get("from") or item.get("role") or "")
            val = item.get("value") if "value" in item else item.get("content")
            if role is None or val is None:
                continue
            content = str(val).strip()
            if content:
                msgs.append({"role": role, "content": content})
        if not msgs:
            return None
        extra = {}
        if obj.get("category") is not None:
            extra["category"] = str(obj["category"]).strip()
        if obj.get("conversation_id") is not None:
            extra["orig_id"] = str(obj["conversation_id"])
        return _mk_chat(source, idx, msgs, [], extra)

    if adapter == "zhihu_kol_parquet":
        question = obj.get("INSTRUCTION") or obj.get("instruction")
        answer = obj.get("RESPONSE") or obj.get("response")
        if not isinstance(question, str) or not question.strip():
            return None
        if not isinstance(answer, str) or not answer.strip():
            return None
        extra = {}
        src = obj.get("SOURCE") or obj.get("source")
        if src:
            extra["orig_source"] = str(src)
        msgs = [
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": answer.strip()},
        ]
        return _mk_chat(source, idx, msgs, [], extra)

    if adapter == "moss_zip_jsonl":
        chat = obj.get("chat")
        if not isinstance(chat, dict) or not chat:
            return None

        def turn_num(key: str) -> int:
            m = re.search(r"\d+", str(key))
            return int(m.group()) if m else 0

        msgs = []
        for key in sorted(chat.keys(), key=turn_num):
            turn = chat.get(key)
            if not isinstance(turn, dict):
                continue
            human = turn.get("Human") or turn.get("human")
            moss = turn.get("MOSS") or turn.get("moss") or turn.get("Assistant")
            if isinstance(human, str):
                content = strip_moss_markers(human)
                if content:
                    msgs.append({"role": "user", "content": content})
            if isinstance(moss, str):
                content = strip_moss_markers(moss)
                if content:
                    msgs.append({"role": "assistant", "content": content})
        if not msgs:
            return None
        return _mk_chat(source, idx, msgs, [])

    if adapter == "lccc_gz":
        dialog = obj.get("dialog") or obj.get("dialogue")
        if not isinstance(dialog, list) or not dialog:
            return None
        msgs = []
        for i, utt in enumerate(dialog):
            if not isinstance(utt, str):
                continue
            content = despace_cjk(utt).strip()
            if not content:
                continue
            role = "user" if i % 2 == 0 else "assistant"
            if msgs and msgs[-1]["role"] == role:
                msgs[-1]["content"] = msgs[-1]["content"] + "\n" + content
            else:
                msgs.append({"role": role, "content": content})
        if not any(m["role"] == "assistant" for m in msgs):
            return None
        return _mk_chat(source, idx, msgs, [])

    if adapter == "text_jsonl":
        text = obj.get("text")
        if not isinstance(text, str) or not text.strip():
            text = obj.get("content")
        if not isinstance(text, str) or not text.strip():
            return None
        return {"id": f"{source}-{idx:07d}", "text": text, "meta": {"source": source, "split": "train"}}

    if adapter == "text_parquet":
        text = obj.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        extra = {}
        for k in ("source", "category", "license", "quality", "est_tokens", "title"):
            if obj.get(k) is not None:
                if k == "source":
                    extra["orig_source"] = obj.get(k)
                else:
                    extra[k] = obj.get(k)
        meta = {"source": source, "split": "train"}
        meta.update(extra)
        return {"id": f"{source}-{idx:07d}", "text": text, "meta": meta}

    if adapter in ("conversations_parquet", "agenttrove_parquet"):
        conv = obj.get("conversations")
        if not isinstance(conv, list) or not conv:
            return None
        msgs = []
        for m in conv:
            if not isinstance(m, dict):
                continue
            role = _role_norm(m.get("role"))
            content = m.get("content")
            if role is None or content is None:
                continue
            item = {"role": role, "content": str(content)}
            if role == "tool" and m.get("name"):
                item["name"] = str(m.get("name"))
            msgs.append(item)
        if not msgs:
            return None
        extra = {}
        if adapter == "agenttrove_parquet":
            for k in ("original_source", "original_teacher", "trial_name", "episode"):
                if obj.get(k) is not None:
                    extra[k] = obj.get(k)
        else:
            for k in ("classify", "difficulty", "system_prompt_key", "magpie_model"):
                if obj.get(k) is not None:
                    extra[k] = obj.get(k)
        return _mk_chat(source, idx, msgs, [], extra)

    if adapter == "ultradata_jsonl":
        raw_msgs = obj.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return None
        msgs = []
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = _role_norm(m.get("role"))
            if role is None:
                continue
            content = m.get("content")
            content = "" if content is None else str(content)
            if role == "assistant" and m.get("tool_calls"):
                parts = [content] if content.strip() else []
                for tc in m["tool_calls"]:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    name = fn.get("name")
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {"_raw": args}
                    payload = json.dumps({"name": name, "arguments": args or {}},
                                         ensure_ascii=False, separators=(",", ":"))
                    parts.append(f"<tool_call>{payload}</tool_call>")
                content = "\n".join(parts)
            item = {"role": role, "content": content}
            if role == "tool":
                item["name"] = str(m.get("name") or m.get("tool_name") or "")
            msgs.append(item)
        if not msgs:
            return None
        tools = normalize_tools(obj.get("tools"))
        extra = {k: obj.get(k) for k in ("source", "domain") if obj.get(k) is not None}
        return _mk_chat(source, idx, msgs, tools, extra)

    if adapter == "apigen_json":
        conv = obj.get("conversations")
        if not isinstance(conv, list) or not conv:
            return None
        msgs = []
        system = obj.get("system")
        if isinstance(system, str) and system.strip():
            msgs.append({"role": "system", "content": system})
        for m in conv:
            if not isinstance(m, dict):
                continue
            frm = m.get("from")
            val = m.get("value")
            if frm == "human":
                msgs.append({"role": "user", "content": str(val)})
            elif frm == "gpt":
                msgs.append({"role": "assistant", "content": str(val)})
            elif frm == "function_call":
                try:
                    payload = json.loads(val)
                    body = json.dumps(
                        {"name": payload.get("name"), "arguments": payload.get("arguments", {})},
                        ensure_ascii=False, separators=(",", ":"),
                    )
                    content = f"<tool_call>{body}</tool_call>"
                except Exception:
                    content = str(val)
                msgs.append({"role": "assistant", "content": content})
            elif frm == "observation":
                msgs.append({"role": "tool", "name": "", "content": str(val)})
        if not msgs:
            return None
        tools = normalize_tools(obj.get("tools"))
        return _mk_chat(source, idx, msgs, tools)

    if adapter == "tool_dpo_jsonl":
        prompt = obj.get("prompt")
        chosen = obj.get("chosen")
        if not prompt or not chosen:
            return None
        chosen2 = convert_bracket_calls(str(chosen))
        msgs = [
            {"role": "user", "content": str(prompt)},
            {"role": "assistant", "content": chosen2},
        ]
        extra = {}
        if isinstance(obj.get("metadata"), dict):
            extra["metadata"] = obj["metadata"]
        if obj.get("id"):
            extra["orig_id"] = obj["id"]
        return _mk_chat(source, idx, msgs, [], extra)

    if adapter == "whiteswan_jsonl":
        raw_msgs = obj.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return None
        msgs = []
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = _role_norm(m.get("role"))
            if role is None:
                continue
            content = m.get("content")
            if role == "assistant":
                content = convert_whiteswan_content(content)
            else:
                content = "" if content is None else str(content)
            item = {"role": role, "content": content}
            if role == "tool" and m.get("name"):
                item["name"] = str(m.get("name"))
            msgs.append(item)
        if not msgs:
            return None
        extra = {k: obj.get(k) for k in ("source", "category") if obj.get(k) is not None}
        return _mk_chat(source, idx, msgs, [], extra)

    return None


# ---------------- 进度与主流程 ----------------

def load_progress(path: Path, source: str) -> dict:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("source") == source:
                return data
        except Exception:
            pass
    return {"source": source, "file_index": 0, "offset": 0, "samples": 0,
            "est_tokens": 0, "done": False, "updated_at": now_iso()}


def save_progress(path: Path, prog: dict) -> None:
    prog["updated_at"] = now_iso()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_log(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def fetch_source(src: dict, args, raw_dir: Path, interim_dir: Path, meta_dir: Path) -> int:
    name = src["name"]
    adapter = src["adapter"]
    if not src.get("enabled", False):
        print(f"[跳过] {name}: 已禁用（{src.get('notes', '')}）")
        return 0
    if adapter == "local_generated":
        print(f"[跳过] {name}: 由本地脚本生成，无需抓取（{src.get('notes', '')}）")
        return 0

    quota_tokens = args.quota_tokens if args.quota_tokens is not None else src.get("quota_tokens")
    quota_samples = args.quota_samples if args.quota_samples is not None else src.get("quota_samples")
    if args.quota_mb:
        quota_tokens = None  # 由字节配额控制

    raw_out = raw_dir / f"{name}.jsonl"
    interim_out = interim_dir / f"{name}.jsonl"
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    progress_path = meta_dir / f"progress_{name}.json"

    if args.resume and progress_path.exists():
        prog = load_progress(progress_path, name)
        if prog.get("done"):
            print(f"[完成] {name}: 此前已完成（samples={prog['samples']} tokens≈{prog['est_tokens']}）")
            return 0
        print(f"[续传] {name}: file_index={prog['file_index']} offset={prog['offset']} "
              f"samples={prog['samples']} tokens≈{prog['est_tokens']}")
        raw_mode = "a"
        interim_mode = "a"
    else:
        prog = {"source": name, "file_index": 0, "offset": 0, "samples": 0,
                "est_tokens": 0, "done": False, "updated_at": now_iso()}
        raw_mode = "w"
        interim_mode = "w"
        for p in (raw_out, interim_out):
            if p.exists():
                p.unlink()
    prog["done"] = False

    files = src.get("files") or []
    if not files:
        print(f"[提示] {name}: catalog 中没有可用文件地址，跳过")
        return 0

    t_start = time.time()
    stop = False
    bytes_sampled = 0
    failed_shards: list[dict] = []
    max_bytes = args.quota_mb * (1 << 20) if args.quota_mb else None

    def should_stop() -> bool:
        if quota_samples and prog["samples"] >= quota_samples:
            return True
        if quota_tokens and prog["est_tokens"] >= quota_tokens:
            return True
        if max_bytes and bytes_sampled >= max_bytes:
            return True
        return False

    def emit(rec: dict | None, raw_obj, raw_line: str | None = None) -> None:
        nonlocal bytes_sampled
        if rec is None:
            return
        prog["samples"] += 1
        prog["est_tokens"] += record_tokens(rec)
        if raw_line is not None:
            raw_text = raw_line.rstrip("\n")
        else:
            raw_text = json.dumps(raw_obj, ensure_ascii=False)
        raw_f.write(raw_text + "\n")
        interim_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        bytes_sampled += len(raw_text)

    with open(raw_out, raw_mode, encoding="utf-8") as raw_f, \
            open(interim_out, interim_mode, encoding="utf-8") as interim_f:

        last_save = time.time()
        for fi in range(prog["file_index"], len(files)):
            fspec = files[fi]
            fpath = fspec.get("path", "")
            url = fspec.get("url", "")
            cache = fspec.get("cache")
            offset = prog["offset"] if fi == prog["file_index"] else 0

            print(f"[抓取] {name}: 文件 {fi + 1}/{len(files)} {fpath} offset={offset}")

            # parquet 适配器需要 pyarrow：先检查依赖，避免把几百 MB~1GB 的
            # 分片下载下来却无法读取。
            if adapter in ("text_parquet", "conversations_parquet", "agenttrove_parquet",
                           "zhihu_kol_parquet", "oasst_parquet") \
                    and pq is None:
                print(f"  [跳过] {name} {fpath}: 缺少可选依赖 pyarrow，无法读取 parquet"
                      "（请安装 requirements-data.txt 中的依赖）")
                failed_shards.append({"path": fpath, "error": "缺少可选依赖 pyarrow"})
                prog["file_index"] = fi + 1
                prog["offset"] = 0
                save_progress(progress_path, prog)
                continue

            local_path = Path(cache) if cache else None
            if local_path and not local_path.exists():
                if url:
                    try:
                        download_file(url, local_path)
                    except Exception as e:
                        print(f"  下载失败: {e}")
                        local_path = None
                else:
                    local_path = None

            if local_path and not local_path.exists():
                local_path = None

            try:
                # --- 文本 jsonl 类适配器 ---
                if adapter in ("text_jsonl", "ultradata_jsonl", "tool_dpo_jsonl", "whiteswan_jsonl",
                               "instruction_jsonl", "sharegpt_jsonl"):
                    if local_path:
                        line_iter = iter_local_lines(local_path, offset)
                    else:
                        line_iter = iter_http_lines(url, offset)
                    for line_bytes, next_off in line_iter:
                        if not line_bytes.strip():
                            prog["offset"] = next_off
                            continue
                        try:
                            raw_line = line_bytes.decode("utf-8", errors="replace").lstrip("\ufeff")
                            obj = json.loads(raw_line)
                        except Exception:
                            prog["offset"] = next_off
                            continue
                        rec = adapt_obj(adapter, obj, name, prog["samples"] + 1)
                        emit(rec, obj, raw_line=raw_line)
                        prog["offset"] = next_off
                        if should_stop():
                            stop = True
                            break
                        if time.time() - last_save > 2:
                            save_progress(progress_path, prog)
                            last_save = time.time()
                    if stop:
                        break
                    prog["file_index"] = fi + 1
                    prog["offset"] = 0
                    save_progress(progress_path, prog)

                # --- TinyStories txt ---
                elif adapter == "tinystories_txt":
                    if local_path:
                        doc_iter = iter_local_docs(local_path, offset)
                    else:
                        doc_iter = iter_http_docs(url, offset)
                    for doc_bytes, next_off in doc_iter:
                        text = doc_bytes.decode("utf-8", errors="replace").strip()
                        if text:
                            rec = {"id": f"{name}-{prog['samples'] + 1:07d}", "text": text,
                                   "meta": {"source": name, "split": "train"}}
                            emit(rec, {"text": text})
                        prog["offset"] = next_off
                        if should_stop():
                            stop = True
                            break
                        if time.time() - last_save > 2:
                            save_progress(progress_path, prog)
                            last_save = time.time()
                    if stop:
                        break
                    prog["file_index"] = fi + 1
                    prog["offset"] = 0
                    save_progress(progress_path, prog)

                # --- JSON 数组（APIGen / Alpaca-zh 等） ---
                elif adapter in ("apigen_json", "instruction_json_array"):
                    if local_path:
                        obj_iter = iter_local_json_array(local_path, offset)
                    else:
                        obj_iter = iter_http_json_array(url, offset)
                    for item_idx, obj in obj_iter:
                        rec = adapt_obj(adapter, obj, name, prog["samples"] + 1)
                        emit(rec, obj)
                        prog["offset"] = item_idx
                        if should_stop():
                            stop = True
                            break
                        if time.time() - last_save > 2:
                            save_progress(progress_path, prog)
                            last_save = time.time()
                    if stop:
                        break
                    prog["file_index"] = fi + 1
                    prog["offset"] = 0
                    save_progress(progress_path, prog)

                # --- OASST1 消息树还原（parquet） ---
                elif adapter == "oasst_parquet":
                    if local_path is None:
                        raise RuntimeError(
                            f"数据源 {name} 需要本地 parquet 文件（{cache or fpath}），"
                            "但文件不存在且下载失败。请检查网络或将文件放到该缓存路径。"
                        )
                    cols = ["message_id", "parent_id", "text", "role", "lang",
                            "message_tree_id", "rank", "deleted"]
                    rows: list[dict] = []
                    for _, batch_rows in iter_parquet_batches(local_path, cols, batch_size=512):
                        rows.extend(batch_rows)
                    convs = build_oasst_conversations(rows, lang="zh")
                    for idx in range(offset, len(convs)):
                        rec = convs[idx]
                        emit(rec, rec)
                        prog["offset"] = idx + 1
                        if should_stop():
                            stop = True
                            break
                        if time.time() - last_save > 2:
                            save_progress(progress_path, prog)
                            last_save = time.time()
                    if stop:
                        break
                    prog["file_index"] = fi + 1
                    prog["offset"] = 0
                    save_progress(progress_path, prog)

                # --- LCCC gzip jsonl ---
                elif adapter == "lccc_gz":
                    if local_path is None:
                        raise RuntimeError(
                            f"数据源 {name} 需要本地 gzip 文件（{cache or fpath}），"
                            "但文件不存在且下载失败。请检查网络或将文件放到该缓存路径。"
                        )
                    with gzip.open(local_path, "rt", encoding="utf-8", errors="replace") as gf:
                        for line_no, line in enumerate(gf):
                            if line_no < offset:
                                continue
                            raw_line = line.strip()
                            if not raw_line:
                                prog["offset"] = line_no + 1
                                continue
                            try:
                                obj = json.loads(raw_line.lstrip("\ufeff"))
                            except Exception:
                                prog["offset"] = line_no + 1
                                continue
                            rec = adapt_obj(adapter, obj, name, prog["samples"] + 1)
                            emit(rec, obj, raw_line=raw_line)
                            prog["offset"] = line_no + 1
                            if should_stop():
                                stop = True
                                break
                            if time.time() - last_save > 2:
                                save_progress(progress_path, prog)
                                last_save = time.time()
                    if stop:
                        break
                    prog["file_index"] = fi + 1
                    prog["offset"] = 0
                    save_progress(progress_path, prog)

                # --- MOSS-003 zip 内 jsonl ---
                elif adapter == "moss_zip_jsonl":
                    if local_path is None:
                        raise RuntimeError(
                            f"数据源 {name} 需要本地 zip 文件（{cache or fpath}），"
                            "但文件不存在且下载失败。请检查网络或将文件放到该缓存路径。"
                        )
                    skip_lines = offset
                    global_line = 0
                    with zipfile.ZipFile(local_path) as zf:
                        members = [m for m in zf.namelist()
                                   if m.lower().endswith((".json", ".jsonl"))]
                        for member in members:
                            with zf.open(member) as mf:
                                for line_bytes in mf:
                                    global_line += 1
                                    if skip_lines > 0:
                                        skip_lines -= 1
                                        prog["offset"] = global_line
                                        continue
                                    raw_line = line_bytes.decode("utf-8", errors="replace").strip()
                                    if not raw_line:
                                        prog["offset"] = global_line
                                        continue
                                    try:
                                        obj = json.loads(raw_line.lstrip("\ufeff"))
                                    except Exception:
                                        prog["offset"] = global_line
                                        continue
                                    rec = adapt_obj(adapter, obj, name, prog["samples"] + 1)
                                    emit(rec, obj, raw_line=raw_line)
                                    prog["offset"] = global_line
                                    if should_stop():
                                        stop = True
                                        break
                                    if time.time() - last_save > 2:
                                        save_progress(progress_path, prog)
                                        last_save = time.time()
                                if stop:
                                    break
                            if stop:
                                break
                    if stop:
                        break
                    prog["file_index"] = fi + 1
                    prog["offset"] = 0
                    save_progress(progress_path, prog)

                # --- parquet 分批读取 ---
                elif adapter in ("text_parquet", "conversations_parquet", "agenttrove_parquet",
                                 "zhihu_kol_parquet"):
                    if local_path is None:
                        raise RuntimeError(
                            f"数据源 {name} 需要本地 parquet 文件（{cache or fpath}），"
                            "但文件不存在且下载失败。请检查网络或将文件放到该缓存路径。"
                        )
                    if adapter == "text_parquet":
                        cols = ["text", "source", "category", "license", "quality",
                                "est_tokens", "title"]
                    elif adapter == "conversations_parquet":
                        cols = ["conversations", "classify", "difficulty",
                                "system_prompt_key", "magpie_model"]
                    elif adapter == "zhihu_kol_parquet":
                        cols = ["INSTRUCTION", "RESPONSE", "SOURCE", "METADATA"]
                    else:
                        cols = ["conversations", "original_source", "original_teacher",
                                "trial_name", "episode"]
                    for row_start, rows in iter_parquet_batches(local_path, cols, batch_size=128):
                        for j, obj in enumerate(rows):
                            row_idx = row_start + j
                            if row_idx < offset:
                                continue
                            rec = adapt_obj(adapter, obj, name, prog["samples"] + 1)
                            emit(rec, obj)
                            prog["offset"] = row_idx + 1
                            if should_stop():
                                stop = True
                                break
                            if time.time() - last_save > 2:
                                save_progress(progress_path, prog)
                                last_save = time.time()
                        if stop:
                            break
                    if stop:
                        break
                    prog["file_index"] = fi + 1
                    prog["offset"] = 0
                    save_progress(progress_path, prog)
                else:
                    raise RuntimeError(f"未知适配器: {adapter}")
            except Exception as e:
                # 单个分片失败不应中断整个数据源：记录并跳到下一个分片继续。
                # （多分片源在扩容后可能有几十个分片，任何一个网络抖动都会
                #   让整个源失败并丢掉已完成的部分。）
                print(f"  [分片失败] {name} {fpath}: {e}")
                failed_shards.append({"path": fpath, "error": str(e)[:300]})
                prog["file_index"] = fi + 1
                prog["offset"] = 0
                save_progress(progress_path, prog)
                continue

    prog["done"] = not stop
    save_progress(progress_path, prog)
    elapsed = time.time() - t_start
    print(f"[结束] {name}: samples={prog['samples']} est_tokens={prog['est_tokens']} "
          f"done={prog['done']} 用时 {elapsed:.1f}s")
    if failed_shards:
        print(f"  [警告] {name}: {len(failed_shards)} 个分片失败（已跳过，其余分片正常入库）")
        for fs in failed_shards[:10]:
            print(f"    - {fs['path']}: {fs['error']}")
        if len(failed_shards) == len(files) and files:
            print(f"  [错误] {name}: 全部 {len(files)} 个分片都失败，本源没有取到任何数据。")
            print("         请检查网络/镜像可用性与可选依赖"
                  "（pip install -r requirements-data.txt）。")
    append_log(meta_dir / "fetch_log.jsonl", {
        "time": now_iso(),
        "source": name,
        "samples": prog["samples"],
        "est_tokens": prog["est_tokens"],
        "done": prog["done"],
        "quota_tokens": quota_tokens,
        "quota_samples": quota_samples,
        "failed_shards": failed_shards,
        "output_raw": str(raw_out),
        "output_interim": str(interim_out),
        "elapsed_sec": round(elapsed, 1),
    })
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="流式下载/抽样数据源并输出统一 JSONL")
    parser.add_argument("--source", required=True, help="数据源名称，或 all")
    parser.add_argument("--catalog", default="data/meta/catalog.json")
    parser.add_argument("--output-dir", default="data/raw", help="原始抽样输出目录")
    parser.add_argument("--interim-dir", default="data/interim")
    parser.add_argument("--meta-dir", default="data/meta")
    parser.add_argument("--quota-tokens", type=int, default=None, help="覆盖 catalog 中的 token 配额")
    parser.add_argument("--quota-samples", type=int, default=None, help="覆盖样本配额")
    parser.add_argument("--quota-mb", type=float, default=None, help="按原始抽样 MB 数配额停止")
    parser.add_argument("--resume", action="store_true", help="从进度文件断点续传")
    args = parser.parse_args()

    catalog_path = Path(args.catalog)
    if not catalog_path.exists():
        print("找不到 catalog.json，请先运行: python scripts/fetch_catalog.py")
        return 2
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    by_name = {s["name"]: s for s in catalog.get("sources", [])}

    if args.source == "all":
        targets = [s for s in catalog.get("sources", []) if s.get("enabled") and s.get("adapter") != "local_generated"]
    else:
        if args.source not in by_name:
            print(f"未知数据源: {args.source}")
            print("可用数据源: " + ", ".join(by_name.keys()))
            return 2
        targets = [by_name[args.source]]

    raw_dir = Path(args.output_dir)
    interim_dir = Path(args.interim_dir)
    meta_dir = Path(args.meta_dir)
    rc = 0
    for src in targets:
        code = fetch_source(src, args, raw_dir, interim_dir, meta_dir)
        rc = rc or code
    return rc


if __name__ == "__main__":
    sys.exit(main())
