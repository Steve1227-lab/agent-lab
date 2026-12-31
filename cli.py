"""终端交互式对话 CLI：加载训练好的模型，支持多轮对话、本地工具调用与历史压缩。

用法：
    python cli.py                         # 自动寻找 SFT/预训练 checkpoint
    python cli.py --ckpt outputs_sft_rope/sft_moe.pt
    python cli.py --once "用 Python 写一个快排"
    python cli.py --no-tools              # 关闭工具调用

对话内命令：
    /help      查看帮助
    /clear     清空对话历史
    /system X  修改系统提示词
    /tools     查看已注册工具
    /exit      退出（也可按 Ctrl+C）
"""

from __future__ import annotations

import argparse
import ast
import codecs
import json
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.tiny import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    ByteTokenizer,
    TinyConfig,
    TinyLM,
)
from model.tokenizer_bpe import ByteBPETokenizer  # noqa: E402

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_SYSTEM = (
    "你是一个可以调用工具的助手，也是 CLI Coding Agent。"
    "日常聊天自然简洁；写代码时严谨、完整、可运行。"
)
DEFAULT_SYSTEM_NO_TOOLS = (
    "你是一个 CLI Coding Agent。日常聊天自然简洁；写代码时严谨、完整、可运行。"
)
TOOL_SYSTEM_SUFFIX = (
    '需要时请使用格式 <tool_call>{"name":"...","arguments":{...}}</tool_call> 调用工具，'
    "然后根据工具结果回答。可用工具：calculator、list_dir、read_file、write_file。"
)
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
CKPT_CANDIDATES = [
    "outputs_sft_rope/sft_moe.pt",
    "outputs_sft_rope/sft_dense.pt",
    "outputs_sft_rope/sft_moe_latest.pt",
    "outputs_sft_rope/sft_dense_latest.pt",
    "outputs_sft/sft_moe.pt",
    "outputs_sft/sft_dense.pt",
    "outputs_sft/sft_moe_latest.pt",
    "outputs_sft/sft_dense_latest.pt",
    "outputs_big/sft_moe.pt",
    "outputs_big/sft_dense.pt",
    "outputs/sft_moe.pt",
    "outputs/sft_dense.pt",
    "outputs_rope/pretrain_moe.pt",
    "outputs/pretrain_moe.pt",
    "outputs_big/pretrain_moe.pt",
]

TOOLS = [
    {
        "name": "calculator",
        "description": "计算四则运算表达式。",
        "parameters": {
            "type": "object",
            "properties": {"expr": {"type": "string", "description": "算术表达式，例如 3+5"}},
            "required": ["expr"],
        },
    },
    {
        "name": "list_dir",
        "description": "列出项目根目录内的目录内容。",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "相对路径，默认 ."}},
            "required": ["path"],
        },
    },
    {
        "name": "read_file",
        "description": "读取项目根目录内的文本文件。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对路径"},
                "max_lines": {"type": "integer", "description": "最多读取行数"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "向项目根目录内写入文本文件（覆盖写入）。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对路径"},
                "content": {"type": "string", "description": "要写入的内容"},
            },
            "required": ["path", "content"],
        },
    },
]


def compact_tools_schema(tools: list[dict]) -> list[dict]:
    """把工具定义压缩为短格式，便于放进 512 上下文。"""
    out = []
    for t in tools:
        params = (t.get("parameters") or {}).get("properties") or {}
        args = {
            k: (v.get("type", "string") if isinstance(v, dict) else "string")
            for k, v in params.items()
        }
        out.append({"name": t.get("name", ""), "args": args})
    return out


_USE_COLOR = False
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
PALETTE = {
    "violet": (167, 139, 250),
    "purple": (139, 92, 246),
    "cyan": (34, 211, 238),
    "blue": (96, 165, 250),
    "green": (52, 211, 153),
    "amber": (251, 191, 36),
    "red": (248, 113, 113),
    "text": (229, 231, 235),
    "white": (255, 255, 255),
    "dim": (107, 114, 128),
    "muted": (75, 85, 99),
    "border": (55, 65, 81),
}


def _enable_windows_ansi() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetStdHandle.argtypes = [ctypes.c_int]
        kernel32.GetStdHandle.restype = ctypes.c_void_p
        kernel32.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel32.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if handle and kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:  # noqa: BLE001
        pass


def setup_console() -> None:
    global _USE_COLOR
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    _enable_windows_ansi()
    _USE_COLOR = bool(sys.stdout.isatty()) and not os.environ.get("NO_COLOR")


def c(text: str, color: str = "text", bold: bool = False) -> str:
    if not _USE_COLOR or not text:
        return text
    r, g, b = PALETTE.get(color, PALETTE["text"])
    prefix = "1;" if bold else ""
    return f"\x1b[{prefix}38;2;{r};{g};{b}m{text}\x1b[0m"


def disp_width(text: str) -> int:
    plain = ANSI_RE.sub("", text)
    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in plain
    )


def ui_width() -> int:
    try:
        cols = shutil.get_terminal_size((92, 24)).columns
    except Exception:  # noqa: BLE001
        cols = 92
    return max(48, min(96, cols - 2))


def _box_top(title: str, width: int) -> str:
    title_plain = f" {title} "
    fill = max(0, width - 3 - disp_width(title_plain))
    return (
        c("╭─", "border")
        + c(title_plain, "violet", bold=True)
        + c("─" * fill + "╮", "border")
    )


def _box_line(content: str, width: int) -> str:
    inner = max(0, width - 4)
    pad = max(0, inner - disp_width(content))
    return c("│ ", "border") + content + " " * pad + c(" │", "border")


def _box_bottom(width: int) -> str:
    return c("╰" + "─" * max(0, width - 2) + "╯", "border")


def print_header(
    ckpt_path: Path,
    kind: str,
    cfg: TinyConfig,
    tok_type: str,
    device: torch.device,
    n_params: int,
    tools_enabled: bool,
) -> None:
    width = ui_width()
    tool_names = "  ".join(c(t["name"], "cyan") for t in TOOLS)
    if not tools_enabled:
        tool_names = c("关闭", "amber")
    lines = [
        f"{c('模型', 'dim')}  {c(kind.upper(), 'violet', bold=True)}  "
        f"{n_params / 1e6:.1f}M 参数  ·  {cfg.d_model}d / {cfg.n_layers}L  ·  "
        f"{tok_type}:{cfg.vocab_size}  ·  ctx {cfg.seq_len}",
        f"{c('权重', 'dim')}  {c(str(ckpt_path), 'text')}",
        f"{c('设备', 'dim')}  {c(str(device), 'text')}",
        f"{c('工具', 'dim')}  {tool_names}",
        f"{c('提示', 'dim')}  {c('/help', 'cyan')} 查看命令  ·  "
        f"{c('/clear', 'cyan')} 清空  ·  {c('/exit', 'cyan')} 退出",
    ]
    print()
    print(_box_top("agent-lab", width))
    for line in lines:
        print(_box_line(line, width))
    print(_box_bottom(width))
    print()


def print_assistant_prefix() -> None:
    print(c("● ", "violet", bold=True) + c("AI", "violet", bold=True) + "  ", end="", flush=True)


def print_tool_call(name: str, args: dict) -> None:
    args_json = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
    print(
        "  "
        + c("⚡ ", "cyan", bold=True)
        + c(name, "cyan", bold=True)
        + "  "
        + c(args_json, "dim")
    )


def print_tool_result(result: str) -> None:
    color = "red" if result.startswith("错误") else "green"
    lines = result.splitlines() or [""]
    print("  " + c("↳ ", color) + c(lines[0][:300], color))
    for line in lines[1:4]:
        print("    " + c(line[:300], "dim"))
    if len(lines) > 4:
        print("    " + c(f"… 共 {len(lines)} 行", "dim"))


def print_status(
    history: list[dict],
    system: str,
    tokenizer,
    cfg: TinyConfig,
    args: argparse.Namespace,
) -> None:
    used = len(build_prompt(history, system, tokenizer))
    limit = max(1, cfg.seq_len)
    pct = int(round(100 * used / limit))
    pct_color = "green" if pct < 70 else ("amber" if pct < 90 else "red")
    print(
        c("  ─ ", "muted")
        + c(f"ctx {used}/{limit} ({pct}%)", pct_color)
        + c(
            f"  ·  temp {args.temp}  ·  top-k {args.top_k}  ·  max {args.max_new_tokens}",
            "dim",
        )
    )


def print_help(args: argparse.Namespace, cfg: TinyConfig, prompt_budget: int) -> None:
    print(c("命令", "violet", bold=True))
    rows = [
        ("/help", "查看帮助"),
        ("/clear", "清空对话历史与摘要"),
        ("/system X", "修改系统提示词"),
        ("/tools", "查看已注册工具"),
        ("/summary", "查看当前对话摘要"),
        ("/exit", "退出（也可按 Ctrl+C）"),
    ]
    for cmd, desc in rows:
        print("  " + c(cmd.ljust(11), "cyan") + c(desc, "dim"))
    print()
    print(c("参数", "violet", bold=True))
    print(
        "  "
        + c(
            f"temp={args.temp}  top_k={args.top_k}  "
            f"max_new_tokens={args.max_new_tokens}  ctx={cfg.seq_len}  "
            f"compact>{prompt_budget}",
            "dim",
        )
    )


def load_tokenizer(tokenizer_dir: Path):
    tok_path = tokenizer_dir / "tokenizer.json"
    if not tok_path.exists():
        return ByteTokenizer(), "byte"
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    if data.get("type") == "byte_bpe":
        return ByteBPETokenizer.load(tok_path), "bpe"
    return ByteTokenizer(), "byte"


def resolve_ckpt(path: str | None) -> Path:
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"找不到 checkpoint: {path}")
        return p
    for cand in CKPT_CANDIDATES:
        p = Path(cand)
        if p.exists():
            return p
    raise FileNotFoundError(
        "找不到可用的 checkpoint，请先训练，或用 --ckpt 指定文件（如 outputs_sft/sft_moe.pt）"
    )


def load_model(ckpt_path: Path, device: torch.device) -> tuple[TinyLM, TinyConfig]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = TinyConfig.from_dict(ckpt["config"])
    model = TinyLM(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, cfg


def token_byte_getter(tokenizer):
    """返回 token_id -> bytes 的取值函数，用于增量 UTF-8 解码。"""
    if hasattr(tokenizer, "_build_id_table"):
        table = tokenizer._build_id_table()

        def get(tid: int) -> bytes:
            return table[tid] if 0 <= tid < len(table) else b""

        return get

    def get_byte(tid: int) -> bytes:
        return bytes([tid]) if 0 <= tid < 256 else b""

    return get_byte


def build_prompt(history: list[dict], system: str, tokenizer) -> list[int]:
    text = f"{IM_START}system\n{system}{IM_END}\n"
    for m in history:
        role = m["role"]
        content = m["content"]
        if role == "tool":
            name = m.get("name") or ""
            prefix = f"{name}\n" if name else ""
            text += f"{IM_START}tool\n{prefix}{content}{IM_END}\n"
        else:
            text += f"{IM_START}{role}\n{content}{IM_END}\n"
    text += f"{IM_START}assistant\n"
    return [BOS_ID] + tokenizer.encode(text)


def _effective_system(system: str, summary: str) -> str:
    if not summary:
        return system
    return system + "\n\n之前对话摘要：\n" + summary


def _trim_summary(summary: str, tokenizer, max_tokens: int = 72) -> str:
    summary = re.sub(r"\s+", " ", str(summary or "")).strip()
    if not summary:
        return ""
    ids = tokenizer.encode(summary)
    if len(ids) <= max_tokens:
        return summary
    return tokenizer.decode(ids[:max_tokens]).rstrip() + "…"


@torch.no_grad()
def summarize_history(
    model: TinyLM,
    tokenizer,
    device: torch.device,
    messages: list[dict],
    prev_summary: str = "",
    max_new_tokens: int = 64,
) -> str:
    """让模型把即将被压缩的旧消息总结成一段可继续使用的摘要。"""
    lines: list[str] = []
    for m in messages:
        role = m.get("role", "")
        if role == "user":
            tag = "用户"
        elif role == "assistant":
            tag = "助手"
        elif role == "tool":
            tag = f"工具[{m.get('name') or ''}]"
        else:
            tag = role
        content = str(m.get("content", ""))
        content = content.replace(IM_START, "").replace(IM_END, "")
        if len(content) > 600:
            content = content[:599] + "…"
        lines.append(f"{tag}: {content}")
    convo = "\n".join(lines)
    prev = _trim_summary(prev_summary, tokenizer, 96)
    header = "请用简洁中文总结以下对话，保留用户目标、关键数字、工具结果和未完成事项。\n"
    if prev:
        header += f"已有摘要：{prev}\n"
    footer = "\n摘要："
    seq_limit = int(getattr(model.config, "seq_len", 512))
    max_prompt = max(96, seq_limit - max_new_tokens - 8)
    fixed_ids = tokenizer.encode(header + footer)
    allow = max(24, max_prompt - len(fixed_ids))
    convo_ids = tokenizer.encode(convo)
    if len(convo_ids) > allow:
        convo = tokenizer.decode(convo_ids[-allow:])
    ids = [BOS_ID] + tokenizer.encode(header + convo + footer)
    if len(ids) > max_prompt:
        ids = [BOS_ID] + ids[-(max_prompt - 1):]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    try:
        out = model.generate(x, max_new_tokens=max_new_tokens, eos_id=EOS_ID)
        new_ids = out[0, len(ids):].tolist() if out.shape[1] > len(ids) else []
        summary = tokenizer.decode(new_ids)
    except Exception:  # noqa: BLE001
        summary = ""
    for marker in (IM_END, IM_START, "<tool_call>", "</tool_call>"):
        summary = summary.split(marker)[0]
    summary = re.sub(r"\s+", " ", summary).strip()
    if not summary:
        summary = prev_summary or convo[-200:].strip()
    return _trim_summary(summary, tokenizer, 72)


def _shrink_current_turn(
    history: list[dict], system: str, tokenizer, budget: int, keep_from: int
) -> int:
    """只剩当前轮时，压缩过长的工具结果/回答，尽量保留当前问题。"""
    trimmed = 0
    for m in history[keep_from:]:
        if m.get("role") == "tool" and len(m.get("content", "")) > 120:
            m["content"] = m["content"][:119] + "…"
            trimmed += 1
    while len(build_prompt(history, system, tokenizer)) > budget:
        candidates = [
            m
            for m in history[keep_from:]
            if m.get("role") != "user" and len(m.get("content", "")) > 24
        ]
        if not candidates:
            candidates = [
                m
                for m in history[keep_from:]
                if m.get("role") == "user" and len(m.get("content", "")) > 24
            ]
        if not candidates:
            break
        msg = max(candidates, key=lambda m: len(m.get("content", "")))
        content = str(msg.get("content", ""))
        target = max(16, len(content) // 2)
        if target >= len(content):
            break
        msg["content"] = content[:target - 1] + "…"
        trimmed += 1
    return trimmed


def compact_history(
    history: list[dict],
    system: str,
    summary: str,
    tokenizer,
    budget: int,
    summarize_fn=None,
) -> tuple[int, str]:
    """历史超过预算时，把最早的旧轮交给模型总结成摘要，再保留当前轮继续。"""
    dropped = 0
    trimmed = 0
    summarized = False
    while len(build_prompt(history, _effective_system(system, summary), tokenizer)) > budget:
        last_user = max(
            (i for i, m in enumerate(history) if m.get("role") == "user"), default=0
        )
        if last_user > 0:
            removed: list[dict] = []
            removed.append(history.pop(0))
            dropped += 1
            while history and history[0].get("role") != "user":
                removed.append(history.pop(0))
                dropped += 1
            while len(build_prompt(history, _effective_system(system, summary), tokenizer)) > budget:
                lu = max(
                    (i for i, m in enumerate(history) if m.get("role") == "user"),
                    default=0,
                )
                if lu == 0:
                    break
                removed.append(history.pop(0))
                dropped += 1
                while history and history[0].get("role") != "user":
                    removed.append(history.pop(0))
                    dropped += 1
            if summarize_fn is not None:
                summary = summarize_fn(removed, summary) or summary
                summarized = True
            continue
        trimmed = _shrink_current_turn(
            history, _effective_system(system, summary), tokenizer, budget, last_user
        )
        break
    if dropped or trimmed:
        parts = []
        if dropped:
            parts.append(f"总结 {dropped} 条旧消息" if summarized else f"丢弃 {dropped} 条旧消息")
        if trimmed:
            parts.append(f"截断 {trimmed} 处内容")
        print(
            "  "
            + c("↻ ", "amber", bold=True)
            + c("上下文压缩", "amber")
            + c(f"  {budget} token 上限，已" + "、".join(parts), "dim")
        )
    return dropped, summary


@torch.no_grad()
def stream_reply(
    model: TinyLM,
    prompt_ids: list[int],
    tokenizer,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    repetition_penalty: float,
) -> str:
    get_bytes = token_byte_getter(tokenizer)
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    seq_limit = model.config.seq_len
    ids = list(prompt_ids)
    amp_enabled = device.type == "cuda"
    stop_markers = (IM_END, IM_START)
    tool_open = "<tool_call>"
    tool_close = "</tool_call>"
    pending = ""
    full_raw = ""
    in_tool = False
    stopped = False

    def _prefix_suffix_len(text: str, marker: str) -> int:
        for k in range(min(len(marker) - 1, len(text)), 0, -1):
            if text.endswith(marker[:k]):
                return k
        return 0

    def emit(piece: str) -> None:
        nonlocal pending, full_raw, in_tool, stopped
        if stopped or not piece:
            return
        full_raw += piece
        pending += piece
        while pending and not stopped:
            if in_tool:
                idx = pending.find(tool_close)
                if idx != -1:
                    pending = pending[idx + len(tool_close):]
                    in_tool = False
                    continue
                hold = _prefix_suffix_len(pending, tool_close)
                pending = pending[-hold:] if hold else ""
                return
            candidates: list[tuple[int, str]] = []
            for marker in stop_markers:
                idx = pending.find(marker)
                if idx != -1:
                    candidates.append((idx, "stop"))
            idx = pending.find(tool_open)
            if idx != -1:
                candidates.append((idx, "tool"))
            if candidates:
                cut, kind = min(candidates, key=lambda x: x[0])
                if cut > 0:
                    chunk = pending[:cut]
                    print(chunk, end="", flush=True)
                if kind == "stop":
                    for marker in stop_markers:
                        at = full_raw.find(marker)
                        if at != -1:
                            full_raw = full_raw[:at]
                    pending = ""
                    stopped = True
                    return
                pending = pending[cut + len(tool_open):]
                in_tool = True
                continue
            hold = max(
                (_prefix_suffix_len(pending, m) for m in (*stop_markers, tool_open)),
                default=0,
            )
            safe_len = len(pending) - hold
            if safe_len > 0:
                chunk = pending[:safe_len]
                print(chunk, end="", flush=True)
                pending = pending[safe_len:]
            return

    for _ in range(max_new_tokens):
        if stopped:
            break
        ctx = ids if len(ids) <= seq_limit else [ids[0]] + ids[-(seq_limit - 1):]
        x = torch.tensor([ctx], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits, _, _ = model(x)
        logits = logits[0, -1].float()

        if repetition_penalty and repetition_penalty != 1.0:
            for tid in set(ids[-256:]):
                if logits[tid] > 0:
                    logits[tid] = logits[tid] / repetition_penalty
                else:
                    logits[tid] = logits[tid] * repetition_penalty

        if temperature <= 0:
            next_id = int(torch.argmax(logits).item())
        else:
            logits = logits / temperature
            if top_k > 0:
                k = min(top_k, logits.size(-1))
                vals, idx = torch.topk(logits, k)
                probs = torch.softmax(vals, dim=-1)
                pick = int(torch.multinomial(probs, 1).item())
                next_id = int(idx[pick].item())
            else:
                probs = torch.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(probs, 1).item())

        if next_id == EOS_ID:
            break
        ids.append(next_id)
        emit(decoder.decode(get_bytes(next_id)))

    emit(decoder.decode(b"", final=True))
    if pending and not stopped and not in_tool:
        print(pending, end="", flush=True)
    print()
    return full_raw.strip()


def parse_tool_calls(text: str) -> list[tuple[str, dict]]:
    calls = []
    for match in TOOL_CALL_RE.finditer(text):
        raw = match.group(1).strip()
        try:
            payload = json.loads(raw)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
            continue
        args = payload.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            continue
        calls.append((payload["name"], args))
    return calls


def _safe_path(path: str) -> Path:
    p = str(path).strip().replace("\\", "/")
    if not p:
        p = "."
    if p.startswith("/") or p.startswith("~") or re.match(r"^[A-Za-z]:", p) or ".." in p.split("/"):
        raise ValueError("路径必须位于项目目录内且为相对路径")
    full = (ROOT / p).resolve()
    if full != ROOT and ROOT not in full.parents:
        raise ValueError("路径越界")
    return full


def _eval_calc(expr: str):
    ops = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
    }

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError("只支持数字与 + - * / 运算")

    return ev(ast.parse(expr, mode="eval").body)


def execute_tool(name: str, args: dict) -> str:
    try:
        if name == "calculator":
            expr = str(args.get("expr", "")).strip()
            if not expr:
                return "错误: 缺少 expr"
            return str(_eval_calc(expr))
        if name == "list_dir":
            target = _safe_path(str(args.get("path", ".")))
            if not target.is_dir():
                return f"错误: 不是目录 {args.get('path')}"
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            return "\n".join(entries[:200]) or "(空目录)"
        if name == "read_file":
            target = _safe_path(str(args.get("path", "")))
            if not target.is_file():
                return f"错误: 文件不存在 {args.get('path')}"
            max_lines = int(args.get("max_lines") or 100)
            max_lines = max(1, min(max_lines, 500))
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[:max_lines])
        if name == "write_file":
            target = _safe_path(str(args.get("path", "")))
            content = str(args.get("content", ""))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"已写入 {args.get('path')}（{len(content)} 字符）"
        return f"错误: 未知工具 {name}"
    except Exception as exc:  # noqa: BLE001
        return f"错误: {exc}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="agent-lab 终端对话 CLI")
    parser.add_argument("--ckpt", default=None, help="模型 checkpoint 路径，默认自动寻找")
    parser.add_argument("--tokenizer-dir", default="data/packed", help="tokenizer.json 所在目录")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="系统提示词")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temp", type=float, default=0.7, help="采样温度，0 表示贪婪解码")
    parser.add_argument("--top-k", type=int, default=40, help="top-k 采样，0 表示不限制")
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--once", default=None, help="只回答一句话后退出")
    parser.add_argument("--no-tools", action="store_true", help="关闭本地工具调用")
    parser.add_argument("--max-tool-rounds", type=int, default=4, help="单次提问最多工具调用轮数")
    return parser.parse_args()


def main() -> None:
    setup_console()
    args = parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    tokenizer, tok_type = load_tokenizer(Path(args.tokenizer_dir))
    ckpt_path = resolve_ckpt(args.ckpt)
    model, cfg = load_model(ckpt_path, device)
    if cfg.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"checkpoint vocab_size={cfg.vocab_size} 与 tokenizer={tokenizer.vocab_size} 不一致，"
            f"请确认 --tokenizer-dir 指向训练时的目录（当前 {args.tokenizer_dir}）"
        )

    kind = "moe" if cfg.use_moe else "dense"

    tools_json = json.dumps(compact_tools_schema(TOOLS), ensure_ascii=False, separators=(",", ":"))
    base_system = args.system
    if args.no_tools and base_system == DEFAULT_SYSTEM:
        base_system = DEFAULT_SYSTEM_NO_TOOLS
    if not args.no_tools:
        base_system = (
            base_system
            + "\n"
            + TOOL_SYSTEM_SUFFIX
            + "\n可用工具（JSON）："
            + tools_json
        )

    interactive = args.once is None
    if interactive:
        n_params = sum(p.numel() for p in model.parameters())
        print_header(
            ckpt_path,
            kind,
            cfg,
            tok_type,
            device,
            n_params,
            tools_enabled=not args.no_tools,
        )

    system = base_system
    history: list[dict] = []
    summary = ""
    prompt_budget = max(64, cfg.seq_len - 64)

    def summarize_fn(messages: list[dict], prev_summary: str) -> str:
        return summarize_history(model, tokenizer, device, messages, prev_summary)

    def ask(text: str) -> str:
        nonlocal summary
        history.append({"role": "user", "content": text})
        reply = ""
        for round_idx in range(args.max_tool_rounds + 1):
            _, summary = compact_history(
                history,
                system,
                summary,
                tokenizer,
                prompt_budget,
                summarize_fn=summarize_fn,
            )
            eff_system = _effective_system(system, summary)
            prompt_ids = build_prompt(history, eff_system, tokenizer)
            print_assistant_prefix()
            reply = stream_reply(
                model,
                prompt_ids,
                tokenizer,
                device,
                args.max_new_tokens,
                args.temp,
                args.top_k,
                args.repetition_penalty,
            )
            calls = [] if args.no_tools else parse_tool_calls(reply)
            if not calls or round_idx >= args.max_tool_rounds:
                history.append({"role": "assistant", "content": reply})
                break
            history.append({"role": "assistant", "content": reply})
            for name, tool_args in calls:
                print_tool_call(name, tool_args)
                result = execute_tool(name, tool_args)
                print_tool_result(result)
                history.append({"role": "tool", "name": name, "content": result[:1500]})
        _, summary = compact_history(
            history,
            system,
            summary,
            tokenizer,
            prompt_budget,
            summarize_fn=summarize_fn,
        )
        if interactive:
            print_status(
                history,
                _effective_system(system, summary),
                tokenizer,
                cfg,
                args,
            )
        return reply

    if args.once is not None:
        ask(args.once)
        return

    width = ui_width()
    while True:
        print(
            c("╭─ ", "border")
            + c("你", "violet", bold=True)
            + c(" " + "─" * max(0, width - 7) + "╮", "border")
        )
        try:
            user = input(c("│ ", "border") + c("› ", "violet", bold=True)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            print(c("╰" + "─" * max(0, width - 2) + "╯", "border"))
            break
        print(c("╰" + "─" * max(0, width - 2) + "╯", "border"))
        if not user:
            continue
        if user in ("/exit", "/quit", "exit", "quit"):
            print("  " + c("◇ ", "violet") + c("已退出 agent-lab", "dim"))
            break
        if user == "/help":
            print_help(args, cfg, prompt_budget)
            continue
        if user == "/clear":
            history.clear()
            summary = ""
            print("  " + c("✓ ", "green") + c("已清空对话历史与摘要", "dim"))
            continue
        if user == "/summary":
            print(c("当前对话摘要", "violet", bold=True))
            if summary:
                print("  " + c(summary, "text"))
            else:
                print("  " + c("（暂无摘要）", "dim"))
            continue
        if user == "/tools":
            print(c("可用工具", "violet", bold=True))
            for t in TOOLS:
                print(
                    "  "
                    + c(t["name"].ljust(12), "cyan", bold=True)
                    + c(t["description"], "dim")
                )
            continue
        if user.startswith("/system"):
            extra = user[len("/system"):].strip()
            system = base_system if not extra else (extra + base_system[len(args.system):])
            print("  " + c("✓ ", "green") + c("系统提示词已更新", "dim"))
            continue
        ask(user)


if __name__ == "__main__":
    main()
