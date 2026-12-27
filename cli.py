"""终端交互式对话 CLI：加载训练好的模型，支持多轮对话、本地工具调用与历史压缩。

用法：
    python cli.py                         # 自动寻找 SFT/预训练 checkpoint
    python cli.py --ckpt outputs_big/sft_moe.pt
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
import re
import sys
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
DEFAULT_SYSTEM = "你是一个有用的编程助手。请用简洁、准确的中文回答。"
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
CKPT_CANDIDATES = [
    "outputs_big/sft_moe.pt",
    "outputs_big/sft_dense.pt",
    "outputs/sft_moe.pt",
    "outputs/sft_dense.pt",
    "outputs_big/pretrain_moe.pt",
    "outputs/pretrain_moe.pt",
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


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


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
        "找不到可用的 checkpoint，请先训练，或用 --ckpt 指定文件（如 outputs_big/sft_moe.pt）"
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


def compact_history(history: list[dict], system: str, tokenizer, budget: int) -> int:
    """历史超过 token 预算时，从最早的一轮开始丢弃。返回丢弃的消息条数。"""
    dropped = 0
    while len(history) > 1:
        ids = build_prompt(history, system, tokenizer)
        if len(ids) <= budget:
            break
        history.pop(0)
        dropped += 1
        while history and history[0]["role"] != "user":
            history.pop(0)
            dropped += 1
    if dropped:
        print(f"[compact] 上下文超过 {budget} token，已丢弃最早的 {dropped} 条消息")
    return dropped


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
    full_text = ""
    printed_len = 0
    stopped = False

    def emit(piece: str) -> None:
        nonlocal full_text, printed_len, stopped
        if not piece or stopped:
            return
        full_text += piece
        cut = len(full_text)
        for marker in stop_markers:
            idx = full_text.find(marker)
            if idx != -1:
                cut = min(cut, idx)
        if cut > printed_len:
            print(full_text[printed_len:cut], end="", flush=True)
            printed_len = cut
        if cut < len(full_text):
            stopped = True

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
    print()
    return full_text[:printed_len].strip()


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
    print(f"已加载 {ckpt_path}（{kind}，{cfg.d_model} 维 / {cfg.n_layers} 层，词表 {tok_type}:{cfg.vocab_size}）")

    tools_json = json.dumps(compact_tools_schema(TOOLS), ensure_ascii=False, separators=(",", ":"))
    base_system = args.system
    if not args.no_tools:
        base_system = (
            base_system
            + '\n需要时用 <tool_call>{"name":"...","arguments":{...}}</tool_call> 调用工具，'
            + "然后根据工具结果回答。可用工具（JSON）："
            + tools_json
        )
    print(f"工具调用: {'关闭' if args.no_tools else '开启（' + '、'.join(t['name'] for t in TOOLS) + '）'}")
    print("输入 /help 查看命令，/exit 退出。\n")

    system = base_system
    history: list[dict] = []
    prompt_budget = max(64, cfg.seq_len - 64)

    def ask(text: str) -> str:
        history.append({"role": "user", "content": text})
        reply = ""
        for round_idx in range(args.max_tool_rounds + 1):
            compact_history(history, system, tokenizer, prompt_budget)
            prompt_ids = build_prompt(history, system, tokenizer)
            print("AI> ", end="", flush=True)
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
                result = execute_tool(name, tool_args)
                short = result if len(result) <= 200 else result[:200] + "..."
                print(f"[工具] {name} {json.dumps(tool_args, ensure_ascii=False)} -> {short}")
                history.append({"role": "tool", "name": name, "content": result[:1500]})
        return reply

    if args.once is not None:
        ask(args.once)
        return

    while True:
        try:
            user = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit", "exit", "quit"):
            break
        if user == "/help":
            print(
                "命令：\n"
                "  /clear       清空对话历史\n"
                "  /system 文本 修改系统提示词\n"
                "  /tools       查看已注册工具\n"
                "  /exit        退出\n"
                f"当前参数：temp={args.temp} top_k={args.top_k} max_new_tokens={args.max_new_tokens} "
                f"上下文上限={cfg.seq_len} token（超过 {prompt_budget} 自动 compact）"
            )
            continue
        if user == "/clear":
            history.clear()
            print("[已清空对话历史]")
            continue
        if user == "/tools":
            for t in TOOLS:
                print(f"- {t['name']}: {t['description']}")
            continue
        if user.startswith("/system"):
            extra = user[len("/system"):].strip()
            system = base_system if not extra else (extra + base_system[len(args.system):])
            print("[系统提示词已更新]")
            continue
        ask(user)


if __name__ == "__main__":
    main()
