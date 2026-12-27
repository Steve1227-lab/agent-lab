"""终端交互式对话 CLI：加载训练好的模型，像平时在终端里一样和 AI 对话。

用法：
    python cli.py                         # 自动寻找 SFT/预训练 checkpoint
    python cli.py --ckpt outputs_big/sft_moe.pt
    python cli.py --once "用 Python 写一个快排"

对话内命令：
    /help      查看帮助
    /clear     清空对话历史
    /system X  修改系统提示词
    /exit      退出（也可按 Ctrl+C）
"""

from __future__ import annotations

import argparse
import codecs
import json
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
CKPT_CANDIDATES = [
    "outputs_big/sft_moe.pt",
    "outputs_big/sft_dense.pt",
    "outputs/sft_moe.pt",
    "outputs/sft_dense.pt",
    "outputs_big/pretrain_moe.pt",
    "outputs/pretrain_moe.pt",
]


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


def build_prompt(history: list[tuple[str, str]], system: str, tokenizer) -> list[int]:
    text = f"{IM_START}system\n{system}{IM_END}\n"
    for role, content in history:
        text += f"{IM_START}{role}\n{content}{IM_END}\n"
    text += f"{IM_START}assistant\n"
    return [BOS_ID] + tokenizer.encode(text)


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
    print("输入 /help 查看命令，/exit 退出。\n")

    system = args.system
    history: list[tuple[str, str]] = []

    def ask(text: str) -> str:
        history.append(("user", text))
        prompt_ids = build_prompt(history, system, tokenizer)
        if len(prompt_ids) >= cfg.seq_len:
            print(f"[提示] 上下文超过 {cfg.seq_len} token，较早内容会被截断")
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
        history.append(("assistant", reply))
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
                "  /exit        退出\n"
                f"当前参数：temp={args.temp} top_k={args.top_k} max_new_tokens={args.max_new_tokens} "
                f"上下文上限={cfg.seq_len} token"
            )
            continue
        if user == "/clear":
            history.clear()
            print("[已清空对话历史]")
            continue
        if user.startswith("/system"):
            system = user[len("/system"):].strip() or DEFAULT_SYSTEM
            print(f"[系统提示词已更新] {system}")
            continue
        ask(user)


if __name__ == "__main__":
    main()
