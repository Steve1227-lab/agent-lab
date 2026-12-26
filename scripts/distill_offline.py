"""可选离线蒸馏脚本。

支持两种教师来源：
1. OpenAI 兼容接口（默认）：需要设置环境变量 OPENAI_API_KEY，可选 OPENAI_BASE_URL / OPENAI_MODEL。
2. 本机教师模型（--teacher local）：需要本机已安装 transformers 与 torch，且提供本地模型目录。

生成内容为“用户自然语言问题 -> tool_call -> 工具结果 -> 总结”样本，
输出 data/interim/distilled.jsonl。生成结束后立即释放教师模型。
本脚本不参与训练进程；未配置教师时给出清晰提示并直接退出。

用法：
    python scripts/distill_offline.py --num-samples 2000
    python scripts/distill_offline.py --teacher local --teacher-path models/teacher --num-samples 2000
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import urllib.request
from pathlib import Path

TOOLS = [
    {"name": "calculator", "description": "计算算术表达式。",
     "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}},
    {"name": "list_dir", "description": "列出项目根目录内的目录内容。",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "read_file", "description": "读取项目根目录内的文本文件。",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "向项目根目录内写入文本文件。",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
]

SYSTEM = (
    "你是一个可以调用工具的助手。需要时使用格式 "
    "<tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call> 调用工具，然后根据工具结果回答。"
)
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)

PROMPTS = [
    "帮我计算 {a} 加 {b} 等于多少。",
    "请计算 {a} 乘 {b} 的结果。",
    "列出 {d} 目录下有哪些文件。",
    "读取 {f} 文件的前几行内容。",
    "把“{c}”写入 {o}。",
    "我想确认项目里 {d} 目录的结构。",
]


def sample_prompt(rng: random.Random) -> str:
    return rng.choice(PROMPTS).format(
        a=rng.randint(1, 99), b=rng.randint(1, 99),
        d=rng.choice([".", "agent", "model", "scripts"]),
        f=rng.choice(["README.md", "agent/core.py", "model/tiny.py"]),
        c=rng.choice(["测试内容", "记录一条结果", "待办事项"]),
        o=rng.choice(["outputs/result.txt", "notes/todo.md"]),
    )


def validate_sample(text: str) -> bool:
    calls = TOOL_CALL_RE.findall(text)
    if not calls:
        return False
    for raw in calls:
        try:
            obj = json.loads(raw.strip())
        except Exception:
            return False
        if not isinstance(obj, dict) or not obj.get("name") or not isinstance(obj.get("arguments"), dict):
            return False
    return True


def call_openai(messages: list[dict], base_url: str, api_key: str, model: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 512,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    })
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def run_openai(args, out_path: Path) -> int:
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = args.teacher_model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        print("未配置教师接口：请设置环境变量 OPENAI_API_KEY（可选 OPENAI_BASE_URL / OPENAI_MODEL），")
        print("或改用 --teacher local --teacher-path <本地教师模型目录>。")
        print("本次跳过离线蒸馏，不影响其他数据步骤。")
        return 0

    rng = random.Random(args.seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(args.num_samples):
            prompt = sample_prompt(rng)
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ]
            try:
                reply = call_openai(messages, base_url, api_key, model)
            except Exception as e:
                print(f"[蒸馏] 第 {i + 1} 条调用失败: {e}")
                continue
            if not validate_sample(reply):
                continue
            rec = {
                "id": f"distill-{i + 1:07d}",
                "messages": messages + [{"role": "assistant", "content": reply}],
                "tools": TOOLS,
                "meta": {"source": "distill_offline", "split": "train", "category": "distilled"},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    print(f"[蒸馏] 完成，写出 {written}/{args.num_samples} 条 -> {out_path}")
    return 0


def run_local(args, out_path: Path) -> int:
    teacher_path = args.teacher_path
    if not teacher_path:
        print("--teacher local 需要提供 --teacher-path <本地教师模型目录>。")
        return 0
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("缺少 transformers 或 torch，无法使用本机教师模型。")
        print("请在本机安装后再试，或改用 OpenAI 兼容接口（设置 OPENAI_API_KEY）。")
        return 0
    if not Path(teacher_path).exists():
        print(f"教师模型目录不存在: {teacher_path}")
        return 0

    print(f"[蒸馏] 加载本机教师模型: {teacher_path}")
    tokenizer = AutoTokenizer.from_pretrained(teacher_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_path, local_files_only=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    rng = random.Random(args.seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            for i in range(args.num_samples):
                prompt = sample_prompt(rng)
                messages = [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ]
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(text, return_tensors="pt")
                if torch.cuda.is_available():
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.7)
                reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                if not validate_sample(reply):
                    continue
                rec = {
                    "id": f"distill-{i + 1:07d}",
                    "messages": messages + [{"role": "assistant", "content": reply}],
                    "tools": TOOLS,
                    "meta": {"source": "distill_offline", "split": "train", "category": "distilled"},
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
                if (i + 1) % 100 == 0:
                    print(f"[蒸馏] 已处理 {i + 1}/{args.num_samples}，有效 {written}")
    finally:
        # 生成完毕立即卸载教师模型，训练阶段显存只留给学生
        del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("[蒸馏] 已卸载教师模型并释放显存/内存。")
    print(f"[蒸馏] 完成，写出 {written}/{args.num_samples} 条 -> {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="可选离线蒸馏：教师造数据并在结束后卸载")
    parser.add_argument("--output", default="data/interim/distilled.jsonl")
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--teacher", choices=["openai", "local"], default="openai")
    parser.add_argument("--teacher-model", default=None)
    parser.add_argument("--teacher-path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.teacher == "local":
        return run_local(args, out_path)
    return run_openai(args, out_path)


if __name__ == "__main__":
    sys.exit(main())
