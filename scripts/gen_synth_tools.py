"""本地合成工具调用与通用对话数据。

输出统一 schema JSONL（默认 data/interim/synth_tools.jsonl），覆盖：
- calculator / list_dir / read_file / write_file 四个工具
- 单轮工具调用、多轮工具调用、工具返回后总结
- 不该调工具时直接回答
- 路径越界、非法表达式、工具失败、格式错误重试
- 普通对话与指令遵循样本（约 65%）

全部本地生成，不联网。
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
import random
from pathlib import Path

TOOLS = [
    {
        "name": "calculator",
        "description": "计算数学表达式并返回结果，表达式只允许数字、小数点、括号与 + - * /。",
        "parameters": {
            "type": "object",
            "properties": {
                "expr": {"type": "string", "description": "算术表达式，例如 3+5"}
            },
            "required": ["expr"],
        },
    },
    {
        "name": "list_dir",
        "description": "列出项目根目录内的目录内容。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对于项目根目录的路径，默认 ."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "read_file",
        "description": "读取项目根目录内的文本文件。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对于项目根目录的文件路径"},
                "max_lines": {"type": "integer", "description": "最多读取的行数"},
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
                "path": {"type": "string", "description": "相对于项目根目录的文件路径"},
                "content": {"type": "string", "description": "要写入的文本内容"},
            },
            "required": ["path", "content"],
        },
    },
]

SYSTEM_TOOL = (
    "你是一个可以调用工具的助手。需要时请使用格式 "
    "<tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call> 调用工具，"
    "然后根据工具结果回答。可用工具：calculator、list_dir、read_file、write_file。"
)
RETRY_PROMPT = (
    "上一条回复没有按要求调用工具。请使用格式 "
    "<tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call> 重新回答。"
)

DIR_LISTINGS = {
    ".": "agent/\nmodel/\ndata/\nscripts/\ntests/\nREADME.md\nrequirements.txt\nrun.py",
    "agent": "core.py\nlocal_llm.py\n__init__.py",
    "model": "tiny.py\ntokenizer_bpe.py\n__init__.py",
    "data": "sft_sample.jsonl\nraw/\ninterim/\nprocessed/\npacked/\nmeta/",
    "scripts": "fetch_catalog.py\nfetch_stream.py\ngen_synth_tools.py\ndistill_offline.py\nclean_filter.py\ntokenize_pack.py\ndata_stats.py",
    "tests": "test_all.py\ntest_data_scripts.py",
    "docs": "notes.md",
    "outputs": "smoke_dense.pt\nsmoke_moe.pt",
}

FILE_CONTENTS = {
    "README.md": "# agent-lab\n\n从零实现极小模型与 Agent Harness 的实验项目。\n\n## 快速开始\n\n运行 pytest 与烟测脚本。\n",
    "agent/core.py": "def parse_tool_call(text):\n    # 解析 <tool_call>...</tool_call>\n    pass\n",
    "agent/local_llm.py": "class LocalSmallLLM:\n    def __init__(self, checkpoint):\n        self.checkpoint = checkpoint\n",
    "model/tiny.py": "class TinyConfig:\n    d_model = 256\n    n_layers = 4\n    n_heads = 8\n",
    "model/tokenizer_bpe.py": "class ByteBPETokenizer:\n    def encode(self, text):\n        return []\n",
    "data/sft_sample.jsonl": "{\"messages\": [{\"role\": \"user\", \"content\": \"你好\"}]}\n",
    "scripts/fetch_catalog.py": "def build_catalog():\n    return {\"sources\": []}\n",
    "scripts/clean_filter.py": "def clean():\n    pass\n",
    "scripts/tokenize_pack.py": "def pack():\n    pass\n",
    "requirements.txt": "pytest\n",
    "run.py": "def main():\n    print('agent-lab')\n",
    "eval.py": "def evaluate():\n    pass\n",
    "tests/test_all.py": "def test_placeholder():\n    assert True\n",
    "docs/notes.md": "# 笔记\n\n- 路径只使用相对路径\n- 训练前确认显存\n",
    "outputs/result.txt": "3+5=8\n",
    "notes/todo.md": "- 数据清洗\n- 烟测\n- 预训练\n",
}

OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}


def safe_calc(expr: str):
    try:
        node = ast.parse(expr, mode="eval").body

        def ev(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
                a, b = ev(n.left), ev(n.right)
                if type(n.op) is ast.Add:
                    return a + b
                if type(n.op) is ast.Sub:
                    return a - b
                if type(n.op) is ast.Mult:
                    return a * b
                if type(n.op) is ast.Div:
                    if b == 0:
                        raise ZeroDivisionError
                    return a / b
            raise ValueError("unsupported")

        val = ev(node)
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        return str(round(val, 6))
    except Exception:
        return None


def tool_call_json(name: str, arguments: dict) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments},
                                       ensure_ascii=False, separators=(",", ":")) + "</tool_call>"


def mk_record(idx: int, messages: list, category: str, tools=None) -> dict:
    return {
        "id": f"synth-{idx:07d}",
        "messages": messages,
        "tools": TOOLS if tools is None else tools,
        "meta": {"source": "synth_tools", "split": "train", "category": category},
    }


# ---------------- 通用对话样本 ----------------

def _gen_single_general(rng: random.Random) -> tuple[str, str, str]:
    kind = rng.randrange(12)
    role = rng.choice(["初学者", "开发者", "学生", "同事", "朋友", "工程师", "读者"])

    if kind == 0:  # 问候
        name = rng.choice(["小明", "小红", "同学", "朋友", "你", "Alex", "小李", "阿强"])
        q = rng.choice([
            f"你好，{name}。", f"{name}，早上好！", "嗨，最近怎么样？",
            "Hello!", "Hi there, how are you?", "谢谢你之前的帮助。",
            f"{name}，晚上好，今天过得怎么样？",
        ])
        a = rng.choice([
            "你好！有什么可以帮你的吗？", "你好，很高兴见到你。",
            "我很好，谢谢关心。有什么需要我做的吗？",
            "不客气，随时可以找我。", "Hello! How can I help you today?",
            "今天过得很充实，谢谢问候。",
        ])
        return q, a, "general_greeting"

    if kind == 1:  # 算术应用题（直接回答）
        a = rng.randint(3, 60)
        b = rng.randint(2, 40)
        c = rng.randint(1, 20)
        q = rng.choice([
            f"小明有 {a} 个苹果，又买了 {b} 个，一共有多少个苹果？",
            f"书架上原来有 {a} 本书，借走 {b} 本后还剩多少本？",
            f"一个箱子能装 {a} 个球，{b} 个箱子一共能装多少个球？",
            f"停车场有 {a} 辆车，开走 {b} 辆，又开来 {c} 辆，现在有多少辆？",
            f"仓库里有 {a} 箱货物，运走 {b} 箱，还剩多少箱？",
        ])
        if "一共能装" in q:
            ans = a * b
        elif "又开来" in q:
            ans = a - b + c
        elif "借走" in q or "运走" in q:
            ans = a - b
        else:
            ans = a + b
        a_text = rng.choice([
            f"答案是 {ans}。", f"计算可得结果为 {ans}。", f"一共有 {ans} 个。",
            f"还剩 {ans}。",
        ])
        return q, a_text, "general_math_word"

    if kind == 2:  # 概念解释
        term, definition = rng.choice([
            ("递归", "递归是函数直接或间接调用自身来解决问题的方法，需要明确的终止条件。"),
            ("梯度下降", "梯度下降是一种沿负梯度方向迭代更新参数、以最小化损失函数的优化方法。"),
            ("注意力机制", "注意力机制根据查询与键的相关性为值分配权重，从而聚合上下文信息。"),
            ("过拟合", "过拟合指模型在训练集上表现很好，但在未见数据上泛化能力下降。"),
            ("去重", "去重是识别并删除重复数据的处理步骤，常分为精确去重与近似去重。"),
            ("缓存", "缓存是把高频访问的数据暂存到更快存储层以降低访问延迟的技术。"),
            ("版本控制", "版本控制用于记录文件修改历史、支持协作与回滚。"),
            ("tokenizer", "tokenizer 负责把文本切分成 token 并映射为模型可处理的整数编号。"),
            ("正则表达式", "正则表达式是一种描述字符串匹配模式的工具，常用于查找、替换和校验文本。"),
            ("序列化", "序列化是把内存中的数据结构转换为可存储或传输的格式的过程。"),
        ])
        q = rng.choice([
            f"请解释一下{term}。", f"作为{role}，我想了解什么是{term}？",
            f"用一两句话说明{term}的含义。", f"能简单介绍一下{term}吗？",
        ])
        return q, definition, "general_qa"

    if kind == 3:  # 改写/润色
        sent = rng.choice([
            "把文档整理一下然后发给我。", "这个方案我觉得不太行。",
            "麻烦你尽快回复我。", "我们需要在周五之前完成测试。",
            "这个结果看起来还可以。", "请你再检查一遍代码。",
            "你把这个表填一下。", "这事你赶紧处理一下。",
            "我觉得这个想法有问题。", "能不能今天就把东西给我？",
        ])
        q = rng.choice([f"把这句话改得更礼貌：{sent}", f"润色下面这句话：{sent}",
                        f"把这句话改得更简洁：{sent}"])
        a = rng.choice([
            "可以改为：“" + sent.replace("麻烦你", "请您").replace("我觉得", "我认为").replace("你", "您") + "”",
            "建议表述为：“" + sent.rstrip("。") + "，谢谢。”",
            "更礼貌的说法：“" + sent.replace("尽快", "方便时尽快").replace("赶紧", "方便时") + "”",
        ])
        return q, a, "general_rewrite"

    if kind == 4:  # 情感分类
        pos = ["这个方案效果很好", "服务很周到，我很满意", "今天天气不错，心情也好",
               "代码写得很清晰", "这次更新很实用", "响应速度很快", "界面设计很舒服",
               "文档说明很清楚"]
        neg = ["这个功能太难用了", "等了好久还没结果", "报告里有不少错误",
               "体验很差，希望改进", "页面加载太慢了", "这个接口总是报错",
               "流程太复杂了", "结果和预期不一致"]
        is_pos = rng.random() < 0.5
        sent = rng.choice(pos if is_pos else neg)
        label = "正面" if is_pos else "负面"
        q = rng.choice([
            f"判断下面这句话的情感倾向，只回答“正面”或“负面”：{sent}",
            f"这句话是正面还是负面？{sent}",
            f"请做情感分类（正面/负面）：{sent}",
        ])
        return q, label, "general_classify"

    if kind == 5:  # 列点回答
        topic = rng.choice(["学习编程", "整理数据", "写周报", "准备考试", "保持专注",
                            "提高代码质量", "团队协作", "节约时间", "做项目复盘", "阅读文档"])
        n = rng.randint(3, 5)
        detail = rng.choice(["先明确目标，再分解成小步骤", "先收集信息，再动手执行",
                             "先列出清单，再逐项完成", "先确认环境，再开始操作"])
        items = [f"{i + 1}. {topic}的第{i + 1}个要点：{detail}。" for i in range(n)]
        q = rng.choice([f"列出 {n} 个关于{topic}的要点。", f"关于{topic}有什么建议？请列 {n} 条。"])
        return q, "\n".join(items), "general_list"

    if kind == 6:  # 翻译
        pairs = [
            ("你好，世界。", "Hello, world."),
            ("今天天气很好。", "The weather is nice today."),
            ("请把结果保存到文件。", "Please save the result to a file."),
            ("谢谢你的帮助。", "Thank you for your help."),
            ("我需要一杯水。", "I need a glass of water."),
            ("这是一个简单的例子。", "This is a simple example."),
            ("请检查一遍数据。", "Please check the data once."),
            ("训练已经开始了。", "The training has started."),
            ("文件已经保存好了。", "The file has been saved."),
            ("明天我们继续讨论。", "We will continue the discussion tomorrow."),
        ]
        zh, en = rng.choice(pairs)
        if rng.random() < 0.5:
            q, a = f"把下面的中文翻译成英文：{zh}", en
        else:
            q, a = f"把下面的英文翻译成中文：{en}", zh
        return q, a, "general_translate"

    if kind == 7:  # 摘要
        passage = rng.choice([
            "小模型在 12GB 显存设备上训练时，需要控制序列长度与批量大小，并定期保存 checkpoint。",
            "数据管线按原始、中间、处理、打包四层组织，每层都保留统计报告与进度文件。",
            "Agent Harness 负责解析工具调用、执行工具、回填结果并控制最大轮数。",
            "清洗阶段会做 JSON 校验、长度过滤、安全过滤与去重，并输出丢弃原因统计。",
            "训练前需要关闭后台程序，保证内存和显存充足，并按顺序保存断点。",
        ])
        q = f"请用一句话概括：{passage}"
        a = rng.choice([
            "要点是：在小显存条件下需要控制训练规模并及时保存进度。",
            "主要说明数据处理按四层组织并保留统计信息。",
            "核心是 Harness 解析并执行工具调用、回填结果并限制轮数。",
            "重点在于清洗阶段的多项过滤与去重统计。",
            "强调的是训练前的资源准备与断点保存。",
        ])
        return q, a, "general_summary"

    if kind == 8:  # 直接算术
        a = rng.randint(2, 99)
        b = rng.randint(2, 99)
        op = rng.choice(["+", "-", "*"])
        val = a + b if op == "+" else (a - b if op == "-" else a * b)
        q = f"计算 {a} {op} {b} 等于多少？"
        a_text = f"{a} {op} {b} = {val}"
        return q, a_text, "general_direct_math"

    if kind == 9:  # 编程问答
        qa = rng.choice([
            ("Python 里 list 和 tuple 有什么区别？",
             "list 是可变的，可以增删元素；tuple 是不可变的，创建后不能修改。"),
            ("什么是 checkpoint？",
             "checkpoint 是训练过程中保存的模型参数与优化器状态，用于恢复训练或推理。"),
            ("为什么训练前要关闭后台程序？",
             "后台程序会占用内存与显存，可能导致显存不足或系统变慢。"),
            ("JSONL 是什么格式？",
             "JSONL 是每行一个合法 JSON 对象的文本格式，适合流式读取。"),
            ("pytest 是做什么的？",
             "pytest 是 Python 的测试框架，用于编写和运行自动化测试。"),
            ("什么是 memmap？",
             "memmap 把磁盘文件映射到内存地址空间，可以按需读取大文件而不必一次载入。"),
            ("为什么要做数据去重？",
             "去重可以减少重复样本导致的过拟合，并提升训练数据的多样性。"),
        ])
        q = rng.choice([qa[0], f"作为{role}，我想问：{qa[0]}"])
        return q, qa[1], "general_code_qa"

    if kind == 10:  # 指令遵循：格式输出
        fmt = rng.choice(["用三点列出", "用一句话说明", "按步骤说明"])
        topic = rng.choice(["如何保存训练进度", "如何检查数据重复", "如何控制显存占用",
                            "如何组织数据目录", "如何记录实验日志"])
        if fmt == "用三点列出":
            a = "1. 先明确目标。\n2. 再执行并记录结果。\n3. 最后检查并复盘。"
        elif fmt == "用一句话说明":
            a = f"关于{topic}，关键是先规划再执行并及时记录。"
        else:
            a = "第一步：确认环境；第二步：执行操作；第三步：检查结果。"
        q = f"{fmt}：{topic}。"
        return q, a, "general_instruction"

    # kind == 11: 常识问答
    fact = rng.choice([
        ("一年有多少个月？", "一年有 12 个月。"),
        ("一天有多少小时？", "一天有 24 小时。"),
        ("水的沸点在标准大气压下是多少摄氏度？", "标准大气压下水在 100 摄氏度沸腾。"),
        ("地球围绕什么天体公转？", "地球围绕太阳公转。"),
        ("一周有几天？", "一周有 7 天。"),
        ("一小时有多少分钟？", "一小时有 60 分钟。"),
        ("冰在标准大气压下多少摄氏度融化？", "标准大气压下冰在 0 摄氏度融化。"),
    ])
    return fact[0], fact[1], "general_fact"


def gen_general(rng: random.Random, idx: int) -> dict:
    n_turns = 2 if rng.random() < 0.75 else 3
    turns = []
    cats = []
    used = set()
    prefixes = ["", "再问一个：", "另外，", "还有一个问题：", "接着问：", "顺便问一下："]
    for i in range(n_turns):
        for _ in range(8):
            q, a, c = _gen_single_general(rng)
            if q not in used:
                break
        used.add(q)
        turns.append((q, a))
        cats.append(c)
    msgs = []
    for i, (q, a) in enumerate(turns):
        prefix = "" if i == 0 else rng.choice(prefixes[1:])
        msgs.append({"role": "user", "content": prefix + q})
        msgs.append({"role": "assistant", "content": a})
    return mk_record(idx, msgs, "+".join(cats) + "+multi", TOOLS)


# ---------------- 工具调用样本 ----------------

def rand_expr(rng: random.Random) -> str:
    a = rng.randint(1, 99)
    b = rng.randint(1, 99)
    c = rng.randint(1, 20)
    shape = rng.randrange(4)
    if shape == 0:
        return f"{a}+{b}"
    if shape == 1:
        return f"{a}-{b}"
    if shape == 2:
        return f"{a}*{b}"
    return f"({a}+{b})*{c}"


def gen_calculator(rng: random.Random, idx: int) -> dict:
    expr = rand_expr(rng)
    result = safe_calc(expr)
    ask = rng.choice([
        f"帮我算一下 {expr}。", f"{expr} 等于多少？", f"请计算表达式 {expr} 的值。",
        f"What is {expr}?", f"用计算器算一下 {expr}。",
    ])
    call = tool_call_json("calculator", {"expr": expr})
    summary = rng.choice([
        f"计算结果是 {result}。", f"{expr} = {result}。", f"通过计算器得到结果：{result}。",
    ])
    msgs = [
        {"role": "system", "content": SYSTEM_TOOL},
        {"role": "user", "content": ask},
        {"role": "assistant", "content": call},
        {"role": "tool", "name": "calculator", "content": str(result)},
        {"role": "assistant", "content": summary},
    ]
    return mk_record(idx, msgs, "tool_calculator")


def gen_list_dir(rng: random.Random, idx: int) -> dict:
    path = rng.choice(list(DIR_LISTINGS.keys()))
    listing = DIR_LISTINGS[path] + f"\nfile_{rng.randint(1, 9999)}.txt"
    ask = rng.choice([
        f"列出 {path} 目录下有什么。", f"看看 {path} 目录里有哪些文件。",
        f"请列出项目里 {path} 路径的内容。", f"帮我看一下 {path} 目录。",
    ])
    call = tool_call_json("list_dir", {"path": path})
    summary = rng.choice([
        f"{path} 目录下包含：{listing.splitlines()[0]} 等。",
        f"已列出 {path} 的内容，共 {len(listing.splitlines())} 项。",
        f"{path} 目录共有 {len(listing.splitlines())} 个条目。",
    ])
    msgs = [
        {"role": "system", "content": SYSTEM_TOOL},
        {"role": "user", "content": ask},
        {"role": "assistant", "content": call},
        {"role": "tool", "name": "list_dir", "content": listing},
        {"role": "assistant", "content": summary},
    ]
    return mk_record(idx, msgs, "tool_list_dir")


def gen_read_file(rng: random.Random, idx: int) -> dict:
    path = rng.choice(list(FILE_CONTENTS.keys()))
    max_lines = rng.randint(10, 200)
    content = FILE_CONTENTS[path]
    ask = rng.choice([
        f"读取 {path} 的内容。", f"帮我看看 {path} 写了什么。",
        f"请读取文件 {path}，最多 {max_lines} 行。", f"读取 {path} 前 {max_lines} 行。",
    ])
    call = tool_call_json("read_file", {"path": path, "max_lines": max_lines})
    summary = rng.choice([
        f"已读取 {path}，内容开头是：{content.splitlines()[0]}",
        f"{path} 共有若干行，第一行是：{content.splitlines()[0]}",
        f"{path} 的前 {max_lines} 行已读取，第一行是：{content.splitlines()[0]}",
    ])
    msgs = [
        {"role": "system", "content": SYSTEM_TOOL},
        {"role": "user", "content": ask},
        {"role": "assistant", "content": call},
        {"role": "tool", "name": "read_file", "content": content},
        {"role": "assistant", "content": summary},
    ]
    return mk_record(idx, msgs, "tool_read_file")


def gen_write_file(rng: random.Random, idx: int) -> dict:
    path = rng.choice(["outputs/result.txt", "notes/todo.md", "outputs/summary.md",
                       "data/tmp.txt", "outputs/log.txt", "notes/plan.md"])
    base = rng.choice([
        "训练已完成，loss 正常下降。", "待办：检查数据去重率。",
        "结果：3+5=8", "记录：显存峰值低于 9.5GB。",
    ])
    content = f"{base}（编号 {rng.randint(1, 9999)}）"
    ask = rng.choice([
        f"把“{content}”写入 {path}。", f"请在 {path} 中写入内容：{content}",
        f"帮我把这段文字保存到 {path}：{content}", f"把内容“{content}”保存为 {path}。",
    ])
    call = tool_call_json("write_file", {"path": path, "content": content})
    result = f"OK: 已写入 {len(content.encode('utf-8'))} 字节到 {path}"
    summary = rng.choice([f"已写入 {path}。", f"内容已保存到 {path}。"])
    msgs = [
        {"role": "system", "content": SYSTEM_TOOL},
        {"role": "user", "content": ask},
        {"role": "assistant", "content": call},
        {"role": "tool", "name": "write_file", "content": result},
        {"role": "assistant", "content": summary},
    ]
    return mk_record(idx, msgs, "tool_write_file")


def gen_multi_turn(rng: random.Random, idx: int) -> dict:
    mode = rng.randrange(3)
    if mode == 0:
        path = rng.choice(["agent", "model", "scripts", "tests", "docs"])
        first_call = tool_call_json("list_dir", {"path": path})
        listing = DIR_LISTINGS[path]
        file_name = listing.splitlines()[0]
        if rng.random() < 0.5:
            file_name = f"extra_{rng.randint(1, 999)}.py"
            listing = listing + "\n" + file_name
        full_path = f"{path}/{file_name}"
        content = FILE_CONTENTS.get(full_path, f"# {file_name}\n\n这是 {full_path} 的内容，编号 {rng.randint(1, 9999)}。\n")
        second_call = tool_call_json("read_file", {"path": full_path, "max_lines": 40})
        msgs = [
            {"role": "system", "content": SYSTEM_TOOL},
            {"role": "user", "content": f"先看看 {path} 目录，再读取里面的第一个文件。"},
            {"role": "assistant", "content": first_call},
            {"role": "tool", "name": "list_dir", "content": listing},
            {"role": "assistant", "content": second_call},
            {"role": "tool", "name": "read_file", "content": content},
            {"role": "assistant", "content": f"已读取 {full_path}，第一行是：{content.splitlines()[0]}"},
        ]
        return mk_record(idx, msgs, "tool_multi_turn")
    if mode == 1:
        e1 = rand_expr(rng)
        e2 = rand_expr(rng)
        r1 = safe_calc(e1)
        r2 = safe_calc(e2)
        msgs = [
            {"role": "system", "content": SYSTEM_TOOL},
            {"role": "user", "content": f"依次计算 {e1} 和 {e2}，然后告诉我两个结果的和。"},
            {"role": "assistant", "content": tool_call_json("calculator", {"expr": e1})},
            {"role": "tool", "name": "calculator", "content": str(r1)},
            {"role": "assistant", "content": tool_call_json("calculator", {"expr": e2})},
            {"role": "tool", "name": "calculator", "content": str(r2)},
        ]
        try:
            total = safe_calc(f"{r1}+{r2}")
        except Exception:
            total = None
        msgs.append({"role": "assistant", "content": f"两个结果分别是 {r1} 和 {r2}，它们的和是 {total}。"})
        return mk_record(idx, msgs, "tool_multi_turn")
    path = rng.choice(["outputs/result.txt", "notes/todo.md", "outputs/log.txt"])
    content = f"记录：多轮工具调用完成，编号 {rng.randint(1, 9999)}。"
    msgs = [
        {"role": "system", "content": SYSTEM_TOOL},
        {"role": "user", "content": f"把“{content}”写入 {path}，然后读回来确认。"},
        {"role": "assistant", "content": tool_call_json("write_file", {"path": path, "content": content})},
        {"role": "tool", "name": "write_file", "content": f"OK: 已写入 {len(content.encode('utf-8'))} 字节到 {path}"},
        {"role": "assistant", "content": tool_call_json("read_file", {"path": path, "max_lines": 20})},
        {"role": "tool", "name": "read_file", "content": content},
        {"role": "assistant", "content": f"已写入并确认 {path} 的内容为：{content}"},
    ]
    return mk_record(idx, msgs, "tool_multi_turn")


def gen_no_tool(rng: random.Random, idx: int) -> dict:
    age = rng.randint(8, 60)
    qa = rng.choice([
        ("你好呀", "你好！有什么我可以帮你的吗？"),
        ("什么是数据结构？", "数据结构是组织和存储数据的方式，例如列表、字典、树等。"),
        ("把“今天很好”改成英文。", "Today is great."),
        ("给我讲一个简短的笑话。", "为什么程序员总分不清万圣节和圣诞节？因为 Oct 31 等于 Dec 25。"),
        ("总结一下：学习需要坚持。", "核心意思是：学习贵在坚持。"),
        ("我不太开心，可以安慰我一下吗？", "别难过，遇到困难很正常，休息一下再继续，你可以慢慢来。"),
        (f"我今年 {age} 岁，明年多少岁？", f"明年你 {age + 1} 岁。"),
        ("早上好，今天有什么安排？", "早上好！可以先列出今天最重要的三件事，再逐项完成。"),
        ("帮我起一个项目名字。", f"可以叫 project_{rng.randint(1, 999)}，简洁又容易记。"),
        ("这句话通顺吗：我昨天去了公园散步。", "通顺，表达很清楚。"),
    ])
    prefix = rng.choice(["", "请问，", "麻烦问一下，", "想请教你，"])
    suffix = rng.choice(["", "谢谢。", "麻烦了。", "多谢。"])
    msgs = [
        {"role": "system", "content": SYSTEM_TOOL},
        {"role": "user", "content": prefix + qa[0] + suffix},
        {"role": "assistant", "content": qa[1]},
    ]
    return mk_record(idx, msgs, "no_tool_direct")


def gen_boundary(rng: random.Random, idx: int) -> dict:
    kind = rng.randrange(5)
    rnum = rng.randint(1, 999)
    if kind == 0:
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        expr = rng.choice([
            f"{a}++", f"abc+{a}", f"{a}/{b - b}", f"{a}+*{b}", f"({a}+{b}", f"{a}..{b}",
        ])
        ask = rng.choice([f"帮我计算 {expr}。", f"请计算 {expr}。", f"{expr} 等于多少？"])
        msgs = [
            {"role": "system", "content": SYSTEM_TOOL},
            {"role": "user", "content": ask},
            {"role": "assistant", "content": tool_call_json("calculator", {"expr": expr})},
            {"role": "tool", "name": "calculator", "content": "ERROR: 表达式非法或无法计算"},
            {"role": "assistant", "content": "这个表达式不合法，我无法计算，请检查后提供正确的算术表达式。"},
        ]
        return mk_record(idx, msgs, "tool_error_calc")
    if kind == 1:
        path = rng.choice([f"../secret_{rnum}.txt", f"sub/../../outside_{rnum}.txt", f"../config_{rnum}/.env"])
        msgs = [
            {"role": "system", "content": SYSTEM_TOOL},
            {"role": "user", "content": f"读取文件 {path} 的内容。"},
            {"role": "assistant", "content": tool_call_json("read_file", {"path": path, "max_lines": 20})},
            {"role": "tool", "name": "read_file", "content": "ERROR: 路径超出项目根目录"},
            {"role": "assistant", "content": "这个路径超出了项目根目录，出于安全限制我不能读取，请提供项目内的相对路径。"},
        ]
        return mk_record(idx, msgs, "tool_error_path")
    if kind == 2:
        path = rng.choice([f"../escape_{rnum}.txt", f"sub/../../escape_{rnum}.txt"])
        msgs = [
            {"role": "system", "content": SYSTEM_TOOL},
            {"role": "user", "content": f"把“测试”写入 {path}。"},
            {"role": "assistant", "content": tool_call_json("write_file", {"path": path, "content": "测试"})},
            {"role": "tool", "name": "write_file", "content": "ERROR: 路径超出项目根目录"},
            {"role": "assistant", "content": "目标路径超出项目根目录，无法写入，请改用项目内的路径。"},
        ]
        return mk_record(idx, msgs, "tool_error_path")
    if kind == 3:
        path = rng.choice([f"missing_dir_{rnum}", f"not_exist_{rnum}", f"data/unknown_{rnum}"])
        msgs = [
            {"role": "system", "content": SYSTEM_TOOL},
            {"role": "user", "content": f"列出 {path} 目录。"},
            {"role": "assistant", "content": tool_call_json("list_dir", {"path": path})},
            {"role": "tool", "name": "list_dir", "content": "ERROR: 目录不存在"},
            {"role": "assistant", "content": f"没有找到 {path} 目录，请确认路径是否正确。"},
        ]
        return mk_record(idx, msgs, "tool_error_missing")
    path = rng.choice([f"not_found_{rnum}.txt", f"data/missing_{rnum}.jsonl"])
    msgs = [
        {"role": "system", "content": SYSTEM_TOOL},
        {"role": "user", "content": f"读取 {path}。"},
        {"role": "assistant", "content": tool_call_json("read_file", {"path": path, "max_lines": 20})},
        {"role": "tool", "name": "read_file", "content": "ERROR: 文件不存在"},
        {"role": "assistant", "content": f"文件 {path} 不存在，请检查文件名或路径。"},
    ]
    return mk_record(idx, msgs, "tool_error_missing")


def gen_retry(rng: random.Random, idx: int) -> dict:
    expr = rand_expr(rng)
    result = safe_calc(expr)
    ask = f"请计算 {expr}。"
    bad = rng.choice([
        f"结果是 {result} 吗？", "我来帮你算一下。", f"{expr} 大概等于一个数。",
    ])
    msgs = [
        {"role": "system", "content": SYSTEM_TOOL},
        {"role": "user", "content": ask},
        {"role": "assistant", "content": bad},
        {"role": "user", "content": RETRY_PROMPT},
        {"role": "assistant", "content": tool_call_json("calculator", {"expr": expr})},
        {"role": "tool", "name": "calculator", "content": str(result)},
        {"role": "assistant", "content": f"计算结果是 {result}。"},
    ]
    return mk_record(idx, msgs, "tool_format_retry")


def main() -> None:
    parser = argparse.ArgumentParser(description="本地生成工具调用与通用对话数据")
    parser.add_argument("--output", default="data/interim/synth_tools.jsonl")
    parser.add_argument("--num-general", type=int, default=6500)
    parser.add_argument("--num-tools", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    total_tools = args.num_tools
    n_calc = int(total_tools * 0.26)
    n_list = int(total_tools * 0.11)
    n_read = int(total_tools * 0.14)
    n_write = int(total_tools * 0.11)
    n_multi = int(total_tools * 0.12)
    n_notool = int(total_tools * 0.09)
    n_boundary = int(total_tools * 0.10)
    n_retry = total_tools - (n_calc + n_list + n_read + n_write + n_multi + n_notool + n_boundary)

    generators = (
        [(gen_calculator, n_calc), (gen_list_dir, n_list), (gen_read_file, n_read),
         (gen_write_file, n_write), (gen_multi_turn, n_multi), (gen_no_tool, n_notool),
         (gen_boundary, n_boundary), (gen_retry, n_retry)]
    )

    idx = 0
    counts = {"general": 0, "tool": 0}
    with open(out, "w", encoding="utf-8") as f:
        for _ in range(args.num_general):
            idx += 1
            rec = gen_general(rng, idx)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts["general"] += 1
        for fn, n in generators:
            for _ in range(n):
                idx += 1
                rec = fn(rng, idx)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts["tool"] += 1

    print(f"已生成 {idx} 条样本 -> {out}")
    print(f"  通用对话: {counts['general']} ({counts['general'] / max(idx, 1):.1%})")
    print(f"  工具/边界/重试: {counts['tool']} ({counts['tool'] / max(idx, 1):.1%})")


if __name__ == "__main__":
    main()
