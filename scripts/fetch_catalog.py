"""维护数据源登记表 data/meta/catalog.json。

只负责登记数据源元信息（名称、平台、许可、字段、配额、优先级、是否启用），
不执行任何下载。

配额策略（2026-12-29 3 小时预训练预算版）：
- 预训练语料总配额约 600M token（约 18000 步 @ 8x8x512），按 12000 步约 1 epoch
  的历史速度估算，对应约 3 小时；避免预训练配额膨胀到 10B 导致训练时间失控。
- SFT 数据池控制在约 1.4B token（general 约 885M + tools 约 522M），
  避免磁盘膨胀到几十 GB；SFT 时长由 --steps 控制，与数据池大小解耦。
- 清洗完成后 data/raw 与 data/interim 可删除，只保留 processed 与 packed，
  可释放大量重复数据占用的磁盘空间。
- est_tokens 与 quota_tokens 基本对齐；命中配额即停，数据源不足则提前结束。
- 多分片数据源（SkyPile / AgentTrove / fineweb-edu / cosmopedia / UltraData）
  通过分片生成函数登记多个文件，fetch_stream.py 会依次流式读取并在达到配额时停止。

真实生活数据（2026-12-28 新增）：
- 从公开数据集调研中挑选真实、多场景、贴近生活的数据：COIG-CQIA、ShareGPT 中文、
  LCCC、Zhihu-KOL、MOSS-003、TigerBot 真实子集、OL-CC、OASST1 中文、Dolly、
  Alpaca-zh、COIG LeetCode。
- 明确不选模板化/大规模合成数据（BELLE generated、Natural Instructions、P3/T0、
  Firefly 任务模板、TigerBot alpaca-zh 0.5M 等）。

用法：
    python scripts/fetch_catalog.py
    python scripts/fetch_catalog.py --output data/meta/catalog.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

HF = "https://hf-mirror.com/datasets/{repo}/resolve/main/{path}"
MS = "https://www.modelscope.cn/api/v1/datasets/{repo}/repo?Revision=master&FilePath={path}"


def hf_file(repo: str, path: str, cache: str | None = None) -> dict:
    item = {"path": path, "url": HF.format(repo=repo, path=path)}
    if cache:
        item["cache"] = cache
    return item


def ms_file(repo: str, path: str, cache: str | None = None) -> dict:
    item = {"path": path, "url": MS.format(repo=repo, path=path)}
    if cache:
        item["cache"] = cache
    return item


def hf_shards(repo: str, prefix: str, suffix: str, count: int,
              start: int = 1, width: int = 0, cache_dir: str | None = None) -> list[dict]:
    """生成分片文件列表。

    prefix 与 suffix 中都可以用 {i} 占位分片编号，例如
    hf_shards("open-thoughts/AgentTrove", "data/train-", "-of-00038.parquet", 38, width=5)
    会生成 data/train-00001-of-00038.parquet … data/train-00038-of-00038.parquet。
    """
    files = []
    for i in range(start, start + count):
        num = str(i).zfill(width) if width else str(i)
        path = (prefix + suffix).replace("{i}", num)
        cache = f"{cache_dir}/{Path(path).name}" if cache_dir else None
        files.append(hf_file(repo, path, cache))
    return files


def build_catalog() -> dict:
    sources = [
        # ---------------- 层 A：通用预训练语料 ----------------
        {
            "name": "tinybrain",
            "layer": "A",
            "kind": "pretrain_text",
            "platform": "modelscope",
            "repo": "caiwangzsnm/tinybrain-dataset",
            "license": "公开数据集，具体许可以仓库说明为准",
            "fields": ["text", "source", "category", "license", "quality", "est_tokens"],
            "format": "parquet",
            "adapter": "text_parquet",
            # 由 nano 档（2GB）切到 mini 档（10.3GB，约 5B token 级别），再叠加 base 档。
            "files": [
                ms_file("caiwangzsnm/tinybrain-dataset", "pretrain_mini.parquet",
                        "data/raw/files/tinybrain/pretrain_mini.parquet"),
                ms_file("caiwangzsnm/tinybrain-dataset", "pretrain_base.parquet",
                        "data/raw/files/tinybrain/pretrain_base.parquet"),
            ],
            "est_tokens": 100000000,
            "quota_tokens": 100000000,
            "quota_samples": None,
            "priority": 1,
            "enabled": True,
            "notes": "tinybrain 预训练语料 mini 档（pretrain_mini，约 5B token 级）+ base 档；"
                     "按配额流式抽样，命中配额即停。",
        },
        {
            "name": "minimind_pretrain",
            "layer": "A",
            "kind": "pretrain_text",
            "platform": "huggingface",
            "repo": "jingyaogong/minimind_dataset",
            "license": "公开数据集，具体许可以仓库说明为准",
            "fields": ["text"],
            "format": "jsonl",
            "adapter": "text_jsonl",
            # 追加全量 pretrain_t2t.jsonl（7.9GB），mini 档保留在前便于先出量。
            "files": [
                hf_file("jingyaogong/minimind_dataset", "pretrain_t2t_mini.jsonl"),
                hf_file("jingyaogong/minimind_dataset", "pretrain_t2t.jsonl"),
            ],
            "est_tokens": 100000000,
            "quota_tokens": 100000000,
            "quota_samples": None,
            "priority": 1,
            "enabled": True,
            "notes": "MiniMind 清洗后高质量预训练语料；mini 档先跑，随后流式读全量 pretrain_t2t。",
        },
        {
            "name": "tinystories_en",
            "layer": "A",
            "kind": "pretrain_text",
            "platform": "huggingface",
            "repo": "roneneldan/TinyStories",
            "license": "CDLA-Sharing-1.0（以仓库说明为准）",
            "fields": ["text"],
            "format": "txt",
            "adapter": "tinystories_txt",
            "files": [
                hf_file("roneneldan/TinyStories", "TinyStories-valid.txt"),
                hf_file("roneneldan/TinyStories", "TinyStories-train.txt"),
            ],
            "est_tokens": 20000000,
            "quota_tokens": 20000000,
            "quota_samples": None,
            "priority": 2,
            "enabled": True,
            "notes": "英文 TinyStories，文档以 <|endoftext|> 分隔；按配额抽样。",
        },
        {
            "name": "tinystories_zh",
            "layer": "A",
            "kind": "pretrain_text",
            "platform": "huggingface",
            "repo": "fzmnm/TinyStories-zh-3",
            "license": "公开数据集，具体许可以仓库说明为准",
            "fields": ["text", "id", "title"],
            "format": "parquet",
            "adapter": "text_parquet",
            "files": [
                hf_file("fzmnm/TinyStories-zh-3", "data/train.parquet",
                        "data/raw/files/tinystories_zh/train.parquet"),
                hf_file("fzmnm/TinyStories-zh-3", "data/validation.parquet",
                        "data/raw/files/tinystories_zh/validation.parquet"),
            ],
            "est_tokens": 15000000,
            "quota_tokens": 15000000,
            "quota_samples": None,
            "priority": 2,
            "enabled": True,
            "notes": "中文 TinyStories，用于小模型语言结构学习。",
        },
        {
            "name": "chinese_fineweb_edu",
            "layer": "A",
            "kind": "pretrain_text",
            "platform": "huggingface",
            "repo": "opencsg/chinese-fineweb-edu",
            "license": "公开数据集，具体许可以仓库说明为准",
            "fields": ["text"],
            "format": "parquet",
            "adapter": "text_parquet",
            "files": hf_shards(
                "opencsg/chinese-fineweb-edu", "tele/{i}", ".parquet", 20, start=1, width=5,
                cache_dir="data/raw/files/chinese_fineweb_edu/tele",
            ),
            "est_tokens": 100000000,
            "quota_tokens": 100000000,
            "quota_samples": None,
            "priority": 1,
            "enabled": True,
            "notes": "OpenCSG Chinese Fineweb-Eedu tele 分片（1-20）；按配额流式抽样，命中即停。",
        },
        {
            "name": "chinese_cosmopedia",
            "layer": "A",
            "kind": "pretrain_text",
            "platform": "huggingface",
            "repo": "opencsg/chinese-cosmopedia",
            "license": "公开数据集，具体许可以仓库说明为准",
            "fields": ["text", "score", "source", "data_format"],
            "format": "parquet",
            "adapter": "text_parquet",
            "files": hf_shards(
                "opencsg/chinese-cosmopedia", "data/{i}", ".parquet", 20, start=0, width=5,
                cache_dir="data/raw/files/chinese_cosmopedia",
            ),
            "est_tokens": 80000000,
            "quota_tokens": 80000000,
            "quota_samples": None,
            "priority": 2,
            "enabled": True,
            "notes": "OpenCSG Chinese Cosmopedia 分片（00000-00019）；按配额流式抽样。",
        },
        {
            "name": "smoltalk_chinese",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "opencsg/smoltalk-chinese",
            "license": "公开数据集，具体许可以仓库说明为准",
            "fields": ["conversations", "system_prompt_key", "classify", "difficulty"],
            "format": "parquet",
            "adapter": "conversations_parquet",
            # 补齐此前漏登记的 math / reasoning / translate / planning / editing 等子集。
            "files": [
                hf_file("opencsg/smoltalk-chinese", f"{name}.parquet",
                        f"data/raw/files/smoltalk_chinese/{name}.parquet")
                for name in [
                    "safe", "coding", "math23k_zh_fixed", "math", "summary", "advice-seeking",
                    "everyday", "creative-writing", "information-seeking", "rewrite",
                    "format-constrain", "reasoning", "translate", "planning", "editing",
                    "brainstorming", "data-analysis", "document-qa", "role-playing",
                ]
            ],
            "est_tokens": 120000000,
            "quota_tokens": 120000000,
            "quota_samples": None,
            "priority": 2,
            "enabled": True,
            "notes": "OpenCSG Smoltalk-Chinese 全子集，作为通用对话 SFT 数据；配额调高以保持通用对话占比 60%–70%。",
        },
        # ---------------- 层 A2：真实生活 / 社区 / 多轮对话（非模板） ----------------
        # 选源原则：优先人工撰写、真实用户提问、社区问答、多轮生活对话；
        # 明确排除 BELLE generated、Natural Instructions、P3/T0、Firefly 任务模板、
        # TigerBot alpaca-zh 0.5M 等模板化/大规模合成数据。
        {
            "name": "coig_cqia",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "m-A-P/COIG-CQIA",
            "license": "以仓库说明为准",
            "fields": ["instruction", "input", "output", "task_type", "domain", "answer_from", "human_verified"],
            "format": "jsonl",
            "adapter": "instruction_jsonl",
            "files": [hf_file("m-A-P/COIG-CQIA", "COIG-CQIA-full.jsonl")],
            "est_tokens": 100000000,
            "quota_tokens": 100000000,
            "quota_samples": None,
            "priority": 1,
            "enabled": True,
            "notes": "COIG-CQIA 全量：知乎/豆瓣/小红书/WikiHow/SegmentFault/考试/金融等真实社区与人工校验问答，"
                     "生活场景丰富，非模板数据。",
        },
        {
            "name": "sharegpt_zh",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "shareAI/ShareGPT-Chinese-English-90k",
            "license": "以仓库说明为准",
            "fields": ["conversation_id", "category", "conversation"],
            "format": "jsonl",
            "adapter": "sharegpt_jsonl",
            # 只取中文日常对话与中文编程对话，不取英文/翻译分片。
            "files": [
                hf_file("shareAI/ShareGPT-Chinese-English-90k", "sharegpt_jsonl/common_zh_70k.jsonl"),
                hf_file("shareAI/ShareGPT-Chinese-English-90k", "sharegpt_jsonl/computer_zh_26k.jsonl"),
            ],
            "est_tokens": 150000000,
            "quota_tokens": 150000000,
            "quota_samples": None,
            "priority": 1,
            "enabled": True,
            "notes": "ShareGPT 中文真实用户多轮对话（common_zh_70k + computer_zh_26k），覆盖生活闲聊、学习、"
                     "工作、编程等场景，非模板。",
        },
        {
            "name": "lccc",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "silver/lccc",
            "license": "MIT（原始仓库 thu-coai/lccc）",
            "fields": ["dialog"],
            "format": "jsonl.gz",
            "adapter": "lccc_gz",
            "files": [
                hf_file("silver/lccc", "lccc_base_train.jsonl.gz",
                        "data/raw/files/lccc/lccc_base_train.jsonl.gz"),
            ],
            "est_tokens": 100000000,
            "quota_tokens": 100000000,
            "quota_samples": None,
            "priority": 2,
            "enabled": True,
            "notes": "LCCC 真实微博多轮日常对话（base_train），清洗后贴近生活；自动去除中文词间空格。",
        },
        {
            "name": "zhihu_kol",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "wangrui6/Zhihu-KOL",
            "license": "以仓库说明为准",
            "fields": ["INSTRUCTION", "RESPONSE", "SOURCE", "METADATA"],
            "format": "parquet",
            "adapter": "zhihu_kol_parquet",
            "files": [
                hf_file("wangrui6/Zhihu-KOL",
                        "data/train-00000-of-00005-a1278ede4e8c5cdb.parquet",
                        "data/raw/files/zhihu_kol/train-00000.parquet"),
                hf_file("wangrui6/Zhihu-KOL",
                        "data/train-00001-of-00005-1fc2da944397e9c2.parquet",
                        "data/raw/files/zhihu_kol/train-00001.parquet"),
                hf_file("wangrui6/Zhihu-KOL",
                        "data/train-00002-of-00005-68ced004a1458143.parquet",
                        "data/raw/files/zhihu_kol/train-00002.parquet"),
                hf_file("wangrui6/Zhihu-KOL",
                        "data/train-00003-of-00005-1dae36b67c12169f.parquet",
                        "data/raw/files/zhihu_kol/train-00003.parquet"),
                hf_file("wangrui6/Zhihu-KOL",
                        "data/train-00004-of-00005-c374cc9fbda9fda7.parquet",
                        "data/raw/files/zhihu_kol/train-00004.parquet"),
            ],
            "est_tokens": 150000000,
            "quota_tokens": 150000000,
            "quota_samples": None,
            "priority": 2,
            "enabled": True,
            "notes": "Zhihu-KOL 真实知乎问答（约 100 万条），人工撰写，覆盖生活、职场、情感、学习等场景。",
        },
        {
            "name": "moss_003_general",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "fnlp/moss-003-sft-data",
            "license": "CC-BY-4.0",
            "fields": ["conversation_id", "meta_instruction", "num_turns", "chat"],
            "format": "zip_jsonl",
            "adapter": "moss_zip_jsonl",
            "files": [
                hf_file("fnlp/moss-003-sft-data", "moss-003-sft-no-tools.jsonl.zip",
                        "data/raw/files/moss_003/moss-003-sft-no-tools.jsonl.zip"),
            ],
            "est_tokens": 150000000,
            "quota_tokens": 150000000,
            "quota_samples": None,
            "priority": 1,
            "enabled": True,
            "notes": "MOSS-003 无插件真实用户对话（写作/角色扮演/代码/头脑风暴/复杂指令等），"
                     "只取纯对话部分，剔除 MOSS 内部 meta_instruction。",
        },
        {
            "name": "tiger_sft_zh",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "TigerResearch/sft_zh",
            "license": "以仓库说明为准",
            "fields": ["instruction", "input", "output"],
            "format": "jsonl",
            "adapter": "instruction_jsonl",
            # 只取知乎/社区/百科/书籍/谜语等真实子集，跳过 0.5M 模板化 alpaca 子集。
            "files": [
                hf_file("TigerResearch/sft_zh", "tigerbot-zhihu-zh-10k.json"),
                hf_file("TigerResearch/sft_zh", "tigerbot-hc3-zh-12k.json"),
                hf_file("TigerResearch/sft_zh", "tigerbot-wiki-qa-zh-1k.json"),
                hf_file("TigerResearch/sft_zh", "tigerbot-book-qa-1k.json"),
                hf_file("TigerResearch/sft_zh", "tigerbot-superclue-c3-zh-5k.json"),
                hf_file("TigerResearch/sft_zh", "tigerbot-riddle-qa-1k.json"),
            ],
            "est_tokens": 50000000,
            "quota_tokens": 50000000,
            "quota_samples": None,
            "priority": 2,
            "enabled": True,
            "notes": "TigerBot 中文真实子集（知乎问答、HC3 人机对话、百科/书籍问答、C3、谜语）；"
                     "明确跳过 tigerbot-alpaca-zh-0.5m 模板化合成数据。",
        },
        {
            "name": "olcc",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "lorinma/BAAI_OL-CC",
            "license": "以仓库说明为准",
            "fields": ["conversations"],
            "format": "jsonl",
            "adapter": "sharegpt_jsonl",
            "files": [
                hf_file("lorinma/BAAI_OL-CC", "BAAI_OL-CC_QA_sharegpt_10006.jsonl"),
                hf_file("lorinma/BAAI_OL-CC", "BAAI_OL-CC_Q_sharegpt_1649.jsonl"),
            ],
            "est_tokens": 15000000,
            "quota_tokens": 15000000,
            "quota_samples": None,
            "priority": 3,
            "enabled": True,
            "notes": "BAAI OL-CC 中文在线社区真实问答，覆盖生活与知识场景。",
        },
        {
            "name": "oasst1_zh",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "OpenAssistant/oasst1",
            "license": "Apache-2.0",
            "fields": ["message_id", "parent_id", "text", "role", "lang", "message_tree_id", "rank"],
            "format": "parquet",
            "adapter": "oasst_parquet",
            "files": [
                hf_file("OpenAssistant/oasst1",
                        "data/train-00000-of-00001-b42a775f407cee45.parquet",
                        "data/raw/files/oasst1/train.parquet"),
            ],
            "est_tokens": 20000000,
            "quota_tokens": 20000000,
            "quota_samples": None,
            "priority": 3,
            "enabled": True,
            "notes": "OpenAssistant OASST1 人工撰写对话，只保留 lang=zh 的中文树路径。",
        },
        {
            "name": "dolly_15k",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "databricks/databricks-dolly-15k",
            "license": "CC-BY-SA-3.0",
            "fields": ["instruction", "context", "response", "category"],
            "format": "jsonl",
            "adapter": "instruction_jsonl",
            "files": [hf_file("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl")],
            "est_tokens": 5000000,
            "quota_tokens": 5000000,
            "quota_samples": None,
            "priority": 3,
            "enabled": True,
            "notes": "Databricks Dolly-15k 人工撰写英文指令，覆盖 7 类任务，作为小比例人工数据补充。",
        },
        {
            "name": "alpaca_zh",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "shibing624/alpaca-zh",
            "license": "以仓库说明为准",
            "fields": ["instruction", "input", "output"],
            "format": "json_array",
            "adapter": "instruction_json_array",
            "files": [hf_file("shibing624/alpaca-zh", "alpaca_gpt4_data_zh.json")],
            "est_tokens": 10000000,
            "quota_tokens": 10000000,
            "quota_samples": None,
            "priority": 3,
            "enabled": True,
            "notes": "Alpaca-zh 小规模多任务指令数据，非模板，作为补充。",
        },
        {
            "name": "coig_leetcode",
            "layer": "A",
            "kind": "general_chat",
            "platform": "huggingface",
            "repo": "BAAI/COIG",
            "license": "以仓库说明为准",
            "fields": ["instruction", "input", "output"],
            "format": "jsonl",
            "adapter": "instruction_jsonl",
            "files": [hf_file("BAAI/COIG", "leetcode_instructions.jsonl")],
            "est_tokens": 15000000,
            "quota_tokens": 15000000,
            "quota_samples": None,
            "priority": 3,
            "enabled": True,
            "notes": "COIG LeetCode 编程题讲解，补充代码场景；非模板化。",
        },
        {
            "name": "skypile",
            "layer": "A",
            "kind": "pretrain_text",
            "platform": "huggingface",
            "repo": "Skywork/SkyPile-150B",
            "license": "Skywork Community License（以仓库许可协议为准）",
            "fields": ["text"],
            "format": "jsonl",
            "adapter": "text_jsonl",
            # 登记 2020-40_zh 全部 head+middle 分片（单片约 1.27GB）。
            "files": (
                [hf_file("Skywork/SkyPile-150B", f"data/2020-40_zh_head_{i:04d}.jsonl")
                 for i in range(18)]
                + [hf_file("Skywork/SkyPile-150B", f"data/2020-40_zh_middle_{i:04d}.jsonl")
                   for i in range(22)]
            ),
            "est_tokens": 150000000,
            "quota_tokens": 150000000,
            "quota_samples": None,
            "priority": 3,
            "enabled": True,
            "notes": "SkyPile 中文预训练集，登记 2020-40_zh 的 head+middle 共 40 个分片；"
                     "每个分片约 1.27GB，按配额流式读取，命中即停。",
        },
        {
            "name": "miniyuanyuan",
            "layer": "A",
            "kind": "pretrain_text",
            "platform": "huggingface",
            "repo": "ChuckleNT/MiniYuanYuan-MiniMind-Pretrain",
            "license": "公开数据集，具体许可以仓库说明为准",
            "fields": ["text"],
            "format": "jsonl",
            "adapter": "text_jsonl",
            "files": [hf_file("ChuckleNT/MiniYuanYuan-MiniMind-Pretrain",
                             "pretrain_miniyuanyuan_raw.jsonl")],
            "est_tokens": 35000000,
            "quota_tokens": 35000000,
            "quota_samples": None,
            "priority": 3,
            "enabled": True,
            "notes": "MiniYuanYuan 中文预训练语料（约 2.96 亿字），全量流式抓取。",
        },
        {
            "name": "cci3_hq",
            "layer": "A",
            "kind": "pretrain_text",
            "platform": "huggingface",
            "repo": "BAAI/CCI3-HQ",
            "license": "受限访问（需申请授权）",
            "fields": ["text"],
            "format": "jsonl",
            "adapter": "text_jsonl",
            "files": [],
            "est_tokens": 500000000,
            "quota_tokens": 500000000,
            "quota_samples": None,
            "priority": 4,
            "enabled": False,
            "notes": "仓库为受限访问，未授权无法下载，默认跳过；获得授权后可启用并补充文件地址。",
        },
        # ---------------- 层 B：Agent / 工具轨迹 ----------------
        {
            "name": "agenttrove",
            "layer": "B",
            "kind": "tool_chat",
            "platform": "huggingface",
            "repo": "open-thoughts/AgentTrove",
            "license": "Apache-2.0",
            "fields": ["conversations", "original_source", "original_teacher", "trial_name"],
            "format": "parquet",
            "adapter": "agenttrove_parquet",
            # 登记全部 38 个分片（每片约 350-400MB）。
            "files": hf_shards(
                "open-thoughts/AgentTrove", "data/train-{i}", "-of-00038.parquet", 38, start=1, width=5,
                cache_dir="data/raw/files/agenttrove",
            ),
            "est_tokens": 300000000,
            "quota_tokens": 300000000,
            "quota_samples": None,
            "priority": 1,
            "enabled": True,
            "notes": "AgentTrove 全部 38 个分片，按配额顺序流式抽样；不再限制 5000 条样本。",
        },
        {
            "name": "ultradata_sft_agent",
            "layer": "B",
            "kind": "tool_chat",
            "platform": "huggingface",
            "repo": "openbmb/UltraData-SFT-Agent-2609",
            "license": "Apache-2.0（以仓库 LICENSE 为准）",
            "fields": ["uuid", "messages", "tools", "source", "domain"],
            "format": "jsonl",
            "adapter": "ultradata_jsonl",
            # Tool_Use 全部 9 个分片 + Code_Agent 全部 7 个分片。
            "files": (
                [hf_file("openbmb/UltraData-SFT-Agent-2609",
                         f"data/Tool_Use/Tool_Use_part-{i}-of-9.jsonl") for i in range(1, 10)]
                + [hf_file("openbmb/UltraData-SFT-Agent-2609",
                           f"data/Code_Agent/Code_Agent_part-{i}-of-7.jsonl") for i in range(1, 8)]
            ),
            "est_tokens": 200000000,
            "quota_tokens": 200000000,
            "quota_samples": None,
            "priority": 1,
            "enabled": True,
            "notes": "UltraData-SFT-Agent 的 Tool_Use（9 片）与 Code_Agent（7 片）子集，按配额流式抽样。",
        },
        {
            "name": "apigen_mt_5k",
            "layer": "B",
            "kind": "tool_chat",
            "platform": "huggingface",
            "repo": "Salesforce/APIGen-MT-5k",
            "license": "CC-BY-4.0（以仓库说明为准）",
            "fields": ["conversations", "tools", "system"],
            "format": "json_array",
            "adapter": "apigen_json",
            "files": [hf_file("Salesforce/APIGen-MT-5k", "apigen-mt_5k.json")],
            "est_tokens": 15000000,
            "quota_tokens": 15000000,
            "quota_samples": None,
            "priority": 2,
            "enabled": True,
            "notes": "APIGen 经过验证的函数调用数据，流式解析 JSON 数组，全量抓取。",
        },
        {
            "name": "tool_use_dpo_100k",
            "layer": "B",
            "kind": "tool_chat",
            "platform": "huggingface",
            "repo": "stindardlogic/tool-use-dpo-100k",
            "license": "公开数据集，具体许可以仓库说明为准",
            "fields": ["prompt", "chosen", "rejected", "metadata", "id"],
            "format": "jsonl",
            "adapter": "tool_dpo_jsonl",
            "files": [hf_file("stindardlogic/tool-use-dpo-100k", "tool-use-dpo-100k.jsonl")],
            "est_tokens": 5000000,
            "quota_tokens": 5000000,
            "quota_samples": None,
            "priority": 3,
            "enabled": False,
            "notes": "该数据集存在大量完全重复行（上次清洗 10000 条仅剩 23 条），"
                     "扩量无收益，默认禁用；如需偏好数据请换源。",
        },
        {
            "name": "whiteswan_agentic_a1",
            "layer": "B",
            "kind": "tool_chat",
            "platform": "huggingface",
            "repo": "ankushthakurr09/whiteswan_agentic_A1",
            "license": "公开数据集，具体许可以仓库说明为准",
            "fields": ["messages", "source", "category"],
            "format": "jsonl",
            "adapter": "whiteswan_jsonl",
            "files": [hf_file("ankushthakurr09/whiteswan_agentic_A1",
                             "raw_data/preprocessed/whiteswan_xlam_25k_clean.jsonl")],
            "est_tokens": 5000000,
            "quota_tokens": 5000000,
            "quota_samples": None,
            "priority": 3,
            "enabled": True,
            "notes": "whiteswan agentic 工具调用数据，全量抓取。",
        },
        # ---------------- 层 C：自合成与离线蒸馏 ----------------
        {
            "name": "synth_tools",
            "layer": "C",
            "kind": "tool_chat",
            "platform": "local",
            "repo": "scripts/gen_synth_tools.py",
            "license": "本地生成，无第三方版权",
            "fields": ["messages", "tools", "meta"],
            "format": "jsonl",
            "adapter": "local_generated",
            "files": [],
            "est_tokens": 2400000,
            "quota_tokens": 2400000,
            "quota_samples": 3000,
            "priority": 3,
            "enabled": True,
            "notes": "本地合成的工具调用格式锚点；配额已从 10000 降到 3000，避免模板化数据占比过高。",
        },
        {
            "name": "distill_offline",
            "layer": "C",
            "kind": "tool_chat",
            "platform": "local",
            "repo": "scripts/distill_offline.py",
            "license": "本地生成，无第三方版权",
            "fields": ["messages", "tools", "meta"],
            "format": "jsonl",
            "adapter": "local_generated",
            "files": [],
            "est_tokens": 3000000,
            "quota_tokens": 3000000,
            "quota_samples": 3000,
            "priority": 2,
            "enabled": False,
            "notes": "可选离线蒸馏；需本机教师模型或 OpenAI 兼容接口，未配置时跳过。",
        },
        {
            "name": "legacy_logs",
            "layer": "C",
            "kind": "tool_chat",
            "platform": "local",
            "repo": "无",
            "license": "需脱敏确认",
            "fields": ["messages"],
            "format": "jsonl",
            "adapter": "local_generated",
            "files": [],
            "est_tokens": 0,
            "quota_tokens": 0,
            "quota_samples": 0,
            "priority": 4,
            "enabled": False,
            "notes": "旧项目脱敏日志；来源不干净或不可用时直接放弃，默认跳过。",
        },
    ]
    return {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "project": "agent-lab",
        "description": "全源数据登记表：记录名称、平台、许可、字段、预计 token、配额、优先级与启用状态。",
        "sources": sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成数据源登记表 catalog.json")
    parser.add_argument("--output", default="data/meta/catalog.json", help="输出路径（相对路径）")
    args = parser.parse_args()

    catalog = build_catalog()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    enabled = [s for s in catalog["sources"] if s["enabled"]]
    total_quota = sum(int(s.get("quota_tokens") or 0) for s in enabled)
    total_est = sum(int(s.get("est_tokens") or 0) for s in enabled)
    total_files = sum(len(s.get("files") or []) for s in enabled)
    print(f"已写入 {out}")
    print(f"数据源总数: {len(catalog['sources'])}，启用: {len(enabled)}，"
          f"启用源登记文件数: {total_files}")
    print(f"启用源预计 token 合计约 {total_est:,}（配额合计 {total_quota:,}）")
    for s in catalog["sources"]:
        flag = "启用" if s["enabled"] else "跳过"
        print(f"  [{flag}] {s['name']} ({s['layer']}/{s['kind']}) "
              f"quota={s.get('quota_tokens')} files={len(s.get('files') or [])}")


if __name__ == "__main__":
    main()
