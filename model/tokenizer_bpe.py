"""纯 Python byte-level BPE tokenizer。

只依赖 Python 标准库。词表结构：
- 0..255   : 原始字节
- 256..259 : 特殊 token（<pad> <unk> <bos> <eos>）
- 260..    : BPE 合并产生的 token

预分词规则把文本切成“小片段”：
- 英文连续字母、连续数字各成片段
- 连续空白成片段
- 其余字符（中文、标点、emoji 等）逐字符成片段

这样中文在 BPE 学习时以单个汉字（3 个 UTF-8 字节）为单位合并，
编码时片段很短，缓存命中率高，纯 Python 也能跑得动。
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from heapq import heappop, heappush
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

PAD_ID = 256
UNK_ID = 257
BOS_ID = 258
EOS_ID = 259
BASE_VOCAB = 260

SPECIAL_TOKENS = {
    "<pad>": PAD_ID,
    "<unk>": UNK_ID,
    "<bos>": BOS_ID,
    "<eos>": EOS_ID,
}

# 预分词：先匹配带前导空格的英文/数字，再匹配连续空白，最后逐字符兜底
_PRETOKEN_RE = re.compile(r" ?[A-Za-z]+| ?[0-9]+|\s+|.", re.DOTALL)


def pretokenize(text: str) -> List[str]:
    return _PRETOKEN_RE.findall(text)


class ByteBPETokenizer:
    def __init__(self, merges: Sequence[Sequence[int]] | None = None):
        self.merges: List[Tuple[int, int]] = [tuple(int(x) for x in m) for m in (merges or [])]
        self.merge_rank = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab_size = BASE_VOCAB + len(self.merges)
        self._encode_cache: dict[bytes, Tuple[int, ...]] = {}
        self._id_to_bytes: List[bytes] | None = None

    # ---------- 编码 ----------
    def _encode_piece(self, piece: Tuple[int, ...]) -> Tuple[int, ...]:
        tokens = list(piece)
        if len(tokens) <= 1:
            return tuple(tokens)
        rank = self.merge_rank
        while len(tokens) >= 2:
            best_rank = None
            best_i = -1
            for i in range(len(tokens) - 1):
                r = rank.get((tokens[i], tokens[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_i < 0:
                break
            new_id = BASE_VOCAB + best_rank
            tokens[best_i:best_i + 2] = [new_id]
        return tuple(tokens)

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        cache = self._encode_cache
        for piece in pretokenize(text):
            b = piece.encode("utf-8")
            if not b:
                continue
            cached = cache.get(b)
            if cached is None:
                cached = self._encode_piece(tuple(b))
                if len(cache) < 300000:
                    cache[b] = cached
            ids.extend(cached)
        return ids

    # ---------- 解码 ----------
    def _build_id_table(self) -> List[bytes]:
        if self._id_to_bytes is not None:
            return self._id_to_bytes
        table: List[bytes] = [bytes([i]) for i in range(256)]
        table.extend([b"", b"", b"", b""])
        for a, b in self.merges:
            table.append(table[a] + table[b])
        self._id_to_bytes = table
        return table

    def decode(self, ids: Iterable[int]) -> str:
        table = self._build_id_table()
        buf = bytearray()
        for i in ids:
            if 0 <= i < len(table):
                buf.extend(table[i])
        return buf.decode("utf-8", errors="replace")

    # ---------- 保存与加载 ----------
    def to_dict(self) -> dict:
        return {
            "type": "byte_bpe",
            "base_vocab": BASE_VOCAB,
            "special_tokens": SPECIAL_TOKENS,
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict) -> "ByteBPETokenizer":
        return cls(data.get("merges", []))

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "byte_bpe":
            raise ValueError("tokenizer.json 不是 byte_bpe 格式")
        return cls.from_dict(data)


def train_bpe(
    texts: Iterable[str],
    vocab_size: int = 4096,
    max_chars: int = 5_000_000,
    verbose: bool = True,
) -> ByteBPETokenizer:
    """在文本迭代器上训练 byte-level BPE。"""
    if vocab_size <= BASE_VOCAB:
        raise ValueError(f"vocab_size 必须大于 {BASE_VOCAB}")

    word_counts: Counter[str] = Counter()
    seen_chars = 0
    for text in texts:
        if not text:
            continue
        seen_chars += len(text)
        for piece in pretokenize(text):
            word_counts[piece] += 1
        if seen_chars >= max_chars:
            break

    # 每个唯一片段 -> [token id 元组, 频次]
    words: List[list] = []
    for piece, cnt in word_counts.items():
        b = tuple(piece.encode("utf-8"))
        if not b:
            continue
        words.append([b, cnt])
    word_counts.clear()

    pair_counts: Counter[Tuple[int, int]] = Counter()
    pair_words: dict[Tuple[int, int], set] = defaultdict(set)
    for wi, (toks, cnt) in enumerate(words):
        for i in range(len(toks) - 1):
            p = (toks[i], toks[i + 1])
            pair_counts[p] += cnt
            pair_words[p].add(wi)

    # 大根堆（用负频次），惰性校验
    heap: List[Tuple[int, int, int]] = [(-c, p[0], p[1]) for p, c in pair_counts.items()]
    from heapq import heapify
    heapify(heap)

    merges: List[Tuple[int, int]] = []
    target_merges = vocab_size - BASE_VOCAB

    for step in range(target_merges):
        best_pair = None
        best_cnt = 0
        while heap:
            neg_c, a, b = heappop(heap)
            p = (a, b)
            cur = pair_counts.get(p, 0)
            if cur == -neg_c and cur >= 2:
                best_pair = p
                best_cnt = cur
                break
        if best_pair is None:
            break

        new_id = BASE_VOCAB + len(merges)
        merges.append(best_pair)
        pair_counts.pop(best_pair, None)
        affected = list(pair_words.pop(best_pair, ()))

        for wi in affected:
            toks, wc = words[wi]
            # 旧片段里的 pair 贡献全部撤回（best_pair 已整体移除）
            for i in range(len(toks) - 1):
                p = (toks[i], toks[i + 1])
                if p == best_pair:
                    continue
                c = pair_counts.get(p, 0) - wc
                if c > 0:
                    pair_counts[p] = c
                    heappush(heap, (-c, p[0], p[1]))
                    s = pair_words.get(p)
                    if s is not None:
                        s.discard(wi)
                        if not s:
                            pair_words.pop(p, None)
                else:
                    pair_counts.pop(p, None)
                    pair_words.pop(p, None)

            # 合并
            new_toks: List[int] = []
            i = 0
            n = len(toks)
            changed = False
            while i < n:
                if i + 1 < n and toks[i] == best_pair[0] and toks[i + 1] == best_pair[1]:
                    new_toks.append(new_id)
                    i += 2
                    changed = True
                else:
                    new_toks.append(toks[i])
                    i += 1
            if not changed:
                continue
            new_tuple = tuple(new_toks)
            words[wi][0] = new_tuple

            # 新片段里的 pair 贡献加上
            for i in range(len(new_tuple) - 1):
                p = (new_tuple[i], new_tuple[i + 1])
                c = pair_counts.get(p, 0) + wc
                pair_counts[p] = c
                pair_words[p].add(wi)
                heappush(heap, (-c, p[0], p[1]))

        if verbose and (step + 1) % 500 == 0:
            print(f"[bpe] merge {step + 1}/{target_merges} pair={best_pair} count={best_cnt}")

    if verbose:
        print(f"[bpe] 训练完成: vocab_size={BASE_VOCAB + len(merges)} merges={len(merges)}")
    return ByteBPETokenizer(merges)
