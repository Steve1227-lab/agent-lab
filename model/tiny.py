"""从零实现的极小 Decoder-only Transformer（Dense / MoE 开关）。

只依赖 Python 标准库与 PyTorch：
- ByteTokenizer：字节级 UTF-8，vocab 260（256 字节 + pad/unk/bos/eos）
- TinyConfig：模型配置
- RMSNorm / SwiGLU / MultiHeadSelfAttention（SDPA + causal）
- MoEFFN：n_experts 个路由专家 + n_shared_experts 个共享专家，top-1/top-k，带 aux 负载均衡 loss
- TinyLM：forward 返回 (logits, loss, aux_loss)，generate 贪婪生成
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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


class ByteTokenizer:
    """字节级 UTF-8 tokenizer，vocab 260。零依赖，中文/JSON 都能编码。"""

    vocab_size = BASE_VOCAB
    pad_id = PAD_ID
    unk_id = UNK_ID
    bos_id = BOS_ID
    eos_id = EOS_ID

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = list(text.encode("utf-8", errors="ignore"))
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {
            "type": "byte",
            "base_vocab": BASE_VOCAB,
            "vocab_size": self.vocab_size,
            "special_tokens": SPECIAL_TOKENS,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "byte":
            raise ValueError("tokenizer.json 不是 byte 格式")
        return cls()


@dataclass
class TinyConfig:
    vocab_size: int = BASE_VOCAB
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    seq_len: int = 256
    ffn_hidden: int = 768
    dropout: float = 0.0
    tie_weights: bool = True
    use_moe: bool = False
    n_experts: int = 4
    n_shared_experts: int = 1
    top_k: int = 1
    aux_loss_coef: float = 0.01
    use_rope: bool = False
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} 必须能被 n_heads={self.n_heads} 整除")
        if self.use_rope and (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("use_rope=True 时 head_dim 必须为偶数")
        if self.use_moe:
            if self.n_experts < 1:
                raise ValueError("n_experts 必须 >= 1")
            if not (1 <= self.top_k <= self.n_experts):
                raise ValueError(f"top_k={self.top_k} 必须在 1..n_experts={self.n_experts} 之间")
            if self.n_shared_experts < 0:
                raise ValueError("n_shared_experts 必须 >= 0")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TinyConfig":
        fields = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**fields)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (x * self.weight.float()).to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, ffn_hidden, bias=False)
        self.w2 = nn.Linear(ffn_hidden, d_model, bias=False)
        self.w3 = nn.Linear(d_model, ffn_hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.use_rope = bool(getattr(config, "use_rope", False))
        self.rope_theta = float(getattr(config, "rope_theta", 10000.0))
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        """对 (B, H, T, D) 应用旋转位置编码。"""
        seqlen = x.size(2)
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / self.head_dim)
        )
        positions = torch.arange(seqlen, device=x.device, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)  # (T, half)
        cos = angles.cos().to(x.dtype).unsqueeze(0).unsqueeze(0)
        sin = angles.sin().to(x.dtype).unsqueeze(0).unsqueeze(0)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seqlen, d_model = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_rope:
            q = self._apply_rope(q)
            k = self._apply_rope(k)

        dropout_p = self.dropout if self.training else 0.0
        if attention_mask is None:
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=True
            )
        else:
            # attention_mask: (B, T) 或 (B, 1, 1, T)，1 表示有效 token
            mask = attention_mask.to(dtype=torch.bool)
            if mask.dim() == 2:
                key_valid = mask.unsqueeze(1).unsqueeze(2)  # (B,1,1,T)
            else:
                key_valid = mask
            causal = torch.ones(seqlen, seqlen, dtype=torch.bool, device=x.device).tril()
            allowed = causal.unsqueeze(0).unsqueeze(0) & key_valid  # (B,1,T,T)
            attn_mask = torch.zeros(
                (bsz, 1, seqlen, seqlen), dtype=q.dtype, device=x.device
            )
            attn_mask = attn_mask.masked_fill(~allowed, float("-inf"))
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=False
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, d_model)
        return self.o_proj(out)


class MoEFFN(nn.Module):
    """稀疏 MoE FFN：路由专家 + 共享专家，top-k 路由，Switch 风格 aux loss。"""

    def __init__(self, config: TinyConfig):
        super().__init__()
        self.n_experts = config.n_experts
        self.top_k = min(config.top_k, config.n_experts)
        self.aux_loss_coef = config.aux_loss_coef
        self.router = nn.Linear(config.d_model, config.n_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(config.d_model, config.ffn_hidden) for _ in range(config.n_experts)]
        )
        self.shared_experts = nn.ModuleList(
            [SwiGLU(config.d_model, config.ffn_hidden) for _ in range(config.n_shared_experts)]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])  # (N, D)
        n_tokens = flat.shape[0]

        router_logits = self.router(flat)  # (N, E)
        probs = F.softmax(router_logits, dim=-1)

        topk_probs, topk_idx = torch.topk(probs, self.top_k, dim=-1)  # (N, k)
        if self.top_k > 1:
            gate = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        else:
            gate = topk_probs

        out = torch.zeros_like(flat)
        for expert_idx in range(self.n_experts):
            token_idx, slot_idx = torch.where(topk_idx == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_out = self.experts[expert_idx](flat[token_idx])
            expert_out = expert_out * gate[token_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, expert_out)

        for shared in self.shared_experts:
            out = out + shared(flat)

        # aux 负载均衡 loss：E * sum_i (f_i * P_i)
        # f_i 用"被分配到专家 i 的 token 比例"（top-k 下按分配次数统计，
        # 而不是只看 top-1），避免 top-k>1 时负载统计偏小、压不住塌缩。
        # 完美均衡时该值为 1.0；数值越大表示专家越集中。
        if self.top_k > 1:
            flat_idx = topk_idx.reshape(-1)
            tokens_per_expert = torch.bincount(
                flat_idx, minlength=self.n_experts
            ).to(flat.dtype)
            denom = max(n_tokens * self.top_k, 1)
        else:
            top1_idx = topk_idx[:, 0]
            tokens_per_expert = torch.bincount(
                top1_idx, minlength=self.n_experts
            ).to(flat.dtype)
            denom = max(n_tokens, 1)
        f = tokens_per_expert / denom
        p = probs.mean(dim=0)
        aux_loss = (f.detach() * p).sum() * self.n_experts

        return out.view(shape), aux_loss


class TinyBlock(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = MultiHeadSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        if config.use_moe:
            self.ffn = MoEFFN(config)
        else:
            self.ffn = SwiGLU(config.d_model, config.ffn_hidden)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = x + self.dropout(self.attn(self.norm1(x), attention_mask))
        if isinstance(self.ffn, MoEFFN):
            ffn_out, aux_loss = self.ffn(self.norm2(h))
        else:
            ffn_out, aux_loss = self.ffn(self.norm2(h)), x.new_zeros(())
        h = h + self.dropout(ffn_out)
        return h, aux_loss


class TinyLM(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.use_rope = bool(getattr(config, "use_rope", False))
        if not self.use_rope:
            self.pos_emb = nn.Embedding(config.seq_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TinyBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        use_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        bsz, seqlen = input_ids.shape
        if seqlen > self.config.seq_len:
            input_ids = input_ids[:, -self.config.seq_len:]
            targets = targets[:, -self.config.seq_len:] if targets is not None else None
            if attention_mask is not None:
                attention_mask = attention_mask[:, -self.config.seq_len:]
            seqlen = self.config.seq_len

        x = self.tok_emb(input_ids)
        if not self.use_rope:
            positions = torch.arange(seqlen, device=input_ids.device).unsqueeze(0)
            x = x + self.pos_emb(positions)
        x = self.dropout(x)

        aux_loss = input_ids.new_zeros((), dtype=torch.float32)
        for block in self.blocks:
            if use_checkpoint and self.training:
                x, block_aux = torch.utils.checkpoint.checkpoint(
                    block, x, attention_mask, use_reentrant=False
                )
            else:
                x, block_aux = block(x, attention_mask)
            aux_loss = aux_loss + block_aux

        logits = self.lm_head(self.norm(x))

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )

        return logits, loss, aux_loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        """贪婪解码。input_ids: (B, T)，返回 (B, T + 新生成 token)。"""
        was_training = self.training
        self.eval()
        try:
            out = input_ids
            for _ in range(max_new_tokens):
                ctx = out[:, -self.config.seq_len:]
                logits, _, _ = self.forward(ctx)
                next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                out = torch.cat([out, next_id], dim=1)
                if eos_id is not None and bool((next_id == eos_id).all()):
                    break
            return out
        finally:
            if was_training:
                self.train()

    @classmethod
    def from_config(cls, config: TinyConfig) -> "TinyLM":
        return cls(config)
