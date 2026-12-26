import math

import torch
import torch.nn.functional as F
from torch import nn

from kestrel.model.kv_cache import KVCache
from kestrel.model.norm import RMSNorm
from kestrel.model.rope import RotaryEmbedding


def expand_kv(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Размножает KV-головы до числа голов запросов: [B, Hkv, T, Dh] -> [B, H, T, Dh].

    Какая KV-голова достаётся голове запросов h, описано в TECH_REPORT.md, раздел 2.2; приложение A.2.
    Если n_heads не делится на Hkv, бросает ValueError.
    """
    n_kv_heads = x.shape[1]
    group_size, remainder = divmod(n_heads, n_kv_heads)
    if remainder:
        raise ValueError("n_heads должно делиться на число KV-голов")
    if group_size == 1:
        return x
    return x.repeat_interleave(group_size, dim=1)


class GQAttention(nn.Module):
    """Grouped-Query Attention с QK-Norm и RoPE/YaRN (MQA: n_kv_heads = 1, MHA: n_kv_heads = n_heads).

    Готовые атрибуты (имена не менять -- по ним загружаются веса в тестах):
    q_proj, k_proj, v_proj, o_proj (Linear без bias), q_norm, k_norm (RMSNorm по оси головы),
    rotary -- общий RotaryEmbedding модели (ссылка, не копия).

    Описание: TECH_REPORT.md, раздел 2.2; пошаговый алгоритм -- приложение A.2.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        norm_eps: float,
        rotary: RotaryEmbedding,
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0, "n_heads должно делиться на n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.q_norm = RMSNorm(head_dim, norm_eps)
        self.k_norm = RMSNorm(head_dim, norm_eps)
        self.rotary = rotary

    def forward(self, x: torch.Tensor, layer_idx: int, cache: KVCache | None = None) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D].

        cache -- KVCache или None. С кэшем новые k, v дописываются в него, а внимание смотрит на весь
        накопленный префикс; должны работать и prefill (T > 1, в том числе при непустом кэше), и
        декодирование (T = 1).

        Внимание считается ТОЛЬКО через F.scaled_dot_product_attention(q, k, v, attn_mask=..., is_causal=...,
        scale=self.rotary.mscale ** 2 / math.sqrt(head_dim)):
        - offset == 0 -> is_causal=True, attn_mask=None;
        - offset > 0  -> булева маска [T, T_k], True = «можно смотреть», is_causal=False;
        - scale передаётся обязательно (иначе теряется m^2).
        Алгоритм: TECH_REPORT.md, раздел 2.2 и приложение A.2.
        """
        batch_size, seq_len, _ = x.shape
        offset = cache.seq_len(layer_idx) if cache is not None else 0
        q = self.q_proj(x).reshape(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        positions = torch.arange(offset, offset + seq_len, device=x.device)
        q = self.rotary(self.q_norm(q).transpose(1, 2), positions)
        k = self.rotary(self.k_norm(k).transpose(1, 2), positions)
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(layer_idx, k, v)

        attn_mask = None
        if offset > 0:
            key_positions = torch.arange(k.shape[2], device=x.device)
            attn_mask = key_positions[None, :] <= positions[:, None]

        attended = F.scaled_dot_product_attention(
            q,
            expand_kv(k, self.n_heads),
            expand_kv(v, self.n_heads),
            attn_mask=attn_mask,
            is_causal=offset == 0,
            scale=self.rotary.mscale ** 2 / math.sqrt(self.head_dim),
        )
        return self.o_proj(attended.transpose(1, 2).reshape(batch_size, seq_len, self.n_heads * self.head_dim))
