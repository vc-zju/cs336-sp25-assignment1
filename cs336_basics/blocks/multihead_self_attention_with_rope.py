from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange

from cs336_basics.functions import scaled_dot_product_attention

from .linear_module import Linear
from .rope import RotaryPositionalEmbedding


class MultiheadSelfAttentionWithRope(nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int,
        theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model: int = d_model
        self.num_heads: int = num_heads
        assert d_model % num_heads == 0
        self.qkv_proj: Linear = Linear(d_model, 3 * d_model, device=device, dtype=dtype)
        self.o_proj: Linear = Linear(d_model, d_model, device=device, dtype=dtype)
        self.rope: RotaryPositionalEmbedding = RotaryPositionalEmbedding(
            theta, d_model // self.num_heads, max_seq_len, device=device
        )
        self.register_buffer(
            'causal_mask', 
            torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool)),
            persistent=False
        )

    def forward(
        self, x: torch.Tensor, token_positions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        assert x.shape[-1] == self.d_model
        seq_len: int = x.shape[-2]
        q, k, v = torch.chunk(self.qkv_proj(x), 3, dim=-1)
        q = rearrange(
            q,
            "... seq_len (num_heads head_dim) -> ... num_heads seq_len head_dim",
            num_heads=self.num_heads,
        )
        k = rearrange(
            k,
            "... seq_len (num_heads head_dim) -> ... num_heads seq_len head_dim",
            num_heads=self.num_heads,
        )
        v = rearrange(
            v,
            "... seq_len (num_heads head_dim) -> ... num_heads seq_len head_dim",
            num_heads=self.num_heads,
        )
        q = self.rope(q, token_positions)
        k = self.rope(k, token_positions)
        mask: torch.Tensor = self.causal_mask[:seq_len, :seq_len]
        output: torch.Tensor = scaled_dot_product_attention(q, k, v, mask)
        output = rearrange(
            output,
            "... num_heads seq_len head_dim -> ... seq_len (num_heads head_dim)",
            num_heads=self.num_heads,
        )
        return self.o_proj(output)
