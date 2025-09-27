import torch
import torch.nn as nn
from einops import rearrange

from cs336_basics.functions.scaled_dot_product_attention import scaled_dot_product_attention

from .linear_module import Linear

class MultiheadSelfAttention(nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
    ):
        super().__init__()
        self.d_model: int = d_model
        self.num_heads: int = num_heads
        assert d_model % num_heads == 0
        self.q_proj: Linear = Linear(d_model, d_model)
        self.k_proj: Linear = Linear(d_model, d_model)
        self.v_proj: Linear = Linear(d_model, d_model)
        self.o_proj: Linear = Linear(d_model, d_model)

        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.d_model
        seq_len: int =  x.shape[-2]
        q_chunks: list[torch.Tensor] = torch.chunk(self.q_proj(x), self.num_heads, dim=-1)
        k_chunks: list[torch.Tensor] = torch.chunk(self.k_proj(x), self.num_heads, dim=-1)
        v_chunks: list[torch.Tensor] = torch.chunk(self.v_proj(x), self.num_heads, dim=-1)
        mask: torch.Tensor = torch.tril(torch.ones(seq_len, seq_len))
        output_chunks: list[torch.Tensor] = []
        for i in range(self.num_heads):
            output_chunks.append(scaled_dot_product_attention(q_chunks[i], k_chunks[i], v_chunks[i], mask))
        output: torch.Tensor = torch.cat(output_chunks, dim=-1)
        return self.o_proj(output)
