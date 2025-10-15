import torch
import torch.nn as nn

from .multihead_self_attention_with_rope import MultiheadSelfAttentionWithRope
from .rms_norm import RMSNorm
from .silu import SiLU


class TransformerBlock(nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.rms_norm1: RMSNorm = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn: MultiheadSelfAttentionWithRope = MultiheadSelfAttentionWithRope(
            d_model, num_heads, max_seq_len, theta, device=device, dtype=dtype
        )

        self.rms_norm2: RMSNorm = RMSNorm(d_model, device=device, dtype=dtype)
        self.silu: SiLU = SiLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sublayer1_res: torch.Tensor = x + self.attn(self.rms_norm1(x))
        return sublayer1_res + self.silu(self.rms_norm2(sublayer1_res))
