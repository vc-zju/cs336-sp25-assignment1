import math
from typing import Optional

import torch
from einops import einsum

from .softmax import softmax


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
):
    d_k: int = Q.shape[-1]
    logits: torch.Tensor = einsum(
        Q, K, "... queries d_k, ... keys d_k -> ... queries keys"
    )
    logits = logits / math.sqrt(d_k)
    if mask is not None:
        logits -= torch.where(mask == False, torch.inf, 0)
    return einsum(
        softmax(logits, dim=-1), V, "... queries keys, ... keys d_v -> ... queries d_v"
    )
