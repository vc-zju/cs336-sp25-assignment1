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
        # Ensure the mask operation happens on the same device as logits
        mask_value = torch.where(mask == False, torch.inf, 0.0)
        logits = logits - mask_value.to(logits.device, logits.dtype)
    return einsum(
        softmax(logits, dim=-1), V, "... queries keys, ... keys d_v -> ... queries d_v"
    )
