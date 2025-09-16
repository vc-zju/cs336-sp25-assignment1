import math
import torch
import torch.nn as nn

from einops import einsum


class Linear(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        std: float = math.sqrt(2 / (in_features + out_features))
        self.weight: nn.Parameter = nn.Parameter(
            torch.empty(
                (out_features, in_features),
                requires_grad=True,
                device=device,
                dtype=dtype,
            )
        )
        nn.init.trunc_normal_(
            self.weight, mean=0, std=std, a=-3 * std, b=3 * std
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(self.weight, x, "out_feature in_feature, ... in_feature -> ... out_feature")

