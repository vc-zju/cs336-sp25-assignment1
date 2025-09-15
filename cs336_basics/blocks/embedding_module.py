import math
import torch
import torch.nn as nn

from einops import einsum


class Embedding(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.__std: float = math.sqrt(2 / (in_features + out_features))
        self.W: nn.Parameter = nn.Parameter(
            torch.empty(
                (out_features, in_features),
                requires_grad=True,
                device=device,
                dtype=dtype,
            )
        )
        nn.init.trunc_normal_(
            self.W, mean=0, std=self.__std, a=-3 * self.__std, b=3 * self.__std
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(self.W, x, "out_feature in_feature, ... in_feature -> ... out_feature")

