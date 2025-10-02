import torch
import torch.nn as nn

from .linear_module import Linear


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_ff = d_ff
        self.w1: Linear = Linear(d_model, d_ff, device, dtype)
        self.w2: Linear = Linear(d_ff, d_model, device, dtype)
        self.w3: Linear = Linear(d_model, d_ff, device, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))
