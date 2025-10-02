import torch
import torch.nn as nn
from einops import reduce


class RMSNorm(nn.Module):

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.__d_model: int = d_model
        self.__eps: float = eps
        self.g: torch.Tensor = nn.Parameter(
            torch.ones((d_model,), requires_grad=True, device=device, dtype=dtype)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype: torch.dtype = x.dtype
        x = x.to(torch.float32)
        rms: torch.Tensor = torch.sqrt(
            reduce(x**2, "... d_model -> ... 1", "mean") + self.__eps
        )
        result: torch.Tensor = x / rms * self.g
        return result.to(in_dtype)
