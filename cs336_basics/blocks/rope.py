import torch
import torch.nn as nn

from typing import Optional

class RotaryPositionalEmbedding(nn.Module):

    cached_rotation_matrix: Optional[torch.Tensor] = None

    @classmethod
    def calculate_rotation_matrix(cls, theta: float, d_k: int, max_seq_len: int, device: torch.device | None):
        cls.cached_rotation_matrix = torch.empty((2 * max_seq_len, d_k), device=device)
        for seq_num in range(max_seq_len):
            thetas = [seq_num / (theta ** (2 * (k // 2) / d_k)) for k in range(0, d_k)]
            cls.cached_rotation_matrix[2 * seq_num] = torch.cos_(torch.Tensor(thetas, device=device))
            cls.cached_rotation_matrix[2 * seq_num + 1] = torch.sin_(torch.Tensor(thetas, device=device))

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ):
        super().__init__()
        assert d_k % 2 == 0
        if self.cached_rotation_matrix is None:
            self.calculate_rotation_matrix(theta, d_k, max_seq_len, device)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        res = torch.empty_like(x)
        for token_position in token_positions:
            token_position = int(token_position)
            cos_tensor: torch.Tensor = self.cached_rotation_matrix[2 * token_position]
            sin_tensor: torch.Tensor = self.cached_rotation_matrix[2 * token_position + 1]
            token: torch.Tensor = x[..., token_position, :]
            original_even: torch.Tensor = token[..., 0::2]
            original_odd: torch.Tensor = token[..., 1::2]
            sin_v: torch.Tensor = torch.stack([-original_odd, original_even], dim=-1).reshape(token.shape)
            cos_v: torch.Tensor = token
            res[..., token_position, :] = cos_v * cos_tensor + sin_v * sin_tensor
        return res