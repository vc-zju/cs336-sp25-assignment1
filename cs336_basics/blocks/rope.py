from typing import Optional

import torch
import torch.nn as nn


class RotaryPositionalEmbedding(nn.Module):

    def __calculate_rotation_matrix(
        self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None
    ) -> torch.Tensor:
        res: torch.Tensor = torch.empty((2 * max_seq_len, d_k), device=device)
        for seq_num in range(max_seq_len):
            thetas = [seq_num / (theta ** (2 * (k // 2) / d_k)) for k in range(0, d_k)]
            res[2 * seq_num] = torch.cos_(torch.tensor(thetas, device=device))
            res[2 * seq_num + 1] = torch.sin_(torch.tensor(thetas, device=device))
        return res

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ):
        super().__init__()
        assert d_k % 2 == 0
        self.register_buffer(
            "cached_rotation_matrix",
            self.__calculate_rotation_matrix(theta, d_k, max_seq_len, device),
            persistent=False,
        )

    def forward(
        self, x: torch.Tensor, token_positions: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if token_positions is None:
            seq_len: int = x.shape[-2]
            token_positions = torch.arange(end=seq_len, device=x.device)
        res = torch.empty_like(x)
        token_positions = token_positions.view(-1)
        for token_position in token_positions:
            token_position = int(token_position)
            cos_tensor: torch.Tensor = self.cached_rotation_matrix[2 * token_position]
            sin_tensor: torch.Tensor = self.cached_rotation_matrix[
                2 * token_position + 1
            ]
            token: torch.Tensor = x[..., token_position, :]
            original_even: torch.Tensor = token[..., 0::2]
            original_odd: torch.Tensor = token[..., 1::2]
            sin_v: torch.Tensor = torch.stack(
                [-original_odd, original_even], dim=-1
            ).reshape(token.shape)
            cos_v: torch.Tensor = token
            res[..., token_position, :] = cos_v * cos_tensor + sin_v * sin_tensor
        return res
