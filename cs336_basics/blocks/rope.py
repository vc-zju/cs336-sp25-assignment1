from typing import Optional

import torch
import torch.nn as nn


class RotaryPositionalEmbedding(nn.Module):

    def __calculate_rotation_matrix(
        self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        position = torch.arange(max_seq_len, dtype=torch.float, device=device).unsqueeze(1)
        dim_indices = torch.arange(0, d_k, 2, dtype=torch.float, device=device)
        
        freqs = 1.0 / (theta ** (dim_indices / d_k))
        
        angles = position * freqs.unsqueeze(0)
        
        return torch.cos(angles), torch.sin(angles)

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ):
        super().__init__()
        assert d_k % 2 == 0
        self.d_k = d_k
        
        cos_vals, sin_vals = self.__calculate_rotation_matrix(theta, d_k, max_seq_len, device)
        self.register_buffer("cos_cached", cos_vals, persistent=False)
        self.register_buffer("sin_cached", sin_vals, persistent=False)

    def forward(
        self, x: torch.Tensor, token_positions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        *batch_dims, seq_len, d_k = x.shape
        
        if token_positions is None:
            cos_vals = self.cos_cached[:seq_len]  # [seq_len, d_k/2]
            sin_vals = self.sin_cached[:seq_len]  # [seq_len, d_k/2]
        else:
            cos_vals = self.cos_cached[token_positions]  # [seq_len, d_k/2]
            sin_vals = self.sin_cached[token_positions]  # [seq_len, d_k/2]
        
        x_reshaped = x.view(*batch_dims, seq_len, d_k // 2, 2)
        x_even = x_reshaped[..., 0]  # [..., seq_len, d_k/2] 
        x_odd = x_reshaped[..., 1]   # [..., seq_len, d_k/2] 
        
        rotated_even = cos_vals * x_even - sin_vals * x_odd
        rotated_odd = sin_vals * x_even + cos_vals * x_odd
        
        rotated = torch.stack([rotated_even, rotated_odd], dim=-1)
        return rotated.view(*batch_dims, seq_len, d_k)
