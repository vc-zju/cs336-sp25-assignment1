import torch
import torch.nn as nn

from cs336_basics.functions.softmax import softmax

from .embedding_module import Embedding
from .linear_module import Linear
from .rms_norm import RMSNorm
from .transformer_block import TransformerBlock


class TransformerLM(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.context_length: int = context_length
        self.embedding: Embedding = Embedding(
            vocab_size, d_model, device=device, dtype=dtype
        )
        self.transformer_blocks: nn.Sequential = nn.Sequential()
        for i in range(num_layers):
            transformer_block: TransformerBlock = TransformerBlock(
                d_model,
                num_heads,
                d_ff,
                context_length,
                rope_theta,
                device=device,
                dtype=dtype,
            )
            self.transformer_blocks.add_module(
                f"transformer_block{i}", transformer_block
            )
        self.rms_norm: RMSNorm = RMSNorm(d_model, device=device, dtype=dtype)
        self.output_linear: Linear = Linear(
            d_model, vocab_size, device=device, dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        transformer_block_res: torch.Tensor = self.transformer_blocks(self.embedding(x))
        logits: torch.Tensor = self.output_linear(self.rms_norm(transformer_block_res))
        return logits
