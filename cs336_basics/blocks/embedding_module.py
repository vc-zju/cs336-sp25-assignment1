import torch
import torch.nn as nn


class Embedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.num_embeddings: int = num_embeddings
        self.weight: nn.Parameter = nn.Parameter(
            torch.empty(
                (num_embeddings, embedding_dim),
                requires_grad=True,
                device=device,
                dtype=dtype,
            )
        )
        nn.init.trunc_normal_(self.weight, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        token_ids = torch.clamp(token_ids, 0, self.num_embeddings - 1)
        return self.weight[token_ids]
