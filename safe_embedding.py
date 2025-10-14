import torch
import torch.nn as nn


class SafeEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, 
                 device: torch.device = None, dtype: torch.dtype = None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim),
                       requires_grad=True, device=device, dtype=dtype)
        )
        nn.init.trunc_normal_(self.weight, mean=0, std=1, a=-3, b=3)
    
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # 🛡️ 范围检查和修正
        if token_ids.min() < 0:
            print(f"⚠️  发现负值token_id: {token_ids.min().item()}")
        if token_ids.max() >= self.num_embeddings:
            print(f"⚠️  发现超范围token_id: {token_ids.max().item()} >= {self.num_embeddings}")
        
        # 安全clamp
        token_ids = torch.clamp(token_ids, 0, self.num_embeddings - 1)
        return self.weight[token_ids]
