import torch


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    max_x: torch.Tensor = torch.max(x, dim=dim, keepdim=True)[0]
    x_exp: torch.Tensor = torch.exp(x - max_x)
    return x_exp / torch.sum(x_exp, dim=dim, keepdim=True)
