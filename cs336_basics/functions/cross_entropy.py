import torch
from einops import reduce


def cross_entropy(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    max_inputs: torch.Tensor = reduce(inputs, "... dim -> ... 1", "max")
    inputs = inputs - max_inputs
    res: torch.Tensor = torch.logsumexp(inputs, dim=-1, keepdim=True) - inputs.gather(
        dim=-1, index=targets.unsqueeze(-1)
    )
    return reduce(res, "... -> 1", "mean")
