from typing import Iterable

import torch


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6
) -> None:
    total_sum = 0.0
    for p in parameters:
        if p.grad is not None:
            total_sum += torch.sum(p.grad.data**2)
    total_norm = torch.sqrt(total_sum)

    if total_norm > max_l2_norm:
        scale_factor = max_l2_norm / (total_norm + eps)
        for p in parameters:
            if p.grad is not None:
                p.grad.data *= scale_factor
