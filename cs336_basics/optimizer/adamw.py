import math
from collections.abc import Callable
from typing import Optional

import torch


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0, eps=1e-8):
        assert len(betas) == 2
        beta1, beta2 = betas
        if lr < 0 or beta1 < 0 or beta2 < 0 or weight_decay < 0:
            raise ValueError(f"Invalid optimizer parameter")
        defaults = {
            "lr": lr,
            "beta1": beta1,
            "beta2": beta2,
            "weight_decay": weight_decay,
            "eps": eps,
        }
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]  # Get the learning rate.
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]  # Get state associated with p.
                t = state.get(
                    "t", 1
                )  # Get iteration number from the state, or initial value.
                m = state.setdefault(
                    "first_moment", torch.zeros_like(p)
                )  # Get first moment from the state, or create and store initial value.
                v = state.setdefault(
                    "second_moment", torch.zeros_like(p)
                )  # Get second moment from the state, or create and store initial value.
                grad = p.grad.data  # Get the gradient of loss with respect to p.
                m.data = beta1 * m.data + (1 - beta1) * grad
                v.data = beta2 * v.data + (1 - beta2) * grad * grad
                current_lr = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)
                p.data -= (
                    current_lr * m / (torch.sqrt(v) + eps)
                )  # Update weight tensor in-place.
                p.data = p.data * (1 - lr * weight_decay)
                state["t"] = t + 1  # Increment iteration number.
        return loss


if __name__ == "__main__":
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = AdamW([weights])
    for t in range(10):
        opt.zero_grad()  # Reset the gradients for all learnable parameters.
        loss = (weights**2).mean()  # Compute a scalar loss value.
        print(loss.cpu().item())
        loss.backward()  # Run backward pass, which computes gradients.
        opt.step()  # Run optimizer step.
