import os
from typing import IO, BinaryIO

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    all_dict: dict = {}
    all_dict["model_state"] = model.state_dict()
    all_dict["optimizer_state"] = optimizer.state_dict()
    all_dict["iteration"] = iteration
    torch.save(all_dict, out)

def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer 
) -> int:
    all_dict: dict = torch.load(src)
    model.load_state_dict(all_dict["model_state"])
    optimizer.load_state_dict(all_dict["optimizer_state"])
    return all_dict["iteration"]
