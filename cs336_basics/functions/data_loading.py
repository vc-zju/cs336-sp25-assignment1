import numpy as np
import torch
from numpy.typing import NDArray


def data_loading(
    dataset: NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    # Keep indices on CPU for numpy indexing, then move final tensors to target device
    start_indices: torch.Tensor = torch.randint(
        0, len(dataset) - context_length, (batch_size,)
    )
    all_indices: torch.Tensor = start_indices[:, None] + torch.arange(
        context_length + 1
    )
    all_data: NDArray = dataset[all_indices]
    inputs: NDArray = all_data[:, :-1]
    labels: NDArray = all_data[:, 1:]
    return tuple(
        torch.from_numpy(x.astype(np.int64)).to(device) for x in [inputs, labels]
    )
