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
    print(start_indices)
    all_indices: torch.Tensor = start_indices[:, None] + torch.arange(
        context_length + 1
    )
    all_data: NDArray = dataset[all_indices]
    inputs: NDArray = all_data[:, :-1]
    labels: NDArray = all_data[:, 1:]
    for data in inputs:
        for d in data:
            if d >= 10000:
                print(data)
                assert False
    for data in labels:
        for d in data:
            if d >= 10000:
                print(data)
                assert False

if __name__ == "__main__":
    dataset = np.load("data/TinyStoriesV2-GPT4-valid_encoded.npy")
    data_loading(dataset, 128, 256, "cpu")