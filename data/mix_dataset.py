"""
Combined dataset wrapper mixing Doc3D and UVDoc (Paper Sec. IV-A: 88k Doc3D + 20k UVDoc).
"""

import torch


class MixDataset(torch.utils.data.Dataset):
    """Wrap two datasets, cycling the shorter one across the length of the longer one."""

    def __init__(self, dataset_a, dataset_b) -> None:
        self.dataset_a = dataset_a
        self.dataset_b = dataset_b
        self.len_a = len(dataset_a)
        self.len_b = len(dataset_b)
        self.total = self.len_a + self.len_b

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int):
        if index < self.len_a:
            return self.dataset_a[index]
        return self.dataset_b[index - self.len_a]
