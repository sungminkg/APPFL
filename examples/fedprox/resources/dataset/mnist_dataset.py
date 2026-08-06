"""
MNIST dataset loader for FedProx experiments.

Partitions MNIST across clients with class-based non-IID heterogeneity:
each client receives samples from only 2 digits.

Returns ``(train_dataset, val_dataset)`` for a single client.
"""

import numpy as np
import torch
import torchvision
from torch.utils.data import Dataset


class _SimpleDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        self.data_input = x
        self.data_label = y

    def __len__(self):
        return len(self.data_label)

    def __getitem__(self, idx):
        return self.data_input[idx], self.data_label[idx]


def get_mnist(
    num_clients: int = 10,
    client_id: int = 0,
    classes_per_client: int = 2,
    seed: int = 42,
    train_ratio: float = 0.8,
    **kwargs,
):
    """Return (train_dataset, val_dataset) for one MNIST client."""
    rng = np.random.RandomState(seed)

    train_ds = torchvision.datasets.MNIST(root="./data", train=True, download=True)
    test_ds = torchvision.datasets.MNIST(root="./data", train=False, download=True)

    all_x = torch.cat([train_ds.data.float(), test_ds.data.float()], dim=0)
    all_y = torch.cat([train_ds.targets, test_ds.targets], dim=0)
    all_x = all_x.reshape(-1, 784) / 255.0
    all_y = all_y.long()

    # Group indices by class
    class_indices = {}
    labels_np = all_y.numpy()
    for c in range(10):
        idx = np.where(labels_np == c)[0]
        rng.shuffle(idx)
        class_indices[c] = idx

    # Assign classes to each client (deterministic)
    client_classes = []
    for _ in range(num_clients):
        assigned = rng.choice(10, classes_per_client, replace=False)
        client_classes.append(sorted(assigned.tolist()))

    # Power-law sample counts
    target_total = min(69035, len(all_x))
    weights = np.array([(k + 1) ** (-1.0) for k in range(num_clients)])
    rng2 = np.random.RandomState(seed + 1)
    rng2.shuffle(weights)
    weights = weights / weights.sum()
    counts = np.maximum(np.round(weights * target_total).astype(int), 2)

    # Pointers per class
    class_ptr = {c: 0 for c in range(10)}

    # Walk through all prior clients to advance pointers
    for k in range(client_id + 1):
        n_k = counts[k]
        assigned = client_classes[k]
        per_class = max(1, n_k // len(assigned))
        device_idx = []
        for c in assigned:
            avail = class_indices[c]
            ptr = class_ptr[c]
            if ptr >= len(avail):
                class_ptr[c] = 0
                ptr = 0
            end = min(ptr + per_class, len(avail))
            device_idx.extend(avail[ptr:end].tolist())
            class_ptr[c] = end
        while len(device_idx) < n_k:
            c = assigned[np.random.RandomState(seed + k).randint(len(assigned))]
            avail = class_indices[c]
            ptr = class_ptr[c]
            if ptr >= len(avail):
                class_ptr[c] = 0
                ptr = 0
            device_idx.append(avail[ptr])
            class_ptr[c] = ptr + 1
        device_idx = device_idx[:n_k]

        if k == client_id:
            x_k = all_x[device_idx]
            y_k = all_y[device_idx]

    # Train/val split
    n = len(x_k)
    perm = np.random.RandomState(seed + client_id + 100).permutation(n)
    n_train = max(1, int(n * train_ratio))
    if n >= 2 and n_train >= n:
        n_train = n - 1

    train_dataset = _SimpleDataset(x_k[perm[:n_train]], y_k[perm[:n_train]])
    val_dataset = _SimpleDataset(x_k[perm[n_train:]], y_k[perm[n_train:]])

    return train_dataset, val_dataset
