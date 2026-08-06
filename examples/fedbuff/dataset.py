"""
Dataset loading for FedBuff experiments on CIFAR-10.

Returns (train_dataset, val_dataset) for a single client partition,
following the Dirichlet non-IID split from the paper.
"""
import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset


class ClientDataset(Dataset):
    def __init__(self, data, targets):
        self.data = data
        self.targets = targets

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


def dirichlet_partition(labels, num_clients=100, alpha=0.1, seed=0):
    rng = np.random.RandomState(seed)
    num_classes = int(labels.max()) + 1
    client_indices = {i: [] for i in range(num_clients)}
    for c in range(num_classes):
        class_idxs = np.where(labels == c)[0]
        rng.shuffle(class_idxs)
        proportions = rng.dirichlet(alpha * np.ones(num_clients))
        proportions = proportions / proportions.sum()
        split_points = (np.cumsum(proportions) * len(class_idxs)).astype(int)
        split_points = np.clip(split_points, 0, len(class_idxs))
        splits = np.split(class_idxs, split_points[:-1])
        for cid, chunk in enumerate(splits):
            client_indices[cid].extend(chunk.tolist())
    return client_indices


def get_cifar10(
    client_id=0,
    num_clients=100,
    alpha=0.1,
    data_dir="./data/cifar10",
    seed=0,
    **kwargs,
):
    """
    Return (train_dataset, val_dataset) for one client.
    Called by APPFL ClientAgent via data_configs.
    """
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )

    # Materialize train
    train_images, train_labels = [], []
    for img, lbl in train_set:
        train_images.append(img)
        train_labels.append(lbl)
    all_images = torch.stack(train_images)
    all_labels = torch.LongTensor(train_labels)

    # Val split
    rng = np.random.RandomState(seed)
    n = len(all_labels)
    n_val = int(n * 0.1)
    perm = rng.permutation(n)
    val_idxs = perm[:n_val]
    train_idxs = perm[n_val:]

    val_images = all_images[val_idxs]
    val_labels = all_labels[val_idxs]
    part_images = all_images[train_idxs]
    part_labels = all_labels[train_idxs]

    # Dirichlet partition
    partition = dirichlet_partition(
        part_labels.numpy(), num_clients=num_clients, alpha=alpha, seed=seed
    )

    cid = int(client_id) % num_clients
    idxs = partition.get(cid, [])
    if len(idxs) == 0:
        # fallback: give a small slice
        idxs = list(range(min(10, len(part_labels))))

    idx_tensor = torch.LongTensor(idxs)
    train_data = ClientDataset(part_images[idx_tensor], part_labels[idx_tensor])
    val_data = ClientDataset(val_images, val_labels)
    return train_data, val_data
