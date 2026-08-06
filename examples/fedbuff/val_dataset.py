"""Validation dataset loader for server-side evaluation."""
import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from dataset import ClientDataset


def get_val_dataset(data_dir="./data/cifar10", seed=0, **kwargs):
    """Return the global validation dataset for CIFAR-10."""
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    images, labels = [], []
    for img, lbl in train_set:
        images.append(img)
        labels.append(lbl)
    all_images = torch.stack(images)
    all_labels = torch.LongTensor(labels)

    rng = np.random.RandomState(seed)
    n = len(all_labels)
    n_val = int(n * 0.1)
    perm = rng.permutation(n)
    val_idxs = perm[:n_val]

    return ClientDataset(all_images[val_idxs], all_labels[val_idxs])
