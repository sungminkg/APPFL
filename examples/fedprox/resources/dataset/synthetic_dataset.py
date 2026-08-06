"""
Synthetic federated dataset generator for FedProx experiments.

Generates data following the procedure in Section 5.1 of the FedProx paper:
    y = argmax(softmax(W*x + b))
with per-device heterogeneity controlled by alpha and beta.

Returns an APPFL-compatible (train_dataset, val_dataset) tuple when called
via ``get_synthetic()``.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class _SyntheticDataset(Dataset):
    """Simple wrapper around feature/label tensors."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        self.data_input = x
        self.data_label = y

    def __len__(self):
        return len(self.data_label)

    def __getitem__(self, idx):
        return self.data_input[idx], self.data_label[idx]


def get_synthetic(
    num_clients: int = 30,
    client_id: int = 0,
    alpha: float = 0.0,
    beta: float = 0.0,
    iid: bool = False,
    seed: int = 42,
    input_dim: int = 60,
    num_classes: int = 10,
    train_ratio: float = 0.8,
    **kwargs,
):
    """
    Generate synthetic data for a single client and return
    ``(train_dataset, val_dataset)`` as expected by APPFL ClientAgent.

    This function is called once per client with a different ``client_id``.
    """
    rng = np.random.RandomState(seed)

    # Covariance diagonal
    sigma_sqrt = np.sqrt(np.array([(j + 1) ** (-1.2) for j in range(input_dim)]))

    # Power-law sample counts
    total_target = 6000
    weights = np.array([(k + 1) ** (-1.0) for k in range(num_clients)])
    rng_w = np.random.RandomState(seed)
    rng_w.shuffle(weights)
    weights = weights / weights.sum()
    sample_counts = np.maximum(np.round(weights * total_target).astype(int), 10)

    # We need to advance the RNG to the state for this client_id
    # Re-seed so every client gets the same global W/b for IID, but
    # different per-device parameters for non-IID.
    rng = np.random.RandomState(seed)

    if iid:
        w_global = rng.normal(0.0, 1.0, size=(num_classes, input_dim))
        b_global = rng.normal(0.0, 1.0, size=(num_classes,))
        # Advance RNG consistently for each prior client
        for k in range(client_id):
            rng.randn(sample_counts[k], input_dim)
        n_k = sample_counts[client_id]
        x_k = rng.randn(n_k, input_dim) * sigma_sqrt
        logits = x_k @ w_global.T + b_global
        y_k = np.argmax(logits, axis=1)
    else:
        # Advance RNG through all prior clients
        for k in range(client_id):
            if alpha > 0:
                rng.normal(0.0, alpha)
            rng.normal(0.0 if alpha == 0 else rng.normal(0.0, alpha), 1.0, size=(num_classes, input_dim))
            rng.normal(0.0, 1.0, size=(num_classes,))
            if beta > 0:
                rng.normal(0.0, beta)
            rng.normal(0.0, 1.0, size=(input_dim,))
            rng.randn(sample_counts[k], input_dim)

        n_k = sample_counts[client_id]
        u_k = rng.normal(0.0, alpha) if alpha > 0 else 0.0
        w_k = rng.normal(u_k, 1.0, size=(num_classes, input_dim))
        b_k = rng.normal(u_k, 1.0, size=(num_classes,))
        b_k_data = rng.normal(0.0, beta) if beta > 0 else 0.0
        v_k = rng.normal(b_k_data, 1.0, size=(input_dim,))
        x_k = rng.randn(n_k, input_dim) * sigma_sqrt + v_k
        logits = x_k @ w_k.T + b_k
        y_k = np.argmax(logits, axis=1)

    x_tensor = torch.FloatTensor(x_k)
    y_tensor = torch.LongTensor(y_k)

    # Train/val split
    perm = np.random.RandomState(seed + client_id).permutation(n_k)
    n_train = max(1, int(n_k * train_ratio))
    if n_k >= 2 and n_train >= n_k:
        n_train = n_k - 1

    train_ds = _SyntheticDataset(x_tensor[perm[:n_train]], y_tensor[perm[:n_train]])
    val_ds = _SyntheticDataset(x_tensor[perm[n_train:]], y_tensor[perm[n_train:]])

    return train_ds, val_ds
