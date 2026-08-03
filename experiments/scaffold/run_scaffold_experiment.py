#!/usr/bin/env python
"""
Experiment driver for SCAFFOLD vs FedAvg on EMNIST with label-sorted heterogeneity.

Paper: SCAFFOLD: Stochastic Controlled Averaging for Federated Learning (ICML 2020)
Experiment: Table 5 — 2-layer FC on EMNIST, N=100 clients, 20% participation,
            5 local epochs, batch_size=263, lr=0.01, 1000 rounds,
            sweep over similarity in {0, 10}.
"""

import os
import sys
import json
import copy
import random
import argparse
import tempfile
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from collections import OrderedDict

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="SCAFFOLD experiment driver")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--data-root", type=str, default="datasets")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--spec-file", type=str, default=None)
    p.add_argument("--num_rounds", type=int, default=None)
    p.add_argument("--max-local-steps", type=int, default=None)
    p.add_argument("--dry-run-subset", type=int, default=None)
    p.add_argument("--dry-run-clients", type=int, default=None)
    p.add_argument("--method", type=str, default="both",
                   choices=["proposed", "baseline", "both"])
    p.add_argument("--sweep-settings", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

# ---------------------------------------------------------------------------
# Model: 2-layer fully connected neural network for EMNIST (62 classes)
# ---------------------------------------------------------------------------
class TwoLayerFC(nn.Module):
    """Simple 2-layer fully connected network for 28x28 grayscale images."""
    def __init__(self, input_dim=784, hidden_dim=200, num_classes=62):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ---------------------------------------------------------------------------
# EMNIST dataset loading from FEMNIST HDF5 files
# ---------------------------------------------------------------------------
import h5py

class EMNISTH5Dataset(Dataset):
    """Load all EMNIST data from the FEMNIST HDF5 file, pooling all writers."""
    def __init__(self, h5_path):
        self.pixels = []
        self.labels = []
        with h5py.File(h5_path, "r") as f:
            examples = f["examples"]
            for client_id in examples.keys():
                pix = examples[client_id]["pixels"][:]
                lab = examples[client_id]["label"][:]
                self.pixels.append(pix)
                self.labels.append(lab)
        self.pixels = np.concatenate(self.pixels, axis=0).astype(np.float32)
        self.labels = np.concatenate(self.labels, axis=0).astype(np.int64)
        # Normalize to [0,1] if not already
        if self.pixels.max() > 1.0:
            self.pixels = self.pixels / 255.0
        self.targets = self.labels  # for label-based partitioning

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Return as (C, H, W) or flat — model flattens anyway
        pixel = torch.tensor(self.pixels[idx], dtype=torch.float32)
        if pixel.ndim == 2:
            pixel = pixel.unsqueeze(0)  # (1, 28, 28)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return pixel, label

# ---------------------------------------------------------------------------
# Partition: s% i.i.d. + (100-s)% sorted by label
# ---------------------------------------------------------------------------
def partition_emnist(dataset, num_clients, similarity_pct, seed=42,
                     dry_run_subset=None):
    """
    Partition dataset indices among num_clients.
    similarity_pct in [0..100]: that fraction of data is distributed i.i.d.,
    the rest is sorted by label and distributed in contiguous blocks.
    """
    rng = np.random.RandomState(seed)
    n = len(dataset)
    indices = np.arange(n)

    if dry_run_subset is not None and dry_run_subset < n:
        indices = rng.choice(indices, size=dry_run_subset, replace=False)
        n = len(indices)

    labels = np.array(dataset.targets)[indices]

    s_frac = similarity_pct / 100.0
    n_iid = int(n * s_frac)
    n_sorted = n - n_iid

    perm = rng.permutation(n)
    iid_idx = indices[perm[:n_iid]]
    sorted_pool_idx = indices[perm[n_iid:]]

    # Sort the non-iid portion by label
    sorted_labels = labels[perm[n_iid:]]
    sort_order = np.argsort(sorted_labels, kind="stable")
    sorted_pool_idx = sorted_pool_idx[sort_order]

    # Distribute i.i.d. portion uniformly
    client_indices = [[] for _ in range(num_clients)]
    iid_split = np.array_split(iid_idx, num_clients)
    for i in range(num_clients):
        client_indices[i].extend(iid_split[i].tolist())

    # Distribute sorted portion in contiguous blocks
    sorted_split = np.array_split(sorted_pool_idx, num_clients)
    for i in range(num_clients):
        client_indices[i].extend(sorted_split[i].tolist())

    # Shuffle within each client
    for i in range(num_clients):
        rng.shuffle(client_indices[i])

    return client_indices

# ---------------------------------------------------------------------------
# Accuracy metric
# ---------------------------------------------------------------------------
def compute_accuracy(targets_true, preds_logits):
    """Compute accuracy from numpy arrays. Returns fraction in [0,1]."""
    if isinstance(preds_logits, np.ndarray) and preds_logits.ndim > 1:
        preds = np.argmax(preds_logits, axis=1)
    else:
        preds = preds_logits
    return float(np.mean(preds == targets_true))

# ---------------------------------------------------------------------------
# Evaluate global model on test set
# ---------------------------------------------------------------------------
def evaluate_model(model, test_dataset, device, batch_size=512):
    model.eval()
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    model.train()
    return 100.0 * correct / total if total > 0 else 0.0

# ---------------------------------------------------------------------------
# SCAFFOLD Trainer (standalone, no framework dependency)
# ---------------------------------------------------------------------------
class SCAFFOLDClient:
    """Client-side SCAFFOLD logic with persistent control variate."""
    def __init__(self, client_id, train_indices, dataset, batch_size, lr,
                 num_local_epochs, device, max_local_steps=None):
        self.client_id = client_id
        self.subset = Subset(dataset, train_indices)
        self.batch_size = batch_size
        self.lr = lr
        self.num_local_epochs = num_local_epochs
        self.device = device
        self.max_local_steps = max_local_steps
        self.client_control_variate = None  # persistent across rounds
        self.loader = DataLoader(self.subset, batch_size=batch_size,
                                 shuffle=True, drop_last=False)

    def train_round(self, global_state, server_cv, model_template):
        """
        Perform one round of SCAFFOLD local training.
        Returns: (delta_y, delta_c) as dicts of tensors on CPU.
        """
        device = self.device

        # Initialize client cv to zeros if first round
        if self.client_control_variate is None:
            self.client_control_variate = {
                name: torch.zeros_like(p, device="cpu", dtype=torch.float32)
                for name, p in global_state.items()
            }

        # Load global model
        model = copy.deepcopy(model_template)
        model.load_state_dict({k: v.clone() for k, v in global_state.items()})
        model.to(device)
        model.train()

        # Snapshot of global model x
        x_snapshot = {name: p.clone().detach() for name, p in global_state.items()}

        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        # Count total steps K for Option II
        total_steps = 0
        max_steps = self.max_local_steps  # None means no cap
        max_epochs = self.max_local_steps if self.max_local_steps is not None else self.num_local_epochs

        for epoch in range(min(self.num_local_epochs, max_epochs if max_epochs is not None else self.num_local_epochs)):
            for data, target in self.loader:
                if max_steps is not None and total_steps >= max_steps:
                    break
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = loss_fn(output, target)
                loss.backward()

                # SCAFFOLD correction: grad += (c - c_i)
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if param.grad is not None and name in server_cv:
                            correction = (
                                server_cv[name].to(device).float()
                                - self.client_control_variate[name].to(device).float()
                            )
                            param.grad.data.add_(correction.to(param.grad.dtype))
                optimizer.step()
                total_steps += 1
            if max_steps is not None and total_steps >= max_steps:
                break

        K = max(total_steps, 1)

        # Compute delta_y = y_i - x and new control variate via Option II
        with torch.no_grad():
            final_state = {name: p.cpu().float() for name, p in model.state_dict().items()}
            delta_y = {}
            delta_c = {}
            new_cv = {}
            for name in x_snapshot:
                x_val = x_snapshot[name].float()
                y_val = final_state[name].float()
                delta_y[name] = (y_val - x_val).cpu()

                c_i = self.client_control_variate[name].float()
                c = server_cv[name].cpu().float()
                # c_i+ = c_i - c + (1/(K*lr)) * (x - y_i)
                c_i_new = c_i - c + (1.0 / (K * self.lr)) * (x_val.cpu() - y_val.cpu())
                new_cv[name] = c_i_new
                delta_c[name] = (c_i_new - c_i).cpu()

            # Update persistent client cv
            self.client_control_variate = {k: v.clone() for k, v in new_cv.items()}

        del model
        return delta_y, delta_c

# ---------------------------------------------------------------------------
# FedAvg Client (standalone)
# ---------------------------------------------------------------------------
class FedAvgClient:
    """Client-side FedAvg logic."""
    def __init__(self, client_id, train_indices, dataset, batch_size, lr,
                 num_local_epochs, device, max_local_steps=None):
        self.client_id = client_id
        self.subset = Subset(dataset, train_indices)
        self.batch_size = batch_size
        self.lr = lr
        self.num_local_epochs = num_local_epochs
        self.device = device
        self.max_local_steps = max_local_steps
        self.loader = DataLoader(self.subset, batch_size=batch_size,
                                 shuffle=True, drop_last=False)

    def train_round(self, global_state, model_template):
        """
        Perform one round of FedAvg local training.
        Returns: local model state dict on CPU.
        """
        device = self.device
        model = copy.deepcopy(model_template)
        model.load_state_dict({k: v.clone() for k, v in global_state.items()})
        model.to(device)
        model.train()

        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        total_steps = 0
        max_steps = self.max_local_steps
        max_epochs = self.max_local_steps if self.max_local_steps is not None else self.num_local_epochs

        for epoch in range(min(self.num_local_epochs, max_epochs if max_epochs is not None else self.num_local_epochs)):
            for data, target in self.loader:
                if max_steps is not None and total_steps >= max_steps:
                    break
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = loss_fn(output, target)
                loss.backward()
                optimizer.step()
                total_steps += 1
            if max_steps is not None and total_steps >= max_steps:
                break

        with torch.no_grad():
            local_state = {name: p.cpu() for name, p in model.state_dict().items()}
        del model
        return local_state

# ---------------------------------------------------------------------------
# SCAFFOLD server aggregation
# ---------------------------------------------------------------------------
def scaffold_aggregate(global_state, server_cv, client_deltas, total_clients,
                       global_lr=1.0):
    """
    SCAFFOLD server update:
        x <- x + (eta_g / |S|) * sum(delta_y_i)
        c <- c + (1/N) * sum(delta_c_i)
    """
    num_active = len(client_deltas)
    new_state = {}
    new_cv = {}
    with torch.no_grad():
        for name in global_state:
            sum_dy = torch.zeros_like(global_state[name], dtype=torch.float32)
            sum_dc = torch.zeros_like(server_cv[name], dtype=torch.float32)
            for dy, dc in client_deltas:
                sum_dy.add_(dy[name].float())
                sum_dc.add_(dc[name].float())
            new_state[name] = (
                global_state[name].float() + (global_lr / num_active) * sum_dy
            )
            new_cv[name] = server_cv[name].float() + (1.0 / total_clients) * sum_dc
    return new_state, new_cv

# ---------------------------------------------------------------------------
# FedAvg server aggregation
# ---------------------------------------------------------------------------
def fedavg_aggregate(global_state, client_states):
    """
    FedAvg: x <- (1/|S|) * sum(y_i)
    """
    num_active = len(client_states)
    new_state = {}
    with torch.no_grad():
        for name in global_state:
            avg = torch.zeros_like(global_state[name], dtype=torch.float32)
            for cs in client_states:
                avg.add_(cs[name].float())
            new_state[name] = avg / num_active
    return new_state

# ---------------------------------------------------------------------------
# Write result atomically
# ---------------------------------------------------------------------------
def write_result_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except:
        os.unlink(tmp)
        raise

# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    device = torch.device(args.device)

    # ---- Load spec ----
    spec_path = args.spec_file
    if spec_path is None:
        # Try default location next to this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        spec_path = os.path.join(script_dir, "experiment_spec.masked.json")
    if os.path.exists(spec_path):
        with open(spec_path) as f:
            spec = json.load(f)
    else:
        spec = None

    # ---- Hyperparameters (exact from spec) ----
    LR = 0.01
    BATCH_SIZE = 263
    NUM_ROUNDS = 1000
    NUM_CLIENTS = 100
    CLIENTS_PER_ROUND = 20
    LOCAL_EPOCHS = 5
    GLOBAL_LR = 1.0
    SEED = args.seed
    NUM_CLASSES = 62

    # Override from CLI
    if args.num_rounds is not None:
        NUM_ROUNDS = args.num_rounds
    if args.dry_run_clients is not None:
        NUM_CLIENTS = min(NUM_CLIENTS, args.dry_run_clients)
        CLIENTS_PER_ROUND = min(CLIENTS_PER_ROUND, args.dry_run_clients)

    max_local_steps = args.max_local_steps  # None means use spec values

    # ---- Sweep settings ----
    all_settings = [
        {"similarity": 0, "partition_description": "0% similarity: 100% of data sorted by label (fully heterogeneous)"},
        {"similarity": 10, "partition_description": "10% similarity: 10% i.i.d. data and 90% sorted by label"},
    ]
    if args.sweep_settings is not None:
        requested = [s.strip() for s in args.sweep_settings.split(",")]
        filtered = []
        for s in all_settings:
            if str(s["similarity"]) in requested:
                filtered.append(s)
        if filtered:
            all_settings = filtered

    # ---- Determine methods to run ----
    methods = []
    if args.method in ("proposed", "both"):
        methods.append("scaffold")
    if args.method in ("baseline", "both"):
        methods.append("fedavg")

    # ---- Load datasets ----
    data_root = args.data_root
    train_h5 = os.path.join(data_root, "FEMNIST", "fed_emnist_train.h5")
    test_h5 = os.path.join(data_root, "FEMNIST", "fed_emnist_test.h5")

    if not os.path.exists(train_h5):
        print(f"ERROR: Training HDF5 not found at {train_h5}")
        sys.exit(1)
    if not os.path.exists(test_h5):
        print(f"ERROR: Test HDF5 not found at {test_h5}")
        sys.exit(1)

    print("Loading EMNIST training data from HDF5...")
    train_dataset = EMNISTH5Dataset(train_h5)
    print(f"  Training samples: {len(train_dataset)}")
    print("Loading EMNIST test data from HDF5...")
    test_dataset = EMNISTH5Dataset(test_h5)
    print(f"  Test samples: {len(test_dataset)}")

    # ---- Model template ----
    model_template = TwoLayerFC(input_dim=784, hidden_dim=200, num_classes=NUM_CLASSES)

    # ---- Run each method × setting ----
    for method in methods:
        result_rows = []

        for setting in all_settings:
            sim = setting["similarity"]
            print(f"\n{'='*60}")
            print(f"Method: {method.upper()} | Similarity: {sim}%")
            print(f"{'='*60}")

            # Seed everything
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            random.seed(SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(SEED)

            # Partition data
            client_indices = partition_emnist(
                train_dataset, NUM_CLIENTS, sim, seed=SEED,
                dry_run_subset=args.dry_run_subset
            )

            # Initialize global model
            model = copy.deepcopy(model_template)
            model.to(device)
            global_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            # Create clients
            if method == "scaffold":
                server_cv = {
                    name: torch.zeros_like(p, dtype=torch.float32)
                    for name, p in global_state.items()
                }
                clients = [
                    SCAFFOLDClient(
                        client_id=i,
                        train_indices=client_indices[i],
                        dataset=train_dataset,
                        batch_size=BATCH_SIZE,
                        lr=LR,
                        num_local_epochs=LOCAL_EPOCHS,
                        device=device,
                        max_local_steps=max_local_steps,
                    )
                    for i in range(NUM_CLIENTS)
                ]
            else:  # fedavg
                clients = [
                    FedAvgClient(
                        client_id=i,
                        train_indices=client_indices[i],
                        dataset=train_dataset,
                        batch_size=BATCH_SIZE,
                        lr=LR,
                        num_local_epochs=LOCAL_EPOCHS,
                        device=device,
                        max_local_steps=max_local_steps,
                    )
                    for i in range(NUM_CLIENTS)
                ]

            # Training loop
            accuracy_trace = []
            all_client_indices = list(range(NUM_CLIENTS))

            for rnd in range(NUM_ROUNDS):
                # Sample active clients
                active = random.sample(all_client_indices, CLIENTS_PER_ROUND)

                if method == "scaffold":
                    deltas = []
                    for ci in active:
                        dy, dc = clients[ci].train_round(
                            global_state, server_cv, model_template
                        )
                        deltas.append((dy, dc))
                    global_state, server_cv = scaffold_aggregate(
                        global_state, server_cv, deltas,
                        total_clients=NUM_CLIENTS, global_lr=GLOBAL_LR
                    )
                else:  # fedavg
                    local_states = []
                    for ci in active:
                        ls = clients[ci].train_round(global_state, model_template)
                        local_states.append(ls)
                    global_state = fedavg_aggregate(global_state, local_states)

                # Evaluate every 50 rounds or last round
                if (rnd + 1) % 50 == 0 or rnd == NUM_ROUNDS - 1 or NUM_ROUNDS <= 10:
                    model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
                    acc = evaluate_model(model, test_dataset, device)
                    accuracy_trace.append({"round": rnd + 1, "accuracy": acc})
                    print(f"  Round {rnd+1}/{NUM_ROUNDS} — Test Accuracy: {acc:.2f}%")

            # Final accuracy
            final_acc = accuracy_trace[-1]["accuracy"] if accuracy_trace else 0.0

            # Build result row
            row = {
                "metric_spec_id": "test_accuracy",
                "method": "SCAFFOLD" if method == "scaffold" else "FedAvg",
                "sweep_variable": "similarity",
                "sweep_value": sim,
                "setting_description": setting["partition_description"],
                "primary_value": final_acc,
                "accuracy_unit": "percentage",
                "trace": accuracy_trace,
                "num_rounds": NUM_ROUNDS,
                "num_clients": NUM_CLIENTS,
                "clients_per_round": CLIENTS_PER_ROUND,
                "local_epochs": LOCAL_EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LR,
                "global_learning_rate": GLOBAL_LR,
                "seed": SEED,
            }
            result_rows.append(row)

            # Free client memory
            del clients
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Write result file atomically after all settings for this method
        results_dir = os.path.join(args.output_dir, "results")
        if method == "scaffold":
            result_path = os.path.join(results_dir, "scaffold_result.json")
        else:
            result_path = os.path.join(results_dir, "fedavg_result.json")

        write_result_atomic(result_path, result_rows)
        print(f"\nResults written to {result_path}")

    print("\nExperiment complete.")


if __name__ == "__main__":
    main()
