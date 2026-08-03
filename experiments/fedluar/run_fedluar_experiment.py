#!/usr/bin/env python
"""
Experiment driver for FedLUAR vs FedAvg on FEMNIST with Dirichlet partitioning.

This script directly orchestrates federated learning without relying on the
APPFL agent/config YAML infrastructure. It manually creates the model, dataset,
trainer, aggregator, and runs the FL loop — producing result JSON files.
"""

import argparse
import json
import math
import os
import sys
import random
import tempfile
import time
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset as TorchDataset
from collections import OrderedDict

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="FedLUAR experiment driver")
parser.add_argument("--device", type=str, default="cpu")
parser.add_argument("--data-root", type=str, default="datasets")
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--spec-file", type=str, default=None)
parser.add_argument("--num_rounds", type=int, default=None)
parser.add_argument("--max-local-steps", type=int, default=None)
parser.add_argument("--dry-run-subset", type=int, default=None)
parser.add_argument("--dry-run-clients", type=int, default=None)
parser.add_argument("--method", type=str, default="both", choices=["proposed", "baseline", "both"])
parser.add_argument("--sweep-settings", type=str, default=None)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Resolve device
# ---------------------------------------------------------------------------
device = torch.device(args.device)

# ---------------------------------------------------------------------------
# Hyperparameters from experiment spec (EXACT values)
# ---------------------------------------------------------------------------
LEARNING_RATE = 0.01
BATCH_SIZE = 20
NUM_ROUNDS = args.num_rounds if args.num_rounds is not None else 200
NUM_CLIENTS = 128
CLIENTS_PER_ROUND = 32
LOCAL_STEPS = 20
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0001
SEED = args.seed
DELTA = 2  # number of layers to recycle for FedLUAR
DIRICHLET_ALPHA = 0.1
NUM_CLASSES = 62

# Apply dry-run overrides
if args.max_local_steps is not None:
    LOCAL_STEPS = min(LOCAL_STEPS, args.max_local_steps)

if args.dry_run_clients is not None:
    NUM_CLIENTS = min(NUM_CLIENTS, args.dry_run_clients)
    CLIENTS_PER_ROUND = min(CLIENTS_PER_ROUND, args.dry_run_clients)

# ---------------------------------------------------------------------------
# Seed everything
# ---------------------------------------------------------------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# ---------------------------------------------------------------------------
# CNN model (same architecture as examples/resources/model/cnn.py for FEMNIST)
# ---------------------------------------------------------------------------
class CNN(nn.Module):
    def __init__(self, num_channel, num_classes, num_pixel):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channel, 32, kernel_size=5, padding=0, stride=1, bias=True)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=0, stride=1, bias=True)
        self.maxpool = nn.MaxPool2d(kernel_size=(2, 2))
        self.act = nn.ReLU(inplace=False)
        X = num_pixel
        X = math.floor(1 + (X + 2 * 0 - 1 * (5 - 1) - 1) / 1)
        X = X / 2
        X = math.floor(1 + (X + 2 * 0 - 1 * (5 - 1) - 1) / 1)
        X = X / 2
        X = int(X)
        self.fc1 = nn.Linear(64 * X * X, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.maxpool(x)
        x = self.act(self.conv2(x))
        x = self.maxpool(x)
        x = torch.flatten(x, 1)
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x

# ---------------------------------------------------------------------------
# Simple Dataset wrapper
# ---------------------------------------------------------------------------
class SimpleDataset(TorchDataset):
    def __init__(self, data_input, data_label):
        self.data_input = data_input
        self.data_label = data_label

    def __len__(self):
        return len(self.data_label)

    def __getitem__(self, idx):
        return self.data_input[idx], self.data_label[idx]

# ---------------------------------------------------------------------------
# Load FEMNIST from HDF5
# ---------------------------------------------------------------------------
import h5py

def load_femnist_h5(data_root):
    """Load FEMNIST from HDF5 files, return (all_pixels, all_labels) as tensors."""
    train_h5_path = os.path.join(data_root, "FEMNIST", "fed_emnist_train.h5")
    test_h5_path = os.path.join(data_root, "FEMNIST", "fed_emnist_test.h5")

    if not os.path.exists(train_h5_path):
        raise FileNotFoundError(f"FEMNIST train HDF5 not found at {train_h5_path}. "
                                "Dataset must be pre-downloaded under --data-root.")
    if not os.path.exists(test_h5_path):
        raise FileNotFoundError(f"FEMNIST test HDF5 not found at {test_h5_path}. "
                                "Dataset must be pre-downloaded under --data-root.")

    def read_h5(path):
        pixels_list, labels_list = [], []
        with h5py.File(path, "r") as f:
            examples = f["examples"]
            for client_id in examples:
                px = examples[client_id]["pixels"][:]
                lb = examples[client_id]["label"][:]
                pixels_list.append(px)
                labels_list.append(lb)
        all_pixels = np.concatenate(pixels_list, axis=0)
        all_labels = np.concatenate(labels_list, axis=0)
        return all_pixels, all_labels

    train_pixels, train_labels = read_h5(train_h5_path)
    test_pixels, test_labels = read_h5(test_h5_path)

    # FEMNIST images are 28x28 grayscale
    # Reshape to (N, 1, 28, 28)
    if train_pixels.ndim == 2:
        train_pixels = train_pixels.reshape(-1, 28, 28)
    if test_pixels.ndim == 2:
        test_pixels = test_pixels.reshape(-1, 28, 28)

    train_x = torch.FloatTensor(train_pixels).unsqueeze(1)  # (N, 1, 28, 28)
    train_y = torch.LongTensor(train_labels.astype(np.int64))
    test_x = torch.FloatTensor(test_pixels).unsqueeze(1)
    test_y = torch.LongTensor(test_labels.astype(np.int64))

    return train_x, train_y, test_x, test_y

# ---------------------------------------------------------------------------
# Dirichlet non-IID partition
# ---------------------------------------------------------------------------
def dirichlet_partition(labels, num_clients, alpha, seed=42):
    """
    Partition dataset indices into num_clients shards using Dirichlet distribution.
    Returns list of index arrays, one per client.
    """
    rng = np.random.RandomState(seed)
    labels_np = labels.numpy() if isinstance(labels, torch.Tensor) else np.array(labels)
    num_classes = int(labels_np.max()) + 1
    n = len(labels_np)

    # Group indices by class
    class_indices = [np.where(labels_np == c)[0] for c in range(num_classes)]
    for c in range(num_classes):
        rng.shuffle(class_indices[c])

    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = class_indices[c]
        if len(idx_c) == 0:
            continue
        proportions = rng.dirichlet([alpha] * num_clients)
        # Balance proportions so each client gets at least something
        proportions = proportions / proportions.sum()
        splits = (proportions * len(idx_c)).astype(int)
        # Fix rounding
        diff = len(idx_c) - splits.sum()
        for i in range(abs(diff)):
            splits[i % num_clients] += 1 if diff > 0 else -1

        start = 0
        for i in range(num_clients):
            end = start + splits[i]
            client_indices[i].extend(idx_c[start:end].tolist())
            start = end

    # Shuffle each client's data
    for i in range(num_clients):
        rng.shuffle(client_indices[i])

    return client_indices

# ---------------------------------------------------------------------------
# Accuracy metric (same as framework's acc.py, returns percentage)
# ---------------------------------------------------------------------------
def accuracy_metric(y_true, y_pred):
    if len(y_pred.shape) == 1:
        y_pred = np.round(y_pred)
    else:
        y_pred = y_pred.argmax(axis=1)
    return 100.0 * np.sum(y_pred == y_true) / y_pred.shape[0]

# ---------------------------------------------------------------------------
# Evaluate model on test set
# ---------------------------------------------------------------------------
def evaluate(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    model.train()
    return 100.0 * correct / total if total > 0 else 0.0

# ---------------------------------------------------------------------------
# Count model parameters (for comm cost)
# ---------------------------------------------------------------------------
def count_param_bytes(state_dict):
    """Count total bytes of all tensors in a state_dict."""
    total = 0
    for k, v in state_dict.items():
        total += v.numel() * v.element_size()
    return total

# ---------------------------------------------------------------------------
# FedAvg aggregation (simple average of full models → updates)
# ---------------------------------------------------------------------------
def fedavg_aggregate(global_state, client_updates, layer_names):
    """Average client updates and apply to global state."""
    new_state = {}
    n = len(client_updates)
    for name in layer_names:
        avg_update = torch.zeros_like(global_state[name], dtype=torch.float32)
        for cu in client_updates:
            if name in cu:
                avg_update += cu[name].to(avg_update.device).float()
        avg_update /= n
        new_state[name] = global_state[name].float() + avg_update
    return new_state

# ---------------------------------------------------------------------------
# FedLUAR aggregation
# ---------------------------------------------------------------------------
class FedLUARAggregatorState:
    def __init__(self, layer_names, delta, eps=1e-10):
        self.layer_names = layer_names
        self.delta = delta
        self.eps = eps
        self.recycling_set = set()  # set of layer indices
        self.previous_global_update = {}

    def init_prev_update(self, global_state):
        for name in self.layer_names:
            self.previous_global_update[name] = torch.zeros_like(global_state[name], device='cpu')

    def aggregate(self, global_state, client_updates):
        """
        FedLUAR aggregation:
        1. Average fresh (non-recycled) layer updates
        2. Use previous global update for recycled layers
        3. Compose and apply
        4. Compute prioritization and select new recycling set
        """
        recycled_names = set()
        for idx in self.recycling_set:
            if idx < len(self.layer_names):
                recycled_names.add(self.layer_names[idx])

        n = len(client_updates)

        # Aggregate fresh updates
        aggregated_fresh = {}
        for name in self.layer_names:
            if name in recycled_names:
                continue
            avg = torch.zeros_like(global_state[name], dtype=torch.float32, device='cpu')
            count = 0
            for cu in client_updates:
                if name in cu:
                    avg += cu[name].cpu().float()
                    count += 1
            if count > 0:
                avg /= count
            aggregated_fresh[name] = avg

        # Extract recycled updates
        recycled_update = {}
        for name in recycled_names:
            recycled_update[name] = self.previous_global_update[name].clone()

        # Compose global update
        composed = {}
        for name in self.layer_names:
            if name in recycled_names:
                composed[name] = recycled_update[name]
            else:
                composed[name] = aggregated_fresh[name]

        # Apply global update
        new_state = {}
        for name in self.layer_names:
            new_state[name] = global_state[name].cpu().float() + composed[name].float()

        # Copy non-layer keys
        for name in global_state:
            if name not in new_state:
                new_state[name] = global_state[name].clone().cpu()

        # Store previous global update
        for name in self.layer_names:
            self.previous_global_update[name] = composed[name].clone()

        # Compute prioritization scores (eq1)
        scores = {}
        for name in self.layer_names:
            update_norm = torch.norm(composed[name].float()).item()
            weight_norm = torch.norm(new_state[name].float()).item()
            scores[name] = update_norm / (weight_norm + self.eps)

        # Compute sampling probabilities (eq2)
        inv_scores = {}
        for name in self.layer_names:
            inv_scores[name] = 1.0 / (scores[name] + self.eps)
        total_inv = sum(inv_scores.values())
        probs = []
        for name in self.layer_names:
            probs.append(inv_scores[name] / total_inv if total_inv > 0 else 1.0 / len(self.layer_names))

        # Select recycling layers
        n_layers = len(self.layer_names)
        delta = min(self.delta, n_layers)
        if delta > 0:
            probs_arr = np.array(probs, dtype=np.float64)
            probs_arr = probs_arr / probs_arr.sum()
            chosen = np.random.choice(n_layers, size=delta, replace=False, p=probs_arr)
            self.recycling_set = set(int(i) for i in chosen)
        else:
            self.recycling_set = set()

        return new_state

# ---------------------------------------------------------------------------
# Client local training
# ---------------------------------------------------------------------------
def client_train(model, train_data, train_labels, local_steps, lr, momentum, weight_decay, device, batch_size):
    """
    Perform local SGD training for `local_steps` steps.
    Returns the update dict (post - pre) on CPU.
    """
    model.to(device)
    model.train()

    # Snapshot pre-training state
    pre_state = {k: v.clone().detach().cpu() for k, v in model.state_dict().items()}

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    dataset = SimpleDataset(train_data, train_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    data_iter = iter(loader)

    for step in range(local_steps):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()

    # Compute update
    post_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    update = {}
    for k in post_state:
        update[k] = post_state[k].float() - pre_state[k].float()

    return update

# ---------------------------------------------------------------------------
# Run one method (FedAvg or FedLUAR)
# ---------------------------------------------------------------------------
def run_method(method_name, delta, global_model_init, client_datasets, test_loader,
               num_rounds, clients_per_round, local_steps, lr, momentum, weight_decay,
               batch_size, device, seed):
    """
    Run FL training loop.
    method_name: 'FedAvg' or 'FedLUAR'
    Returns: list of per-round test accuracies and total comm bytes
    """
    seed_everything(seed)

    # Deep copy initial model
    model = CNN(num_channel=1, num_classes=NUM_CLASSES, num_pixel=28)
    model.load_state_dict(copy.deepcopy(global_model_init))
    model.to(device)

    # Get layer names (float params only)
    layer_names = []
    for name, param in model.state_dict().items():
        if param.dtype in (torch.int32, torch.int64):
            continue
        layer_names.append(name)

    global_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

    # Setup aggregator state
    luar_state = None
    if method_name == "FedLUAR":
        luar_state = FedLUARAggregatorState(layer_names, delta=delta)
        luar_state.init_prev_update(global_state)

    num_clients = len(client_datasets)
    all_indices = list(range(num_clients))
    acc_trace = []
    total_comm_bytes = 0

    # Compute full model size in bytes for reference
    full_model_bytes = count_param_bytes(global_state)

    for rnd in range(num_rounds):
        # Select active clients
        active = random.sample(all_indices, min(clients_per_round, num_clients))

        # Determine which layer names are recycled (for FedLUAR comm cost)
        recycled_names = set()
        if luar_state is not None:
            for idx in luar_state.recycling_set:
                if idx < len(layer_names):
                    recycled_names.add(layer_names[idx])

        client_updates = []
        round_comm_bytes = 0

        for ci in active:
            train_x, train_y = client_datasets[ci]

            # Create a fresh copy of global model for this client
            client_model = CNN(num_channel=1, num_classes=NUM_CLASSES, num_pixel=28)
            client_model.load_state_dict(copy.deepcopy(global_state))

            update = client_train(
                client_model, train_x, train_y,
                local_steps, lr, momentum, weight_decay, device, batch_size
            )

            # For FedLUAR, remove recycled layers from update (comm savings)
            if method_name == "FedLUAR" and recycled_names:
                partial_update = {k: v for k, v in update.items() if k not in recycled_names}
                round_comm_bytes += count_param_bytes(partial_update)
                client_updates.append(partial_update)
            else:
                round_comm_bytes += count_param_bytes(update)
                client_updates.append(update)

            del client_model

        # Also count download: server -> each active client (full model)
        round_comm_bytes += full_model_bytes * len(active)

        total_comm_bytes += round_comm_bytes

        # Aggregate
        if method_name == "FedLUAR":
            global_state = luar_state.aggregate(global_state, client_updates)
        else:
            global_state = fedavg_aggregate(global_state, client_updates, layer_names)
            # Copy non-layer keys
            for name in model.state_dict():
                if name not in global_state:
                    global_state[name] = model.state_dict()[name].clone().cpu()

        # Load global state into model and evaluate
        model.load_state_dict({k: v.clone() for k, v in global_state.items()}, strict=False)
        model.to(device)
        test_acc = evaluate(model, test_loader, device)
        acc_trace.append(test_acc)

        print(f"[{method_name}] Round {rnd+1}/{num_rounds}  Test Acc: {test_acc:.2f}%  "
              f"Comm(round): {round_comm_bytes/1e6:.2f}MB  Comm(total): {total_comm_bytes/1e6:.2f}MB")

    return acc_trace, total_comm_bytes

# ---------------------------------------------------------------------------
# Write result file atomically
# ---------------------------------------------------------------------------
def write_result_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Device: {device}")
    print(f"Data root: {args.data_root}")
    print(f"Output dir: {args.output_dir}")
    print(f"Method: {args.method}")
    print(f"Rounds: {NUM_ROUNDS}, Clients: {NUM_CLIENTS}, Per-round: {CLIENTS_PER_ROUND}")
    print(f"Local steps: {LOCAL_STEPS}, LR: {LEARNING_RATE}, Batch: {BATCH_SIZE}")
    print(f"Delta (FedLUAR): {DELTA}")

    # ---- Load data ----
    print("Loading FEMNIST data...")
    train_x, train_y, test_x, test_y = load_femnist_h5(args.data_root)
    print(f"  Train: {train_x.shape}, Test: {test_x.shape}")
    print(f"  Train labels range: [{train_y.min().item()}, {train_y.max().item()}]")
    print(f"  Test labels range: [{test_y.min().item()}, {test_y.max().item()}]")

    # ---- Apply dry-run-subset ----
    if args.dry_run_subset is not None:
        n_train = min(args.dry_run_subset, len(train_x))
        n_test = min(args.dry_run_subset, len(test_x))
        train_x = train_x[:n_train]
        train_y = train_y[:n_train]
        test_x = test_x[:n_test]
        test_y = test_y[:n_test]
        print(f"  [dry-run] Subset train={n_train}, test={n_test}")

    # ---- Create test loader ----
    test_dataset = SimpleDataset(test_x, test_y)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # ---- Partition training data ----
    print(f"Partitioning data with Dirichlet alpha={DIRICHLET_ALPHA} into {NUM_CLIENTS} clients...")
    client_index_lists = dirichlet_partition(train_y, NUM_CLIENTS, DIRICHLET_ALPHA, seed=SEED)

    client_datasets = []
    for i in range(NUM_CLIENTS):
        indices = client_index_lists[i]
        if len(indices) == 0:
            # Give at least one sample to avoid empty clients
            indices = [0]
        cx = train_x[indices]
        cy = train_y[indices]
        client_datasets.append((cx, cy))

    print(f"  Client dataset sizes: min={min(len(c[1]) for c in client_datasets)}, "
          f"max={max(len(c[1]) for c in client_datasets)}, "
          f"mean={np.mean([len(c[1]) for c in client_datasets]):.1f}")

    # ---- Initialize global model ----
    seed_everything(SEED)
    init_model = CNN(num_channel=1, num_classes=NUM_CLASSES, num_pixel=28)
    init_state = copy.deepcopy(init_model.state_dict())

    # ---- Determine which methods to run ----
    methods_to_run = []
    if args.method in ("proposed", "both"):
        methods_to_run.append(("FedLUAR", DELTA))
    if args.method in ("baseline", "both"):
        methods_to_run.append(("FedAvg", 0))

    # Determine sweep settings
    sweep_settings = None
    if args.sweep_settings:
        sweep_settings = [s.strip() for s in args.sweep_settings.split(",")]

    results_dir = os.path.join(args.output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    for method_name, delta in methods_to_run:
        print(f"\n{'='*60}")
        print(f"Running {method_name} (delta={delta})")
        print(f"{'='*60}")

        acc_trace, total_comm_bytes = run_method(
            method_name=method_name,
            delta=delta,
            global_model_init=init_state,
            client_datasets=client_datasets,
            test_loader=test_loader,
            num_rounds=NUM_ROUNDS,
            clients_per_round=CLIENTS_PER_ROUND,
            local_steps=LOCAL_STEPS,
            lr=LEARNING_RATE,
            momentum=MOMENTUM,
            weight_decay=WEIGHT_DECAY,
            batch_size=BATCH_SIZE,
            device=device,
            seed=SEED,
        )

        final_acc = acc_trace[-1] if acc_trace else 0.0

        # Build result rows
        setting_value = method_name
        result_rows = []

        # Row for test_accuracy metric
        result_rows.append({
            "metric_spec_id": "test_accuracy",
            "method": method_name,
            "setting": setting_value,
            "primary_value": final_acc,
            "accuracy_unit": "percentage",
            "trace": acc_trace,
            "num_rounds": NUM_ROUNDS,
            "delta": delta,
            "seed": SEED,
        })

        # Row for comm_cost metric
        # Compute ratio to FedAvg comm cost: FedAvg sends full model each round
        # For FedAvg baseline, ratio = 1.0. For FedLUAR, compute actual ratio.
        # Full model bytes per param
        full_model_bytes = count_param_bytes(init_state)
        fedavg_total_comm = full_model_bytes * CLIENTS_PER_ROUND * NUM_ROUNDS * 2  # up + down
        comm_ratio = total_comm_bytes / fedavg_total_comm if fedavg_total_comm > 0 else 1.0

        result_rows.append({
            "metric_spec_id": "comm_cost",
            "method": method_name,
            "setting": setting_value,
            "primary_value": comm_ratio,
            "unit": "ratio_to_fedavg",
            "total_bytes": total_comm_bytes,
            "num_rounds": NUM_ROUNDS,
            "delta": delta,
            "seed": SEED,
        })

        # Write result file
        if method_name == "FedLUAR":
            result_path = os.path.join(results_dir, "fedluar_result.json")
        else:
            result_path = os.path.join(results_dir, "fedavg_result.json")

        write_result_atomic(result_path, result_rows)
        print(f"  -> Wrote {result_path}")
        print(f"  Final accuracy: {final_acc:.2f}%")
        print(f"  Comm cost ratio: {comm_ratio:.4f}")
        print(f"  Total comm bytes: {total_comm_bytes}")

    print("\nDone.")

if __name__ == "__main__":
    main()
