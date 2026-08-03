#!/usr/bin/env python
"""
Experiment driver for SCAFFOLD (Stochastic Controlled Averaging for Federated Learning).

Exercises Phase-3 components:
  - appfl.algorithm.aggregator.SCAFFOLDAggregator
  - appfl.algorithm.trainer.SCAFFOLDTrainer
  - examples/serial/scaffold_runtime.py :: run_scaffold (pattern reference)

Dataset: EMNIST ByClass (62 classes) from FEMNIST HDF5 files.
Model: Logistic regression (multinomial, 62 classes).
Partition: 0% similarity — 100% sorted by label among 100 clients.
Sweep: local_epochs in {1, 5, 10, 20}.
Baseline: FedAvg (same setup but VanillaTrainer + FedAvgAggregator, no control variates).
"""

import os
import sys
import json
import copy
import math
import random
import tempfile
import argparse
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset, DataLoader
import h5py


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
# Seed
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Minimal logger that satisfies VanillaTrainer's self.logger calls
# ---------------------------------------------------------------------------
class _MinimalLogger:
    def log_title(self, title):
        pass

    def set_title(self, title):
        pass

    def log_content(self, content):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass


# ---------------------------------------------------------------------------
# Accuracy metric compatible with VanillaTrainer
# ---------------------------------------------------------------------------
def accuracy_metric(y_true, y_pred):
    """y_true: (N,) or (N,d), y_pred: (N, D) logits or (N,) predictions."""
    if len(y_pred.shape) == 1:
        y_pred = np.round(y_pred)
    else:
        y_pred = y_pred.argmax(axis=1)
    return 100.0 * np.sum(y_pred == y_true) / y_pred.shape[0]


# ---------------------------------------------------------------------------
# Model: Logistic Regression for EMNIST (62 classes)
# ---------------------------------------------------------------------------
class LogisticRegression(nn.Module):
    """Multinomial logistic regression: flatten 28x28 -> 784, then linear -> 62."""
    def __init__(self, input_dim=784, num_classes=62):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.linear(x)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
class ClientDataset(TorchDataset):
    """Simple dataset wrapping tensors."""
    def __init__(self, data, targets):
        self.data = data
        self.targets = targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


def load_femnist_h5(data_root):
    """Load FEMNIST data from HDF5 files and return combined arrays."""
    train_h5_path = os.path.join(data_root, "FEMNIST", "fed_emnist_train.h5")
    test_h5_path = os.path.join(data_root, "FEMNIST", "fed_emnist_test.h5")

    if not os.path.exists(train_h5_path):
        raise FileNotFoundError(
            f"FEMNIST train HDF5 not found at {train_h5_path}. "
            "Ensure the dataset is available under --data-root."
        )
    if not os.path.exists(test_h5_path):
        raise FileNotFoundError(
            f"FEMNIST test HDF5 not found at {test_h5_path}. "
            "Ensure the dataset is available under --data-root."
        )

    train_pixels, train_labels = [], []
    with h5py.File(train_h5_path, "r") as f:
        examples = f["examples"]
        for cid in examples.keys():
            train_pixels.append(examples[cid]["pixels"][:])
            train_labels.append(examples[cid]["label"][:])
    train_pixels = np.concatenate(train_pixels, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)

    test_pixels, test_labels = [], []
    with h5py.File(test_h5_path, "r") as f:
        examples = f["examples"]
        for cid in examples.keys():
            test_pixels.append(examples[cid]["pixels"][:])
            test_labels.append(examples[cid]["label"][:])
    test_pixels = np.concatenate(test_pixels, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)

    return train_pixels, train_labels, test_pixels, test_labels


def _to_image_tensor(pixels):
    """Convert pixel array to [N, 1, 28, 28] float tensor."""
    t = torch.FloatTensor(pixels)
    if t.dim() == 2:
        # [N, 784] -> [N, 1, 28, 28]
        t = t.view(-1, 1, 28, 28)
    elif t.dim() == 3:
        # [N, 28, 28] -> [N, 1, 28, 28]
        t = t.unsqueeze(1)
    return t


def partition_sorted_by_label(train_pixels, train_labels, num_clients,
                              dry_run_subset=None):
    """
    Partition data among clients with 0% similarity (100% sorted by label).
    Sort all training data by label, then split into num_clients equal-sized shards.
    """
    if dry_run_subset is not None:
        indices = np.random.permutation(len(train_labels))[:dry_run_subset]
        train_pixels = train_pixels[indices]
        train_labels = train_labels[indices]

    sorted_indices = np.argsort(train_labels, kind='stable')
    train_pixels = train_pixels[sorted_indices]
    train_labels = train_labels[sorted_indices]

    total = len(train_labels)
    shard_size = total // num_clients
    client_datasets = []
    for i in range(num_clients):
        start = i * shard_size
        end = start + shard_size if i < num_clients - 1 else total
        px = _to_image_tensor(train_pixels[start:end])
        lb = torch.LongTensor(train_labels[start:end].astype(np.int64))
        client_datasets.append(ClientDataset(px, lb))

    return client_datasets


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(model, test_dataset, device, batch_size=256):
    """Evaluate model on test dataset, return accuracy in [0, 100]."""
    model.eval()
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            target = target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    model.train()
    if total == 0:
        return 0.0
    return 100.0 * correct / total


# ---------------------------------------------------------------------------
# Import Phase-3 components
# ---------------------------------------------------------------------------
def import_scaffold_components():
    from appfl.algorithm.aggregator import SCAFFOLDAggregator
    from appfl.algorithm.trainer import SCAFFOLDTrainer
    return SCAFFOLDAggregator, SCAFFOLDTrainer


def import_fedavg_components():
    from appfl.algorithm.aggregator import FedAvgAggregator
    from appfl.algorithm.trainer import VanillaTrainer
    return FedAvgAggregator, VanillaTrainer


# ---------------------------------------------------------------------------
# Training loop: SCAFFOLD
# ---------------------------------------------------------------------------
def run_scaffold_training(
    model_init_state, client_datasets, test_dataset,
    num_rounds, local_epochs, steps_per_epoch, lr, global_lr,
    num_clients, clients_per_round, batch_size_fraction,
    device, seed, max_local_steps=None, target_accuracy=50.0,
):
    """
    Run SCAFFOLD training using Phase-3 SCAFFOLDAggregator and SCAFFOLDTrainer.
    """
    SCAFFOLDAggregator, SCAFFOLDTrainer = import_scaffold_components()
    from omegaconf import OmegaConf

    set_seed(seed)

    # Actual local steps per round
    actual_local_steps = steps_per_epoch * local_epochs
    actual_local_epochs = local_epochs
    if max_local_steps is not None:
        actual_local_steps = min(actual_local_steps, max_local_steps)
        actual_local_epochs = min(actual_local_epochs, max_local_steps)

    # Create aggregator model and aggregator
    agg_model = LogisticRegression(input_dim=784, num_classes=62).to(device)
    agg_model.load_state_dict(model_init_state)

    agg_config = OmegaConf.create({
        "eta_g": global_lr,
        "global_learning_rate": global_lr,
        "num_clients_total": num_clients,
    })
    aggregator = SCAFFOLDAggregator(
        model=agg_model,
        aggregator_configs=agg_config,
        logger=_MinimalLogger(),
    )

    # Create persistent per-client trainers
    logger = _MinimalLogger()
    trainers = []
    for i in range(num_clients):
        client_ds = client_datasets[i]
        client_batch_size = max(1, round(batch_size_fraction * len(client_ds)))

        train_config = OmegaConf.create({
            "mode": "step",
            "num_local_steps": actual_local_steps,
            "num_local_epochs": actual_local_epochs,
            "optim": "SGD",
            "optim_args": {"lr": lr},
            "do_validation": False,
            "do_pre_validation": False,
            "train_batch_size": client_batch_size,
            "val_batch_size": 64,
            "train_data_shuffle": True,
            "val_data_shuffle": False,
            "device": str(device),
            "clip_grad": False,
            "use_dp": False,
        })

        trainer_model = LogisticRegression(input_dim=784, num_classes=62).to(device)
        loss_fn = nn.CrossEntropyLoss().to(device)

        trainer = SCAFFOLDTrainer(
            model=trainer_model,
            loss_fn=loss_fn,
            metric=accuracy_metric,
            train_dataset=client_ds,
            val_dataset=None,
            train_configs=train_config,
            logger=logger,
        )
        trainers.append(trainer)

    # Training loop
    accuracy_trace = []
    target_round = None
    all_client_indices = list(range(num_clients))

    for round_idx in range(num_rounds):
        active_indices = random.sample(
            all_client_indices, min(clients_per_round, num_clients)
        )

        # Get global params + server control variate from aggregator
        params, metadata = aggregator.get_parameters()
        params = {k: v.to(device) for k, v in params.items()}
        if "server_control_variate" in metadata:
            metadata["server_control_variate"] = {
                k: v.to(device)
                for k, v in metadata["server_control_variate"].items()
            }
        global_params_and_meta = (params, metadata)

        # Active clients: load, train, collect
        local_models = {}
        for idx in active_indices:
            trainer = trainers[idx]
            trainer.load_parameters(global_params_and_meta)
            trainer.train()
            result = trainer.get_parameters()
            if isinstance(result, tuple):
                local_model = result[0]
            else:
                local_model = result
            local_model = {k: v.to(device) for k, v in local_model.items()}
            local_models[f"Client{idx + 1}"] = local_model

        # Aggregate
        aggregator.aggregate(local_models)

        # Evaluate
        eval_model = LogisticRegression(input_dim=784, num_classes=62).to(device)
        gp = aggregator.get_parameters()[0]
        gp = {k: v.to(device) for k, v in gp.items()}
        eval_model.load_state_dict(gp)
        acc = evaluate_model(eval_model, test_dataset, device)
        accuracy_trace.append(acc)

        print(f"  [SCAFFOLD] Round {round_idx + 1}/{num_rounds} — "
              f"Test Accuracy: {acc:.2f}%")

        if target_accuracy is not None and acc >= target_accuracy and target_round is None:
            target_round = round_idx + 1
            print(f"  [SCAFFOLD] Target {target_accuracy}% reached at round {target_round}")
            break

    return accuracy_trace, target_round


# ---------------------------------------------------------------------------
# Training loop: FedAvg (baseline)
# ---------------------------------------------------------------------------
def run_fedavg_training(
    model_init_state, client_datasets, test_dataset,
    num_rounds, local_epochs, steps_per_epoch, lr, global_lr,
    num_clients, clients_per_round, batch_size_fraction,
    device, seed, max_local_steps=None, target_accuracy=50.0,
):
    """
    Run FedAvg training using framework's FedAvgAggregator and VanillaTrainer.
    """
    FedAvgAggregator, VanillaTrainer = import_fedavg_components()
    from omegaconf import OmegaConf

    set_seed(seed)

    actual_local_steps = steps_per_epoch * local_epochs
    actual_local_epochs = local_epochs
    if max_local_steps is not None:
        actual_local_steps = min(actual_local_steps, max_local_steps)
        actual_local_epochs = min(actual_local_epochs, max_local_steps)

    agg_model = LogisticRegression(input_dim=784, num_classes=62).to(device)
    agg_model.load_state_dict(model_init_state)

    agg_config = OmegaConf.create({
        "client_weights_mode": "equal",
    })
    aggregator = FedAvgAggregator(
        model=agg_model,
        aggregator_configs=agg_config,
        logger=_MinimalLogger(),
    )

    logger = _MinimalLogger()
    trainers = []
    for i in range(num_clients):
        client_ds = client_datasets[i]
        client_batch_size = max(1, round(batch_size_fraction * len(client_ds)))

        train_config = OmegaConf.create({
            "mode": "step",
            "num_local_steps": actual_local_steps,
            "num_local_epochs": actual_local_epochs,
            "optim": "SGD",
            "optim_args": {"lr": lr},
            "do_validation": False,
            "do_pre_validation": False,
            "train_batch_size": client_batch_size,
            "val_batch_size": 64,
            "train_data_shuffle": True,
            "val_data_shuffle": False,
            "device": str(device),
            "clip_grad": False,
            "use_dp": False,
        })

        trainer_model = LogisticRegression(input_dim=784, num_classes=62).to(device)
        loss_fn = nn.CrossEntropyLoss().to(device)

        trainer = VanillaTrainer(
            model=trainer_model,
            loss_fn=loss_fn,
            metric=accuracy_metric,
            train_dataset=client_ds,
            val_dataset=None,
            train_configs=train_config,
            logger=logger,
        )
        trainers.append(trainer)

    accuracy_trace = []
    target_round = None
    all_client_indices = list(range(num_clients))

    for round_idx in range(num_rounds):
        active_indices = random.sample(
            all_client_indices, min(clients_per_round, num_clients)
        )

        # Get global params
        global_params = aggregator.get_parameters()
        if isinstance(global_params, tuple):
            global_params = global_params[0]
        global_params = {k: v.to(device) for k, v in global_params.items()}

        local_models = {}
        for idx in active_indices:
            trainer = trainers[idx]
            trainer.load_parameters(global_params)
            trainer.train()
            result = trainer.get_parameters()
            if isinstance(result, tuple):
                local_model = result[0]
            else:
                local_model = result
            local_model = {k: v.to(device) for k, v in local_model.items()}
            local_models[f"Client{idx + 1}"] = local_model

        aggregator.aggregate(local_models)

        eval_model = LogisticRegression(input_dim=784, num_classes=62).to(device)
        gp = aggregator.get_parameters()
        if isinstance(gp, tuple):
            gp = gp[0]
        gp = {k: v.to(device) for k, v in gp.items()}
        eval_model.load_state_dict(gp)
        acc = evaluate_model(eval_model, test_dataset, device)
        accuracy_trace.append(acc)

        print(f"  [FedAvg] Round {round_idx + 1}/{num_rounds} — "
              f"Test Accuracy: {acc:.2f}%")

        if target_accuracy is not None and acc >= target_accuracy and target_round is None:
            target_round = round_idx + 1
            print(f"  [FedAvg] Target {target_accuracy}% reached at round {target_round}")
            break

    return accuracy_trace, target_round


# ---------------------------------------------------------------------------
# Result writing (atomic)
# ---------------------------------------------------------------------------
def write_result_atomic(filepath, result_data):
    """Write result JSON atomically (write to temp, then rename)."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=os.path.dirname(filepath), suffix=".tmp", prefix=".result_"
    )
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(result_data, f, indent=2)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def build_result_rows(method_name, sweep_setting, accuracy_trace, target_round,
                      target_accuracy, local_epochs):
    """Build result rows for rounds_to_target_accuracy metric."""
    rows = []

    if target_round is not None:
        row = {
            "method": method_name,
            "metric_spec_id": "rounds_to_target_accuracy",
            "primary_value": target_round,
            "not_reached": False,
            "accuracy_unit": "percentage",
            "target_value": target_accuracy,
            "target_metric": "test_accuracy",
            "trace": accuracy_trace,
            "sweep_setting": sweep_setting,
            "local_epochs": local_epochs,
            "num_rounds_run": len(accuracy_trace),
        }
    else:
        row = {
            "method": method_name,
            "metric_spec_id": "rounds_to_target_accuracy",
            "primary_value": None,
            "not_reached": True,
            "accuracy_unit": "percentage",
            "target_value": target_accuracy,
            "target_metric": "test_accuracy",
            "trace": accuracy_trace,
            "sweep_setting": sweep_setting,
            "local_epochs": local_epochs,
            "num_rounds_run": len(accuracy_trace),
        }
    rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    device = torch.device(args.device)
    set_seed(args.seed)

    # Load spec if provided
    spec = None
    if args.spec_file and os.path.exists(args.spec_file):
        with open(args.spec_file, "r") as f:
            spec = json.load(f)

    # --- Experiment parameters (exact hyperparameters) ---
    num_clients = 100
    clients_per_round = 20
    num_rounds = 1000
    steps_per_epoch = 5
    lr = 0.1
    global_lr = 1.0
    batch_size_fraction = 0.2
    target_accuracy = 50.0
    seed = args.seed

    # Override from spec if available
    if spec:
        ee = spec.get("easiest_experiment", {})
        num_clients = ee.get("num_clients", num_clients)
        clients_per_round = ee.get("clients_per_round", clients_per_round)
        num_rounds = ee.get("num_rounds", num_rounds)
        steps_per_epoch = ee.get("steps_per_epoch", steps_per_epoch)
        lr = ee.get("learning_rate", lr)
        global_lr = ee.get("global_learning_rate", global_lr)
        batch_size_fraction = ee.get("batch_size_fraction", batch_size_fraction)
        target_accuracy = ee.get("target_value", target_accuracy)

    # Override from CLI
    if args.num_rounds is not None:
        num_rounds = args.num_rounds
    if args.dry_run_clients is not None:
        num_clients = min(num_clients, args.dry_run_clients)
        clients_per_round = min(clients_per_round, args.dry_run_clients)

    # Sweep settings
    default_sweep = [
        {"local_epochs": 1, "derived_local_steps": 5, "similarity": "0%"},
        {"local_epochs": 5, "derived_local_steps": 25, "similarity": "0%"},
        {"local_epochs": 10, "derived_local_steps": 50, "similarity": "0%"},
        {"local_epochs": 20, "derived_local_steps": 100, "similarity": "0%"},
    ]
    if spec and "sweep" in spec:
        default_sweep = spec["sweep"].get("settings", default_sweep)

    # Filter sweep settings if --sweep-settings provided
    if args.sweep_settings:
        requested = [s.strip() for s in args.sweep_settings.split(",")]
        filtered = []
        for setting in default_sweep:
            le = str(setting.get("local_epochs", ""))
            if le in requested:
                filtered.append(setting)
        if filtered:
            default_sweep = filtered

    # --- Load data ---
    print("Loading FEMNIST data...")
    train_pixels, train_labels, test_pixels, test_labels = load_femnist_h5(
        args.data_root
    )
    print(f"  Train: {train_pixels.shape}, Test: {test_pixels.shape}")
    print(f"  Labels range: {train_labels.min()} - {train_labels.max()}")

    # Build test dataset
    tp = _to_image_tensor(test_pixels)
    tl = torch.LongTensor(test_labels.astype(np.int64))

    if args.dry_run_subset is not None:
        test_sub = min(args.dry_run_subset, len(tl))
        tp = tp[:test_sub]
        tl = tl[:test_sub]

    test_dataset = ClientDataset(tp, tl)

    # Partition training data
    print(f"Partitioning training data among {num_clients} clients "
          f"(sorted by label, 0% similarity)...")
    client_datasets = partition_sorted_by_label(
        train_pixels, train_labels, num_clients,
        dry_run_subset=args.dry_run_subset,
    )
    print(f"  Client 0 dataset size: {len(client_datasets[0])}")

    # Create initial model state (shared for fair comparison)
    init_model = LogisticRegression(input_dim=784, num_classes=62).to(device)
    model_init_state = {k: v.clone() for k, v in init_model.state_dict().items()}

    # --- Determine methods to run ---
    methods = []
    if args.method in ("proposed", "both"):
        methods.append("scaffold")
    if args.method in ("baseline", "both"):
        methods.append("fedavg")

    # --- Run experiments ---
    results_dir = os.path.join(args.output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    for method in methods:
        print(f"\n{'='*60}")
        print(f"Running method: {method.upper()}")
        print(f"{'='*60}")

        all_rows = []

        for setting in default_sweep:
            local_epochs = setting["local_epochs"]
            derived_local_steps = setting.get(
                "derived_local_steps", steps_per_epoch * local_epochs
            )

            print(f"\n--- Sweep: local_epochs={local_epochs}, "
                  f"derived_local_steps={derived_local_steps} ---")

            # Reset seed for each setting for reproducibility
            set_seed(seed)
            init_state = {k: v.clone().to(device) for k, v in model_init_state.items()}

            if method == "scaffold":
                accuracy_trace, target_round = run_scaffold_training(
                    model_init_state=init_state,
                    client_datasets=client_datasets,
                    test_dataset=test_dataset,
                    num_rounds=num_rounds,
                    local_epochs=local_epochs,
                    steps_per_epoch=steps_per_epoch,
                    lr=lr,
                    global_lr=global_lr,
                    num_clients=num_clients,
                    clients_per_round=clients_per_round,
                    batch_size_fraction=batch_size_fraction,
                    device=device,
                    seed=seed,
                    max_local_steps=args.max_local_steps,
                    target_accuracy=target_accuracy,
                )
            else:
                accuracy_trace, target_round = run_fedavg_training(
                    model_init_state=init_state,
                    client_datasets=client_datasets,
                    test_dataset=test_dataset,
                    num_rounds=num_rounds,
                    local_epochs=local_epochs,
                    steps_per_epoch=steps_per_epoch,
                    lr=lr,
                    global_lr=global_lr,
                    num_clients=num_clients,
                    clients_per_round=clients_per_round,
                    batch_size_fraction=batch_size_fraction,
                    device=device,
                    seed=seed,
                    max_local_steps=args.max_local_steps,
                    target_accuracy=target_accuracy,
                )

            sweep_label = f"local_epochs={local_epochs}"
            method_name = "SCAFFOLD" if method == "scaffold" else "FedAvg"
            rows = build_result_rows(
                method_name=method_name,
                sweep_setting=sweep_label,
                accuracy_trace=accuracy_trace,
                target_round=target_round,
                target_accuracy=target_accuracy,
                local_epochs=local_epochs,
            )
            all_rows.extend(rows)

            # Write incrementally after each setting
            result_file = os.path.join(
                results_dir,
                "scaffold_result.json" if method == "scaffold"
                else "fedavg_result.json",
            )
            write_result_atomic(result_file, all_rows)
            print(f"  Results written to {result_file}")

    print("\nExperiment complete.")


if __name__ == "__main__":
    main()
