#!/usr/bin/env python
"""
Experiment driver for FedLUAR on FEMNIST with CNN.

Sweep variable: delta (number of recycled layers).
  - delta=0 degenerates FedLUAR to FedAvg (baseline).
  - delta=2 is the proposed FedLUAR setting.

CLI flags (set by the deterministic runtime):
  --device, --output_dir, --spec-file, --seed, --num_rounds,
  --dry-run-subset, --method {proposed,baseline,both}, --sweep-settings
"""

import argparse
import copy
import json
import math
import os
import sys
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from omegaconf import DictConfig, OmegaConf

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FRAMEWORK_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "libraries", "appfl")
)
# Ensure framework src is importable
_src = os.path.join(FRAMEWORK_ROOT, "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

# Also add examples dir so fedluar_runtime can be imported
_examples = os.path.join(FRAMEWORK_ROOT, "examples")
if _examples not in sys.path:
    sys.path.insert(0, _examples)

DATA_DIR = os.environ.get(
    "DATA_DIR",
    os.path.join(FRAMEWORK_ROOT, "datasets", "RawData"),
)

# ---------------------------------------------------------------------------
# Imports from APPFL
# ---------------------------------------------------------------------------
from serial.fedluar_runtime import run_fedluar  # noqa: E402

# ---------------------------------------------------------------------------
# CNN model for FEMNIST (62 classes, 28x28 grayscale)
# ---------------------------------------------------------------------------
class FemnistCNN(nn.Module):
    """Simple CNN for FEMNIST (62-class), following the paper's CNN spec."""
    def __init__(self, num_classes: int = 62):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 2048)
        self.fc2 = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ---------------------------------------------------------------------------
# FEMNIST dataset loading from HDF5
# ---------------------------------------------------------------------------
class FemnistClientDataset(Dataset):
    """Dataset for a single FEMNIST client loaded from HDF5."""
    def __init__(self, pixels, labels):
        # pixels: np array (N, 784) or (N, 28, 28), labels: np array (N,)
        self.pixels = torch.tensor(pixels, dtype=torch.float32)
        if self.pixels.ndim == 2:
            side = int(math.sqrt(self.pixels.shape[1]))
            self.pixels = self.pixels.view(-1, 1, side, side)
        elif self.pixels.ndim == 3:
            self.pixels = self.pixels.unsqueeze(1)  # (N,1,28,28)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.pixels[idx], self.labels[idx]


def load_femnist_from_h5(data_dir, max_clients=None):
    """
    Load FEMNIST from HDF5 files.
    Returns (train_datasets_by_writer, test_dataset).
    """
    import h5py

    train_path = os.path.join(data_dir, "FEMNIST", "fed_emnist_train.h5")
    test_path = os.path.join(data_dir, "FEMNIST", "fed_emnist_test.h5")

    # Also check the datasets dir directly
    if not os.path.exists(train_path):
        alt = os.path.join(
            os.path.dirname(os.path.dirname(data_dir)),
            "datasets", "FEMNIST", "fed_emnist_train.h5",
        )
        if os.path.exists(alt):
            train_path = alt
            test_path = os.path.join(
                os.path.dirname(alt), "fed_emnist_test.h5"
            )
    # Also check the canonical dataset location
    if not os.path.exists(train_path):
        canon = "/home/sungminkang/ANL/FedPort/datasets/FEMNIST/fed_emnist_train.h5"
        if os.path.exists(canon):
            train_path = canon
            test_path = "/home/sungminkang/ANL/FedPort/datasets/FEMNIST/fed_emnist_test.h5"

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"FEMNIST train HDF5 not found. Searched: {train_path}"
        )

    # Load training data per writer
    train_datasets = []
    with h5py.File(train_path, "r") as f:
        examples = f["examples"]
        client_ids = sorted(examples.keys())
        if max_clients is not None:
            client_ids = client_ids[:max_clients]
        for cid in client_ids:
            px = np.array(examples[cid]["pixels"])
            lb = np.array(examples[cid]["label"])
            train_datasets.append(FemnistClientDataset(px, lb))

    # Load test data (pool all writers)
    all_test_px = []
    all_test_lb = []
    if os.path.exists(test_path):
        with h5py.File(test_path, "r") as f:
            examples = f["examples"]
            for cid in sorted(examples.keys()):
                all_test_px.append(np.array(examples[cid]["pixels"]))
                all_test_lb.append(np.array(examples[cid]["label"]))
    if all_test_px:
        test_dataset = FemnistClientDataset(
            np.concatenate(all_test_px), np.concatenate(all_test_lb)
        )
    else:
        test_dataset = None

    return train_datasets, test_dataset


def partition_dirichlet(dataset, num_clients, alpha, seed):
    """
    Partition a flat dataset into num_clients shards using Dirichlet.
    Returns list of Subset datasets.
    """
    rng = np.random.RandomState(seed)
    labels = []
    for i in range(len(dataset)):
        _, lbl = dataset[i]
        labels.append(int(lbl) if isinstance(lbl, (int, float, np.integer)) else lbl.item())
    labels = np.array(labels)
    num_classes = int(labels.max()) + 1
    client_indices = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet([alpha] * num_clients)
        # Split indices according to proportions
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)
        splits = np.clip(splits, 0, len(idx_c))
        prev = 0
        for k in range(num_clients):
            end = splits[k]
            client_indices[k].extend(idx_c[prev:end].tolist())
            prev = end
    return [Subset(dataset, idxs) for idxs in client_indices]


def repartition_writer_datasets(writer_datasets, num_clients, alpha, seed):
    """
    Pool all writer datasets and repartition via Dirichlet into num_clients shards.
    """
    all_pixels = []
    all_labels = []
    for ds in writer_datasets:
        for i in range(len(ds)):
            px, lb = ds[i]
            all_pixels.append(px)
            all_labels.append(lb)

    class PooledDataset(Dataset):
        def __init__(self, pixels, labels):
            self.pixels = pixels
            self.labels = labels
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            return self.pixels[idx], self.labels[idx]

    pooled = PooledDataset(all_pixels, all_labels)
    return partition_dirichlet(pooled, num_clients, alpha, seed)


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------
def evaluate_model(model, test_dataset, device, batch_size=256):
    """Evaluate model accuracy on test_dataset. Returns accuracy in [0,100]."""
    if test_dataset is None or len(test_dataset) == 0:
        return 0.0
    model.eval()
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            x, y = batch
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------
def run_experiment(
    delta: int,
    num_clients: int,
    clients_per_round: int,
    num_rounds: int,
    local_steps: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    train_datasets,
    test_dataset,
    dry_run_subset: bool = False,
):
    """
    Run one FedLUAR experiment with a given delta.
    Returns dict with per-round accuracy trace and final accuracy.
    """
    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Possibly subset for dry run
    actual_rounds = num_rounds
    actual_num_clients = num_clients
    actual_clients_per_round = clients_per_round
    actual_train_datasets = train_datasets

    if dry_run_subset:
        actual_rounds = min(2, num_rounds)
        actual_num_clients = min(4, num_clients)
        actual_clients_per_round = min(2, actual_num_clients)
        actual_train_datasets = train_datasets[:actual_num_clients]

    # Build model
    model = FemnistCNN(num_classes=62).to(device)
    loss_fn = nn.CrossEntropyLoss()

    # Metric function
    def accuracy_metric(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_pred.ndim > 1:
            y_pred = np.argmax(y_pred, axis=-1)
        return float(np.mean(y_true == y_pred))

    # Trainer configs
    trainer_cfg = DictConfig({
        "mode": "step",
        "num_local_steps": local_steps,
        "optim": "SGD",
        "optim_args": {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
        },
        "device": str(device),
        "train_batch_size": batch_size,
        "train_data_shuffle": True,
        "optimize_memory": False,
    })

    # Aggregator configs
    aggregator_cfg = DictConfig({
        "delta": delta,
        "client_weights_mode": "equal",
    })

    # We need per-round evaluation, so we'll run a custom loop
    # using the same components as run_fedluar but with eval callbacks.
    from appfl.algorithm.aggregator import FedLUARAggregator
    from appfl.algorithm.trainer import FedLUARTrainer
    from appfl.algorithm.scheduler import SyncScheduler

    class _Logger:
        def info(self, msg): pass
        def log_title(self, t): pass
        def set_title(self, t): pass
        def log_content(self, c): pass
        def warning(self, m): pass
        def error(self, m): pass

    logger = _Logger()

    # Create aggregator
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=aggregator_cfg,
        logger=logger,
    )

    # Create scheduler
    scheduler_configs = DictConfig({"num_clients": actual_clients_per_round})
    scheduler = SyncScheduler(
        scheduler_configs=scheduler_configs,
        aggregator=aggregator,
        logger=logger,
    )

    # Create N client trainers
    trainers = []
    for i in range(actual_num_clients):
        client_model = copy.deepcopy(model)
        trainer = FedLUARTrainer(
            model=client_model,
            loss_fn=copy.deepcopy(loss_fn),
            metric=accuracy_metric,
            train_dataset=actual_train_datasets[i],
            val_dataset=None,
            train_configs=trainer_cfg,
            logger=logger,
        )
        trainers.append(trainer)

    # Set sample sizes
    for i in range(actual_num_clients):
        aggregator.set_client_sample_size(i, len(trainers[i].train_dataset))

    # Training loop with per-round evaluation
    accuracy_trace = []
    rng = random.Random(seed)

    for round_t in range(actual_rounds):
        t0 = time.time()

        # Sample active clients
        all_ids = list(range(actual_num_clients))
        active_ids = rng.sample(all_ids, min(actual_clients_per_round, actual_num_clients))

        scheduler.num_clients = len(active_ids)

        # Get global params
        global_params = scheduler.get_parameters(serial_run=True)

        # Train active clients
        for cid in active_ids:
            trainer = trainers[cid]
            aggregator.set_client_sample_size(cid, len(trainer.train_dataset))
            trainer.load_parameters(global_params)
            trainer.train(round=round_t)
            local_update = trainer.get_parameters()
            scheduler.schedule(cid, local_update)

        # Evaluate global model
        eval_state = aggregator.get_parameters()
        if isinstance(eval_state, tuple):
            eval_state = eval_state[0]
        eval_model = FemnistCNN(num_classes=62).to(device)
        eval_model.load_state_dict(eval_state)
        acc = evaluate_model(eval_model, test_dataset, device)
        accuracy_trace.append(acc)
        del eval_model

        elapsed = time.time() - t0
        print(f"  Round {round_t+1}/{actual_rounds} | "
              f"delta={delta} | acc={acc:.2f}% | time={elapsed:.1f}s")

    final_accuracy = accuracy_trace[-1] if accuracy_trace else 0.0

    return {
        "final_accuracy": final_accuracy,
        "accuracy_trace": accuracy_trace,
        "num_rounds_completed": len(accuracy_trace),
    }


# ---------------------------------------------------------------------------
# Result construction helpers
# ---------------------------------------------------------------------------
def build_result_row(
    method_name: str,
    delta: int,
    run_output: dict,
    spec: dict,
    seed: int,
    num_rounds: int,
):
    """Build one MetricSpec-valid result row."""
    ms = spec["easiest_experiment"]["metric_spec"]
    row = {
        "method": method_name,
        "dataset": spec["easiest_experiment"]["dataset"],
        "model": spec["easiest_experiment"]["model"],
        "metric_id": ms["id"],
        "metric_family": ms["family"],
        "metric_direction": ms["direction"],
        "accuracy_unit": "percentage",
        "primary_value": run_output["final_accuracy"],
        "accuracy_trace": run_output["accuracy_trace"],
        "num_rounds": run_output["num_rounds_completed"],
        "seed": seed,
        "sweep_variable": "delta",
        "sweep_value": delta,
        "hyperparameters": {
            "delta": delta,
            "num_clients": spec["easiest_experiment"]["num_clients"],
            "clients_per_round": spec["easiest_experiment"]["clients_per_round"],
            "local_steps": spec["easiest_experiment"]["local_steps"],
            "batch_size": spec["easiest_experiment"]["batch_size"],
            "lr": spec["easiest_experiment"]["learning_rate"],
            "momentum": spec["easiest_experiment"]["momentum"],
            "weight_decay": spec["easiest_experiment"]["weight_decay"],
            "partition": spec["easiest_experiment"]["partition"],
        },
    }

    # Target metric handling
    target_val = spec["easiest_experiment"].get("target_value")
    if target_val is not None:
        target_val = float(target_val)
        reached = run_output["final_accuracy"] >= target_val
        # Find round where target was first reached
        round_reached = None
        for i, a in enumerate(run_output["accuracy_trace"]):
            if a >= target_val:
                round_reached = i + 1
                break
        row["target_value"] = target_val
        row["target_metric_trace"] = run_output["accuracy_trace"]
        if reached:
            row["not_reached"] = False
            row["rounds_to_target"] = round_reached
        else:
            row["not_reached"] = True
            row["primary_value"] = None
    return row


def write_result_file(path, rows):
    """Atomically write result JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rows, f, indent=2)
    os.replace(tmp, path)
    print(f"Wrote result: {path}")


# ---------------------------------------------------------------------------
# CLI + main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="FedLUAR experiment driver")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--output_dir", type=str,
                   default=os.path.dirname(os.path.abspath(__file__)))
    p.add_argument("--spec-file", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num_rounds", type=int, default=None)
    p.add_argument("--dry-run-subset", action="store_true", default=False)
    p.add_argument("--method", type=str, default="both",
                   choices=["proposed", "baseline", "both"])
    p.add_argument("--sweep-settings", type=str, default=None,
                   help="JSON string of sweep settings to run")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    # Load spec
    spec_file = args.spec_file
    if spec_file is None:
        spec_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "experiment_spec.json"
        )
    with open(spec_file, "r") as f:
        spec = json.load(f)

    exp = spec["easiest_experiment"]
    sweep = spec["sweep"]

    # Resolve parameters (CLI overrides spec)
    seed = args.seed if args.seed is not None else spec.get("seed", 42)
    num_rounds = args.num_rounds if args.num_rounds is not None else exp["num_rounds"]
    num_clients = exp["num_clients"]         # 128
    clients_per_round = exp["clients_per_round"]  # 32
    local_steps = exp["local_steps"]         # 20
    batch_size = exp["batch_size"]           # 20
    lr = exp["learning_rate"]                # 0.01
    momentum = exp["momentum"]              # 0.9
    weight_decay = exp["weight_decay"]       # 0.0001

    # Resolve sweep settings
    if args.sweep_settings is not None:
        sweep_settings = json.loads(args.sweep_settings)
    else:
        sweep_settings = sweep["settings"]  # [{"delta": 0}, {"delta": 2}]

    # Determine which methods to run
    run_proposed = args.method in ("proposed", "both")
    run_baseline = args.method in ("baseline", "both")

    # Collect all delta values from sweep settings
    all_deltas = [s["delta"] for s in sweep_settings]

    # For baseline: delta=0 is the degenerate FedAvg case
    # For proposed: any delta>0 is FedLUAR
    baseline_deltas = []
    proposed_deltas = []

    if run_baseline:
        # Always include delta=0 for baseline
        baseline_deltas = [0]
    if run_proposed:
        # Include all non-zero deltas from sweep; if none, default to 2
        proposed_deltas = [d for d in all_deltas if d != 0]
        if not proposed_deltas:
            proposed_deltas = [2]

    print(f"Device: {device}")
    print(f"Seed: {seed}")
    print(f"Rounds: {num_rounds}")
    print(f"Clients: {num_clients}, per round: {clients_per_round}")
    print(f"Baseline deltas: {baseline_deltas}")
    print(f"Proposed deltas: {proposed_deltas}")
    print(f"Dry run: {args.dry_run_subset}")

    # -----------------------------------------------------------------------
    # Load FEMNIST data
    # -----------------------------------------------------------------------
    print("Loading FEMNIST data...")
    writer_datasets, test_dataset = load_femnist_from_h5(DATA_DIR,
                                                          max_clients=None)
    print(f"  Loaded {len(writer_datasets)} writer datasets from HDF5")

    # Re-partition via Dirichlet(alpha=0.1) into num_clients shards
    effective_num_clients = num_clients
    if args.dry_run_subset:
        effective_num_clients = min(4, num_clients)

    print(f"  Repartitioning into {effective_num_clients} clients "
          f"with Dirichlet alpha=0.1 ...")
    train_datasets = repartition_writer_datasets(
        writer_datasets, effective_num_clients, alpha=0.1, seed=seed
    )
    # Free writer datasets
    del writer_datasets
    print(f"  Done. Test set size: {len(test_dataset) if test_dataset else 0}")

    # -----------------------------------------------------------------------
    # Run experiments
    # -----------------------------------------------------------------------
    results_dir = os.path.join(args.output_dir, "results")

    # --- Baseline (FedAvg = delta=0) ---
    if run_baseline:
        baseline_rows = []
        for d in baseline_deltas:
            print(f"\n=== Running FedAvg (delta={d}) ===")
            out = run_experiment(
                delta=d,
                num_clients=effective_num_clients if args.dry_run_subset else num_clients,
                clients_per_round=min(clients_per_round, effective_num_clients) if args.dry_run_subset else clients_per_round,
                num_rounds=num_rounds,
                local_steps=local_steps,
                batch_size=batch_size,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                seed=seed,
                device=device,
                train_datasets=train_datasets,
                test_dataset=test_dataset,
                dry_run_subset=args.dry_run_subset,
            )
            row = build_result_row("FedAvg", d, out, spec, seed, num_rounds)
            baseline_rows.append(row)
        write_result_file(os.path.join(results_dir, "fedavg_result.json"),
                          baseline_rows)

    # --- Proposed (FedLUAR = delta>0) ---
    if run_proposed:
        proposed_rows = []
        for d in proposed_deltas:
            print(f"\n=== Running FedLUAR (delta={d}) ===")
            out = run_experiment(
                delta=d,
                num_clients=effective_num_clients if args.dry_run_subset else num_clients,
                clients_per_round=min(clients_per_round, effective_num_clients) if args.dry_run_subset else clients_per_round,
                num_rounds=num_rounds,
                local_steps=local_steps,
                batch_size=batch_size,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                seed=seed,
                device=device,
                train_datasets=train_datasets,
                test_dataset=test_dataset,
                dry_run_subset=args.dry_run_subset,
            )
            row = build_result_row("FedLUAR", d, out, spec, seed, num_rounds)
            proposed_rows.append(row)
        write_result_file(os.path.join(results_dir, "fedluar_result.json"),
                          proposed_rows)

    print("\nExperiment driver complete.")


if __name__ == "__main__":
    main()
