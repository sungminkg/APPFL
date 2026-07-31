#!/usr/bin/env python
"""
Experiment driver for SCAFFOLD (Karimireddy et al., 2020) on EMNIST ByClass.

Reproduces Table 3 from the paper: rounds-to-target-accuracy (50%) for
SCAFFOLD vs FedAvg, sweeping local_epochs in {1, 5, 10, 20}.

  100 clients, 20 sampled per round, 0% similarity (sorted-by-label partition),
  logistic regression (62-class), Option II control variates.

CLI flags (set by the runtime):
  --device, --output_dir, --spec-file, --seed, --num_rounds,
  --dry-run-subset, --method {proposed,baseline,both}, --sweep-settings
"""

import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from omegaconf import DictConfig

# ---------------------------------------------------------------------------
# Framework root – make sure `import appfl` resolves
# ---------------------------------------------------------------------------
FRAMEWORK_ROOT = "/home/sungminkang/ANL/FedPort/libraries/appfl"
_src = os.path.join(FRAMEWORK_ROOT, "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from appfl.algorithm.aggregator.scaffold_aggregator import SCAFFOLDAggregator
from appfl.algorithm.aggregator.fedavg_aggregator import FedAvgAggregator
from appfl.algorithm.trainer.scaffold_trainer import SCAFFOLDTrainer
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer
from appfl.algorithm.scheduler.sync_scheduler import SyncScheduler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR = "/home/sungminkang/ANL/FedPort/libraries/appfl/datasets/RawData"
NUM_CLASSES = 62
NUM_CLIENTS = 100
CLIENTS_PER_ROUND = 20
TARGET_ACCURACY = 50.0   # percentage
DEFAULT_NUM_ROUNDS = 1000
DEFAULT_SEED = 42


# ---------------------------------------------------------------------------
# Minimal logger (matches framework expectation)
# ---------------------------------------------------------------------------
class _SimpleLogger:
    def info(self, msg): pass
    def log_title(self, title): pass
    def set_title(self, title): pass
    def log_content(self, content): pass
    def warning(self, msg): pass
    def error(self, msg): pass


# ---------------------------------------------------------------------------
# EMNIST ByClass Dataset – reads raw idx files already on disk
# ---------------------------------------------------------------------------
class EMNISTByClassDataset(Dataset):
    def __init__(self, root, train=True):
        split = "train" if train else "test"
        prefix = f"emnist-byclass-{split}"
        raw_dir = os.path.join(root, "EMNIST", "raw")
        img_file = os.path.join(raw_dir, f"{prefix}-images-idx3-ubyte")
        lbl_file = os.path.join(raw_dir, f"{prefix}-labels-idx1-ubyte")
        if not os.path.isfile(img_file):
            raise FileNotFoundError(f"Not found: {img_file}")
        if not os.path.isfile(lbl_file):
            raise FileNotFoundError(f"Not found: {lbl_file}")
        self.images = self._read_images(img_file)
        self.labels = self._read_labels(lbl_file)

    @staticmethod
    def _read_images(path):
        with open(path, "rb") as f:
            _ = int.from_bytes(f.read(4), "big")
            num = int.from_bytes(f.read(4), "big")
            rows = int.from_bytes(f.read(4), "big")
            cols = int.from_bytes(f.read(4), "big")
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)

    @staticmethod
    def _read_labels(path):
        with open(path, "rb") as f:
            _ = int.from_bytes(f.read(4), "big")
            _ = int.from_bytes(f.read(4), "big")
            return np.frombuffer(f.read(), dtype=np.uint8)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = torch.tensor(self.images[idx].astype(np.float32) / 255.0,
                           dtype=torch.float32).unsqueeze(0)
        return img, int(self.labels[idx])


# ---------------------------------------------------------------------------
# Data partition: sorted-by-label ≡ 0 % similarity
# ---------------------------------------------------------------------------
def partition_sorted_by_label(dataset, num_clients, seed=42):
    n = len(dataset)
    labels = np.array([dataset[i][1] for i in range(n)])
    sorted_idx = np.argsort(labels, kind="stable")
    shards = np.array_split(sorted_idx, num_clients)
    rng = np.random.RandomState(seed)
    rng.shuffle(shards)
    return [Subset(dataset, s.tolist()) for s in shards]


# ---------------------------------------------------------------------------
# Model: multinomial logistic regression (28×28 → 62)
# ---------------------------------------------------------------------------
class LogisticRegression(nn.Module):
    def __init__(self, input_dim=784, num_classes=62):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x.view(x.size(0), -1))


# ---------------------------------------------------------------------------
# Accuracy metric (matches framework signature)
# ---------------------------------------------------------------------------
def accuracy_metric(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_pred.ndim > 1:
        y_pred = np.argmax(y_pred, axis=-1)
    return float(np.mean(y_true == y_pred))


# ---------------------------------------------------------------------------
# Evaluate global model on test set  →  accuracy in [0, 100]
# ---------------------------------------------------------------------------
def evaluate(model, test_dataset, device, batch_size=256):
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            pred = model(data).argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    model.train()
    return 100.0 * correct / total


# ---------------------------------------------------------------------------
# Core FL loop – works for both SCAFFOLD and FedAvg
# ---------------------------------------------------------------------------
def run_experiment(
    method,            # "scaffold" | "fedavg"
    local_epochs,
    num_rounds,
    train_datasets,
    test_dataset,
    device,
    seed,
    num_clients=NUM_CLIENTS,
    clients_per_round=CLIENTS_PER_ROUND,
    steps_per_epoch=5,
    target_accuracy=TARGET_ACCURACY,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = LogisticRegression(input_dim=784, num_classes=NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    local_steps = local_epochs * steps_per_epoch
    logger = _SimpleLogger()

    trainer_cfg = DictConfig({
        "mode": "step",
        "num_local_steps": local_steps,
        "optim": "SGD",
        "optim_args": {"lr": 0.1},
        "device": str(device),
        "train_batch_size": 64,
        "train_data_shuffle": True,
    })

    is_scaffold = (method == "scaffold")

    # ---- build trainers ----
    trainers = []
    for i in range(num_clients):
        cm = copy.deepcopy(model)
        tc = copy.deepcopy(trainer_cfg)
        if is_scaffold:
            t = SCAFFOLDTrainer(
                model=cm, loss_fn=copy.deepcopy(loss_fn),
                metric=accuracy_metric, train_dataset=train_datasets[i],
                val_dataset=None, train_configs=tc, logger=logger,
            )
        else:
            t = VanillaTrainer(
                model=cm, loss_fn=copy.deepcopy(loss_fn),
                metric=accuracy_metric, train_dataset=train_datasets[i],
                val_dataset=None, train_configs=tc, logger=logger,
            )
        trainers.append(t)

    # ---- build aggregator ----
    if is_scaffold:
        aggregator = SCAFFOLDAggregator(
            model=copy.deepcopy(model),
            aggregator_configs=DictConfig({"server_lr": 1.0,
                                           "num_clients": num_clients}),
            logger=logger,
        )
    else:
        aggregator = FedAvgAggregator(
            model=copy.deepcopy(model),
            aggregator_configs=DictConfig({}),
            logger=logger,
        )

    scheduler = SyncScheduler(
        scheduler_configs=DictConfig({"num_clients": clients_per_round}),
        aggregator=aggregator, logger=logger,
    )

    accuracy_trace = []
    target_round = None

    for rnd in range(num_rounds):
        active_ids = random.sample(range(num_clients),
                                   min(clients_per_round, num_clients))
        scheduler.num_clients = len(active_ids)

        global_params = scheduler.get_parameters(serial_run=True)

        for cid in active_ids:
            trainer = trainers[cid]
            aggregator.set_client_sample_size(cid, len(trainer.train_dataset))
            trainer.load_parameters(global_params)
            trainer.train(round=rnd)

            result = trainer.get_parameters()
            if isinstance(result, tuple) and len(result) == 2:
                local_model, meta = result
            else:
                local_model = result
                meta = {}

            # For FedAvg the meta dict is val_results with harmless keys;
            # the scheduler stores them in aggregation_kwargs and
            # FedAvgAggregator ignores unknown kwargs.
            scheduler.schedule(cid, local_model, **meta)

        # ---- evaluate global model ----
        agg_params = aggregator.get_parameters()
        if isinstance(agg_params, tuple):
            eval_state = agg_params[0]
        else:
            eval_state = agg_params

        eval_model = LogisticRegression(input_dim=784,
                                        num_classes=NUM_CLASSES).to(device)
        eval_model.load_state_dict(eval_state)
        test_acc = evaluate(eval_model, test_dataset, device)
        accuracy_trace.append(test_acc)
        del eval_model

        if target_round is None and test_acc >= target_accuracy:
            target_round = rnd + 1          # 1-indexed

        if (rnd + 1) % 50 == 0 or rnd == 0:
            print(f"[{method.upper()}] K={local_epochs} "
                  f"Round {rnd+1}/{num_rounds} "
                  f"Test Acc: {test_acc:.2f}%", flush=True)

    return accuracy_trace, target_round


# ---------------------------------------------------------------------------
# Build one MetricSpec result row
# ---------------------------------------------------------------------------
def build_result_row(method_name, setting_value, accuracy_trace,
                     target_round, target_accuracy, num_rounds, seed):
    not_reached = (target_round is None)
    return {
        "method": method_name,
        "dataset": "EMNIST",
        "model": "logistic_regression",
        "metric_id": "rounds_to_target_accuracy",
        "metric_family": "rounds_to_target",
        "direction": "lower_better",
        "metric_unit": "rounds",
        "primary_value": None if not_reached else target_round,
        "not_reached": not_reached,
        "target_value": target_accuracy,
        "target_metric": "test_accuracy",
        "accuracy_unit": "percentage",
        "num_rounds": num_rounds,
        "seed": seed,
        "sweep_axis": "local_epochs",
        "sweep_value": setting_value,
        "condition": {
            "local_epochs": setting_value,
            "similarity": "0%",
            "num_clients": NUM_CLIENTS,
            "clients_per_round": CLIENTS_PER_ROUND,
        },
        "per_round": {
            "test_accuracy": accuracy_trace,
        },
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SCAFFOLD experiment driver")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--spec-file", type=str, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num_rounds", type=int, default=DEFAULT_NUM_ROUNDS)
    parser.add_argument("--dry-run-subset", action="store_true", default=False)
    parser.add_argument("--method", type=str, default="both",
                        choices=["proposed", "baseline", "both"])
    parser.add_argument("--sweep-settings", type=str, default=None,
                        help="Comma-separated local_epochs values")
    args = parser.parse_args()

    device = torch.device(args.device)
    output_dir = args.output_dir
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    seed = args.seed
    num_rounds = args.num_rounds

    sweep_values = ([int(x.strip()) for x in args.sweep_settings.split(",")]
                    if args.sweep_settings else [1, 5, 10, 20])

    # Load spec
    target_accuracy = TARGET_ACCURACY
    steps_per_epoch = 5
    if args.spec_file and os.path.isfile(args.spec_file):
        with open(args.spec_file) as f:
            spec = json.load(f)
        ee = spec.get("easiest_experiment", {})
        target_accuracy = ee.get("target_value", TARGET_ACCURACY)
        steps_per_epoch = ee.get("steps_per_epoch", 5)
        if args.num_rounds == DEFAULT_NUM_ROUNDS and "num_rounds" in ee:
            num_rounds = ee["num_rounds"]

    # Dry-run: tiny problem
    if args.dry_run_subset:
        num_rounds = min(num_rounds, 3)
        num_clients = 4
        clients_per_round = 2
        max_samples = 50
    else:
        num_clients = NUM_CLIENTS
        clients_per_round = CLIENTS_PER_ROUND
        max_samples = None

    print(f"Device: {device}", flush=True)
    print(f"Seed: {seed}", flush=True)
    print(f"Num rounds: {num_rounds}", flush=True)
    print(f"Sweep: {sweep_values}", flush=True)
    print(f"Method: {args.method}", flush=True)
    print(f"Dry run: {args.dry_run_subset}", flush=True)

    # ---- Load EMNIST ByClass ----
    print("Loading EMNIST ByClass dataset …", flush=True)
    train_data = EMNISTByClassDataset(DATA_DIR, train=True)
    test_data = EMNISTByClassDataset(DATA_DIR, train=False)
    print(f"Train: {len(train_data)}, Test: {len(test_data)}", flush=True)

    # ---- Partition (sorted by label = 0 % similarity) ----
    print(f"Partitioning among {num_clients} clients …", flush=True)
    client_datasets = partition_sorted_by_label(train_data, num_clients,
                                                seed=seed)
    if max_samples is not None:
        client_datasets = [
            Subset(d, list(range(min(len(d), max_samples))))
            for d in client_datasets
        ]
    if args.dry_run_subset and len(test_data) > 500:
        test_data = Subset(test_data, list(range(500)))

    print(f"Per-client sizes: min={min(len(d) for d in client_datasets)}, "
          f"max={max(len(d) for d in client_datasets)}", flush=True)

    # ---- Which methods to run ----
    run_proposed = args.method in ("proposed", "both")
    run_baseline = args.method in ("baseline", "both")
    scaffold_results = []
    fedavg_results = []

    for le in sweep_values:
        print(f"\n{'='*60}\nlocal_epochs = {le}\n{'='*60}", flush=True)

        if run_proposed:
            print(f"Running SCAFFOLD …", flush=True)
            t0 = time.time()
            trace, trnd = run_experiment(
                "scaffold", le, num_rounds, client_datasets, test_data,
                device, seed, num_clients, clients_per_round,
                steps_per_epoch, target_accuracy)
            print(f"  target_round={trnd}, final_acc={trace[-1]:.2f}%, "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
            scaffold_results.append(build_result_row(
                "SCAFFOLD", le, trace, trnd, target_accuracy,
                num_rounds, seed))

        if run_baseline:
            print(f"Running FedAvg …", flush=True)
            t0 = time.time()
            trace, trnd = run_experiment(
                "fedavg", le, num_rounds, client_datasets, test_data,
                device, seed, num_clients, clients_per_round,
                steps_per_epoch, target_accuracy)
            print(f"  target_round={trnd}, final_acc={trace[-1]:.2f}%, "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
            fedavg_results.append(build_result_row(
                "FedAvg", le, trace, trnd, target_accuracy,
                num_rounds, seed))

    # ---- Write results atomically ----
    if run_proposed and scaffold_results:
        p = os.path.join(results_dir, "scaffold_result.json")
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(scaffold_results, f, indent=2)
        os.replace(tmp, p)
        print(f"Wrote {p}", flush=True)

    if run_baseline and fedavg_results:
        p = os.path.join(results_dir, "fedavg_result.json")
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(fedavg_results, f, indent=2)
        os.replace(tmp, p)
        print(f"Wrote {p}", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
