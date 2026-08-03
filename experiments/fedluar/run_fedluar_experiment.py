#!/usr/bin/env python
"""
Experiment driver for FedLUAR — Layer-wise Update Aggregation with Recycling.

Exercises Phase-3 components:
  - FedLUARAggregator  (appfl.algorithm.aggregator.FedLUARAggregator)
  - FedLUARTrainer     (appfl.algorithm.trainer.FedLUARTrainer)

Dataset: CIFAR-10, ResNet20, Dirichlet(0.1), 128 clients, 32/round, 200 rounds.
Sweep variable: delta (number of recycled layers): 0, 4, 8, 12, 16.
"""

import argparse
import copy
import json
import os
import random
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="FedLUAR experiment driver")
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
# Minimal logger satisfying the VanillaTrainer interface
# ---------------------------------------------------------------------------
class _SimpleLogger:
    def __init__(self, name=""):
        self._name = name

    def log_title(self, titles):
        self.titles = titles

    def set_title(self, titles):
        if not hasattr(self, "titles"):
            self.titles = titles

    def log_content(self, contents):
        pass  # suppress per-step noise

    def info(self, msg):
        pass

    def debug(self, msg):
        pass

    def error(self, msg):
        print(f"[ERROR] {msg}", file=sys.stderr)

    def warning(self, msg):
        pass


# ---------------------------------------------------------------------------
# Metric function matching framework expectation (numpy in, scalar out)
# ---------------------------------------------------------------------------
def accuracy_metric(y_true, y_pred):
    if len(y_pred.shape) == 1:
        y_pred = np.round(y_pred)
    else:
        y_pred = y_pred.argmax(axis=1)
    return 100.0 * np.sum(y_pred == y_true) / y_pred.shape[0]


# ---------------------------------------------------------------------------
# ResNet20 for CIFAR-10  (standard 3-group, width 16-32-64)
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class _ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        return self.linear(out)


def ResNet20(num_classes=10):
    return _ResNet(BasicBlock, [3, 3, 3], num_classes=num_classes)


# ---------------------------------------------------------------------------
# Dirichlet non-IID partition (operates on label array, not on __getitem__)
# ---------------------------------------------------------------------------
def dirichlet_partition(targets, num_clients, alpha=0.1, seed=42):
    rng = np.random.RandomState(seed)
    if isinstance(targets, torch.Tensor):
        targets = targets.numpy()
    targets = np.array(targets)
    num_classes = int(targets.max()) + 1
    client_indices = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx_c = np.where(targets == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        proportions = proportions / proportions.sum()
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)
        parts = np.split(idx_c, splits[:-1])
        for i, part in enumerate(parts):
            client_indices[i].extend(part.tolist())
    return client_indices


# ---------------------------------------------------------------------------
# Simple dataset wrapper (pre-loaded tensors)
# ---------------------------------------------------------------------------
class TensorDataset(torch.utils.data.Dataset):
    def __init__(self, data_x, data_y):
        self.data_x = data_x
        self.data_y = data_y

    def __len__(self):
        return len(self.data_y)

    def __getitem__(self, idx):
        return self.data_x[idx], self.data_y[idx]


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------
def evaluate(model, test_loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Atomic JSON write
# ---------------------------------------------------------------------------
def atomic_write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


# ===================================================================
# MAIN
# ===================================================================
def main():
    args = parse_args()
    device = torch.device(args.device)

    # --- Ensure framework imports resolve ---
    framework_root = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "..", "..", "libraries", "appfl-opus",
    ))
    src_dir = os.path.join(framework_root, "src")
    for d in (src_dir, framework_root):
        if d not in sys.path:
            sys.path.insert(0, d)

    # --- Import Phase-3 components ---
    from appfl.algorithm.aggregator import FedLUARAggregator
    from appfl.algorithm.aggregator.fedavg_aggregator import FedAvgAggregator
    from appfl.algorithm.trainer import FedLUARTrainer
    from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer
    from omegaconf import DictConfig

    # --- Hyperparameters ---
    NUM_ROUNDS = args.num_rounds if args.num_rounds is not None else 200
    NUM_CLIENTS = 128
    CLIENTS_PER_ROUND = 32
    LOCAL_STEPS = 20
    BATCH_SIZE = 32
    LR = 0.2
    MOMENTUM = 0.9
    WEIGHT_DECAY = 0.0001
    LR_DECAY_FACTOR = 0.1
    LR_DECAY_ROUNDS = {100, 150}
    SEED = args.seed
    DIRICHLET_ALPHA = 0.1

    if args.max_local_steps is not None:
        LOCAL_STEPS = min(LOCAL_STEPS, args.max_local_steps)
    if args.dry_run_clients is not None:
        NUM_CLIENTS = min(NUM_CLIENTS, args.dry_run_clients)
        CLIENTS_PER_ROUND = min(CLIENTS_PER_ROUND, args.dry_run_clients)

    # --- Seed ---
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # --- Sweep settings ---
    ALL_SETTINGS = [
        {"setting_name": "delta_0",  "delta": 0},
        {"setting_name": "delta_4",  "delta": 4},
        {"setting_name": "delta_8",  "delta": 8},
        {"setting_name": "delta_12", "delta": 12},
        {"setting_name": "delta_16", "delta": 16},
    ]
    if args.sweep_settings is not None:
        requested = [s.strip() for s in args.sweep_settings.split(",")]
        ALL_SETTINGS = [
            s for s in ALL_SETTINGS
            if s["setting_name"] in requested or str(s["delta"]) in requested
        ]

    run_proposed = args.method in ("proposed", "both")
    run_baseline = args.method in ("baseline", "both")

    # --- Load CIFAR-10 ---
    print(f"[INFO] Loading CIFAR-10 from {args.data_root} ...")
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    # Try several common sub-directory layouts
    cifar_dir = args.data_root
    for subdir in ("CIFAR10", "cifar10", "RawData", ""):
        candidate = os.path.join(args.data_root, subdir) if subdir else args.data_root
        if os.path.isdir(os.path.join(candidate, "cifar-10-batches-py")):
            cifar_dir = candidate
            break

    train_dataset_raw = torchvision.datasets.CIFAR10(
        cifar_dir, train=True, download=False, transform=transform_train,
    )
    test_dataset_raw = torchvision.datasets.CIFAR10(
        cifar_dir, train=False, download=False, transform=transform_test,
    )

    # Optional dry-run subset
    if args.dry_run_subset is not None:
        n_tr = min(args.dry_run_subset, len(train_dataset_raw))
        n_te = min(args.dry_run_subset, len(test_dataset_raw))
        train_dataset_raw = torch.utils.data.Subset(train_dataset_raw, list(range(n_tr)))
        test_dataset_raw = torch.utils.data.Subset(test_dataset_raw, list(range(n_te)))

    test_loader = torch.utils.data.DataLoader(
        test_dataset_raw, batch_size=128, shuffle=False, num_workers=0,
    )

    # Extract targets array efficiently (no __getitem__ iteration)
    if hasattr(train_dataset_raw, "targets"):
        all_targets = np.array(train_dataset_raw.targets)
    elif hasattr(train_dataset_raw, "dataset") and hasattr(train_dataset_raw.dataset, "targets"):
        all_targets = np.array([train_dataset_raw.dataset.targets[i] for i in train_dataset_raw.indices])
    else:
        all_targets = np.array([train_dataset_raw[i][1] for i in range(len(train_dataset_raw))])

    client_indices = dirichlet_partition(all_targets, NUM_CLIENTS, alpha=DIRICHLET_ALPHA, seed=SEED)

    # Pre-load per-client data as tensors
    print(f"[INFO] Partitioning data for {NUM_CLIENTS} clients ...")
    client_data = []
    for ci in range(NUM_CLIENTS):
        idxs = client_indices[ci]
        if len(idxs) == 0:
            idxs = [0]
        xs, ys = [], []
        for idx in idxs:
            x, y = train_dataset_raw[idx]
            xs.append(x)
            ys.append(y)
        client_data.append((torch.stack(xs), torch.tensor(ys, dtype=torch.long)))

    # Model parameter counts for comm cost
    ref_model = ResNet20()
    total_params = sum(p.numel() for p in ref_model.parameters())
    num_layers = len(list(ref_model.state_dict().keys()))
    bytes_per_param = 4
    del ref_model
    print(f"[INFO] ResNet20: {total_params} params, {num_layers} state_dict keys")

    # ------------------------------------------------------------------
    # Helper: run one FL training loop for a (method, setting) pair
    # ------------------------------------------------------------------
    def run_one(delta, setting_name, use_fedluar):
        """Return (acc_trace, final_acc, comm_ratio, total_upload_bytes)."""
        print(f"\n{'='*60}")
        print(f"  Setting={setting_name}  delta={delta}  fedluar={use_fedluar}")
        print(f"{'='*60}")

        # Deterministic per-setting seed
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        # Global model
        global_model = ResNet20().to(device)
        loss_fn = nn.CrossEntropyLoss()
        layer_names = list(global_model.state_dict().keys())
        recycling_ratio = delta / len(layer_names) if len(layer_names) > 0 else 0.0

        # --- Create aggregator (Phase-3 component) ---
        agg_cfg = DictConfig({
            "client_weights_mode": "equal",
            "recycling_ratio": recycling_ratio if use_fedluar else 0.0,
        })
        if use_fedluar:
            aggregator = FedLUARAggregator(
                model=copy.deepcopy(global_model),
                aggregator_configs=agg_cfg,
            )
        else:
            aggregator = FedAvgAggregator(
                model=copy.deepcopy(global_model),
                aggregator_configs=agg_cfg,
            )

        # --- Create per-client trainers (Phase-3 component) ---
        trainers = []
        for ci in range(NUM_CLIENTS):
            cx, cy = client_data[ci]
            ds = TensorDataset(cx, cy)
            tcfg = DictConfig({
                "device": str(device),
                "mode": "step",
                "num_local_steps": LOCAL_STEPS,
                "optim": "SGD",
                "optim_args": {"lr": LR, "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY},
                "train_batch_size": BATCH_SIZE,
                "val_batch_size": 128,
                "train_data_shuffle": True,
                "val_data_shuffle": False,
                "do_validation": False,
                "do_pre_validation": False,
            })
            logger = _SimpleLogger(name=f"Client{ci}")
            TrainerCls = FedLUARTrainer if use_fedluar else VanillaTrainer
            trainer = TrainerCls(
                model=copy.deepcopy(global_model),
                loss_fn=copy.deepcopy(loss_fn),
                metric=accuracy_metric,
                train_dataset=ds,
                train_configs=tcfg,
                logger=logger,
            )
            trainers.append(trainer)

        current_lr = LR
        acc_trace = []
        total_uploaded_params = 0
        all_client_ids = list(range(NUM_CLIENTS))

        for rnd in range(NUM_ROUNDS):
            t0 = time.time()

            # LR step decay
            if rnd in LR_DECAY_ROUNDS:
                current_lr *= LR_DECAY_FACTOR
                print(f"  [LR decay] round {rnd}: lr -> {current_lr:.6f}")

            # Sample active clients
            active = random.sample(all_client_ids, min(CLIENTS_PER_ROUND, NUM_CLIENTS))

            # Get global params + recycling metadata from aggregator
            if use_fedluar:
                agg_out = aggregator.get_parameters()
                if isinstance(agg_out, tuple):
                    global_params, meta = agg_out
                else:
                    global_params, meta = agg_out, {"recycling_layer_indices": []}
            else:
                raw = aggregator.get_parameters()
                if isinstance(raw, tuple):
                    global_params = raw[0]
                else:
                    global_params = raw
                meta = {"recycling_layer_indices": []}

            # Ensure params on device
            global_params_dev = {k: v.to(device) for k, v in global_params.items()}

            recycling_indices = meta.get("recycling_layer_indices", [])
            local_models = {}

            for ci in active:
                tr = trainers[ci]
                tr.model.to(device)

                # Set current LR (optimizer is recreated each train() call)
                tr.train_configs.optim_args.lr = current_lr

                # Load global parameters
                if use_fedluar:
                    tr.load_parameters((global_params_dev, meta))
                else:
                    tr.load_parameters(global_params_dev)

                # Local training
                tr.train()

                # Collect local update
                local_model = tr.get_parameters()
                if isinstance(local_model, tuple):
                    local_model = local_model[0]

                # Move to device for aggregator
                lm_dev = {k: v.to(device) for k, v in local_model.items()}
                local_models[f"Client{ci}"] = lm_dev

                # Track uploaded params
                total_uploaded_params += sum(v.numel() for v in local_model.values())

            # Aggregate
            aggregator.aggregate(local_models)

            # Evaluate
            eval_out = aggregator.get_parameters()
            eval_params = eval_out[0] if isinstance(eval_out, tuple) else eval_out
            global_model.load_state_dict(eval_params)
            global_model.to(device)
            acc = evaluate(global_model, test_loader, device)
            acc_trace.append(acc)

            elapsed = time.time() - t0
            if rnd % max(1, NUM_ROUNDS // 20) == 0 or rnd == NUM_ROUNDS - 1:
                print(f"  Round {rnd+1}/{NUM_ROUNDS}: acc={acc:.2f}%  "
                      f"recycled={len(recycling_indices)}  time={elapsed:.1f}s")

        fedavg_total = total_params * CLIENTS_PER_ROUND * NUM_ROUNDS
        comm_ratio = total_uploaded_params / fedavg_total if fedavg_total > 0 else 1.0
        upload_bytes = total_uploaded_params * bytes_per_param
        final_acc = acc_trace[-1] if acc_trace else 0.0

        print(f"\n  => final_acc={final_acc:.2f}%  comm_ratio={comm_ratio:.4f}  "
              f"upload_bytes={upload_bytes}")
        return acc_trace, final_acc, comm_ratio, upload_bytes

    # ------------------------------------------------------------------
    # Run sweep
    # ------------------------------------------------------------------
    results_dir = os.path.join(args.output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    fedluar_results = []
    fedavg_results = []

    for setting in ALL_SETTINGS:
        delta = setting["delta"]
        sname = setting["setting_name"]

        # --- Proposed (FedLUAR) ---
        if run_proposed:
            at, fa, cr, ub = run_one(delta, sname, use_fedluar=True)
            fedluar_results.append({
                "metric_spec_id": "test_accuracy",
                "method": "FedLUAR",
                "setting_name": sname,
                "sweep_variable": "delta",
                "sweep_value": delta,
                "primary_value": fa,
                "accuracy_unit": "percentage",
                "trace": at,
                "num_rounds": len(at),
                "not_reached": False,
            })
            fedluar_results.append({
                "metric_spec_id": "comm_cost",
                "method": "FedLUAR",
                "setting_name": sname,
                "sweep_variable": "delta",
                "sweep_value": delta,
                "primary_value": cr,
                "unit": "ratio_to_fedavg",
                "total_upload_bytes": ub,
                "not_reached": False,
            })
            # Write incrementally
            atomic_write_json(
                os.path.join(results_dir, "fedluar_result.json"), fedluar_results
            )

        # --- Baseline (FedAvg) — only for delta_0 ---
        if run_baseline and delta == 0:
            at, fa, cr, ub = run_one(0, "delta_0", use_fedluar=False)
            fedavg_results.append({
                "metric_spec_id": "test_accuracy",
                "method": "FedAvg",
                "setting_name": "delta_0",
                "sweep_variable": "delta",
                "sweep_value": 0,
                "primary_value": fa,
                "accuracy_unit": "percentage",
                "trace": at,
                "num_rounds": len(at),
                "not_reached": False,
            })
            fedavg_results.append({
                "metric_spec_id": "comm_cost",
                "method": "FedAvg",
                "setting_name": "delta_0",
                "sweep_variable": "delta",
                "sweep_value": 0,
                "primary_value": 1.0,
                "unit": "ratio_to_fedavg",
                "total_upload_bytes": ub,
                "not_reached": False,
            })
            atomic_write_json(
                os.path.join(results_dir, "fedavg_result.json"), fedavg_results
            )

    # If baseline requested but delta_0 wasn't in sweep, run it now
    if run_baseline and not fedavg_results:
        at, fa, cr, ub = run_one(0, "delta_0", use_fedluar=False)
        fedavg_results.append({
            "metric_spec_id": "test_accuracy",
            "method": "FedAvg",
            "setting_name": "delta_0",
            "sweep_variable": "delta",
            "sweep_value": 0,
            "primary_value": fa,
            "accuracy_unit": "percentage",
            "trace": at,
            "num_rounds": len(at),
            "not_reached": False,
        })
        fedavg_results.append({
            "metric_spec_id": "comm_cost",
            "method": "FedAvg",
            "setting_name": "delta_0",
            "sweep_variable": "delta",
            "sweep_value": 0,
            "primary_value": 1.0,
            "unit": "ratio_to_fedavg",
            "total_upload_bytes": ub,
            "not_reached": False,
        })
        atomic_write_json(
            os.path.join(results_dir, "fedavg_result.json"), fedavg_results
        )

    print("\n[INFO] Experiment complete.")


if __name__ == "__main__":
    main()
