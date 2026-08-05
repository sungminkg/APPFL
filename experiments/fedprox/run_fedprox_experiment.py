#!/usr/bin/env python
"""
FedProx / FedAvg (mu=0) experiment driver.

This driver does NOT reimplement any FedProx algorithm mathematics. All
algorithm behavior comes from the validated P3 components declared in
implementation.json:

  - appfl.algorithm.aggregator.fedprox_aggregator.FedProxAggregator
      (uniform 1/K server-side aggregation, `compute_steps` override)
  - appfl.algorithm.trainer.fedprox_trainer.FedProxTrainer
      (client-side proximal local objective, `_train_batch` override)
  - examples/serial/fedprox_runtime.run_fedprox
      (serial round loop: sample K clients, broadcast, local train,
      submit updates, aggregate)

The driver's job is limited to: CLI/config plumbing, dataset loading and
non-IID partitioning (using label metadata only), building real
`ServerAgent` / `ClientAgent` instances wired to the components above via
DictConfig (name-based selection, matching the framework's config-driven
component-registration convention), invoking `run_fedprox` for the
requested round budget, and measuring/recording metrics (accuracy trace,
communication bytes) from the executed run.

The baseline (FedAvg) is obtained by running the *same* components with
mu=0 (the paper's documented degenerate case: FedProxTrainer's proximal
term vanishes and FedProxAggregator's uniform averaging equals FedAvg),
never by substituting a separate hand-written baseline implementation.
"""

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

# ---------------------------------------------------------------------------
# Framework wiring
# ---------------------------------------------------------------------------
FRAMEWORK_ROOT = "/home/sungminkang/ANL/FedPort/libraries/appfl-ablated-fedprox"
SRC_DIR = os.path.join(FRAMEWORK_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

FEDPROX_RUNTIME_PATH = os.path.join(FRAMEWORK_ROOT, "examples", "serial", "fedprox_runtime.py")
THIS_FILE = os.path.abspath(__file__)

CANONICAL_DATA_ROOT = (
    "/home/sungminkang/ANL/FedPort/libraries/appfl-ablated-fedprox/datasets/RawData"
)

DEFAULT_SPEC = {
    "learning_rate": 0.03,
    "batch_size": 10,
    "num_rounds": 100,
    "num_clients": 1000,
    "clients_per_round": 10,
    "local_epochs": 20,
    "steps_per_epoch": 6,
    "derived_local_steps": 120,
    "dataset_classes": 10,
    "execution_matrix": {
        "proposed": [{"seed": 42, "setting": {"setting_name": "mu_1", "mu": 1}}],
        "baseline": [
            {
                "seed": 42,
                "setting": {"setting_name": "fedavg_baseline", "mu": 0},
                "compare_to_proposed": 0,
            }
        ],
    },
}


def _load_run_fedprox():
    spec = importlib.util.spec_from_file_location("fedprox_runtime_module", FEDPROX_RUNTIME_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_fedprox


# ---------------------------------------------------------------------------
# Model: multinomial logistic regression (as specified in the paper)
# ---------------------------------------------------------------------------
class MNISTLogisticRegression(nn.Module):
    def __init__(self, input_dim: int = 784, num_classes: int = 10):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        x = x.reshape(x.size(0), -1)
        return self.linear(x)


def accuracy_metric(y_true, y_pred):
    """Metric function loaded by the ClientAgent's trainer via
    metric_path/metric_name (framework convention: a standalone callable
    scored against (y_true, y_pred))."""
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if y_pred.ndim > 1:
        pred_labels = np.argmax(y_pred, axis=1)
    else:
        pred_labels = y_pred
    return float((pred_labels == y_true).mean())


# ---------------------------------------------------------------------------
# Non-IID partition: MNIST, 2 digit classes per device, power-law sample
# counts, 80/20 per-client train/test split (paper_deviations_notes).
# Partitioning uses only the label array, never a full image decode pass.
# ---------------------------------------------------------------------------
_PARTITION_CACHE = {}


def _mnist_label_arrays(data_root):
    from torchvision import datasets

    train_ds = datasets.MNIST(root=data_root, train=True, download=False)
    test_ds = datasets.MNIST(root=data_root, train=False, download=False)
    train_images = train_ds.data.numpy()
    train_labels = train_ds.targets.numpy()
    test_images = test_ds.data.numpy()
    test_labels = test_ds.targets.numpy()
    images = np.concatenate([train_images, test_images], axis=0)
    labels = np.concatenate([train_labels, test_labels], axis=0)
    return images, labels


def build_partition(data_root, num_clients, seed, dry_run_subset=None):
    key = (data_root, int(num_clients), int(seed), dry_run_subset)
    if key in _PARTITION_CACHE:
        return _PARTITION_CACHE[key]

    images, labels = _mnist_label_arrays(data_root)

    if dry_run_subset is not None and int(dry_run_subset) > 0:
        rng_sub = np.random.RandomState(seed)
        n_take = min(int(dry_run_subset), len(labels))
        subset_idx = rng_sub.choice(len(labels), size=n_take, replace=False)
        images = images[subset_idx]
        labels = labels[subset_idx]

    rng = np.random.RandomState(seed)
    num_classes = 10
    class_indices = [np.where(labels == c)[0].copy() for c in range(num_classes)]
    for c in range(num_classes):
        rng.shuffle(class_indices[c])
    class_cursor = [0] * num_classes

    slots_per_class = max(1, math.ceil(2 * num_clients / num_classes))
    class_slots = []
    for c in range(num_classes):
        class_slots.extend([c] * slots_per_class)
    rng.shuffle(class_slots)

    client_classes = []
    ptr = 0
    for _ in range(num_clients):
        chosen = []
        tries = 0
        while len(chosen) < 2 and ptr < len(class_slots) and tries < 4 * num_classes:
            c = class_slots[ptr]
            ptr += 1
            tries += 1
            if c not in chosen:
                chosen.append(c)
        while len(chosen) < 2:
            c = int(rng.randint(0, num_classes))
            if c not in chosen:
                chosen.append(c)
        client_classes.append(sorted(chosen))

    mean_samples = max(10.0, len(labels) / max(num_clients, 1))
    raw_sizes = rng.lognormal(mean=math.log(mean_samples), sigma=0.6, size=num_clients)
    raw_sizes = np.clip(raw_sizes, 5, None)

    partitions = []
    for i in range(num_clients):
        c1, c2 = client_classes[i]
        want = int(round(raw_sizes[i]))
        half = max(1, want // 2)
        idx_parts = []
        for c in (c1, c2):
            avail = len(class_indices[c]) - class_cursor[c]
            take = max(0, min(half, avail))
            if take > 0:
                start = class_cursor[c]
                idx_parts.append(class_indices[c][start:start + take])
                class_cursor[c] += take
        idxs = np.concatenate(idx_parts) if idx_parts else np.array([], dtype=np.int64)
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = max(1, int(round(n * 0.8))) if n > 0 else 0
        partitions.append({"train_idx": idxs[:n_train], "test_idx": idxs[n_train:]})

    result = {
        "images": images,
        "labels": labels,
        "partitions": partitions,
        "num_classes": num_classes,
        "client_classes": client_classes,
    }
    _PARTITION_CACHE[key] = result
    return result


class _ArrayImageDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, indices):
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        img = self.images[idx].astype(np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)
        label = int(self.labels[idx])
        return img, label


def get_mnist_client_dataset(**kwargs):
    """Dataset loader invoked by the framework's ClientAgent via
    data_configs.dataset_path/dataset_name (name-based component wiring)."""
    client_id = int(kwargs["client_id"])
    num_clients = int(kwargs["num_clients"])
    data_root = kwargs["data_root"]
    seed = int(kwargs["seed"])
    dry_run_subset = kwargs.get("dry_run_subset", None)
    part = build_partition(data_root, num_clients, seed, dry_run_subset)
    p = part["partitions"][client_id]
    train_ds = _ArrayImageDataset(part["images"], part["labels"], p["train_idx"])
    test_ds = _ArrayImageDataset(part["images"], part["labels"], p["test_idx"])
    return train_ds, test_ds


# ---------------------------------------------------------------------------
# Config builders (name-based selection of P3 components; the framework's
# ServerAgent/ClientAgent dynamically instantiate the named classes)
# ---------------------------------------------------------------------------
def build_client_agent_config(client_id, num_clients, data_root, seed, dry_run_subset,
                               lr, batch_size, local_steps, mu, device):
    return OmegaConf.create({
        "client_id": f"client_{client_id}",
        "train_configs": {
            "trainer": "FedProxTrainer",
            "mode": "step",
            "num_local_steps": int(local_steps),
            "optim": "SGD",
            "optim_args": {"lr": float(lr)},
            "loss_fn": "CrossEntropyLoss",
            "loss_fn_kwargs": {},
            "do_validation": True,
            "do_pre_validation": False,
            "metric_path": THIS_FILE,
            "metric_name": "accuracy_metric",
            "train_batch_size": int(batch_size),
            "val_batch_size": int(batch_size),
            "train_data_shuffle": True,
            "val_data_shuffle": False,
            "device": device,
            "mu": float(mu),
        },
        "model_configs": {
            "model_path": THIS_FILE,
            "model_name": "MNISTLogisticRegression",
            "model_kwargs": {"input_dim": 784, "num_classes": 10},
        },
        "data_configs": {
            "dataset_path": THIS_FILE,
            "dataset_name": "get_mnist_client_dataset",
            "dataset_kwargs": {
                "client_id": client_id,
                "num_clients": num_clients,
                "data_root": data_root,
                "seed": seed,
                "dry_run_subset": dry_run_subset,
            },
        },
    })


def build_server_agent_config(num_clients_per_round, num_rounds, mu, lr, batch_size,
                               local_steps, device, output_dir, data_root, num_clients,
                               seed, dry_run_subset):
    client_template = build_client_agent_config(
        0, num_clients, data_root, seed, dry_run_subset, lr, batch_size, local_steps, mu, device
    )
    return OmegaConf.create({
        "client_configs": client_template,
        "server_configs": {
            "num_clients": int(num_clients_per_round),
            "scheduler": "SyncScheduler",
            "scheduler_kwargs": {},
            "aggregator": "FedProxAggregator",
            "aggregator_kwargs": {"client_weights_mode": "equal"},
            "device": device,
            "num_global_epochs": int(num_rounds),
            "logging_output_dirname": output_dir,
            "logging_output_filename": "server_log",
        },
    })


# ---------------------------------------------------------------------------
# Evaluation / measurement helpers (driver-owned; no algorithm math here)
# ---------------------------------------------------------------------------
def build_eval_loader(part, num_clients, device, batch_size=256):
    test_indices = []
    for cid in range(num_clients):
        test_indices.extend(part["partitions"][cid]["test_idx"].tolist())
    ds = _ArrayImageDataset(part["images"], part["labels"], np.asarray(test_indices, dtype=np.int64))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    return loader, len(ds)


def evaluate_global_model(state_dict, eval_loader, device):
    model = MNISTLogisticRegression()
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in eval_loader:
            data = data.to(device)
            target = target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    if total == 0:
        return 0.0
    return 100.0 * correct / total


def count_model_bits(state_dict):
    total_params = 0
    for v in state_dict.values():
        if torch.is_tensor(v):
            total_params += v.numel()
    total_bits = total_params * 32  # float32 tensors
    return total_params, total_bits


def atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Single-run execution: builds ServerAgent + ClientAgents wired to the P3
# components, drives the exact `run_fedprox` serial loop round by round
# (each call runs exactly 1 real communication round through the framework's
# unmodified component), and records the per-round accuracy trace and
# communication evidence from the executed run.
# ---------------------------------------------------------------------------
def run_one_setting(method_label, seed, setting, args, spec):
    from appfl.agent.server import ServerAgent
    from appfl.agent.client import ClientAgent

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    mu = float(setting["mu"])
    device = args.device

    num_clients = int(spec["num_clients"])
    if args.dry_run_clients is not None and args.dry_run_clients > 0:
        num_clients = min(num_clients, args.dry_run_clients)

    clients_per_round = min(int(spec["clients_per_round"]), num_clients)

    num_rounds = int(spec["num_rounds"])
    if args.num_rounds is not None and args.num_rounds > 0:
        num_rounds = min(num_rounds, args.num_rounds)

    local_steps = int(spec["derived_local_steps"])
    if args.max_local_steps is not None and args.max_local_steps > 0:
        local_steps = min(local_steps, args.max_local_steps)

    lr = float(spec["learning_rate"])
    batch_size = int(spec["batch_size"])
    dry_run_subset = args.dry_run_subset if (args.dry_run_subset and args.dry_run_subset > 0) else None
    data_root = args.data_root

    # Build the shared label partition once (used for client datasets and
    # for the held-out evaluation set).
    part = build_partition(data_root, num_clients, seed, dry_run_subset)

    server_cfg = build_server_agent_config(
        num_clients_per_round=clients_per_round,
        num_rounds=num_rounds,
        mu=mu,
        lr=lr,
        batch_size=batch_size,
        local_steps=local_steps,
        device=device,
        output_dir=args.output_dir,
        data_root=data_root,
        num_clients=num_clients,
        seed=seed,
        dry_run_subset=dry_run_subset,
    )
    server_agent = ServerAgent(server_agent_config=server_cfg)

    client_agents = []
    for cid in range(num_clients):
        ccfg = build_client_agent_config(
            client_id=cid,
            num_clients=num_clients,
            data_root=data_root,
            seed=seed,
            dry_run_subset=dry_run_subset,
            lr=lr,
            batch_size=batch_size,
            local_steps=local_steps,
            mu=mu,
            device=device,
        )
        client_agents.append(ClientAgent(client_agent_config=ccfg))

    run_fedprox = _load_run_fedprox()

    eval_loader, eval_examples = build_eval_loader(part, num_clients, device)

    total_train_examples = sum(len(part["partitions"][c]["train_idx"]) for c in range(num_clients))
    total_test_examples = sum(len(part["partitions"][c]["test_idx"]) for c in range(num_clients))

    init_params = server_agent.get_parameters(serial_run=True, blocking=True)
    total_params, total_bits = count_model_bits(init_params)
    bytes_per_transfer = total_params * 4  # float32
    bytes_per_round = 2 * clients_per_round * bytes_per_transfer  # broadcast + upload

    accuracy_trace = []
    cumulative_bytes = 0
    start_time = time.time()

    executed_rounds = 0
    for r in range(num_rounds):
        if server_agent.training_finished():
            break
        # Execute exactly one real FedProx communication round through the
        # unmodified P3 serial-orchestration component.
        run_fedprox(server_agent, client_agents, num_rounds=1, num_clients_per_round=clients_per_round)
        executed_rounds += 1
        cumulative_bytes += bytes_per_round

        global_params = server_agent.get_parameters(serial_run=True, blocking=True)
        acc = evaluate_global_model(global_params, eval_loader, device)
        accuracy_trace.append({
            "round": executed_rounds,
            "accuracy": acc,
            "cumulative_bytes": cumulative_bytes,
        })

        if server_agent.training_finished():
            break

    elapsed_sec = time.time() - start_time
    final_accuracy = accuracy_trace[-1]["accuracy"] if accuracy_trace else 0.0

    run_config = {
        "dataset": "MNIST",
        "dataset_classes": spec["dataset_classes"],
        "model": "multinomial_logistic_regression",
        "num_rounds_requested": int(spec["num_rounds"]),
        "num_rounds_executed": executed_rounds,
        "num_clients_population": num_clients,
        "clients_per_round": clients_per_round,
        "local_steps": local_steps,
        "batch_size": batch_size,
        "learning_rate": lr,
        "lr_schedule": "constant",
        "optimizer": "SGD",
        "mu": mu,
        "seed": seed,
        "device": device,
    }
    if method_label == "proposed":
        run_config["algorithm_parameters"] = {
            "num_selected_clients": clients_per_round,
            "num_rounds": run_config["num_rounds_requested"],
        }

    data_evidence = {
        "dataset_id": "MNIST",
        "class_count": spec["dataset_classes"],
        "partition": "non_iid_2_digits_per_device_power_law_samples",
        "num_clients": num_clients,
        "train_examples_loaded": int(total_train_examples),
        "test_examples_loaded": int(total_test_examples),
        "eval_examples_used": int(eval_examples),
    }

    communication_evidence = {
        "num_communicated_parameters": int(total_params),
        "total_bits_per_transfer": int(total_bits),
        "bytes_per_transfer": int(bytes_per_transfer),
        "bytes_per_round": int(bytes_per_round),
        "total_bytes_communicated": int(cumulative_bytes),
        "rounds_executed": executed_rounds,
        "clients_per_round": clients_per_round,
    }

    row = {
        "method": method_label,
        "seed": seed,
        "setting": setting,
        "metric_spec_id": "test_accuracy",
        "metric_unit": "percentage",
        "accuracy_unit": "percentage",
        "primary_value": final_accuracy,
        "not_reached": False,
        "final_target_value": final_accuracy,
        "accuracy_trace": accuracy_trace,
        "run_config": run_config,
        "data_evidence": data_evidence,
        "communication_evidence": communication_evidence,
        "wall_clock_seconds": elapsed_sec,
    }
    return row


# ---------------------------------------------------------------------------
# CLI / orchestration
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="FedProx / FedAvg experiment driver")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--data-root", type=str, default=CANONICAL_DATA_ROOT)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--spec-file", type=str, default=None)
    p.add_argument("--num_rounds", type=int, default=None)
    p.add_argument("--max-local-steps", type=int, default=None)
    p.add_argument("--dry-run-subset", type=int, default=None)
    p.add_argument("--dry-run-clients", type=int, default=None)
    p.add_argument("--method", type=str, default="both", choices=["proposed", "baseline", "both"])
    p.add_argument("--sweep-settings", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def load_spec(spec_file):
    spec = dict(DEFAULT_SPEC)
    if spec_file and os.path.exists(spec_file):
        try:
            with open(spec_file, "r") as f:
                raw = json.load(f)
            easiest = raw.get("easiest_experiment", {})
            for key in ("num_clients", "client_population"):
                if key in easiest:
                    spec["num_clients"] = easiest[key]
                    break
            if "clients_per_round" in easiest:
                spec["clients_per_round"] = easiest["clients_per_round"]
            if "num_rounds" in easiest:
                spec["num_rounds"] = easiest["num_rounds"]
            if "batch_size" in easiest:
                spec["batch_size"] = easiest["batch_size"]
            if "learning_rate" in easiest:
                spec["learning_rate"] = easiest["learning_rate"]
            if "derived_local_steps" in easiest:
                spec["derived_local_steps"] = easiest["derived_local_steps"]
            if "dataset_classes" in easiest:
                spec["dataset_classes"] = easiest["dataset_classes"]
            if "execution_matrix" in raw:
                spec["execution_matrix"] = raw["execution_matrix"]
        except Exception:
            pass
    return spec


def filter_settings(rows, sweep_settings, seed_override):
    if sweep_settings:
        try:
            allowed = json.loads(sweep_settings)
            if isinstance(allowed, str):
                allowed = [allowed]
        except Exception:
            allowed = [s.strip() for s in sweep_settings.split(",") if s.strip()]
        allowed_names = set()
        for a in allowed:
            if isinstance(a, dict):
                allowed_names.add(a.get("setting_name"))
            else:
                allowed_names.add(a)
        rows = [r for r in rows if r["setting"].get("setting_name") in allowed_names]
    if seed_override is not None:
        rows = [dict(r, seed=seed_override) for r in rows]
    return rows


def main():
    args = parse_args()
    spec = load_spec(args.spec_file)
    matrix = spec["execution_matrix"]

    proposed_rows = matrix.get("proposed", [])[:3]
    baseline_rows = matrix.get("baseline", [])[:1]

    proposed_rows = filter_settings(proposed_rows, args.sweep_settings, args.seed)
    baseline_rows = filter_settings(baseline_rows, args.sweep_settings, args.seed)

    results_dir = os.path.join(args.output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    if args.method in ("proposed", "both"):
        out_rows = []
        out_path = os.path.join(results_dir, "fedprox_result.json")
        for entry in proposed_rows:
            row = run_one_setting("proposed", entry["seed"], entry["setting"], args, spec)
            out_rows.append(row)
            atomic_write_json(out_path, {"algorithm": "FedProx", "rows": out_rows})

    if args.method in ("baseline", "both"):
        out_rows = []
        out_path = os.path.join(results_dir, "fedavg_result.json")
        for entry in baseline_rows:
            row = run_one_setting("baseline", entry["seed"], entry["setting"], args, spec)
            out_rows.append(row)
            atomic_write_json(out_path, {"algorithm": "FedAvg", "rows": out_rows})


if __name__ == "__main__":
    main()
