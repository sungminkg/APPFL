"""
FedBuff experiment driver.

Orchestrates the validated P3 FedBuff implementation (FedBuffAggregator,
FedBuffScheduler, FedBuffTrainer, and the serial orchestration entry point
`run_fedbuff` in examples/serial/fedbuff_runtime.py) on CIFAR-10 with a
Dirichlet(0.1) non-iid partition across 5000 clients, exactly as specified
in the experiment spec.

This driver performs ONLY orchestration, data loading, metric collection,
and result I/O. All FedBuff algorithm behavior (buffer accumulation,
staleness scaling, server update, pseudo-gradient computation) comes from
the P3-implemented framework components, invoked through
`run_fedbuff(server_agent_config, client_agent_configs, num_server_steps,
seed)`.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Framework wiring
# ---------------------------------------------------------------------------
FRAMEWORK_ROOT = "/home/sungminkang/ANL/FedPort/libraries/appfl-ablated-fedbuff"
FRAMEWORK_SRC = os.path.join(FRAMEWORK_ROOT, "src")
FRAMEWORK_SERIAL = os.path.join(FRAMEWORK_ROOT, "examples", "serial")
CANONICAL_DATA_ROOT = (
    "/home/sungminkang/ANL/FedPort/libraries/appfl-ablated-fedbuff/datasets/RawData"
)

if FRAMEWORK_SRC not in sys.path:
    sys.path.insert(0, FRAMEWORK_SRC)
if FRAMEWORK_SERIAL not in sys.path:
    sys.path.insert(0, FRAMEWORK_SERIAL)

from omegaconf import OmegaConf  # noqa: E402
from appfl.config import ServerAgentConfig, ClientAgentConfig  # noqa: E402

# The P3 serial orchestration entry point. This call is the ONLY place the
# FedBuff asynchronous client-server loop is executed; the driver never
# re-implements the buffer/server-update/pseudo-gradient equations itself.
from fedbuff_runtime import run_fedbuff  # noqa: E402


# ---------------------------------------------------------------------------
# Model definition (standard architecture setup, not algorithm math).
# This file is also used as the `model_path` for dynamic model loading by
# ClientAgent, so heavy work below must stay behind `if __name__ == "__main__"`.
# ---------------------------------------------------------------------------
class FedBuffCIFARCNN(nn.Module):
    """4-layer CNN (dropout=0.1, stride=1, padding=2) for CIFAR-10.

    `init_state_path`, when given, points to a checkpoint file written by
    the driver between chunked calls to `run_fedbuff`; this lets the
    (otherwise stateless, freshly-constructed) server/client model
    instances used internally by the framework's agents continue training
    from the previous chunk's final global weights. This is standard model
    initialization plumbing, not FedBuff algorithm logic.
    """

    def __init__(
        self,
        num_channel: int = 3,
        num_classes: int = 10,
        num_pixel: int = 32,
        init_state_path: str = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channel, 32, kernel_size=3, stride=1, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.1)
        self.act = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(64 * 4 * 4, num_classes)
        if init_state_path is not None and os.path.exists(init_state_path):
            state = torch.load(init_state_path, map_location="cpu")
            self.load_state_dict(state, strict=False)

    def forward(self, x):
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        x = self.act(self.conv3(x))
        x = self.act(self.conv4(x))
        x = self.gap(x)
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def accuracy_metric(y_true, y_pred):
    """Standard top-1 accuracy metric, 0-100 percentage scale."""
    if hasattr(y_pred, "detach"):
        y_pred = y_pred.detach().cpu().numpy()
    if hasattr(y_true, "detach"):
        y_true = y_true.detach().cpu().numpy()
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if y_pred.ndim > 1:
        y_pred = np.argmax(y_pred, axis=-1)
    return float(100.0 * np.mean(y_pred == y_true))


# ---------------------------------------------------------------------------
# Data loading + Dirichlet(0.1) non-iid partition (Hsu et al. 2019).
# Standard data loading belongs in the driver, not in the P3 components.
# ---------------------------------------------------------------------------
def load_cifar10(data_root, train):
    import torchvision
    import torchvision.transforms as transforms

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    ds = torchvision.datasets.CIFAR10(
        root=data_root, train=train, download=False, transform=transform
    )
    return ds


def dirichlet_partition(labels, num_clients, alpha, seed):
    """Hsu et al. (2019) Dirichlet(alpha) label-skew partition."""
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    num_classes = int(labels.max()) + 1
    client_indices = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(alpha=np.repeat(alpha, num_clients))
        # split idx_c across clients proportionally
        cum = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        splits = np.split(idx_c, cum)
        for cid, split in enumerate(splits):
            client_indices[cid].extend(split.tolist())
    # Guarantee no empty client: borrow one sample deterministically from the
    # global pool if a client received zero samples (edge case of Dirichlet
    # with small alpha and many clients).
    all_idx = np.arange(len(labels))
    for cid in range(num_clients):
        if len(client_indices[cid]) == 0:
            fallback = int(rng.choice(all_idx))
            client_indices[cid].append(fallback)
    return client_indices


# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------
def build_server_agent_config(
    device, clients_per_round, buffer_size, server_lr, staleness_alpha,
    use_staleness, num_clients, model_kwargs, this_file,
):
    cfg = ServerAgentConfig(
        client_configs=OmegaConf.create(
            {
                "train_configs": {
                    "trainer": "FedBuffTrainer",
                    "mode": "step",
                    "device": device,
                    "num_local_steps": 1,
                    "optim": "SGD",
                    "optim_args": {"lr": 0.000195},
                    "loss_fn": "CrossEntropyLoss",
                    "loss_fn_kwargs": {},
                    "do_validation": False,
                    "do_pre_test": False,
                    "metric_path": this_file,
                    "metric_name": "accuracy_metric",
                    "train_batch_size": 32,
                    "val_batch_size": 32,
                    "train_data_shuffle": True,
                    "val_data_shuffle": False,
                },
                "model_configs": {
                    "model_path": this_file,
                    "model_name": "FedBuffCIFARCNN",
                    "model_kwargs": model_kwargs,
                },
                "data_configs": {
                    "dataset_path": this_file,
                    "dataset_name": "get_client_dataset",
                    "dataset_kwargs": {},
                },
                "comm_configs": {"compressor_configs": {"enable_compression": False}},
            }
        ),
        server_configs=OmegaConf.create(
            {
                "scheduler": "FedBuffScheduler",
                "scheduler_kwargs": {},
                "aggregator": "FedBuffAggregator",
                "aggregator_kwargs": {
                    "buffer_size": int(buffer_size),
                    "server_learning_rate": float(server_lr),
                    "staleness_alpha": float(staleness_alpha),
                    "use_staleness": bool(use_staleness),
                    "gradient_based": True,
                },
                "device": device,
                "num_clients": int(num_clients),
                "num_global_epochs": 1,
                "server_do_validation": False,
            }
        ),
    )
    return cfg


def build_client_agent_configs(num_clients, device, batch_size, lr, max_local_steps,
                                this_file, client_sizes, model_kwargs=None,
                                endpoint_id_prefix="client"):
    if model_kwargs is None:
        model_kwargs = {"num_channel": 3, "num_classes": 10, "num_pixel": 32}
    configs = []
    for cid in range(num_clients):
        local_steps = max(1, math.ceil(client_sizes[cid] / batch_size))
        if max_local_steps is not None:
            local_steps = min(local_steps, max_local_steps)
        cfg = ClientAgentConfig(
            train_configs=OmegaConf.create(
                {
                    "trainer": "FedBuffTrainer",
                    "mode": "step",
                    "device": device,
                    "num_local_steps": int(local_steps),
                    "optim": "SGD",
                    "optim_args": {"lr": float(lr)},
                    "loss_fn": "CrossEntropyLoss",
                    "loss_fn_kwargs": {},
                    "do_validation": False,
                    "do_pre_test": False,
                    "metric_path": this_file,
                    "metric_name": "accuracy_metric",
                    "train_batch_size": int(batch_size),
                    "val_batch_size": int(batch_size),
                    "train_data_shuffle": True,
                    "val_data_shuffle": False,
                }
            ),
            model_configs=OmegaConf.create(
                {
                    "model_path": this_file,
                    "model_name": "FedBuffCIFARCNN",
                    "model_kwargs": dict(model_kwargs),
                }
            ),
            data_configs=OmegaConf.create(
                {
                    "dataset_path": this_file,
                    "dataset_name": "get_client_dataset",
                    "dataset_kwargs": {"client_id": int(cid)},
                }
            ),
            comm_configs=OmegaConf.create({}),
        )
        cfg.client_id = f"{endpoint_id_prefix}_{cid}"
        configs.append(cfg)
    return configs


# Global state used by `get_client_dataset` when dynamically loaded by
# ClientAgent instances (self-referencing this file as dataset_path). This
# state is populated once by the driver before ClientAgents are created.
_CLIENT_DATASETS = {}


def get_client_dataset(client_id=None, **kwargs):
    """Dataset loader hook: returns the pre-computed Subset for a client."""
    return _CLIENT_DATASETS[int(client_id)], None


# ---------------------------------------------------------------------------
# Model parameter byte-size helpers (communication evidence only).
# ---------------------------------------------------------------------------
def model_param_bytes(model):
    total = 0
    n_params = 0
    for p in model.state_dict().values():
        total += p.numel() * p.element_size()
        n_params += p.numel()
    return total, n_params


# ---------------------------------------------------------------------------
# Driver main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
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
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_spec(spec_file):
    default_spec = {
        "easiest_experiment": {
            "dataset": "CIFAR-10",
            "dataset_classes": 10,
            "num_clients": 5000,
            "clients_per_round": 10,
            "num_rounds": 80000,
            "batch_size": 32,
            "learning_rate": 0.000195,
            "optimizer": "SGD",
            "partition": "Dirichlet(0.1), 5000 clients, split seed=0",
            "metric_spec_id": "client_transmissions_to_target_accuracy",
            "metric_unit": "client_transmissions",
            "accuracy_unit": "percentage",
        },
        "algorithm_parameters": [
            {"id": "server_learning_rate", "value": 40.9},
            {"id": "staleness_exponent", "value": 0.5},
        ],
        "execution_matrix": {
            "proposed": [{"seed": 0, "setting": {"buffer_size": 10, "clients_per_round": 10}}],
            "baseline": [
                {
                    "seed": 0,
                    "setting": {"buffer_size": 1, "clients_per_round": 1},
                    "compare_to_proposed": 0,
                }
            ],
        },
        "target_accuracy": 60.0,
    }
    if spec_file and os.path.exists(spec_file):
        with open(spec_file, "r") as f:
            spec = json.load(f)
        merged = default_spec.copy()
        merged.update(spec)
        return merged
    return default_spec


def get_algorithm_param(spec, param_id, default):
    for item in spec.get("algorithm_parameters", []):
        if item.get("id") == param_id:
            return item["value"]
    return default


def filter_settings(rows, sweep_settings_arg):
    if not sweep_settings_arg:
        return rows
    try:
        wanted = json.loads(sweep_settings_arg)
    except (json.JSONDecodeError, TypeError):
        return rows
    if not isinstance(wanted, list):
        wanted = [wanted]
    out = []
    for row in rows:
        for w in wanted:
            if all(row["setting"].get(k) == v for k, v in w.items()):
                out.append(row)
                break
    return out if out else rows


def evaluate_global_model(model, state_dict, test_loader, device):
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return 100.0 * correct / max(1, total)


def run_setting(method_name, seed, setting, args, spec, this_file):
    easy = spec["easiest_experiment"]
    num_clients_full = int(easy.get("num_clients", 5000))
    batch_size = int(easy.get("batch_size", 32))
    lr = float(easy.get("learning_rate", 0.000195))
    num_rounds_full = int(easy.get("num_rounds", 80000))
    target_accuracy = float(spec.get("target_accuracy", 60.0))
    alpha = 0.1

    buffer_size = int(setting["buffer_size"])
    clients_per_round = int(setting.get("clients_per_round", buffer_size))

    num_clients = num_clients_full
    if args.dry_run_clients is not None:
        num_clients = min(num_clients_full, max(args.dry_run_clients, clients_per_round))

    num_rounds = num_rounds_full
    if args.num_rounds is not None:
        num_rounds = min(num_rounds_full, args.num_rounds)

    server_lr = float(get_algorithm_param(spec, "server_learning_rate", 40.9))
    staleness_alpha = float(get_algorithm_param(spec, "staleness_exponent", 0.5))

    device = args.device
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- Data loading + partition ----
    train_ds = load_cifar10(args.data_root, train=True)
    test_ds = load_cifar10(args.data_root, train=False)

    if args.dry_run_subset is not None:
        n = min(len(train_ds), args.dry_run_subset)
        train_indices_pool = list(range(n))
        train_ds_used = torch.utils.data.Subset(train_ds, train_indices_pool)
        labels_used = [train_ds.targets[i] for i in train_indices_pool]
        n_test = min(len(test_ds), max(200, args.dry_run_subset // 5))
        test_ds = torch.utils.data.Subset(test_ds, list(range(n_test)))
    else:
        train_ds_used = train_ds
        labels_used = train_ds.targets

    partitions = dirichlet_partition(labels_used, num_clients, alpha, seed=0)

    global _CLIENT_DATASETS
    _CLIENT_DATASETS = {}
    client_sizes = []
    for cid in range(num_clients):
        idx = partitions[cid]
        _CLIENT_DATASETS[cid] = torch.utils.data.Subset(train_ds_used, idx)
        client_sizes.append(len(idx))

    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=256, shuffle=False)

    base_model_kwargs = {"num_channel": 3, "num_classes": 10, "num_pixel": 32}
    eval_model = FedBuffCIFARCNN(**base_model_kwargs).to(device)
    total_bytes, n_params = model_param_bytes(eval_model)

    # Checkpointing across incremental calls to `run_fedbuff` so that the
    # asynchronous simulation continues from where it left off (rather than
    # re-initializing global weights on every chunk) while still letting the
    # driver read a per-round-chunk accuracy trace. The checkpoint is passed
    # to `FedBuffCIFARCNN` via `init_state_path` in `model_kwargs`, so both
    # the ServerAgent's aggregator model and every ClientAgent's model are
    # constructed with the correct starting weights for this chunk -- this
    # is standard model-initialization plumbing, not FedBuff algorithm math.
    ckpt_dir = os.path.join(args.output_dir, "_fedbuff_ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(
        ckpt_dir, f"{method_name}_seed{seed}_K{buffer_size}.pt"
    )

    n_checkpoints = min(num_rounds, 20) if num_rounds > 0 else 1
    n_checkpoints = max(1, n_checkpoints)
    increment = max(1, num_rounds // n_checkpoints)

    trace = []
    target_round = None
    target_reached = False
    rounds_done = 0
    cumulative_bytes = 0.0
    bytes_per_round = 2.0 * clients_per_round * total_bytes  # broadcast + upload
    global_state = None
    current_init_path = None

    t_start = time.time()
    while rounds_done < num_rounds:
        this_increment = min(increment, num_rounds - rounds_done)

        model_kwargs = dict(base_model_kwargs)
        if current_init_path is not None:
            model_kwargs["init_state_path"] = current_init_path

        server_agent_config = build_server_agent_config(
            device=device,
            clients_per_round=clients_per_round,
            buffer_size=buffer_size,
            server_lr=server_lr,
            staleness_alpha=staleness_alpha,
            use_staleness=True,
            num_clients=num_clients,
            model_kwargs=model_kwargs,
            this_file=this_file,
        )
        client_agent_configs = build_client_agent_configs(
            num_clients=num_clients,
            device=device,
            batch_size=batch_size,
            lr=lr,
            max_local_steps=args.max_local_steps,
            this_file=this_file,
            client_sizes=client_sizes,
            model_kwargs=model_kwargs,
        )

        result_model = run_fedbuff(
            server_agent_config=server_agent_config,
            client_agent_configs=client_agent_configs,
            num_server_steps=this_increment,
            seed=seed + rounds_done,
        )
        global_state = OrderedDict(
            (k, v.clone() if hasattr(v, "clone") else v) for k, v in dict(result_model).items()
        )
        torch.save(global_state, ckpt_path)
        current_init_path = ckpt_path

        rounds_done += this_increment
        cumulative_bytes += bytes_per_round * this_increment

        acc = evaluate_global_model(eval_model, global_state, test_loader, device)
        trace.append({"round": rounds_done, "accuracy": acc, "cumulative_bytes": cumulative_bytes})

        if not target_reached and acc >= target_accuracy:
            target_reached = True
            target_round = rounds_done

    elapsed = time.time() - t_start
    model_kwargs = base_model_kwargs
    final_acc = trace[-1]["accuracy"] if trace else 0.0

    if target_reached:
        client_transmissions = target_round * clients_per_round
        primary_value = float(client_transmissions)
        not_reached = False
    else:
        primary_value = None
        not_reached = True
        client_transmissions = None

    run_config = {
        "dataset": "CIFAR-10",
        "model": "4-layer CNN (dropout=0.1, stride=1, padding=2)",
        "num_rounds_executed": rounds_done,
        "num_rounds_spec": num_rounds_full,
        "num_clients": num_clients,
        "num_clients_spec": num_clients_full,
        "clients_per_round": clients_per_round,
        "buffer_size": buffer_size,
        "batch_size": batch_size,
        "learning_rate": lr,
        "optimizer": "SGD",
        "device": device,
        "seed": seed,
        "wall_time_seconds": elapsed,
        "algorithm_parameters": {
            "server_learning_rate": server_lr,
            "staleness_exponent": staleness_alpha,
        },
        "communication_evidence": {
            "total_parameters": n_params,
            "bytes_per_parameter_dtype": "float32",
            "bytes_per_round": bytes_per_round,
            "total_bytes_communicated": cumulative_bytes,
            "bits_per_parameter_total_bits": cumulative_bytes * 8.0,
            "bits_per_parameter_denominator_params": n_params,
        },
    }

    data_evidence = {
        "dataset_id": "CIFAR-10",
        "num_classes": 10,
        "partition": f"Dirichlet(0.1), {num_clients} clients, split seed=0",
        "num_clients": num_clients,
        "train_examples_loaded": len(train_ds_used),
        "test_examples_loaded": len(test_ds),
        "avg_client_examples": float(np.mean(client_sizes)) if client_sizes else 0.0,
    }

    row = {
        "seed": seed,
        "setting": setting,
        "metric_spec_id": easy.get("metric_spec_id", "client_transmissions_to_target_accuracy"),
        "metric_unit": easy.get("metric_unit", "client_transmissions"),
        "primary_value": primary_value,
        "not_reached": not_reached,
        "final_metric_value": final_acc,
        "target_metric_value": target_accuracy,
        "accuracy_unit": "percentage",
        "accuracy_trace": trace,
        "run_config": run_config,
        "data_evidence": data_evidence,
    }
    return row


def write_result_atomic(path, payload):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp_path, path)


def main():
    args = parse_args()
    this_file = os.path.abspath(__file__)
    spec = load_spec(args.spec_file)
    execution_matrix = spec.get("execution_matrix", {})

    proposed_rows_spec = execution_matrix.get("proposed", [])
    baseline_rows_spec = execution_matrix.get("baseline", [])

    proposed_rows_spec = filter_settings(proposed_rows_spec, args.sweep_settings)
    baseline_rows_spec = filter_settings(baseline_rows_spec, args.sweep_settings)

    if args.method in ("proposed", "both"):
        proposed_results = []
        for entry in proposed_rows_spec:
            seed = args.seed if args.seed is not None else entry.get("seed", 0)
            row = run_setting("proposed", seed, entry["setting"], args, spec, this_file)
            proposed_results.append(row)
            out_path = os.path.join(args.output_dir, "results", "fedbuff_result.json")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            write_result_atomic(
                out_path,
                {
                    "algorithm_name": "FedBuff",
                    "method": "proposed",
                    "baseline_method": spec.get(
                        "baseline_method",
                        "Asynchronous local SGD with per-update server steps",
                    ),
                    "rows": proposed_results,
                },
            )

    if args.method in ("baseline", "both"):
        baseline_results = []
        for entry in baseline_rows_spec:
            seed = args.seed if args.seed is not None else entry.get("seed", 0)
            row = run_setting("baseline", seed, entry["setting"], args, spec, this_file)
            row["compare_to_proposed"] = entry.get("compare_to_proposed", 0)
            baseline_results.append(row)
            out_path = os.path.join(
                args.output_dir,
                "results",
                "asynchronous_local_sgd_with_per_update_server_steps_result.json",
            )
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            write_result_atomic(
                out_path,
                {
                    "algorithm_name": "FedBuff",
                    "method": "baseline",
                    "baseline_method": spec.get(
                        "baseline_method",
                        "Asynchronous local SGD with per-update server steps",
                    ),
                    "rows": baseline_results,
                },
            )


if __name__ == "__main__":
    main()
