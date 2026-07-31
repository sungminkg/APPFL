"""
Serial orchestration driver for SCAFFOLD.

Creates N persistent SCAFFOLDTrainer instances, one SCAFFOLDAggregator, and
one SyncScheduler.  Each round:
  1. Samples ``clients_per_round`` clients uniformly without replacement.
  2. Sets ``scheduler.num_clients = len(active_ids)``.
  3. Broadcasts ``(x, c)`` from ``aggregator.get_parameters()`` to active
     clients via ``load_parameters``.
  4. Runs local training and collects ``(Delta_y_i, {delta_c_i: …})``
     from ``trainer.get_parameters()``.
  5. Submits each update to ``scheduler.schedule(client_id, delta_y_i,
     delta_c_i=…)``, which triggers aggregation after all active clients
     have submitted.
"""

import copy
import random
import torch
import torch.nn as nn
import numpy as np
from typing import Any, Dict, List, Optional
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Dataset

from appfl.algorithm.aggregator import SCAFFOLDAggregator
from appfl.algorithm.trainer import SCAFFOLDTrainer
from appfl.algorithm.scheduler import SyncScheduler


def run_scaffold(
    model: nn.Module,
    loss_fn: nn.Module,
    train_datasets: Optional[List[Dataset]] = None,
    num_clients: int = 2,
    clients_per_round: Optional[int] = None,
    num_rounds: int = 1,
    trainer_configs: DictConfig = DictConfig({}),
    aggregator_configs: DictConfig = DictConfig({}),
    metric: Optional[Any] = None,
    val_datasets: Optional[List[Optional[Dataset]]] = None,
    logger: Optional[Any] = None,
    seed: Optional[int] = None,
    # Aliases for compatibility
    datasets: Optional[List[Dataset]] = None,
    local_steps: Optional[int] = None,
    local_epochs: Optional[int] = None,
    num_local_epochs: Optional[int] = None,
    num_local_steps: Optional[int] = None,
    device: Optional[str] = None,
    lr: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """
    Run SCAFFOLD with serial execution and optional partial participation.

    Args:
        model:              The global model.
        loss_fn:            Loss function for training.
        train_datasets:     List of N training datasets, one per client.
        num_clients:        Total number of clients N.
        clients_per_round:  Number of active clients per round (|S|).
                            Defaults to num_clients (full participation).
        num_rounds:         Total number of communication rounds R.
        trainer_configs:    DictConfig for trainer configuration.
        aggregator_configs: DictConfig for aggregator configuration.
                            Should contain server_lr (eta_g) and num_clients (N).
        metric:             Metric function for evaluation.
        val_datasets:       Optional list of validation datasets per client.
        logger:             Optional logger instance.
        seed:               Optional random seed for reproducibility.

    Returns:
        Final global model state dict.
    """
    # Handle aliases
    if train_datasets is None and datasets is not None:
        train_datasets = datasets
    if train_datasets is None:
        raise ValueError("train_datasets (or datasets) must be provided.")
    if clients_per_round is None:
        clients_per_round = num_clients

    # ---- Build trainer_configs ----
    tc_dict = OmegaConf.to_container(trainer_configs, resolve=True) if trainer_configs else {}
    if device is not None:
        tc_dict["device"] = device
    if local_steps is not None:
        tc_dict["mode"] = "step"
        tc_dict["num_local_steps"] = local_steps
    if local_epochs is not None:
        if "mode" not in tc_dict:
            tc_dict["mode"] = "epoch"
        tc_dict["num_local_epochs"] = local_epochs
    if num_local_epochs is not None:
        if "mode" not in tc_dict:
            tc_dict["mode"] = "epoch"
        tc_dict["num_local_epochs"] = num_local_epochs
    if num_local_steps is not None:
        tc_dict["mode"] = "step"
        tc_dict["num_local_steps"] = num_local_steps
    if lr is not None:
        if "optim_args" not in tc_dict:
            tc_dict["optim_args"] = {}
        tc_dict["optim_args"]["lr"] = lr
    trainer_configs = OmegaConf.create(tc_dict)

    # Ensure required trainer config defaults
    if not hasattr(trainer_configs, "mode"):
        trainer_configs.mode = "step"
    if trainer_configs.mode == "step" and not hasattr(trainer_configs, "num_local_steps"):
        trainer_configs.num_local_steps = 1
    if trainer_configs.mode == "epoch" and not hasattr(trainer_configs, "num_local_epochs"):
        trainer_configs.num_local_epochs = 1
    if not hasattr(trainer_configs, "optim"):
        trainer_configs.optim = "SGD"
    if not hasattr(trainer_configs, "optim_args"):
        trainer_configs.optim_args = DictConfig({"lr": 0.01})
    if not hasattr(trainer_configs, "device"):
        trainer_configs.device = "cpu"

    # ---- Build aggregator_configs – inject total N if missing ----
    ac_dict = OmegaConf.to_container(aggregator_configs, resolve=True) if aggregator_configs else {}
    if "num_clients" not in ac_dict:
        ac_dict["num_clients"] = num_clients
    aggregator_configs = OmegaConf.create(ac_dict)

    # Default metric
    if metric is None:
        def _default_accuracy(y_true, y_pred):
            y_true = np.asarray(y_true)
            y_pred = np.asarray(y_pred)
            if y_pred.ndim > 1:
                y_pred = np.argmax(y_pred, axis=-1)
            return float(np.mean(y_true == y_pred))
        metric = _default_accuracy

    if seed is not None:
        random.seed(seed)

    if logger is None:
        logger = _SimpleLogger()

    # ---- Create N persistent client trainers ----
    trainers: List[SCAFFOLDTrainer] = []
    for i in range(num_clients):
        val_ds = val_datasets[i] if val_datasets is not None and i < len(val_datasets) else None
        client_model = copy.deepcopy(model)
        trainer = SCAFFOLDTrainer(
            model=client_model,
            loss_fn=loss_fn,
            metric=metric,
            train_dataset=train_datasets[i],
            val_dataset=val_ds,
            train_configs=trainer_configs,
            logger=logger,
        )
        trainers.append(trainer)

    # ---- Create aggregator ----
    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs=aggregator_configs,
        logger=logger,
    )

    # ---- Create scheduler (initial num_clients = clients_per_round) ----
    scheduler_configs = DictConfig({"num_clients": clients_per_round})
    scheduler = SyncScheduler(
        scheduler_configs=scheduler_configs,
        aggregator=aggregator,
        logger=logger,
    )

    # ---- Main training loop ----
    for round_t in range(num_rounds):
        # Step 1: Sample active clients
        all_client_ids = list(range(num_clients))
        active_ids = random.sample(all_client_ids, min(clients_per_round, num_clients))

        # Step 2: Set scheduler's expected count
        scheduler.num_clients = len(active_ids)

        # Step 3: Get global parameters (x, c) from aggregator via scheduler
        global_params = scheduler.get_parameters(serial_run=True)

        # Step 4: For each active client – broadcast, train, collect
        for client_id in active_ids:
            trainer = trainers[client_id]

            # Set client sample size on aggregator
            aggregator.set_client_sample_size(
                client_id, len(trainer.train_dataset)
            )

            # Broadcast (x, c) to client
            trainer.load_parameters(global_params)

            # Run local corrected SGD
            trainer.train(round=round_t)

            # Collect (Delta_y_i, {delta_c_i: Delta_c_i})
            client_result = trainer.get_parameters()

            # Unpack the tuple for schedule()
            if isinstance(client_result, tuple) and len(client_result) == 2:
                delta_y_i, client_metadata = client_result
            else:
                delta_y_i = client_result
                client_metadata = {}

            # Submit to scheduler – delta_c_i goes as kwarg
            scheduler.schedule(
                client_id,
                delta_y_i,
                **client_metadata,
            )

        # aggregation is triggered automatically by last schedule() call

    # ---- Return final global model ----
    final_params = aggregator.get_parameters()
    if isinstance(final_params, tuple):
        return final_params[0]
    return final_params


class _SimpleLogger:
    """Minimal logger for standalone usage when no logger is provided."""

    def info(self, msg):
        pass

    def log_title(self, title):
        pass

    def set_title(self, title):
        pass

    def log_content(self, content):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass
