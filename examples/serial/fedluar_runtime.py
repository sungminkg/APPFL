"""
Serial orchestration driver for FedLUAR.

Creates N persistent client trainers, one FedLUARAggregator, and one SyncScheduler.
Each round:
  1. Samples `clients_per_round` clients uniformly without replacement from the full
     N-client population.
  2. Broadcasts (x_t, R_t) to active clients via load_parameters.
  3. Runs local training on active clients and collects partial updates.
  4. Submits each partial update to the scheduler, which triggers aggregation
     after all active clients have submitted.
"""

import random
import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Dataset

from appfl.algorithm.aggregator import FedLUARAggregator
from appfl.algorithm.trainer import FedLUARTrainer
from appfl.algorithm.scheduler import SyncScheduler


def run_fedluar(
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
    local_epochs: Optional[int] = None,
    device: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """
    Run FedLUAR with serial execution and partial participation.

    Args:
        model: The global model.
        loss_fn: Loss function for training.
        train_datasets: List of N training datasets, one per client.
        num_clients: Total number of clients N.
        clients_per_round: Number of active clients per round (a).
        num_rounds: Total number of communication rounds T.
        trainer_configs: DictConfig for trainer configuration.
        aggregator_configs: DictConfig for aggregator configuration.
        metric: Metric function for evaluation.
        val_datasets: Optional list of validation datasets per client.
        logger: Optional logger instance.
        seed: Optional random seed for reproducibility.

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

    # Apply device alias to trainer_configs
    tc_dict = OmegaConf.to_container(trainer_configs, resolve=True) if trainer_configs else {}
    if device is not None:
        tc_dict["device"] = device

    # Apply local_epochs alias to trainer_configs
    if local_epochs is not None:
        if "mode" not in tc_dict:
            tc_dict["mode"] = "epoch"
        tc_dict["num_local_epochs"] = local_epochs

    trainer_configs = OmegaConf.create(tc_dict)

    # Default metric if none provided
    if metric is None:
        import numpy as np
        def _default_accuracy(y_true, y_pred):
            y_true = np.asarray(y_true)
            y_pred = np.asarray(y_pred)
            if y_pred.ndim > 1:
                y_pred = np.argmax(y_pred, axis=-1)
            return float(np.mean(y_true == y_pred))
        metric = _default_accuracy

    if seed is not None:
        random.seed(seed)

    # Create a simple logger if none provided
    if logger is None:
        logger = _SimpleLogger()

    # Ensure trainer configs have required fields
    trainer_configs = OmegaConf.create(OmegaConf.to_container(trainer_configs, resolve=True))
    if not OmegaConf.is_missing(trainer_configs, "mode"):
        pass
    else:
        trainer_configs.mode = "step"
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

    # Create N persistent client trainers
    trainers = []
    for i in range(num_clients):
        val_ds = val_datasets[i] if val_datasets is not None and i < len(val_datasets) else None
        import copy as _copy
        client_model = _copy.deepcopy(model)
        trainer = FedLUARTrainer(
            model=client_model,
            loss_fn=loss_fn,
            metric=metric,
            train_dataset=train_datasets[i],
            val_dataset=val_ds,
            train_configs=trainer_configs,
            logger=logger,
        )
        trainers.append(trainer)

    # Create aggregator
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=aggregator_configs,
        logger=logger,
    )

    # Create scheduler with num_clients = clients_per_round
    scheduler_configs = DictConfig({
        "num_clients": clients_per_round,
    })
    scheduler = SyncScheduler(
        scheduler_configs=scheduler_configs,
        aggregator=aggregator,
        logger=logger,
    )

    # Main training loop
    for round_t in range(num_rounds):
        # Step 1: Sample active clients
        all_client_ids = list(range(num_clients))
        active_ids = random.sample(all_client_ids, min(clients_per_round, num_clients))

        # Update scheduler's num_clients to match active count
        scheduler.num_clients = len(active_ids)

        # Step 2: Get global parameters (x_t, R_t) from aggregator
        global_params = scheduler.get_parameters(serial_run=True)

        # Step 3: Broadcast to active clients, train, and collect updates
        for client_id in active_ids:
            trainer = trainers[client_id]

            # Set client sample size on aggregator
            aggregator.set_client_sample_size(
                client_id, len(trainer.train_dataset)
            )

            # Load global model + recycling metadata into client
            trainer.load_parameters(global_params)

            # Run local training (inherits from VanillaTrainer)
            trainer.train(round=round_t)

            # Get partial local update (only non-recycled layers)
            local_update = trainer.get_parameters()

            # Submit to scheduler
            future = scheduler.schedule(client_id, local_update)

        # The last schedule() call triggers aggregation automatically

    # Return final global model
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
