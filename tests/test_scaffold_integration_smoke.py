"""
Integration smoke test for SCAFFOLD serial training loop.

Verifies that a full SCAFFOLD serial training loop completes 3 rounds with
4 clients (2 clients_per_round) using a small linear model, CrossEntropyLoss,
and CPU TensorDataset fixtures, and returns a final global model state dict
whose keys match the original model's state_dict keys.
"""

import copy
import torch
import torch.nn as nn
import numpy as np
import pytest
from collections import OrderedDict
from typing import Dict, Union, Tuple
from torch.utils.data import TensorDataset
from omegaconf import OmegaConf, DictConfig

from appfl.algorithm.trainer import SCAFFOLDTrainer
from appfl.algorithm.aggregator.base_aggregator import BaseAggregator
from appfl.algorithm.scheduler.sync_scheduler import SyncScheduler


# ---------------------------------------------------------------------------
# Tiny model
# ---------------------------------------------------------------------------
class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(x)


# ---------------------------------------------------------------------------
# Simple FedAvg-style aggregator (real subclass of BaseAggregator)
# ---------------------------------------------------------------------------
class SimpleFedAvgAggregator(BaseAggregator):
    """Minimal real aggregator that averages local models."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.global_state = copy.deepcopy(model.state_dict())

    def aggregate(self, local_models: Dict, **kwargs):
        # local_models is dict[client_id -> state_dict or (state_dict, metadata)]
        states = []
        for cid, val in local_models.items():
            if isinstance(val, tuple):
                states.append(val[0])
            else:
                states.append(val)
        avg = OrderedDict()
        for key in self.global_state:
            avg[key] = torch.stack([s[key].float() for s in states]).mean(dim=0)
        self.global_state = avg
        return copy.deepcopy(avg)

    def get_parameters(self, **kwargs):
        return copy.deepcopy(self.global_state)


# ---------------------------------------------------------------------------
# Minimal logger that satisfies the framework's logger interface
# ---------------------------------------------------------------------------
class SimpleLogger:
    def info(self, msg):
        pass

    def debug(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass

    def log_title(self, title):
        pass

    def set_title(self, title):
        pass

    def log_content(self, content):
        pass


# ---------------------------------------------------------------------------
# Simple accuracy metric
# ---------------------------------------------------------------------------
def simple_metric(y_true, y_pred):
    if y_pred.ndim > 1:
        pred_labels = np.argmax(y_pred, axis=1)
    else:
        pred_labels = y_pred
    return np.mean(pred_labels == y_true.flatten())


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def seed():
    torch.manual_seed(42)
    np.random.seed(42)


@pytest.fixture
def model():
    return TinyModel()


@pytest.fixture
def original_keys(model):
    return set(model.state_dict().keys())


@pytest.fixture
def loss_fn():
    return nn.CrossEntropyLoss()


@pytest.fixture
def logger():
    return SimpleLogger()


@pytest.fixture
def datasets():
    """Create 4 tiny TensorDataset fixtures for 4 clients."""
    all_ds = []
    for i in range(4):
        x = torch.randn(16, 4)
        y = torch.randint(0, 3, (16,))
        all_ds.append(TensorDataset(x, y))
    return all_ds


@pytest.fixture
def train_configs():
    return OmegaConf.create(
        {
            "mode": "step",
            "num_local_steps": 2,
            "optim": "SGD",
            "optim_args": {"lr": 0.01},
            "device": "cpu",
            "do_validation": False,
            "do_pre_validation": False,
            "train_batch_size": 8,
            "train_data_shuffle": False,
            "num_workers": 0,
        }
    )


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------
def test_scaffold_serial_loop(seed, model, original_keys, loss_fn, logger, datasets, train_configs):
    """
    Full SCAFFOLD serial training loop: 3 rounds, 4 clients, 2 clients_per_round.
    Asserts completion and that the final global model keys match the original.
    """
    num_clients = 2  # clients_per_round (sync scheduler expects this many per round)
    num_rounds = 3
    total_clients = 4

    # Build aggregator from the global model
    aggregator = SimpleFedAvgAggregator(model)

    # Build scheduler
    scheduler_configs = OmegaConf.create({"num_clients": num_clients})
    scheduler = SyncScheduler(scheduler_configs, aggregator, logger)

    # Build one SCAFFOLDTrainer per client
    trainers = []
    for cid in range(total_clients):
        client_model = copy.deepcopy(model)
        trainer = SCAFFOLDTrainer(
            model=client_model,
            loss_fn=copy.deepcopy(loss_fn),
            metric=simple_metric,
            train_dataset=datasets[cid],
            val_dataset=None,
            train_configs=copy.deepcopy(train_configs),
            logger=logger,
            client_id=cid,
        )
        trainers.append(trainer)

    # Run serial rounds
    for round_idx in range(num_rounds):
        # Select 2 clients for this round (round-robin)
        selected = [round_idx * num_clients % total_clients + j for j in range(num_clients)]
        selected = [s % total_clients for s in selected]

        # Get global parameters and distribute to selected clients
        global_params = aggregator.get_parameters()
        for cid in selected:
            trainers[cid].load_parameters(copy.deepcopy(global_params))

        # Each selected client trains and submits
        futures = []
        for cid in selected:
            trainers[cid].train(round=round_idx)
            local_params = trainers[cid].get_parameters()
            # get_parameters may return (state_dict, val_results) or just state_dict
            if isinstance(local_params, tuple):
                local_state = local_params[0]
            else:
                local_state = local_params
            future = scheduler.schedule(cid, local_state)
            futures.append(future)

        # Wait for aggregation (synchronous, should be immediate)
        for f in futures:
            result = f.result(timeout=5)
            assert result is not None

    # Final global model
    final_params = aggregator.get_parameters()
    assert isinstance(final_params, (dict, OrderedDict))

    # Keys must match original model's state_dict keys
    final_keys = set(final_params.keys())
    assert final_keys == original_keys, (
        f"Key mismatch: expected {original_keys}, got {final_keys}"
    )

    # Shapes must match too
    ref_model = TinyModel()
    ref_state = ref_model.state_dict()
    for key in original_keys:
        assert final_params[key].shape == ref_state[key].shape, (
            f"Shape mismatch for {key}: expected {ref_state[key].shape}, "
            f"got {final_params[key].shape}"
        )

    # Values should be tensors
    for key in final_params:
        assert isinstance(final_params[key], torch.Tensor)


def test_scaffold_trainer_hooks_smoke(seed, model, loss_fn, logger, datasets, train_configs):
    """
    Verify that SCAFFOLDTrainer can be constructed and its hooks
    (load_parameters, train, get_parameters) run without crashing.
    """
    trainer = SCAFFOLDTrainer(
        model=copy.deepcopy(model),
        loss_fn=copy.deepcopy(loss_fn),
        metric=simple_metric,
        train_dataset=datasets[0],
        val_dataset=None,
        train_configs=copy.deepcopy(train_configs),
        logger=logger,
        client_id=0,
    )

    # load_parameters
    global_params = copy.deepcopy(model.state_dict())
    trainer.load_parameters(global_params)

    # train
    trainer.train(round=0)

    # get_parameters
    result = trainer.get_parameters()
    assert result is not None

    # The result should contain a state dict (possibly as tuple)
    if isinstance(result, tuple):
        state = result[0]
        assert isinstance(result[1], dict)  # val_results metadata
    else:
        state = result

    assert isinstance(state, (dict, OrderedDict))
    expected_keys = set(model.state_dict().keys())
    assert set(state.keys()) == expected_keys
