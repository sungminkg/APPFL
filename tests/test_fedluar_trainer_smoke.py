"""
L1 smoke test for FedLUARTrainer.
Constructs the trainer through its real framework interface, calls each hook
(load_parameters, train, get_parameters) once on a tiny CPU input, and asserts
only that nothing crashes.
"""

import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict
from omegaconf import DictConfig
from torch.utils.data import TensorDataset

from appfl.algorithm.trainer import FedLUARTrainer
from appfl.logger import ClientAgentFileLogger


# ---------------------------------------------------------------------------
# Tiny fixtures
# ---------------------------------------------------------------------------

def _make_model():
    """A minimal 2-layer linear model."""
    return nn.Sequential(
        OrderedDict([
            ("fc1", nn.Linear(4, 3)),
            ("fc2", nn.Linear(3, 2)),
        ])
    )


def _make_dataset():
    """8-sample dataset: 4 features, 2 classes."""
    torch.manual_seed(0)
    X = torch.randn(8, 4)
    y = torch.randint(0, 2, (8,))
    return TensorDataset(X, y)


def _metric(y_true, y_pred):
    """Simple accuracy metric matching the numpy-array interface the trainer uses."""
    preds = y_pred.argmax(axis=-1)
    return float((preds == y_true).astype(float).mean())


def _train_configs():
    """Minimal DictConfig that satisfies VanillaTrainer._sanity_check."""
    return DictConfig({
        "mode": "step",
        "num_local_steps": 2,
        "device": "cpu",
        "optim": "SGD",
        "optim_args": {"lr": 0.01},
        "train_batch_size": 4,
        "train_data_shuffle": False,
        "num_workers": 0,
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_fedluar_trainer_construct():
    """FedLUARTrainer can be constructed without error."""
    model = _make_model()
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_metric,
        train_dataset=_make_dataset(),
        train_configs=_train_configs(),
        logger=ClientAgentFileLogger(),
    )
    assert trainer is not None


def test_fedluar_trainer_load_parameters():
    """load_parameters accepts a state dict without crashing."""
    model = _make_model()
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_metric,
        train_dataset=_make_dataset(),
        train_configs=_train_configs(),
        logger=ClientAgentFileLogger(),
    )
    # Create global params to load (a copy of the model's own state)
    global_params = OrderedDict(
        {k: v.clone() for k, v in model.state_dict().items()}
    )
    trainer.load_parameters(global_params)


def test_fedluar_trainer_train():
    """train() completes one round of local training without crashing."""
    model = _make_model()
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_metric,
        train_dataset=_make_dataset(),
        train_configs=_train_configs(),
        logger=ClientAgentFileLogger(),
    )
    trainer.train()


def test_fedluar_trainer_get_parameters():
    """get_parameters() returns a non-None result after training."""
    model = _make_model()
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_metric,
        train_dataset=_make_dataset(),
        train_configs=_train_configs(),
        logger=ClientAgentFileLogger(),
    )
    trainer.train()
    result = trainer.get_parameters()
    assert result is not None


def test_fedluar_trainer_full_lifecycle():
    """Full lifecycle: load_parameters -> train -> get_parameters."""
    model = _make_model()
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_metric,
        train_dataset=_make_dataset(),
        train_configs=_train_configs(),
        logger=ClientAgentFileLogger(),
    )
    # Simulate receiving global model
    global_params = OrderedDict(
        {k: v.clone() for k, v in model.state_dict().items()}
    )
    trainer.load_parameters(global_params)

    # Local training
    trainer.train()

    # Return local update
    result = trainer.get_parameters()
    assert result is not None

    # Defensively unwrap: result may be dict or (dict, metadata)
    state = result[0] if isinstance(result, tuple) else result
    assert isinstance(state, (dict, OrderedDict))
    assert len(state) > 0
