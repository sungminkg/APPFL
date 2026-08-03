"""
L1 smoke test for FedLUARTrainer.
Verifies that the component can be constructed and each hook
(load_parameters, train, get_parameters) runs without crashing.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset
from omegaconf import DictConfig
from appfl.algorithm.trainer import FedLUARTrainer


# ---------------------------------------------------------------------------
# Tiny fixtures
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(x)


class _SimpleLogger:
    """Minimal logger that satisfies the interface used by VanillaTrainer."""
    def log_title(self, title):
        pass

    def set_title(self, title):
        pass

    def log_content(self, content):
        pass

    def info(self, msg):
        pass


def _metric(y_true, y_pred):
    """Simple accuracy metric matching the numpy-array calling convention."""
    preds = np.argmax(y_pred, axis=-1)
    return float(np.mean(preds == y_true))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_fedluar_trainer_construct():
    """FedLUARTrainer can be constructed without error."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    train_dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    train_configs = DictConfig({
        "device": "cpu",
        "mode": "step",
        "num_local_steps": 2,
        "optim": "SGD",
        "optim_args": {"lr": 0.01},
    })
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_metric,
        train_dataset=train_dataset,
        train_configs=train_configs,
        logger=_SimpleLogger(),
    )
    assert trainer is not None


def test_fedluar_trainer_load_parameters():
    """load_parameters accepts a state dict without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    train_dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    train_configs = DictConfig({
        "device": "cpu",
        "mode": "step",
        "num_local_steps": 2,
        "optim": "SGD",
        "optim_args": {"lr": 0.01},
    })
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_metric,
        train_dataset=train_dataset,
        train_configs=train_configs,
        logger=_SimpleLogger(),
    )
    # Build a fresh state dict to load
    fresh_model = _TinyModel()
    params = fresh_model.state_dict()
    trainer.load_parameters(params)


def test_fedluar_trainer_train():
    """train() completes without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    train_dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    train_configs = DictConfig({
        "device": "cpu",
        "mode": "step",
        "num_local_steps": 2,
        "optim": "SGD",
        "optim_args": {"lr": 0.01},
    })
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_metric,
        train_dataset=train_dataset,
        train_configs=train_configs,
        logger=_SimpleLogger(),
    )
    trainer.train()


def test_fedluar_trainer_get_parameters():
    """get_parameters() returns a non-None result after training."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    train_dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    train_configs = DictConfig({
        "device": "cpu",
        "mode": "step",
        "num_local_steps": 2,
        "optim": "SGD",
        "optim_args": {"lr": 0.01},
    })
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_metric,
        train_dataset=train_dataset,
        train_configs=train_configs,
        logger=_SimpleLogger(),
    )
    trainer.train()
    result = trainer.get_parameters()
    assert result is not None


def test_fedluar_trainer_full_lifecycle():
    """Full lifecycle: load_parameters -> train -> get_parameters."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    train_dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    train_configs = DictConfig({
        "device": "cpu",
        "mode": "step",
        "num_local_steps": 2,
        "optim": "SGD",
        "optim_args": {"lr": 0.01},
    })
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_metric,
        train_dataset=train_dataset,
        train_configs=train_configs,
        logger=_SimpleLogger(),
    )

    # Step 1: load parameters (simulating server broadcast)
    fresh_model = _TinyModel()
    trainer.load_parameters(fresh_model.state_dict())

    # Step 2: train
    trainer.train()

    # Step 3: get parameters (simulating client upload)
    result = trainer.get_parameters()
    assert result is not None

    # Defensively unwrap: result may be a dict or (dict, metadata)
    state = result[0] if isinstance(result, tuple) else result
    assert isinstance(state, dict)
    assert len(state) > 0
