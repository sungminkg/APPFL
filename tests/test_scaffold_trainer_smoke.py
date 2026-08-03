"""
L1 smoke test for SCAFFOLDTrainer.
Verifies the component can be constructed and its hooks
(load_parameters, train, get_parameters) run without crashing
on a tiny CPU fixture.
"""

import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict
from omegaconf import DictConfig
from torch.utils.data import TensorDataset
from appfl.algorithm.trainer import SCAFFOLDTrainer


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


def _make_metric():
    """A real metric callable: accuracy."""
    def metric(y_true, y_pred):
        if isinstance(y_pred, np.ndarray) and y_pred.ndim == 2:
            y_pred = y_pred.argmax(axis=1)
        return float((y_pred == y_true).astype(float).mean())
    return metric


def _make_train_configs():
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


def _make_dataset():
    torch.manual_seed(42)
    X = torch.randn(8, 4)
    y = torch.randint(0, 3, (8,))
    return TensorDataset(X, y)


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

def test_scaffold_trainer_construct():
    """SCAFFOLDTrainer can be constructed without error."""
    model = _TinyModel()
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_make_metric(),
        train_dataset=_make_dataset(),
        val_dataset=None,
        train_configs=_make_train_configs(),
        logger=_SimpleLogger(),
    )
    assert trainer is not None


def test_scaffold_trainer_load_parameters():
    """load_parameters runs without crashing."""
    model = _TinyModel()
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_make_metric(),
        train_dataset=_make_dataset(),
        val_dataset=None,
        train_configs=_make_train_configs(),
        logger=_SimpleLogger(),
    )
    # Build a parameter dict matching the model's state_dict keys
    params = OrderedDict(
        {k: v.clone() for k, v in model.state_dict().items()}
    )
    trainer.load_parameters(params)


def test_scaffold_trainer_train():
    """train() runs without crashing on a tiny dataset."""
    torch.manual_seed(0)
    model = _TinyModel()
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_make_metric(),
        train_dataset=_make_dataset(),
        val_dataset=None,
        train_configs=_make_train_configs(),
        logger=_SimpleLogger(),
    )
    # Load initial parameters (simulates server broadcast)
    params = OrderedDict(
        {k: v.clone() for k, v in model.state_dict().items()}
    )
    trainer.load_parameters(params)
    # Train
    trainer.train()


def test_scaffold_trainer_get_parameters():
    """get_parameters() returns a non-None result after training."""
    torch.manual_seed(0)
    model = _TinyModel()
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_make_metric(),
        train_dataset=_make_dataset(),
        val_dataset=None,
        train_configs=_make_train_configs(),
        logger=_SimpleLogger(),
    )
    params = OrderedDict(
        {k: v.clone() for k, v in model.state_dict().items()}
    )
    trainer.load_parameters(params)
    trainer.train()
    out = trainer.get_parameters()
    assert out is not None


def test_scaffold_trainer_full_lifecycle():
    """Full lifecycle: construct -> load_parameters -> train -> get_parameters,
    simulating two consecutive rounds."""
    torch.manual_seed(0)
    model = _TinyModel()
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_make_metric(),
        train_dataset=_make_dataset(),
        val_dataset=None,
        train_configs=_make_train_configs(),
        logger=_SimpleLogger(),
    )

    for round_num in range(2):
        params = OrderedDict(
            {k: v.clone() for k, v in model.state_dict().items()}
        )
        trainer.load_parameters(params)
        trainer.train()
        out = trainer.get_parameters()
        assert out is not None
