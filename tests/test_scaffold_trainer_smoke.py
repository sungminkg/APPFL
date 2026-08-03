"""
L1 smoke test for SCAFFOLDTrainer.
Verifies that the component can be constructed and each hook
(load_parameters, train, get_parameters) runs without crashing
on a tiny CPU fixture.
"""

import torch
import torch.nn as nn
import numpy as np
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import TensorDataset

from appfl.algorithm.trainer import SCAFFOLDTrainer


# ---------------------------------------------------------------------------
# Tiny helpers
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    """A 1-layer linear model for smoke testing."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(x)


class _MinimalLogger:
    """Minimal logger satisfying the APPFL trainer logger interface.
    This is a pure side-effect stub (logging output) – not a framework
    collaborator that participates in computation."""
    def log_title(self, title):
        pass

    def set_title(self, title):
        pass

    def log_content(self, content):
        pass

    def info(self, msg):
        pass


def _make_metric():
    """Return a simple accuracy metric matching the APPFL trainer contract:
    metric(y_true: np.ndarray, y_pred: np.ndarray) -> float"""
    def metric(y_true, y_pred):
        if y_pred.ndim > 1:
            preds = y_pred.argmax(axis=1)
        else:
            preds = y_pred
        return float((preds == y_true).mean())
    return metric


def _make_train_configs():
    """Minimal DictConfig that satisfies VanillaTrainer._sanity_check."""
    return OmegaConf.create({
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
# Smoke tests
# ---------------------------------------------------------------------------

def test_scaffold_trainer_construct():
    """SCAFFOLDTrainer can be instantiated without error."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_make_metric(),
        train_dataset=dataset,
        train_configs=_make_train_configs(),
        logger=_MinimalLogger(),
    )
    assert trainer is not None


def test_scaffold_trainer_load_parameters():
    """load_parameters runs without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_make_metric(),
        train_dataset=dataset,
        train_configs=_make_train_configs(),
        logger=_MinimalLogger(),
    )
    # Provide global model parameters (plain state dict)
    params = {k: v.clone() for k, v in model.state_dict().items()}
    trainer.load_parameters(params)


def test_scaffold_trainer_train():
    """train() runs without crashing after load_parameters."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_make_metric(),
        train_dataset=dataset,
        train_configs=_make_train_configs(),
        logger=_MinimalLogger(),
    )
    params = {k: v.clone() for k, v in model.state_dict().items()}
    trainer.load_parameters(params)
    trainer.train()


def test_scaffold_trainer_get_parameters():
    """get_parameters() returns a non-None result after training."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_make_metric(),
        train_dataset=dataset,
        train_configs=_make_train_configs(),
        logger=_MinimalLogger(),
    )
    params = {k: v.clone() for k, v in model.state_dict().items()}
    trainer.load_parameters(params)
    trainer.train()
    result = trainer.get_parameters()
    assert result is not None


def test_scaffold_trainer_full_lifecycle():
    """Full lifecycle: construct → load_parameters → train → get_parameters
    for two consecutive rounds to exercise round state transitions."""
    torch.manual_seed(0)
    model = _TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    dataset = TensorDataset(
        torch.randn(8, 4),
        torch.randint(0, 3, (8,)),
    )
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_make_metric(),
        train_dataset=dataset,
        train_configs=_make_train_configs(),
        logger=_MinimalLogger(),
    )

    for round_idx in range(2):
        params = {k: v.clone() for k, v in model.state_dict().items()}
        trainer.load_parameters(params)
        trainer.train()
        result = trainer.get_parameters()
        assert result is not None

        # Defensively unwrap to verify model state is present
        state = result[0] if isinstance(result, tuple) else result
        assert isinstance(state, dict)
        assert len(state) > 0
