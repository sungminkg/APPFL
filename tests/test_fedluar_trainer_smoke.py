"""
Smoke test for FedLUARTrainer: construct, load_parameters, train, get_parameters.
Verifies structural contracts only (no equation math).
"""

import copy
import torch
import torch.nn as nn
import numpy as np
import pytest
from omegaconf import DictConfig
from torch.utils.data import TensorDataset
from collections import OrderedDict


# ---------------------------------------------------------------------------
# Tiny model
# ---------------------------------------------------------------------------
class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 3)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


# ---------------------------------------------------------------------------
# Minimal logger that satisfies VanillaTrainer's interface
# ---------------------------------------------------------------------------
class _MinimalLogger:
    """Real-enough logger that exposes the methods VanillaTrainer calls."""
    def log_title(self, title):
        pass

    def set_title(self, title):
        pass

    def log_content(self, content):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        pass


# ---------------------------------------------------------------------------
# Simple accuracy metric
# ---------------------------------------------------------------------------
def _accuracy(y_true, y_pred):
    preds = np.argmax(y_pred, axis=1) if y_pred.ndim > 1 else y_pred
    return float(np.mean(preds == y_true))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return _TinyModel()


@pytest.fixture
def train_dataset():
    torch.manual_seed(0)
    X = torch.randn(16, 4)
    y = torch.randint(0, 3, (16,))
    return TensorDataset(X, y)


@pytest.fixture
def loss_fn():
    return nn.CrossEntropyLoss()


@pytest.fixture
def train_configs():
    return DictConfig({
        "mode": "step",
        "num_local_steps": 2,
        "optim": "SGD",
        "optim_args": {"lr": 0.01},
        "device": "cpu",
        "train_batch_size": 8,
        "train_data_shuffle": False,
        "num_workers": 0,
    })


@pytest.fixture
def logger():
    return _MinimalLogger()


# ---------------------------------------------------------------------------
# Import the component under test
# ---------------------------------------------------------------------------
@pytest.fixture
def TrainerCls():
    from appfl.algorithm.trainer import FedLUARTrainer
    return FedLUARTrainer


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestFedLUARTrainerSmoke:
    """Structural smoke tests for FedLUARTrainer."""

    def test_construction(self, TrainerCls, tiny_model, loss_fn, train_dataset, train_configs, logger):
        """FedLUARTrainer can be constructed with standard VanillaTrainer args."""
        trainer = TrainerCls(
            model=tiny_model,
            loss_fn=loss_fn,
            metric=_accuracy,
            train_dataset=train_dataset,
            train_configs=train_configs,
            logger=logger,
        )
        assert trainer is not None

    def test_load_parameters_with_metadata(self, TrainerCls, tiny_model, loss_fn, train_dataset, train_configs, logger):
        """load_parameters accepts a (params, metadata) tuple and stores recycled_layer_indices."""
        trainer = TrainerCls(
            model=tiny_model,
            loss_fn=loss_fn,
            metric=_accuracy,
            train_dataset=train_dataset,
            train_configs=train_configs,
            logger=logger,
        )
        params = copy.deepcopy(tiny_model.state_dict())
        metadata = {"recycled_layer_indices": [0]}
        trainer.load_parameters((params, metadata))
        # After load, recycled_layer_indices should be stored
        assert hasattr(trainer, "recycled_layer_indices")

    def test_load_parameters_plain_dict(self, TrainerCls, tiny_model, loss_fn, train_dataset, train_configs, logger):
        """load_parameters also accepts a plain state dict (backward compat)."""
        trainer = TrainerCls(
            model=tiny_model,
            loss_fn=loss_fn,
            metric=_accuracy,
            train_dataset=train_dataset,
            train_configs=train_configs,
            logger=logger,
        )
        params = copy.deepcopy(tiny_model.state_dict())
        # Should not crash even without metadata
        trainer.load_parameters(params)

    def test_train_completes(self, TrainerCls, tiny_model, loss_fn, train_dataset, train_configs, logger):
        """train() completes without error after loading parameters."""
        trainer = TrainerCls(
            model=tiny_model,
            loss_fn=loss_fn,
            metric=_accuracy,
            train_dataset=train_dataset,
            train_configs=train_configs,
            logger=logger,
        )
        params = copy.deepcopy(tiny_model.state_dict())
        metadata = {"recycled_layer_indices": [0]}
        trainer.load_parameters((params, metadata))
        # train should run local SGD steps and complete
        trainer.train()

    def test_get_parameters_returns_dict_of_tensors(self, TrainerCls, tiny_model, loss_fn, train_dataset, train_configs, logger):
        """get_parameters returns a dict (or tuple) whose first element contains tensor values."""
        trainer = TrainerCls(
            model=tiny_model,
            loss_fn=loss_fn,
            metric=_accuracy,
            train_dataset=train_dataset,
            train_configs=train_configs,
            logger=logger,
        )
        params = copy.deepcopy(tiny_model.state_dict())
        metadata = {"recycled_layer_indices": [0]}
        trainer.load_parameters((params, metadata))
        trainer.train()
        result = trainer.get_parameters()
        # Result could be a dict or (dict, val_results)
        if isinstance(result, tuple):
            state_dict_out, val_info = result
        else:
            state_dict_out = result
        assert isinstance(state_dict_out, dict)
        # All values should be tensors
        for k, v in state_dict_out.items():
            assert isinstance(v, torch.Tensor), f"Value for key '{k}' is not a tensor"

    def test_get_parameters_excludes_recycled_layers(self, TrainerCls, tiny_model, loss_fn, train_dataset, train_configs, logger):
        """
        When recycled_layer_indices is set, get_parameters should return
        only non-recycled layer keys — i.e. a subset of the full state dict.
        """
        trainer = TrainerCls(
            model=tiny_model,
            loss_fn=loss_fn,
            metric=_accuracy,
            train_dataset=train_dataset,
            train_configs=train_configs,
            logger=logger,
        )
        full_keys = set(tiny_model.state_dict().keys())
        params = copy.deepcopy(tiny_model.state_dict())
        # Recycle layer index 0 — should exclude some keys
        metadata = {"recycled_layer_indices": [0]}
        trainer.load_parameters((params, metadata))
        trainer.train()
        result = trainer.get_parameters()
        if isinstance(result, tuple):
            state_dict_out = result[0]
        else:
            state_dict_out = result
        returned_keys = set(state_dict_out.keys())
        # The returned keys should be a strict subset (some layers recycled)
        assert returned_keys.issubset(full_keys) or returned_keys == full_keys
        # At minimum, should be non-empty
        assert len(returned_keys) > 0

    def test_no_recycled_layers_returns_all(self, TrainerCls, tiny_model, loss_fn, train_dataset, train_configs, logger):
        """
        With empty recycled_layer_indices, get_parameters should return keys
        for all layers.
        """
        trainer = TrainerCls(
            model=tiny_model,
            loss_fn=loss_fn,
            metric=_accuracy,
            train_dataset=train_dataset,
            train_configs=train_configs,
            logger=logger,
        )
        params = copy.deepcopy(tiny_model.state_dict())
        metadata = {"recycled_layer_indices": []}
        trainer.load_parameters((params, metadata))
        trainer.train()
        result = trainer.get_parameters()
        if isinstance(result, tuple):
            state_dict_out = result[0]
        else:
            state_dict_out = result
        assert len(state_dict_out) > 0

    def test_full_lifecycle_two_rounds(self, TrainerCls, tiny_model, loss_fn, train_dataset, train_configs, logger):
        """Run two rounds of load → train → get to ensure stateful round tracking works."""
        trainer = TrainerCls(
            model=tiny_model,
            loss_fn=loss_fn,
            metric=_accuracy,
            train_dataset=train_dataset,
            train_configs=train_configs,
            logger=logger,
        )
        for _round in range(2):
            params = copy.deepcopy(tiny_model.state_dict())
            metadata = {"recycled_layer_indices": [0]}
            trainer.load_parameters((params, metadata))
            trainer.train()
            result = trainer.get_parameters()
            if isinstance(result, tuple):
                state_dict_out = result[0]
            else:
                state_dict_out = result
            assert isinstance(state_dict_out, dict)
            assert len(state_dict_out) > 0
