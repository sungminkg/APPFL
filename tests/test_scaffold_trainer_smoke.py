"""
Smoke test for SCAFFOLDTrainer: construct, load_parameters, train, get_parameters.
Verifies structural contracts only — no equation math assertions.
"""

import copy
import torch
import torch.nn as nn
import numpy as np
import pytest
from collections import OrderedDict
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import TensorDataset

from appfl.algorithm.trainer import SCAFFOLDTrainer


# ---------------------------------------------------------------------------
# Tiny fixtures
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    """A minimal model for CPU smoke testing."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(x)


def _make_dataset(n_samples=16):
    """Create a small TensorDataset with random data and integer labels."""
    torch.manual_seed(42)
    x = torch.randn(n_samples, 4)
    y = torch.randint(0, 3, (n_samples,))
    return TensorDataset(x, y)


def _accuracy_metric(y_true, y_pred):
    """Simple accuracy metric matching the (y_true, y_pred_logits) convention."""
    preds = np.argmax(y_pred, axis=1)
    return float(np.mean(preds == y_true))


class _SimpleLogger:
    """Minimal logger satisfying the interface used by VanillaTrainer."""
    def log_title(self, title):
        pass

    def set_title(self, title):
        pass

    def log_content(self, content):
        pass

    def info(self, msg):
        pass


def _default_train_configs():
    return OmegaConf.create({
        "device": "cpu",
        "mode": "step",
        "num_local_steps": 2,
        "optim": "SGD",
        "optim_args": {"lr": 0.01},
        "train_batch_size": 8,
        "train_data_shuffle": False,
        "num_workers": 0,
        "optimize_memory": False,
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSCAFFOLDTrainerSmoke:
    """Structural smoke tests for SCAFFOLDTrainer."""

    def _make_trainer(self):
        model = _TinyModel()
        loss_fn = nn.CrossEntropyLoss()
        dataset = _make_dataset(16)
        configs = _default_train_configs()
        logger = _SimpleLogger()
        trainer = SCAFFOLDTrainer(
            model=model,
            loss_fn=loss_fn,
            metric=_accuracy_metric,
            train_dataset=dataset,
            train_configs=configs,
            logger=logger,
        )
        return trainer

    # -- construction --------------------------------------------------

    def test_construction(self):
        """SCAFFOLDTrainer can be constructed without error."""
        trainer = self._make_trainer()
        assert trainer is not None
        assert isinstance(trainer.model, nn.Module)

    # -- load_parameters -----------------------------------------------

    def test_load_parameters_with_state_dict(self):
        """load_parameters accepts a plain state_dict without crashing."""
        trainer = self._make_trainer()
        state = copy.deepcopy(trainer.model.state_dict())
        trainer.load_parameters(state)

    def test_load_parameters_with_tuple(self):
        """load_parameters accepts a (state_dict, metadata) tuple."""
        trainer = self._make_trainer()
        state = copy.deepcopy(trainer.model.state_dict())
        metadata = {"server_control_variate": {k: torch.zeros_like(v) for k, v in state.items()}}
        trainer.load_parameters((state, metadata))

    # -- train ---------------------------------------------------------

    def test_train_completes(self):
        """train() runs one round of local steps without error."""
        trainer = self._make_trainer()
        # Possibly need to initialise via load_parameters first
        state = copy.deepcopy(trainer.model.state_dict())
        metadata = {"server_control_variate": {k: torch.zeros_like(v) for k, v in state.items()}}
        trainer.load_parameters((state, metadata))
        trainer.train()

    # -- get_parameters ------------------------------------------------

    def test_get_parameters_structure(self):
        """get_parameters returns a tuple whose first element is a dict of tensors."""
        trainer = self._make_trainer()
        state = copy.deepcopy(trainer.model.state_dict())
        metadata = {"server_control_variate": {k: torch.zeros_like(v) for k, v in state.items()}}
        trainer.load_parameters((state, metadata))
        trainer.train()
        result = trainer.get_parameters()
        # The result should be a tuple: (model_state_dict, metadata_dict)
        assert isinstance(result, tuple), (
            f"get_parameters should return a tuple, got {type(result)}"
        )
        assert len(result) == 2, (
            f"get_parameters tuple should have 2 elements, got {len(result)}"
        )
        model_state, meta = result
        # First element: dict of tensors (model state)
        assert isinstance(model_state, (dict, OrderedDict)), (
            f"First element should be a dict, got {type(model_state)}"
        )
        for key, val in model_state.items():
            assert isinstance(val, torch.Tensor), (
                f"model_state['{key}'] should be a Tensor, got {type(val)}"
            )
        # Second element: dict (metadata / val_results), should contain delta_c_i
        assert isinstance(meta, dict), (
            f"Second element should be a dict, got {type(meta)}"
        )

    def test_get_parameters_has_model_keys(self):
        """get_parameters model state contains the expected parameter keys."""
        trainer = self._make_trainer()
        state = copy.deepcopy(trainer.model.state_dict())
        metadata = {"server_control_variate": {k: torch.zeros_like(v) for k, v in state.items()}}
        trainer.load_parameters((state, metadata))
        trainer.train()
        result = trainer.get_parameters()
        model_state = result[0] if isinstance(result, tuple) else result
        expected_keys = {"fc.weight", "fc.bias"}
        assert expected_keys.issubset(set(model_state.keys())), (
            f"Expected keys {expected_keys} in model_state, got {set(model_state.keys())}"
        )

    # -- parameter shapes unchanged ------------------------------------

    def test_parameter_shapes_preserved(self):
        """Model parameter shapes are preserved after train + get_parameters."""
        trainer = self._make_trainer()
        original_shapes = {k: v.shape for k, v in trainer.model.state_dict().items()}
        state = copy.deepcopy(trainer.model.state_dict())
        metadata = {"server_control_variate": {k: torch.zeros_like(v) for k, v in state.items()}}
        trainer.load_parameters((state, metadata))
        trainer.train()
        result = trainer.get_parameters()
        model_state = result[0] if isinstance(result, tuple) else result
        for key, expected_shape in original_shapes.items():
            assert key in model_state, f"Key '{key}' missing from returned state"
            assert model_state[key].shape == expected_shape, (
                f"Shape mismatch for '{key}': expected {expected_shape}, got {model_state[key].shape}"
            )

    # -- multi-round stability -----------------------------------------

    def test_two_rounds(self):
        """Trainer can run load_parameters -> train -> get_parameters for two rounds."""
        trainer = self._make_trainer()
        state = copy.deepcopy(trainer.model.state_dict())
        zeros_meta = {"server_control_variate": {k: torch.zeros_like(v) for k, v in state.items()}}

        for _ in range(2):
            trainer.load_parameters((state, zeros_meta))
            trainer.train()
            result = trainer.get_parameters()
            assert isinstance(result, tuple)
            model_state = result[0]
            assert isinstance(model_state, (dict, OrderedDict))
            # Use returned state for next round
            state = copy.deepcopy(model_state)
