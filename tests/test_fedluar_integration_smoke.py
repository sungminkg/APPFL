"""
Integration smoke test for FedLUAR algorithm.

Runs a full FedLUAR serial round loop for 3 rounds on a tiny 2-layer model
with 4 clients and 2 active clients per round. Asserts completion without
error and that the returned model state dict has the expected parameter keys
and tensor shapes.
"""

import copy
import logging
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict
from torch.utils.data import TensorDataset
from omegaconf import DictConfig, OmegaConf

from appfl.algorithm.aggregator import FedLUARAggregator
from appfl.algorithm.trainer import FedLUARTrainer


# ---------------------------------------------------------------------------
# Tiny model
# ---------------------------------------------------------------------------
class TinyModel(nn.Module):
    """A minimal 2-layer model for testing."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 3)
        self.fc2 = nn.Linear(3, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


# ---------------------------------------------------------------------------
# Minimal logger that satisfies the framework's logger interface
# ---------------------------------------------------------------------------
class _MinimalLogger:
    def info(self, msg, *a, **kw):
        pass

    def debug(self, msg, *a, **kw):
        pass

    def warning(self, msg, *a, **kw):
        pass

    def error(self, msg, *a, **kw):
        pass

    def log_title(self, title):
        pass

    def set_title(self, title):
        pass

    def log_content(self, content):
        pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_dataset(n_samples=16, n_features=4, n_classes=2, seed=42):
    torch.manual_seed(seed)
    x = torch.randn(n_samples, n_features)
    y = torch.randint(0, n_classes, (n_samples,))
    return TensorDataset(x, y)


def _accuracy_metric(y_true, y_pred):
    """Simple accuracy metric matching the framework's expected signature."""
    preds = np.argmax(y_pred, axis=-1) if y_pred.ndim > 1 else y_pred
    return float(np.mean(preds == y_true))


def _make_train_configs():
    return OmegaConf.create({
        "device": "cpu",
        "mode": "step",
        "num_local_steps": 2,
        "optim": "SGD",
        "optim_args": {"lr": 0.01},
        "train_batch_size": 8,
        "train_data_shuffle": False,
        "num_workers": 0,
        "train_drop_last": False,
    })


# ---------------------------------------------------------------------------
# Test: full serial round loop
# ---------------------------------------------------------------------------
def test_fedluar_serial_round_loop():
    """
    Run 3 rounds of FedLUAR with 4 total clients, 2 active per round.
    Verify: completes without error, final model has correct keys & shapes.
    """
    torch.manual_seed(0)

    num_rounds = 3
    num_clients = 4
    num_active = 2

    logger = _MinimalLogger()
    loss_fn = nn.CrossEntropyLoss()

    # Reference model (server side)
    server_model = TinyModel()
    expected_keys = set(server_model.state_dict().keys())
    expected_shapes = {k: v.shape for k, v in server_model.state_dict().items()}

    # ---------- Aggregator ----------
    aggregator = FedLUARAggregator(
        model=copy.deepcopy(server_model),
        aggregator_configs=DictConfig({}),
        logger=logger,
    )

    # ---------- Per-client trainers and datasets ----------
    trainers = {}
    for cid in range(num_clients):
        ds = _make_dataset(n_samples=16, seed=cid)
        trainer = FedLUARTrainer(
            model=copy.deepcopy(server_model),
            loss_fn=copy.deepcopy(loss_fn),
            metric=_accuracy_metric,
            train_dataset=ds,
            train_configs=_make_train_configs(),
            logger=logger,
        )
        trainers[cid] = trainer

    # Register sample sizes (framework pattern)
    for cid in range(num_clients):
        aggregator.set_client_sample_size(cid, 16)

    # ---------- Serial round loop ----------
    for rnd in range(num_rounds):
        # Get global parameters from the aggregator
        global_params = aggregator.get_parameters()
        if isinstance(global_params, tuple):
            global_params = global_params[0]

        # Select active clients for this round
        active_clients = list(range(rnd % (num_clients - num_active + 1),
                                     rnd % (num_clients - num_active + 1) + num_active))
        # Ensure valid client ids
        active_clients = [c % num_clients for c in active_clients]

        local_models = {}
        for cid in active_clients:
            trainer = trainers[cid]
            # Load global model into trainer
            trainer.load_parameters(copy.deepcopy(global_params))
            # Local training
            trainer.train(round=rnd)
            # Get local update
            params = trainer.get_parameters()
            if isinstance(params, tuple):
                local_models[cid] = params[0]
            else:
                local_models[cid] = params

        # Aggregate
        aggregated = aggregator.aggregate(local_models)

    # ---------- Assertions ----------
    # Get final global model
    final_params = aggregator.get_parameters()
    if isinstance(final_params, tuple):
        final_params = final_params[0]

    assert isinstance(final_params, (dict, OrderedDict)), (
        f"Expected dict-like final params, got {type(final_params)}"
    )

    # Check keys match the original model
    final_keys = set(final_params.keys())
    assert final_keys == expected_keys, (
        f"Key mismatch. Missing: {expected_keys - final_keys}, "
        f"Extra: {final_keys - expected_keys}"
    )

    # Check tensor shapes match
    for k in expected_keys:
        assert final_params[k].shape == expected_shapes[k], (
            f"Shape mismatch for '{k}': expected {expected_shapes[k]}, "
            f"got {final_params[k].shape}"
        )

    # Check all values are finite tensors
    for k, v in final_params.items():
        assert isinstance(v, torch.Tensor), f"'{k}' is not a Tensor"
        assert torch.isfinite(v).all(), f"'{k}' contains non-finite values"


def test_fedluar_aggregator_constructs():
    """Verify FedLUARAggregator can be instantiated."""
    model = TinyModel()
    logger = _MinimalLogger()
    agg = FedLUARAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=logger,
    )
    assert agg is not None
    params = agg.get_parameters()
    if isinstance(params, tuple):
        params = params[0]
    assert isinstance(params, (dict, OrderedDict))
    assert set(params.keys()) == set(model.state_dict().keys())


def test_fedluar_trainer_constructs():
    """Verify FedLUARTrainer can be instantiated."""
    model = TinyModel()
    ds = _make_dataset()
    logger = _MinimalLogger()
    trainer = FedLUARTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=_accuracy_metric,
        train_dataset=ds,
        train_configs=_make_train_configs(),
        logger=logger,
    )
    assert trainer is not None
    # Verify get_parameters returns model state
    params = trainer.get_parameters()
    if isinstance(params, tuple):
        params = params[0]
    assert isinstance(params, (dict, OrderedDict))
    assert set(params.keys()) == set(model.state_dict().keys())


if __name__ == "__main__":
    test_fedluar_aggregator_constructs()
    print("PASS: test_fedluar_aggregator_constructs")
    test_fedluar_trainer_constructs()
    print("PASS: test_fedluar_trainer_constructs")
    test_fedluar_serial_round_loop()
    print("PASS: test_fedluar_serial_round_loop")
