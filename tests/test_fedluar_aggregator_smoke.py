"""
L1 smoke test for FedLUARAggregator.
Verifies that the component can be constructed and its hooks called
without crashing on tiny CPU inputs. No equation correctness is checked.
"""

import torch
import torch.nn as nn
from collections import OrderedDict
from omegaconf import DictConfig

from appfl.algorithm.aggregator import FedLUARAggregator


# ---------------------------------------------------------------------------
# Tiny model fixture
# ---------------------------------------------------------------------------
class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 3, bias=False)
        self.fc2 = nn.Linear(3, 2, bias=False)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_local_models(global_state, n_clients=2):
    """Create n_clients slightly perturbed copies of global_state."""
    torch.manual_seed(42)
    local_models = {}
    for i in range(n_clients):
        local = OrderedDict()
        for name, tensor in global_state.items():
            local[name] = tensor.clone() + 0.01 * torch.randn_like(tensor)
        local_models[f"client_{i}"] = local
    return local_models


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_fedluar_aggregator_construct():
    """FedLUARAggregator can be constructed with a tiny model."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator_configs = DictConfig({})
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=aggregator_configs,
        logger=None,
    )
    assert aggregator is not None


def test_fedluar_aggregator_get_parameters_before_aggregate():
    """get_parameters returns something before any aggregation round."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )
    out = aggregator.get_parameters()
    # Unwrap defensively – could be dict or (dict, metadata)
    state = out[0] if isinstance(out, tuple) else out
    assert state is not None
    assert len(state) > 0


def test_fedluar_aggregator_aggregate_round0():
    """aggregate completes without error on round 0 with 2 clients."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )

    global_state = model.state_dict()
    local_models = _make_local_models(global_state, n_clients=2)

    result = aggregator.aggregate(local_models)
    assert result is not None


def test_fedluar_aggregator_aggregate_two_rounds():
    """aggregate completes for two consecutive rounds."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )

    # Round 0
    global_state = model.state_dict()
    local_models_r0 = _make_local_models(global_state, n_clients=2)
    result_r0 = aggregator.aggregate(local_models_r0)
    assert result_r0 is not None

    # Round 1 – use the updated global state as base for new local models
    state_r0 = result_r0[0] if isinstance(result_r0, tuple) else result_r0
    local_models_r1 = _make_local_models(state_r0, n_clients=2)
    result_r1 = aggregator.aggregate(local_models_r1)
    assert result_r1 is not None


def test_fedluar_aggregator_get_parameters_after_aggregate():
    """get_parameters works after an aggregation round."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )

    global_state = model.state_dict()
    local_models = _make_local_models(global_state, n_clients=2)
    aggregator.aggregate(local_models)

    out = aggregator.get_parameters()
    state = out[0] if isinstance(out, tuple) else out
    assert state is not None
    assert len(state) > 0


def test_fedluar_aggregator_set_client_sample_size():
    """set_client_sample_size does not crash."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )
    aggregator.set_client_sample_size("client_0", 100)
    aggregator.set_client_sample_size("client_1", 200)
    # Now aggregate with sample-size weighting
    aggregator.client_weights_mode = "sample_size"
    global_state = model.state_dict()
    local_models = _make_local_models(global_state, n_clients=2)
    result = aggregator.aggregate(local_models)
    assert result is not None
