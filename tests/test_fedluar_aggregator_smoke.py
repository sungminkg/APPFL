"""
L1 smoke test for FedLUARAggregator.
Verifies that the component can be constructed through its real framework
interface and that each hook (aggregate, get_parameters) runs once on a
tiny CPU input without crashing.
"""

import torch
import torch.nn as nn
from collections import OrderedDict
from omegaconf import DictConfig

from appfl.algorithm.aggregator import FedLUARAggregator


# ---------------------------------------------------------------------------
# Tiny deterministic model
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
def _make_local_model(model: nn.Module, seed: int) -> OrderedDict:
    """Create a fake local-model state dict slightly perturbed from the global."""
    torch.manual_seed(seed)
    state = OrderedDict()
    for name, param in model.state_dict().items():
        state[name] = param.clone() + torch.randn_like(param.float()) * 0.1
    return state


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_fedluar_aggregator_construct():
    """FedLUARAggregator can be instantiated with the standard aggregator interface."""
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
    """get_parameters returns the initial model state before any aggregation."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator_configs = DictConfig({})
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=aggregator_configs,
        logger=None,
    )
    result = aggregator.get_parameters()
    # Defensively unwrap if tuple
    state = result[0] if isinstance(result, tuple) else result
    assert state is not None


def test_fedluar_aggregator_aggregate_single_round():
    """aggregate runs without crashing for one round with 2 clients."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator_configs = DictConfig({})
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=aggregator_configs,
        logger=None,
    )

    # Simulate two clients sending local model state dicts
    local_models = {
        "client_0": _make_local_model(model, seed=1),
        "client_1": _make_local_model(model, seed=2),
    }

    result = aggregator.aggregate(local_models)
    # Defensively unwrap if tuple
    state = result[0] if isinstance(result, tuple) else result
    assert state is not None


def test_fedluar_aggregator_get_parameters_after_aggregate():
    """get_parameters returns updated state after aggregation."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator_configs = DictConfig({})
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=aggregator_configs,
        logger=None,
    )

    local_models = {
        "client_0": _make_local_model(model, seed=1),
        "client_1": _make_local_model(model, seed=2),
    }
    aggregator.aggregate(local_models)

    result = aggregator.get_parameters()
    state = result[0] if isinstance(result, tuple) else result
    assert state is not None


def test_fedluar_aggregator_multiple_rounds():
    """aggregate + get_parameters over two consecutive rounds without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator_configs = DictConfig({})
    aggregator = FedLUARAggregator(
        model=model,
        aggregator_configs=aggregator_configs,
        logger=None,
    )

    for round_idx in range(2):
        local_models = {
            "client_0": _make_local_model(model, seed=10 + round_idx),
            "client_1": _make_local_model(model, seed=20 + round_idx),
        }
        agg_result = aggregator.aggregate(local_models)
        agg_state = agg_result[0] if isinstance(agg_result, tuple) else agg_result
        assert agg_state is not None

        params_result = aggregator.get_parameters()
        params_state = params_result[0] if isinstance(params_result, tuple) else params_result
        assert params_state is not None
