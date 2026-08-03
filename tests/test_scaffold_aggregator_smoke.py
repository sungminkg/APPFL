"""
L1 smoke test for SCAFFOLDAggregator.
Verifies that the component can be constructed and its hooks
(aggregate, get_parameters) run without crashing on tiny CPU inputs.
"""
import copy
import torch
import torch.nn as nn
from collections import OrderedDict
from omegaconf import DictConfig

from appfl.algorithm.aggregator import SCAFFOLDAggregator


# ---------------------------------------------------------------------------
# Tiny model for testing
# ---------------------------------------------------------------------------
class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2, bias=False)

    def forward(self, x):
        return self.fc(x)


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

def test_scaffold_aggregator_construct():
    """SCAFFOLDAggregator can be constructed without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )
    assert aggregator is not None


def test_scaffold_aggregator_get_parameters():
    """get_parameters returns something without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )
    result = aggregator.get_parameters()
    assert result is not None


def test_scaffold_aggregator_aggregate():
    """aggregate runs on tiny local models without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )
    # Register two clients with sample sizes
    aggregator.set_client_sample_size("client_0", 10)
    aggregator.set_client_sample_size("client_1", 10)

    # Build two local model updates (state dicts with slight perturbation)
    base_state = model.state_dict()
    local_models = {}
    for i in range(2):
        local_state = OrderedDict()
        for k, v in base_state.items():
            local_state[k] = v + (i + 1) * 0.01
        local_models[f"client_{i}"] = local_state

    result = aggregator.aggregate(local_models)
    assert result is not None


def test_scaffold_aggregator_aggregate_then_get_parameters():
    """Full lifecycle: aggregate then get_parameters without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )
    aggregator.set_client_sample_size("client_0", 8)
    aggregator.set_client_sample_size("client_1", 12)

    base_state = model.state_dict()
    local_models = {}
    for i in range(2):
        local_state = OrderedDict()
        for k, v in base_state.items():
            local_state[k] = v + (i + 1) * 0.1
        local_models[f"client_{i}"] = local_state

    agg_result = aggregator.aggregate(local_models)
    assert agg_result is not None

    params_result = aggregator.get_parameters()
    assert params_result is not None

    # Defensively unwrap to check it contains model-shaped parameters
    state = params_result[0] if isinstance(params_result, tuple) else params_result
    if isinstance(state, dict):
        assert len(state) > 0


def test_scaffold_aggregator_multiple_rounds():
    """Two consecutive aggregate rounds complete without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs=DictConfig({}),
        logger=None,
    )
    aggregator.set_client_sample_size("client_0", 5)
    aggregator.set_client_sample_size("client_1", 5)

    base_state = model.state_dict()

    for rnd in range(2):
        local_models = {}
        for i in range(2):
            local_state = OrderedDict()
            for k, v in base_state.items():
                local_state[k] = v + (rnd + 1) * (i + 1) * 0.05
            local_models[f"client_{i}"] = local_state

        result = aggregator.aggregate(local_models)
        assert result is not None

        params = aggregator.get_parameters()
        assert params is not None
