"""
L1 Smoke test for SCAFFOLDAggregator.
Verifies that the component can be constructed and its hooks
(aggregate, get_parameters) run without crashing on tiny CPU inputs.
"""

import torch
import torch.nn as nn
from collections import OrderedDict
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
    """SCAFFOLDAggregator can be constructed with a tiny model."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(model=model)
    assert aggregator is not None


def test_scaffold_aggregator_get_parameters():
    """get_parameters runs without crashing and returns non-None."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(model=model)
    result = aggregator.get_parameters()
    assert result is not None
    # Defensively unwrap if tuple
    state = result[0] if isinstance(result, tuple) else result
    assert isinstance(state, (dict, OrderedDict))


def test_scaffold_aggregator_aggregate():
    """aggregate runs with two client updates without crashing."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(model=model)

    # Register two clients with sample sizes
    aggregator.set_client_sample_size("client_0", 10)
    aggregator.set_client_sample_size("client_1", 10)

    # Build two fake client local model updates as state dicts
    # Each client returns a slightly perturbed copy of the global model params
    global_params = aggregator.get_parameters()
    global_state = global_params[0] if isinstance(global_params, tuple) else global_params

    client_updates = {}
    for i in range(2):
        client_id = f"client_{i}"
        local_state = OrderedDict()
        for k, v in global_state.items():
            local_state[k] = v.clone() + (i + 1) * 0.01
        client_updates[client_id] = local_state

    # Call aggregate with the client updates
    result = aggregator.aggregate(client_updates)
    assert result is not None


def test_scaffold_aggregator_aggregate_with_metadata():
    """
    aggregate runs when client updates include SCAFFOLD-specific metadata
    (control variate deltas) without crashing.
    """
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(model=model)

    aggregator.set_client_sample_size("client_0", 8)
    aggregator.set_client_sample_size("client_1", 12)

    global_params = aggregator.get_parameters()
    global_state = global_params[0] if isinstance(global_params, tuple) else global_params

    # Build client updates – some implementations expect (state_dict, metadata)
    # tuples where metadata carries control variate deltas.
    client_updates = {}
    for i in range(2):
        client_id = f"client_{i}"
        local_state = OrderedDict()
        control_delta = OrderedDict()
        for k, v in global_state.items():
            local_state[k] = v.clone() + (i + 1) * 0.02
            control_delta[k] = torch.zeros_like(v) + (i + 1) * 0.001
        # Provide as tuple (local_model, metadata_with_control_delta)
        client_updates[client_id] = (local_state, {"control_variate_delta": control_delta})

    result = aggregator.aggregate(client_updates)
    assert result is not None


def test_scaffold_aggregator_two_rounds():
    """Run aggregate twice to ensure state persists across rounds."""
    torch.manual_seed(0)
    model = _TinyModel()
    aggregator = SCAFFOLDAggregator(model=model)

    aggregator.set_client_sample_size("client_0", 10)
    aggregator.set_client_sample_size("client_1", 10)

    for rnd in range(2):
        global_params = aggregator.get_parameters()
        global_state = global_params[0] if isinstance(global_params, tuple) else global_params

        client_updates = {}
        for i in range(2):
            client_id = f"client_{i}"
            local_state = OrderedDict()
            for k, v in global_state.items():
                local_state[k] = v.clone() + (rnd + 1) * (i + 1) * 0.01
            client_updates[client_id] = local_state

        result = aggregator.aggregate(client_updates)
        assert result is not None
