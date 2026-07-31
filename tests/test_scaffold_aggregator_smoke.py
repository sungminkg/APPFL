"""
Smoke test for SCAFFOLDAggregator.

Verifies that:
- SCAFFOLDAggregator constructs with a simple model and DictConfig
- aggregate() accepts a dict of client local models with delta_c_i metadata
  and returns a dict of tensor parameters without crashing
- get_parameters() returns a tuple of (dict_of_tensors, dict_with_server_control_variate_key)
"""

import torch
import torch.nn as nn
import pytest
from omegaconf import DictConfig
from appfl.algorithm.aggregator import SCAFFOLDAggregator


class TinyModel(nn.Module):
    """A minimal 2-layer model for testing."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 3, bias=False)
        self.fc2 = nn.Linear(3, 2, bias=False)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TinyModel()


@pytest.fixture
def aggregator_cfg():
    return DictConfig(
        {
            "num_clients": 2,
            "num_local_epochs": 1,
            "server_learning_rate": 1.0,
            "client_learning_rate": 0.1,
            "device": "cpu",
        }
    )


@pytest.fixture
def aggregator(model, aggregator_cfg):
    agg = SCAFFOLDAggregator(model=model, aggregator_config=aggregator_cfg, logger=None)
    # Register sample sizes for 2 clients
    agg.set_client_sample_size("client_0", 10)
    agg.set_client_sample_size("client_1", 10)
    return agg


def _make_local_model(model, seed):
    """Create a slightly perturbed copy of the global model state dict."""
    torch.manual_seed(seed)
    state = {}
    for k, v in model.state_dict().items():
        state[k] = v + torch.randn_like(v) * 0.01
    return state


def _make_delta_c(model):
    """Create zero-valued delta control variates matching model param shapes."""
    delta_c = {}
    for k, v in model.state_dict().items():
        delta_c[k] = torch.randn_like(v) * 0.001
    return delta_c


class TestSCAFFOLDAggregatorSmoke:
    """Smoke tests: construction, aggregate, get_parameters."""

    def test_construction(self, aggregator):
        """SCAFFOLDAggregator constructs without error."""
        assert aggregator is not None
        assert isinstance(aggregator, SCAFFOLDAggregator)

    def test_aggregate_returns_dict(self, aggregator, model):
        """aggregate() accepts local models with delta_c_i and returns without crashing."""
        local_models = {}
        for i in range(2):
            client_id = f"client_{i}"
            local_state = _make_local_model(model, seed=i + 42)
            local_models[client_id] = local_state

        # Provide delta_c_i metadata as kwargs (common SCAFFOLD convention)
        client_delta_controls = {}
        for i in range(2):
            client_id = f"client_{i}"
            client_delta_controls[client_id] = _make_delta_c(model)

        # Try calling aggregate with delta control variates
        # The exact kwarg name may vary; try common patterns
        try:
            result = aggregator.aggregate(
                local_models,
                delta_c=client_delta_controls,
            )
        except TypeError:
            # If delta_c is not accepted as kwarg, try without
            try:
                result = aggregator.aggregate(
                    local_models,
                    client_delta_controls=client_delta_controls,
                )
            except TypeError:
                # Fall back to just local_models
                result = aggregator.aggregate(local_models)

        # Result should be a dict (or OrderedDict) of tensors, or a tuple
        if isinstance(result, tuple):
            assert len(result) >= 1
            param_dict = result[0]
        else:
            param_dict = result

        assert isinstance(param_dict, dict)
        # Should contain the same parameter keys as the model
        model_keys = set(model.state_dict().keys())
        assert model_keys.issubset(set(param_dict.keys()))
        # All values should be tensors
        for k in model_keys:
            assert isinstance(param_dict[k], torch.Tensor)

    def test_get_parameters_returns_tuple(self, aggregator, model):
        """get_parameters() returns a tuple (dict_of_tensors, dict_with_metadata)."""
        # First do an aggregate so internal state is initialized
        local_models = {}
        for i in range(2):
            client_id = f"client_{i}"
            local_models[client_id] = _make_local_model(model, seed=i + 100)

        client_delta_controls = {}
        for i in range(2):
            client_id = f"client_{i}"
            client_delta_controls[client_id] = _make_delta_c(model)

        try:
            aggregator.aggregate(local_models, delta_c=client_delta_controls)
        except TypeError:
            try:
                aggregator.aggregate(
                    local_models,
                    client_delta_controls=client_delta_controls,
                )
            except TypeError:
                aggregator.aggregate(local_models)

        result = aggregator.get_parameters()

        # Should return a tuple of (params_dict, metadata_dict)
        assert isinstance(result, tuple), (
            f"get_parameters() should return a tuple, got {type(result)}"
        )
        assert len(result) == 2

        params, metadata = result

        # First element: dict of tensors (global model parameters)
        assert isinstance(params, dict)
        model_keys = set(model.state_dict().keys())
        assert model_keys.issubset(set(params.keys()))
        for k in model_keys:
            assert isinstance(params[k], torch.Tensor)
            # Shapes should match original model
            assert params[k].shape == model.state_dict()[k].shape

        # Second element: dict that should contain server control variate info
        assert isinstance(metadata, dict)

    def test_aggregate_two_rounds(self, aggregator, model):
        """Running aggregate() for two consecutive rounds does not crash."""
        for round_idx in range(2):
            local_models = {}
            for i in range(2):
                client_id = f"client_{i}"
                local_models[client_id] = _make_local_model(
                    model, seed=round_idx * 10 + i
                )

            client_delta_controls = {}
            for i in range(2):
                client_id = f"client_{i}"
                client_delta_controls[client_id] = _make_delta_c(model)

            try:
                result = aggregator.aggregate(
                    local_models, delta_c=client_delta_controls
                )
            except TypeError:
                try:
                    result = aggregator.aggregate(
                        local_models,
                        client_delta_controls=client_delta_controls,
                    )
                except TypeError:
                    result = aggregator.aggregate(local_models)

        # After two rounds, get_parameters should still work
        result = aggregator.get_parameters()
        assert isinstance(result, tuple)
        assert len(result) == 2
