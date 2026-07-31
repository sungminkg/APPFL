"""
Smoke test for FedLUARAggregator.

Constructs the aggregator with a small nn.Module and DictConfig,
then exercises each hook (get_parameters, aggregate, set_client_sample_size)
with small synthetic inputs on CPU. Asserts only structural properties
(types, keys, shapes) — no equation math.
"""

import torch
import torch.nn as nn
import pytest
from omegaconf import DictConfig, OmegaConf
from collections import OrderedDict


# ---------------------------------------------------------------------------
# Tiny model fixture
# ---------------------------------------------------------------------------
class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 3, bias=True)
        self.fc2 = nn.Linear(3, 2, bias=True)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _model_keys(model: nn.Module):
    return set(model.state_dict().keys())


def _make_local_update(model: nn.Module, scale: float = 0.01, seed: int = 0):
    """Return a state_dict-shaped OrderedDict with small random deltas."""
    torch.manual_seed(seed)
    sd = model.state_dict()
    update = OrderedDict()
    for k, v in sd.items():
        update[k] = v + scale * torch.randn_like(v)
    return update


# ---------------------------------------------------------------------------
# Import the component under test
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def aggregator_class():
    from appfl.algorithm.aggregator import FedLUARAggregator
    return FedLUARAggregator


@pytest.fixture()
def model():
    torch.manual_seed(42)
    return _TinyModel()


@pytest.fixture()
def aggregator_cfg():
    """Minimal DictConfig that FedLUARAggregator might need."""
    cfg = OmegaConf.create({
        "aggregator": "FedLUARAggregator",
        # Common APPFL aggregator config keys
        "num_clients": 2,
        "num_rounds": 3,
        # FedLUAR-specific: fraction of layers to recycle (safe defaults)
        "recycling_fraction": 0.5,
        "recycling_ratio": 0.5,
        "alpha": 0.5,
        "beta": 0.5,
        # In case the impl looks for these
        "device": "cpu",
    })
    return cfg


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestFedLUARAggregatorSmoke:
    """Structural smoke tests — no numeric / equation assertions."""

    def test_construction(self, aggregator_class, model, aggregator_cfg):
        """Aggregator can be instantiated without error."""
        agg = aggregator_class(model=model, aggregator_config=aggregator_cfg)
        assert agg is not None

    def test_set_client_sample_size(self, aggregator_class, model, aggregator_cfg):
        """set_client_sample_size runs without crashing."""
        agg = aggregator_class(model=model, aggregator_config=aggregator_cfg)
        agg.set_client_sample_size("client_0", 50)
        agg.set_client_sample_size("client_1", 60)

    def test_get_parameters_returns_tuple(self, aggregator_class, model, aggregator_cfg):
        """get_parameters returns a (dict, dict) tuple with expected keys."""
        agg = aggregator_class(model=model, aggregator_config=aggregator_cfg)
        result = agg.get_parameters()

        expected_keys = _model_keys(model)

        # BaseAggregator.get_parameters may return dict or (dict, dict)
        if isinstance(result, tuple):
            assert len(result) == 2
            params, metadata = result
            assert isinstance(params, dict)
            assert isinstance(metadata, dict)
            assert set(params.keys()) == expected_keys
        else:
            assert isinstance(result, dict)
            assert set(result.keys()) == expected_keys

    def test_aggregate_single_round(self, aggregator_class, model, aggregator_cfg):
        """aggregate() completes on synthetic local updates and returns a dict
        whose keys match the model state_dict."""
        agg = aggregator_class(model=model, aggregator_config=aggregator_cfg)

        # Register client sample sizes
        agg.set_client_sample_size("client_0", 50)
        agg.set_client_sample_size("client_1", 60)

        # Build synthetic local model state dicts (as clients would upload)
        local_models = {
            "client_0": _make_local_update(model, scale=0.01, seed=1),
            "client_1": _make_local_update(model, scale=0.01, seed=2),
        }

        result = agg.aggregate(local_models)

        expected_keys = _model_keys(model)

        if isinstance(result, tuple):
            global_params = result[0]
        else:
            global_params = result

        assert isinstance(global_params, dict)
        assert set(global_params.keys()) == expected_keys

        # Every value must be a tensor with matching shape
        sd = model.state_dict()
        for k in expected_keys:
            assert isinstance(global_params[k], torch.Tensor)
            assert global_params[k].shape == sd[k].shape

    def test_aggregate_two_rounds(self, aggregator_class, model, aggregator_cfg):
        """Running aggregate twice (two rounds) does not crash — exercises
        recycling state carried across rounds."""
        agg = aggregator_class(model=model, aggregator_config=aggregator_cfg)

        agg.set_client_sample_size("client_0", 40)
        agg.set_client_sample_size("client_1", 40)

        for round_idx in range(2):
            local_models = {
                "client_0": _make_local_update(model, scale=0.01, seed=round_idx * 10 + 1),
                "client_1": _make_local_update(model, scale=0.01, seed=round_idx * 10 + 2),
            }
            result = agg.aggregate(local_models)

        if isinstance(result, tuple):
            global_params = result[0]
        else:
            global_params = result

        expected_keys = _model_keys(model)
        assert set(global_params.keys()) == expected_keys

    def test_get_parameters_after_aggregate(self, aggregator_class, model, aggregator_cfg):
        """get_parameters after an aggregate round returns updated params."""
        agg = aggregator_class(model=model, aggregator_config=aggregator_cfg)
        agg.set_client_sample_size("client_0", 50)

        local_models = {
            "client_0": _make_local_update(model, scale=0.05, seed=7),
        }
        agg.aggregate(local_models)

        result = agg.get_parameters()
        if isinstance(result, tuple):
            params = result[0]
        else:
            params = result

        expected_keys = _model_keys(model)
        assert isinstance(params, dict)
        assert set(params.keys()) == expected_keys
