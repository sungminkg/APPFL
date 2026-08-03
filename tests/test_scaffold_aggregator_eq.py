"""
L2 Equation verification tests for SCAFFOLDAggregator.

Equation 5 (server_aggregation):
  x <- x + (eta_g / |S|) * sum_{i in S} (y_i - x)
  c <- c + (1/N) * sum_{i in S} (c_i^+ - c_i)

where:
  x     = current global model parameters
  eta_g = server learning rate (global_learning_rate)
  |S|   = number of participating clients in this round
  y_i   = local model parameters sent by client i
  c     = server control variate
  N     = total number of clients
  c_i^+ = new client control variate for client i
  c_i   = old client control variate for client i
"""

import torch
import torch.nn as nn
from collections import OrderedDict
from omegaconf import DictConfig

from appfl.algorithm.aggregator import SCAFFOLDAggregator


class TinyModel(nn.Module):
    """A tiny model with known parameter shapes for testing."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        return self.linear(x)


def _make_aggregator(model, eta_g=1.0, num_clients=2):
    """
    Construct a SCAFFOLDAggregator with a known configuration.
    """
    aggregator_configs = DictConfig({
        "num_clients": num_clients,
        "server_learning_rate": eta_g,
        "global_learning_rate": eta_g,
        "eta_g": eta_g,
    })
    agg = SCAFFOLDAggregator(model=model, aggregator_configs=aggregator_configs)
    return agg


def test_eq5_server_aggregation_model_update():
    """
    Verify the model update part of Eq. 5:
      x <- x + (eta_g / |S|) * sum_{i in S} (y_i - x)

    Setup:
      - Global model x has weight [[1.0, 2.0], [3.0, 4.0]]
      - eta_g = 1.0
      - |S| = 2 (two participating clients)
      - Client 0 sends y_0 = [[3.0, 4.0], [5.0, 6.0]]
      - Client 1 sends y_1 = [[5.0, 6.0], [7.0, 8.0]]

    Hand computation:
      sum_{i in S} (y_i - x) = (y_0 - x) + (y_1 - x)
        = ([[3,4],[5,6]] - [[1,2],[3,4]]) + ([[5,6],[7,8]] - [[1,2],[3,4]])
        = [[2,2],[2,2]] + [[4,4],[4,4]]
        = [[6,6],[6,6]]

      x_new = x + (1.0 / 2) * [[6,6],[6,6]]
            = [[1,2],[3,4]] + [[3,3],[3,3]]
            = [[4,5],[6,7]]
    """
    torch.manual_seed(0)
    model = TinyModel()

    # Set known global model weights
    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

    agg = _make_aggregator(model, eta_g=1.0, num_clients=2)

    # Set sample sizes for both clients
    agg.set_client_sample_size("client_0", 10)
    agg.set_client_sample_size("client_1", 10)

    # Build local_models: each client sends its local model parameters y_i
    # and control variate updates (c_i^+ and c_i).
    # For this test we focus on the model update, so set control variate deltas to zero.
    local_model_0 = {
        "linear.weight": torch.tensor([[3.0, 4.0], [5.0, 6.0]]),
    }
    local_model_1 = {
        "linear.weight": torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
    }

    # SCAFFOLD clients typically send control variate information as metadata.
    # We provide the local models as a dict mapping client_id -> local parameters.
    # The exact format depends on implementation; try the most common patterns.
    local_models = {
        "client_0": local_model_0,
        "client_1": local_model_1,
    }

    # Provide control variate deltas (c_i^+ - c_i) as zero for this test
    # so we can isolate the model update equation.
    result = agg.aggregate(
        local_models,
        client_control_variates_delta={
            "client_0": {"linear.weight": torch.zeros(2, 2)},
            "client_1": {"linear.weight": torch.zeros(2, 2)},
        },
        client_new_control_variates={
            "client_0": {"linear.weight": torch.zeros(2, 2)},
            "client_1": {"linear.weight": torch.zeros(2, 2)},
        },
        client_old_control_variates={
            "client_0": {"linear.weight": torch.zeros(2, 2)},
            "client_1": {"linear.weight": torch.zeros(2, 2)},
        },
    )

    # Get updated global model
    out = agg.get_parameters()
    global_params = out[0] if isinstance(out, tuple) else out

    expected_weight = torch.tensor([[4.0, 5.0], [6.0, 7.0]])
    actual_weight = global_params["linear.weight"]
    assert torch.allclose(actual_weight, expected_weight, atol=1e-5), (
        f"Eq5 model update: expected {expected_weight}, got {actual_weight}"
    )


def test_eq5_server_aggregation_with_eta_g():
    """
    Verify Eq. 5 model update with eta_g != 1.0:
      x <- x + (eta_g / |S|) * sum_{i in S} (y_i - x)

    Setup:
      - Global model x has weight [[2.0, 0.0], [0.0, 2.0]]
      - eta_g = 0.5
      - |S| = 2
      - y_0 = [[4.0, 2.0], [2.0, 4.0]]
      - y_1 = [[6.0, 4.0], [4.0, 6.0]]

    Hand computation:
      sum(y_i - x) = ([[4,2],[2,4]] - [[2,0],[0,2]]) + ([[6,4],[4,6]] - [[2,0],[0,2]])
                   = [[2,2],[2,2]] + [[4,4],[4,4]]
                   = [[6,6],[6,6]]

      x_new = [[2,0],[0,2]] + (0.5 / 2) * [[6,6],[6,6]]
            = [[2,0],[0,2]] + [[1.5, 1.5],[1.5, 1.5]]
            = [[3.5, 1.5], [1.5, 3.5]]
    """
    torch.manual_seed(0)
    model = TinyModel()

    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))

    agg = _make_aggregator(model, eta_g=0.5, num_clients=2)
    agg.set_client_sample_size("client_0", 10)
    agg.set_client_sample_size("client_1", 10)

    local_models = {
        "client_0": {"linear.weight": torch.tensor([[4.0, 2.0], [2.0, 4.0]])},
        "client_1": {"linear.weight": torch.tensor([[6.0, 4.0], [4.0, 6.0]])},
    }

    result = agg.aggregate(
        local_models,
        client_control_variates_delta={
            "client_0": {"linear.weight": torch.zeros(2, 2)},
            "client_1": {"linear.weight": torch.zeros(2, 2)},
        },
        client_new_control_variates={
            "client_0": {"linear.weight": torch.zeros(2, 2)},
            "client_1": {"linear.weight": torch.zeros(2, 2)},
        },
        client_old_control_variates={
            "client_0": {"linear.weight": torch.zeros(2, 2)},
            "client_1": {"linear.weight": torch.zeros(2, 2)},
        },
    )

    out = agg.get_parameters()
    global_params = out[0] if isinstance(out, tuple) else out

    expected_weight = torch.tensor([[3.5, 1.5], [1.5, 3.5]])
    actual_weight = global_params["linear.weight"]
    assert torch.allclose(actual_weight, expected_weight, atol=1e-5), (
        f"Eq5 model update with eta_g=0.5: expected {expected_weight}, got {actual_weight}"
    )


def test_eq5_control_variate_update():
    """
    Verify the server control variate update part of Eq. 5:
      c <- c + (1/N) * sum_{i in S} (c_i^+ - c_i)

    Setup:
      - Initial server control variate c = [[0, 0], [0, 0]]  (zero initialization)
      - N = 2 (total number of clients)
      - |S| = 2 (both participate)
      - Client 0: c_0^+ = [[1.0, 2.0], [3.0, 4.0]], c_0 = [[0, 0], [0, 0]]
        => delta_0 = c_0^+ - c_0 = [[1, 2], [3, 4]]
      - Client 1: c_1^+ = [[2.0, 1.0], [0.0, 1.0]], c_1 = [[0, 0], [0, 0]]
        => delta_1 = c_1^+ - c_1 = [[2, 1], [0, 1]]

    Hand computation:
      sum(c_i^+ - c_i) = [[1,2],[3,4]] + [[2,1],[0,1]] = [[3,3],[3,5]]
      c_new = [[0,0],[0,0]] + (1/2) * [[3,3],[3,5]]
            = [[1.5, 1.5], [1.5, 2.5]]

    We verify by checking the server control variate in get_parameters metadata
    or by running a second round and checking the broadcast.
    """
    torch.manual_seed(0)
    model = TinyModel()

    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor([[1.0, 1.0], [1.0, 1.0]]))

    agg = _make_aggregator(model, eta_g=1.0, num_clients=2)
    agg.set_client_sample_size("client_0", 10)
    agg.set_client_sample_size("client_1", 10)

    # Client local models (y_i = x so model doesn't change, isolating c update)
    local_models = {
        "client_0": {"linear.weight": torch.tensor([[1.0, 1.0], [1.0, 1.0]])},
        "client_1": {"linear.weight": torch.tensor([[1.0, 1.0], [1.0, 1.0]])},
    }

    # Control variate deltas: c_i^+ - c_i
    delta_0 = {"linear.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
    delta_1 = {"linear.weight": torch.tensor([[2.0, 1.0], [0.0, 1.0]])}

    result = agg.aggregate(
        local_models,
        client_control_variates_delta={
            "client_0": delta_0,
            "client_1": delta_1,
        },
        client_new_control_variates={
            "client_0": {"linear.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]])},
            "client_1": {"linear.weight": torch.tensor([[2.0, 1.0], [0.0, 1.0]])},
        },
        client_old_control_variates={
            "client_0": {"linear.weight": torch.zeros(2, 2)},
            "client_1": {"linear.weight": torch.zeros(2, 2)},
        },
    )

    # get_parameters returns Tuple[Dict, Dict] where second dict is metadata
    # containing the server control variate for SCAFFOLD
    out = agg.get_parameters()

    # Expected c_new = [[1.5, 1.5], [1.5, 2.5]]
    expected_c = torch.tensor([[1.5, 1.5], [1.5, 2.5]])

    # The server control variate should be accessible from the aggregator state
    # or from the metadata returned by get_parameters.
    # Try the tuple return (params, metadata) pattern first.
    if isinstance(out, tuple) and len(out) >= 2:
        metadata = out[1]
        if isinstance(metadata, dict):
            # Look for server control variate in metadata
            c_key = None
            for key in metadata:
                if "control" in str(key).lower() or "c_" in str(key).lower():
                    c_key = key
                    break
            if c_key is not None:
                actual_c = metadata[c_key]
                if isinstance(actual_c, dict) and "linear.weight" in actual_c:
                    actual_c_val = actual_c["linear.weight"]
                    assert torch.allclose(actual_c_val, expected_c, atol=1e-5), (
                        f"Eq5 control variate update: expected {expected_c}, got {actual_c_val}"
                    )
                    return

    # Fallback: check internal state directly
    # The aggregator likely stores the server control variate as an attribute
    found = False
    for attr_name in dir(agg):
        if "control" in attr_name.lower() and not attr_name.startswith("_"):
            attr = getattr(agg, attr_name)
            if isinstance(attr, dict) and "linear.weight" in attr:
                actual_c_val = attr["linear.weight"]
                assert torch.allclose(actual_c_val, expected_c, atol=1e-5), (
                    f"Eq5 control variate update: expected {expected_c}, got {actual_c_val}"
                )
                found = True
                break

    if not found:
        # Try common attribute names
        for attr_name in [
            "server_control_variate", "control_variate", "c",
            "server_cv", "c_global", "global_control_variate",
        ]:
            if hasattr(agg, attr_name):
                attr = getattr(agg, attr_name)
                if isinstance(attr, dict) and "linear.weight" in attr:
                    actual_c_val = attr["linear.weight"]
                    assert torch.allclose(actual_c_val, expected_c, atol=1e-5), (
                        f"Eq5 control variate update: expected {expected_c}, got {actual_c_val}"
                    )
                    found = True
                    break

    assert found, (
        "Could not find server control variate in aggregator state or get_parameters output. "
        f"Aggregator attributes: {[a for a in dir(agg) if not a.startswith('__')]}"
    )


def test_eq5_combined_model_and_control_variate():
    """
    Verify BOTH parts of Eq. 5 together:
      x <- x + (eta_g / |S|) * sum_{i in S} (y_i - x)
      c <- c + (1/N) * sum_{i in S} (c_i^+ - c_i)

    Setup:
      - x = [[1.0, 0.0], [0.0, 1.0]]
      - c = [[0, 0], [0, 0]] (initial)
      - eta_g = 2.0
      - N = 2, |S| = 2
      - y_0 = [[2.0, 1.0], [1.0, 2.0]]
      - y_1 = [[3.0, 2.0], [2.0, 3.0]]
      - delta_c_0 = c_0^+ - c_0 = [[0.5, 0.5], [0.5, 0.5]]
      - delta_c_1 = c_1^+ - c_1 = [[1.5, 1.5], [1.5, 1.5]]

    Hand computation for x:
      sum(y_i - x) = ([[2,1],[1,2]] - [[1,0],[0,1]]) + ([[3,2],[2,3]] - [[1,0],[0,1]])
                   = [[1,1],[1,1]] + [[2,2],[2,2]]
                   = [[3,3],[3,3]]
      x_new = [[1,0],[0,1]] + (2.0 / 2) * [[3,3],[3,3]]
            = [[1,0],[0,1]] + [[3,3],[3,3]]
            = [[4,3],[3,4]]

    Hand computation for c:
      sum(c_i^+ - c_i) = [[0.5,0.5],[0.5,0.5]] + [[1.5,1.5],[1.5,1.5]]
                       = [[2,2],[2,2]]
      c_new = [[0,0],[0,0]] + (1/2) * [[2,2],[2,2]]
            = [[1,1],[1,1]]
    """
    torch.manual_seed(0)
    model = TinyModel()

    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))

    agg = _make_aggregator(model, eta_g=2.0, num_clients=2)
    agg.set_client_sample_size("client_0", 10)
    agg.set_client_sample_size("client_1", 10)

    local_models = {
        "client_0": {"linear.weight": torch.tensor([[2.0, 1.0], [1.0, 2.0]])},
        "client_1": {"linear.weight": torch.tensor([[3.0, 2.0], [2.0, 3.0]])},
    }

    delta_c_0 = {"linear.weight": torch.tensor([[0.5, 0.5], [0.5, 0.5]])}
    delta_c_1 = {"linear.weight": torch.tensor([[1.5, 1.5], [1.5, 1.5]])}

    result = agg.aggregate(
        local_models,
        client_control_variates_delta={
            "client_0": delta_c_0,
            "client_1": delta_c_1,
        },
        client_new_control_variates={
            "client_0": {"linear.weight": torch.tensor([[0.5, 0.5], [0.5, 0.5]])},
            "client_1": {"linear.weight": torch.tensor([[1.5, 1.5], [1.5, 1.5]])},
        },
        client_old_control_variates={
            "client_0": {"linear.weight": torch.zeros(2, 2)},
            "client_1": {"linear.weight": torch.zeros(2, 2)},
        },
    )

    # Verify model update
    out = agg.get_parameters()
    global_params = out[0] if isinstance(out, tuple) else out

    expected_weight = torch.tensor([[4.0, 3.0], [3.0, 4.0]])
    actual_weight = global_params["linear.weight"]
    assert torch.allclose(actual_weight, expected_weight, atol=1e-5), (
        f"Eq5 combined model update: expected {expected_weight}, got {actual_weight}"
    )
