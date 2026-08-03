"""
L2 Equation verification tests for SCAFFOLDAggregator.

Equation 5 (Server model and control variate aggregation):
  x  ← x + (η_g / |S|) * Σ_{i∈S} (y_i - x)
  c  ← c + (1/N) * Σ_{i∈S} (c_i+ - c_i)

Where:
  x   = current global model parameters
  y_i = local model parameters returned by client i after local training
  c   = server control variate
  c_i = old client control variate for client i
  c_i+= new (updated) client control variate for client i
  η_g = server learning rate (global_lr)
  |S| = number of participating clients in this round
  N   = total number of clients
"""
import copy
import torch
import torch.nn as nn
from collections import OrderedDict

from appfl.algorithm.aggregator import SCAFFOLDAggregator


class TinyModel(nn.Module):
    """A minimal model with two parameters for hand computation."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1, bias=False)

    def forward(self, x):
        return self.linear(x)


def _make_state(w_values):
    """Create an OrderedDict mimicking model state_dict with given weight values."""
    sd = OrderedDict()
    sd["linear.weight"] = torch.tensor(w_values, dtype=torch.float32)
    return sd


def test_eq5_model_update_two_clients():
    """
    Verify the model-update part of Eq 5:
      x_new = x + (η_g / |S|) * Σ_{i∈S} (y_i - x)

    Setup:
      x = [2.0, 4.0]          (global model weights, 1×2)
      y_1 = [6.0, 8.0]        (client 1 local model after training)
      y_2 = [4.0, 6.0]        (client 2 local model after training)
      η_g = 1.0, |S| = 2, N = 2

    Hand computation:
      Δ_1 = y_1 - x = [6-2, 8-4] = [4.0, 4.0]
      Δ_2 = y_2 - x = [4-2, 6-4] = [2.0, 2.0]
      sum_Δ = [4+2, 4+2] = [6.0, 6.0]
      x_new = x + (1.0/2) * [6.0, 6.0] = [2+3, 4+3] = [5.0, 7.0]
    """
    torch.manual_seed(0)

    model = TinyModel()
    # Set model weights to x = [2.0, 4.0]
    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor([[2.0, 4.0]]))

    # Construct aggregator with global_lr=1.0
    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs={"num_clients": 2, "global_lr": 1.0},
    )

    # Prepare client local model results.
    # Each client sends: its local model state (y_i), plus control variate updates.
    # For this sub-test we focus on model update; set control variate deltas to zero.
    client_1_params = _make_state([[6.0, 8.0]])
    client_2_params = _make_state([[4.0, 6.0]])

    # Client updates typically include control variate info.
    # We'll provide c_i_new and c_i_old both as zeros so c-update is zero,
    # isolating the model update.
    zero_cv = _make_state([[0.0, 0.0]])

    local_models = {
        "client_0": {
            "local_model": client_1_params,
            "control_variate_new": copy.deepcopy(zero_cv),
            "control_variate_old": copy.deepcopy(zero_cv),
        },
        "client_1": {
            "local_model": client_2_params,
            "control_variate_new": copy.deepcopy(zero_cv),
            "control_variate_old": copy.deepcopy(zero_cv),
        },
    }

    # Set sample sizes (equal weighting)
    aggregator.set_client_sample_size("client_0", 10)
    aggregator.set_client_sample_size("client_1", 10)

    result = aggregator.aggregate(local_models)
    # Unwrap if tuple
    global_state = result[0] if isinstance(result, tuple) else result

    expected_weight = torch.tensor([[5.0, 7.0]])
    actual_weight = global_state["linear.weight"]
    assert torch.allclose(actual_weight, expected_weight, atol=1e-5), (
        f"Eq5 model update: expected {expected_weight}, got {actual_weight}"
    )


def test_eq5_control_variate_update_two_clients():
    """
    Verify the control-variate-update part of Eq 5:
      c_new = c + (1/N) * Σ_{i∈S} (c_i+ - c_i)

    Setup:
      c = [0.0, 0.0]          (initial server control variate, zeros)
      c_1_old = [1.0, 2.0]    c_1_new = [3.0, 5.0]
      c_2_old = [0.5, 1.0]    c_2_new = [2.5, 4.0]
      N = 2, |S| = 2, η_g = 1.0

    Hand computation for control variate:
      Δc_1 = c_1_new - c_1_old = [3-1, 5-2] = [2.0, 3.0]
      Δc_2 = c_2_new - c_2_old = [2.5-0.5, 4-1] = [2.0, 3.0]
      sum_Δc = [2+2, 3+3] = [4.0, 6.0]
      c_new = [0,0] + (1/2)*[4,6] = [2.0, 3.0]

    Hand computation for model (η_g=1.0):
      y_1 = y_2 = x = [2.0, 4.0]  (no model change to isolate CV test)
      x_new = x + (1/2)*( (x-x)+(x-x) ) = x = [2.0, 4.0]
    """
    torch.manual_seed(0)

    model = TinyModel()
    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor([[2.0, 4.0]]))

    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs={"num_clients": 2, "global_lr": 1.0},
    )

    # Both clients return the same model as global (no model change)
    same_model = _make_state([[2.0, 4.0]])

    local_models = {
        "client_0": {
            "local_model": copy.deepcopy(same_model),
            "control_variate_new": _make_state([[3.0, 5.0]]),
            "control_variate_old": _make_state([[1.0, 2.0]]),
        },
        "client_1": {
            "local_model": copy.deepcopy(same_model),
            "control_variate_new": _make_state([[2.5, 4.0]]),
            "control_variate_old": _make_state([[0.5, 1.0]]),
        },
    }

    aggregator.set_client_sample_size("client_0", 10)
    aggregator.set_client_sample_size("client_1", 10)

    result = aggregator.aggregate(local_models)

    # After aggregation, the server control variate should be [2.0, 3.0].
    # Access it from the aggregator's internal state.
    # It may be stored as an attribute or returned as metadata.
    # Try metadata first (if result is tuple), then internal attribute.
    if isinstance(result, tuple) and len(result) > 1:
        metadata = result[1]
        if isinstance(metadata, dict) and "server_control_variate" in metadata:
            cv = metadata["server_control_variate"]["linear.weight"]
            expected_cv = torch.tensor([[2.0, 3.0]])
            assert torch.allclose(cv, expected_cv, atol=1e-5), (
                f"Eq5 CV update (metadata): expected {expected_cv}, got {cv}"
            )
            return

    # Check internal attribute for control variate
    cv_attr = None
    for attr_name in [
        "server_control_variate", "control_variate", "c",
        "server_cv", "global_control_variate",
    ]:
        if hasattr(aggregator, attr_name):
            cv_attr = getattr(aggregator, attr_name)
            break

    assert cv_attr is not None, (
        "Could not find server control variate attribute on aggregator"
    )
    if isinstance(cv_attr, dict):
        cv_weight = cv_attr["linear.weight"]
    else:
        cv_weight = cv_attr
    expected_cv = torch.tensor([[2.0, 3.0]])
    assert torch.allclose(cv_weight, expected_cv, atol=1e-5), (
        f"Eq5 CV update: expected {expected_cv}, got {cv_weight}"
    )


def test_eq5_combined_model_and_cv_update():
    """
    Verify BOTH parts of Eq 5 simultaneously with distinct values.

    Setup:
      x = [1.0, 2.0]
      y_1 = [5.0, 6.0],  y_2 = [3.0, 4.0]
      c = [0.0, 0.0]  (initialized to zero)
      c_1_old = [0.0, 0.0],  c_1_new = [1.0, 1.0]
      c_2_old = [0.0, 0.0],  c_2_new = [2.0, 3.0]
      η_g = 0.5, N = 2, |S| = 2

    Model update hand computation:
      Δ_1 = y_1 - x = [5-1, 6-2] = [4.0, 4.0]
      Δ_2 = y_2 - x = [3-1, 4-2] = [2.0, 2.0]
      sum_Δ = [6.0, 6.0]
      x_new = x + (0.5/2)*[6, 6] = [1+1.5, 2+1.5] = [2.5, 3.5]

    CV update hand computation:
      Δc_1 = [1-0, 1-0] = [1.0, 1.0]
      Δc_2 = [2-0, 3-0] = [2.0, 3.0]
      sum_Δc = [3.0, 4.0]
      c_new = [0,0] + (1/2)*[3,4] = [1.5, 2.0]
    """
    torch.manual_seed(0)

    model = TinyModel()
    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor([[1.0, 2.0]]))

    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs={"num_clients": 2, "global_lr": 0.5},
    )

    zero_cv = _make_state([[0.0, 0.0]])

    local_models = {
        "client_0": {
            "local_model": _make_state([[5.0, 6.0]]),
            "control_variate_new": _make_state([[1.0, 1.0]]),
            "control_variate_old": copy.deepcopy(zero_cv),
        },
        "client_1": {
            "local_model": _make_state([[3.0, 4.0]]),
            "control_variate_new": _make_state([[2.0, 3.0]]),
            "control_variate_old": copy.deepcopy(zero_cv),
        },
    }

    aggregator.set_client_sample_size("client_0", 10)
    aggregator.set_client_sample_size("client_1", 10)

    result = aggregator.aggregate(local_models)
    global_state = result[0] if isinstance(result, tuple) else result

    # Verify model update: x_new = [2.5, 3.5]
    expected_weight = torch.tensor([[2.5, 3.5]])
    actual_weight = global_state["linear.weight"]
    assert torch.allclose(actual_weight, expected_weight, atol=1e-5), (
        f"Eq5 combined model: expected {expected_weight}, got {actual_weight}"
    )

    # Verify CV update: c_new = [1.5, 2.0]
    cv_attr = None
    for attr_name in [
        "server_control_variate", "control_variate", "c",
        "server_cv", "global_control_variate",
    ]:
        if hasattr(aggregator, attr_name):
            cv_attr = getattr(aggregator, attr_name)
            break

    if cv_attr is not None and isinstance(cv_attr, dict):
        cv_weight = cv_attr["linear.weight"]
        expected_cv = torch.tensor([[1.5, 2.0]])
        assert torch.allclose(cv_weight, expected_cv, atol=1e-5), (
            f"Eq5 combined CV: expected {expected_cv}, got {cv_weight}"
        )


def test_eq5_nonunit_global_lr():
    """
    Verify Eq 5 model update with η_g = 2.0 to confirm the learning rate
    is applied correctly.

    Setup:
      x = [0.0, 0.0]
      y_1 = [4.0, 2.0],  y_2 = [2.0, 6.0]
      η_g = 2.0, |S| = 2, N = 2

    Hand computation:
      Δ_1 = [4-0, 2-0] = [4.0, 2.0]
      Δ_2 = [2-0, 6-0] = [2.0, 6.0]
      sum_Δ = [6.0, 8.0]
      x_new = [0,0] + (2.0/2)*[6, 8] = [6.0, 8.0]
    """
    torch.manual_seed(0)

    model = TinyModel()
    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor([[0.0, 0.0]]))

    aggregator = SCAFFOLDAggregator(
        model=model,
        aggregator_configs={"num_clients": 2, "global_lr": 2.0},
    )

    zero_cv = _make_state([[0.0, 0.0]])

    local_models = {
        "client_0": {
            "local_model": _make_state([[4.0, 2.0]]),
            "control_variate_new": copy.deepcopy(zero_cv),
            "control_variate_old": copy.deepcopy(zero_cv),
        },
        "client_1": {
            "local_model": _make_state([[2.0, 6.0]]),
            "control_variate_new": copy.deepcopy(zero_cv),
            "control_variate_old": copy.deepcopy(zero_cv),
        },
    }

    aggregator.set_client_sample_size("client_0", 10)
    aggregator.set_client_sample_size("client_1", 10)

    result = aggregator.aggregate(local_models)
    global_state = result[0] if isinstance(result, tuple) else result

    expected_weight = torch.tensor([[6.0, 8.0]])
    actual_weight = global_state["linear.weight"]
    assert torch.allclose(actual_weight, expected_weight, atol=1e-5), (
        f"Eq5 η_g=2.0: expected {expected_weight}, got {actual_weight}"
    )
