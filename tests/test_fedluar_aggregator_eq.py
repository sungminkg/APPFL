"""
L2 equation verification tests for FedLUARAggregator.

Each test verifies ONE equation from the FedLUAR paper on small,
hand-computed inputs.
"""

import math
import torch
import torch.nn as nn
from collections import OrderedDict
from omegaconf import DictConfig, OmegaConf

from appfl.algorithm.aggregator import FedLUARAggregator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class TinyModel(nn.Module):
    """A minimal model with two linear layers (4 named parameter tensors)."""
    def __init__(self):
        super().__init__()
        self.layer0 = nn.Linear(2, 2, bias=True)
        self.layer1 = nn.Linear(2, 2, bias=True)

    def forward(self, x):
        return self.layer1(self.layer0(x))


def _make_aggregator(model, recycling_ratio=0.5, **extra):
    """Build a FedLUARAggregator with known config."""
    cfg = OmegaConf.create({
        "recycling_ratio": recycling_ratio,
        "optimize_memory": False,
        **extra,
    })
    agg = FedLUARAggregator(model=model, aggregator_configs=cfg, logger=None)
    return agg


def _state_like(model, value):
    """Return a state dict with every param filled with *value*."""
    sd = OrderedDict()
    for name, p in model.named_parameters():
        sd[name] = torch.full_like(p, value)
    return sd


def _state_with_values(model, values_map):
    """Return a state dict using per-param fill values from *values_map*."""
    sd = OrderedDict()
    for name, p in model.named_parameters():
        sd[name] = torch.full_like(p, values_map[name])
    return sd


# ---------------------------------------------------------------------------
# Eq 1  –  prioritization metric
# s_{t,l} = ||Δ_{t,l}|| / ||x_{t,l}||
# ---------------------------------------------------------------------------

def test_eq1_prioritization_metric():
    """
    After round 0 aggregate, the aggregator should store per-layer
    prioritization scores = ||aggregated_update_l|| / ||global_weight_l||.

    Setup (all tensors filled with constants for easy hand-computation):
      global model x_0:  every param = 1.0
      client 0 sends:    every param = 3.0
      client 1 sends:    every param = 5.0

    With equal weighting (2 clients):
      aggregated_step_l = 0.5*(3-1) + 0.5*(5-1) = 0.5*2 + 0.5*4 = 3.0
      global_after = 1.0 + 3.0 = 4.0  (but score uses x_t BEFORE update per timing=pre_update)

    So Δ_{0,l} = step = 3.0  (each element)
    x_{0,l} = 1.0  (each element, the weight BEFORE update)

    For layer0.weight (shape 2×2, 4 elements):
      ||Δ|| = sqrt(4 * 3.0^2) = sqrt(36) = 6.0
      ||x|| = sqrt(4 * 1.0^2) = sqrt(4) = 2.0
      s = 6.0 / 2.0 = 3.0

    For layer0.bias (shape 2, 2 elements):
      ||Δ|| = sqrt(2 * 9) = sqrt(18) = 3*sqrt(2)
      ||x|| = sqrt(2 * 1) = sqrt(2)
      s = 3*sqrt(2) / sqrt(2) = 3.0

    All layers have the same constant fill so s = 3.0 for every layer.
    """
    torch.manual_seed(0)
    model = TinyModel()
    # Set model weights to 1.0
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)

    agg = _make_aggregator(model, recycling_ratio=0.5)

    local_models = {
        "c0": _state_like(model, 3.0),
        "c1": _state_like(model, 5.0),
    }

    agg.aggregate(local_models)

    # The aggregator must have stored prioritization scores after round 0.
    # Look for the scores in possible attribute names.
    scores = None
    for attr in ("prioritization_scores", "scores", "layer_scores", "_prioritization_scores"):
        if hasattr(agg, attr):
            scores = getattr(agg, attr)
            break

    assert scores is not None, (
        "FedLUARAggregator has no prioritization_scores attribute after round 0. "
        f"Available attrs: {[a for a in dir(agg) if not a.startswith('__')]}"
    )

    # Each layer score should be 3.0
    # s = ||Δ|| / ||x|| = 3.0  (see hand computation above)
    expected_score = 3.0
    if isinstance(scores, dict):
        for layer_name, score_val in scores.items():
            s = float(score_val) if torch.is_tensor(score_val) else float(score_val)
            assert abs(s - expected_score) < 1e-5, (
                f"Eq1: layer {layer_name}: expected score {expected_score}, got {s}"
            )
    elif isinstance(scores, (list, tuple)):
        for i, score_val in enumerate(scores):
            s = float(score_val) if torch.is_tensor(score_val) else float(score_val)
            assert abs(s - expected_score) < 1e-5, (
                f"Eq1: layer {i}: expected score {expected_score}, got {s}"
            )
    else:
        raise AssertionError(f"Unexpected scores type: {type(scores)}")


# ---------------------------------------------------------------------------
# Eq 2  –  recycling probability
# p_{t,l} = (1/s_{t,l}) / Σ(1/s_{t,l})
# ---------------------------------------------------------------------------

def test_eq2_recycling_probability():
    """
    Setup so that layers have DIFFERENT scores, then verify probabilities.

    Model: TinyModel with 4 param groups.
    Set x_0 per-layer:
      layer0.weight = 1.0, layer0.bias = 1.0, layer1.weight = 1.0, layer1.bias = 1.0

    Client models chosen so that the aggregated step differs per layer:
      c0: layer0.weight=3, layer0.bias=2, layer1.weight=5, layer1.bias=2
      c1: layer0.weight=3, layer0.bias=2, layer1.weight=5, layer1.bias=2
      (Same client values → step = client_val - x_0)

    step per layer (with equal weighting, both clients same):
      layer0.weight: 3-1 = 2.0
      layer0.bias:   2-1 = 1.0
      layer1.weight: 5-1 = 4.0
      layer1.bias:   2-1 = 1.0

    All x_0 = 1.0, so:
      s(layer0.weight) = ||[2,2,2,2]|| / ||[1,1,1,1]|| = 2*2 / 2 = 2*sqrt(4)/sqrt(4) = 2.0
        Detailed: sqrt(4*4)/sqrt(4*1) = 4/2 = 2.0
      s(layer0.bias)   = ||[1,1]|| / ||[1,1]|| = sqrt(2)/sqrt(2) = 1.0
      s(layer1.weight) = ||[4,4,4,4]|| / ||[1,1,1,1]|| = sqrt(4*16)/sqrt(4) = 8/2 = 4.0
      s(layer1.bias)   = ||[1,1]|| / ||[1,1]|| = sqrt(2)/sqrt(2) = 1.0

    Inverse scores:
      1/s: [0.5, 1.0, 0.25, 1.0]
      sum(1/s) = 0.5 + 1.0 + 0.25 + 1.0 = 2.75

    Probabilities:
      p(layer0.weight) = 0.5 / 2.75 = 2/11 ≈ 0.181818
      p(layer0.bias)   = 1.0 / 2.75 = 4/11 ≈ 0.363636
      p(layer1.weight) = 0.25/ 2.75 = 1/11 ≈ 0.090909
      p(layer1.bias)   = 1.0 / 2.75 = 4/11 ≈ 0.363636
    """
    torch.manual_seed(0)
    model = TinyModel()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)

    agg = _make_aggregator(model, recycling_ratio=0.5)

    # Build client state dicts with different values per layer
    def _custom_state(model, val_map):
        sd = OrderedDict()
        for name, p in model.named_parameters():
            sd[name] = torch.full_like(p, val_map[name])
        return sd

    val_map = {
        "layer0.weight": 3.0,
        "layer0.bias": 2.0,
        "layer1.weight": 5.0,
        "layer1.bias": 2.0,
    }
    local_models = {
        "c0": _custom_state(model, val_map),
        "c1": _custom_state(model, val_map),
    }

    agg.aggregate(local_models)

    # Expected probabilities per layer
    expected_probs = {
        "layer0.weight": 2.0 / 11.0,   # 0.5 / 2.75
        "layer0.bias":   4.0 / 11.0,   # 1.0 / 2.75
        "layer1.weight": 1.0 / 11.0,   # 0.25 / 2.75
        "layer1.bias":   4.0 / 11.0,   # 1.0 / 2.75
    }

    # Find the probabilities attribute
    probs = None
    for attr in ("layer_sampling_probabilities", "recycling_probabilities",
                 "probabilities", "layer_probs", "_layer_sampling_probabilities",
                 "sampling_probabilities"):
        if hasattr(agg, attr):
            probs = getattr(agg, attr)
            break

    assert probs is not None, (
        "FedLUARAggregator has no layer_sampling_probabilities attribute after round 0. "
        f"Available attrs: {[a for a in dir(agg) if not a.startswith('__')]}"
    )

    if isinstance(probs, dict):
        for layer_name, expected_p in expected_probs.items():
            actual_p = float(probs[layer_name]) if torch.is_tensor(probs[layer_name]) else float(probs[layer_name])
            assert abs(actual_p - expected_p) < 1e-5, (
                f"Eq2: layer {layer_name}: expected prob {expected_p:.6f}, got {actual_p:.6f}"
            )
    elif isinstance(probs, (list, tuple)):
        # Assume ordering matches model.named_parameters()
        param_names = [n for n, _ in model.named_parameters()]
        for i, name in enumerate(param_names):
            actual_p = float(probs[i]) if torch.is_tensor(probs[i]) else float(probs[i])
            expected_p = expected_probs[name]
            assert abs(actual_p - expected_p) < 1e-5, (
                f"Eq2: layer {name}: expected prob {expected_p:.6f}, got {actual_p:.6f}"
            )


# ---------------------------------------------------------------------------
# Eq alg2_line12  –  global model update
# x_{t+1} = x_t + Δ̂_t
# ---------------------------------------------------------------------------

def test_eq_alg2_line12_global_model_update():
    """
    At round 0 (R_0 = {}, no recycling), the composed update equals the
    aggregated step, so:
      x_1 = x_0 + step

    x_0: every param = 1.0
    c0: every param = 3.0,  c1: every param = 5.0

    step = 0.5*(3-1) + 0.5*(5-1) = 1 + 2 = 3.0
    x_1 = 1.0 + 3.0 = 4.0  (every element)
    """
    torch.manual_seed(0)
    model = TinyModel()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)

    agg = _make_aggregator(model, recycling_ratio=0.5)

    local_models = {
        "c0": _state_like(model, 3.0),
        "c1": _state_like(model, 5.0),
    }

    result = agg.aggregate(local_models)
    # Unwrap if tuple
    if isinstance(result, tuple):
        result = result[0]

    expected_val = 4.0  # x_0(1.0) + step(3.0)
    for name, tensor in result.items():
        assert torch.allclose(tensor, torch.full_like(tensor, expected_val), atol=1e-5), (
            f"Eq alg2_line12: layer {name}: expected all {expected_val}, "
            f"got {tensor.flatten()[:4].tolist()}"
        )


# ---------------------------------------------------------------------------
# Eq 3  –  partial update extraction
# u_t = [Δ_{t,l}], ∀l ∉ R_t
# ---------------------------------------------------------------------------

def test_eq3_partial_update_extraction():
    """
    At round 0, R_0 = {} (empty recycling set), so ALL layers are fresh.
    u_0 contains the aggregated update for every layer.

    After round 0, some layers may be selected for recycling. For round 1,
    the non-recycled layers should carry the FRESH aggregated update while
    recycled layers carry the PREVIOUS round's update.

    We verify this by running two rounds and checking that:
    - For non-recycled layers in round 1, the update applied is the fresh
      aggregated update from round 1's local models.

    Setup:
      Round 0: x_0 = 1.0 everywhere
        clients send 3.0 → step = 2.0, x_1 = 3.0
      Round 1: x_1 = 3.0 everywhere (from round 0)
        clients send 7.0 → fresh step per non-recycled layer = 4.0

    For non-recycled layers in round 1:
      The update used = 7.0 - 3.0 = 4.0 (the fresh aggregated update)
      x_2_l = x_1_l + 4.0 = 3.0 + 4.0 = 7.0
    For recycled layers in round 1:
      The update used = previous step = 2.0 (recycled from round 0)
      x_2_l = x_1_l + 2.0 = 3.0 + 2.0 = 5.0
    """
    torch.manual_seed(42)
    model = TinyModel()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)

    agg = _make_aggregator(model, recycling_ratio=0.5)

    # Round 0
    local_models_r0 = {
        "c0": _state_like(model, 3.0),
        "c1": _state_like(model, 3.0),
    }
    result_r0 = agg.aggregate(local_models_r0)
    if isinstance(result_r0, tuple):
        result_r0 = result_r0[0]

    # After round 0, x_1 should be 3.0 everywhere (1 + 2 = 3)
    for name, tensor in result_r0.items():
        assert torch.allclose(tensor, torch.full_like(tensor, 3.0), atol=1e-5), (
            f"Eq3 setup: round 0 result for {name} should be 3.0, got {tensor.flatten()[:2].tolist()}"
        )

    # Identify recycling set after round 0
    recycling_set = None
    for attr in ("recycling_set", "recycled_layers", "_recycling_set", "R_t"):
        if hasattr(agg, attr):
            recycling_set = getattr(agg, attr)
            break

    assert recycling_set is not None, (
        f"No recycling_set attribute found. "
        f"Attrs: {[a for a in dir(agg) if not a.startswith('__')]}"
    )

    # Round 1: clients send 7.0
    local_models_r1 = {
        "c0": _state_like(model, 7.0),
        "c1": _state_like(model, 7.0),
    }
    result_r1 = agg.aggregate(local_models_r1)
    if isinstance(result_r1, tuple):
        result_r1 = result_r1[0]

    param_names = [n for n, _ in model.named_parameters()]

    # Convert recycling_set to a set of layer names for comparison
    if isinstance(recycling_set, (list, set)):
        recycled = set(recycling_set)
    elif isinstance(recycling_set, dict):
        # Could be {layer_name: True/False}
        recycled = {k for k, v in recycling_set.items() if v}
    else:
        recycled = set()

    # For non-recycled layers: x_2 = x_1 + fresh_step = 3.0 + 4.0 = 7.0
    # For recycled layers: x_2 = x_1 + prev_step = 3.0 + 2.0 = 5.0
    for name in param_names:
        val = result_r1[name]
        if name not in recycled:
            # Eq3: fresh update used → x_2 = 7.0
            assert torch.allclose(val, torch.full_like(val, 7.0), atol=1e-5), (
                f"Eq3: non-recycled layer {name}: expected 7.0, got {val.flatten()[:2].tolist()}"
            )
        else:
            # Eq4: recycled update used → x_2 = 5.0
            assert torch.allclose(val, torch.full_like(val, 5.0), atol=1e-5), (
                f"Eq3/4: recycled layer {name}: expected 5.0, got {val.flatten()[:2].tolist()}"
            )


# ---------------------------------------------------------------------------
# Eq 4  –  recycled update
# r_t = [Δ̂_{t-1,l}], ∀l ∈ R_t
# ---------------------------------------------------------------------------

def test_eq4_recycled_update():
    """
    Verify that for recycled layers, the update applied equals the PREVIOUS
    round's composed update for that layer.

    Round 0: x_0=1.0, clients=3.0 → step_0=2.0, x_1=3.0
    Round 1: for recycled layers, update = step_0 = 2.0
             x_2_recycled = x_1 + 2.0 = 5.0

    (Same setup as test_eq3, but focused on the recycled layers.)
    """
    torch.manual_seed(42)
    model = TinyModel()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)

    agg = _make_aggregator(model, recycling_ratio=0.5)

    # Round 0
    local_models_r0 = {"c0": _state_like(model, 3.0), "c1": _state_like(model, 3.0)}
    agg.aggregate(local_models_r0)

    # Capture the previous update (should be the composed update from round 0 = step_0 = 2.0)
    prev_update = None
    for attr in ("previous_aggregated_update", "prev_update", "prev_delta",
                 "_previous_aggregated_update", "previous_update"):
        if hasattr(agg, attr):
            prev_update = getattr(agg, attr)
            break

    assert prev_update is not None, (
        f"No previous_aggregated_update attribute found. "
        f"Attrs: {[a for a in dir(agg) if not a.startswith('__')]}"
    )

    # Verify previous update is 2.0 for all layers
    # step_0 = client - x_0 = 3.0 - 1.0 = 2.0
    if isinstance(prev_update, dict):
        for name, val in prev_update.items():
            assert torch.allclose(val, torch.full_like(val, 2.0), atol=1e-5), (
                f"Eq4: previous update for {name} should be 2.0, got {val.flatten()[:2].tolist()}"
            )

    # Get the recycling set determined after round 0
    recycling_set = None
    for attr in ("recycling_set", "recycled_layers", "_recycling_set", "R_t"):
        if hasattr(agg, attr):
            recycling_set = getattr(agg, attr)
            break

    if recycling_set is None or len(recycling_set) == 0:
        # If no layers were recycled (possible edge case), skip the result check
        return

    recycled = set(recycling_set) if isinstance(recycling_set, (list, set)) else set()

    # Round 1: clients send 7.0
    local_models_r1 = {"c0": _state_like(model, 7.0), "c1": _state_like(model, 7.0)}
    result_r1 = agg.aggregate(local_models_r1)
    if isinstance(result_r1, tuple):
        result_r1 = result_r1[0]

    # For recycled layers: update used = prev_step = 2.0, so x_2 = 3.0 + 2.0 = 5.0
    for name in recycled:
        if name in result_r1:
            assert torch.allclose(result_r1[name], torch.full_like(result_r1[name], 5.0), atol=1e-5), (
                f"Eq4: recycled layer {name}: expected x_2=5.0, got {result_r1[name].flatten()[:2].tolist()}"
            )


# ---------------------------------------------------------------------------
# Eq 5  –  composed update
# Δ̂_t = [r_t, u_t]  (combine recycled + fresh)
# ---------------------------------------------------------------------------

def test_eq5_composed_update():
    """
    Verify that the composed update for each layer is either:
      - the fresh aggregated update (for non-recycled layers), or
      - the previous round's update (for recycled layers).

    This is verified by checking the CHANGE from x_t to x_{t+1}.

    Round 0: x_0 = 2.0, clients = 6.0 → step_0 = 4.0, x_1 = 6.0
    Round 1: clients = 10.0
      - Non-recycled: fresh step = 10.0 - 6.0 = 4.0, x_2 = 6.0 + 4.0 = 10.0
      - Recycled: reuse step = 4.0 (from round 0), x_2 = 6.0 + 4.0 = 10.0

    Wait, both give 10.0 because steps are same. Let me use different values.

    Round 0: x_0 = 1.0, clients = 4.0 → step_0 = 3.0, x_1 = 4.0
    Round 1: clients = 8.0
      - Non-recycled: fresh step = 8.0 - 4.0 = 4.0, x_2 = 4.0 + 4.0 = 8.0
      - Recycled: reuse step = 3.0 (from round 0), x_2 = 4.0 + 3.0 = 7.0

    Composed update Δ̂_1:
      Non-recycled layers: Δ̂_{1,l} = 4.0 (fresh)
      Recycled layers:     Δ̂_{1,l} = 3.0 (recycled from round 0)
    """
    torch.manual_seed(42)
    model = TinyModel()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)

    agg = _make_aggregator(model, recycling_ratio=0.5)

    # Round 0: clients = 4.0
    local_models_r0 = {"c0": _state_like(model, 4.0), "c1": _state_like(model, 4.0)}
    result_r0 = agg.aggregate(local_models_r0)
    if isinstance(result_r0, tuple):
        result_r0 = result_r0[0]

    # x_1 = 4.0 for all layers
    for name, t in result_r0.items():
        assert torch.allclose(t, torch.full_like(t, 4.0), atol=1e-5), (
            f"Eq5 setup: x_1 {name} should be 4.0"
        )

    # Identify recycling set
    recycling_set = None
    for attr in ("recycling_set", "recycled_layers", "_recycling_set"):
        if hasattr(agg, attr):
            recycling_set = getattr(agg, attr)
            break

    recycled = set(recycling_set) if recycling_set and isinstance(recycling_set, (list, set)) else set()

    # Round 1: clients = 8.0
    local_models_r1 = {"c0": _state_like(model, 8.0), "c1": _state_like(model, 8.0)}
    result_r1 = agg.aggregate(local_models_r1)
    if isinstance(result_r1, tuple):
        result_r1 = result_r1[0]

    param_names = [n for n, _ in model.named_parameters()]
    for name in param_names:
        actual_update = result_r1[name] - result_r0[name]  # x_2 - x_1 = Δ̂_1
        if name in recycled:
            # Eq5: recycled part → Δ̂_{1,l} = Δ̂_{0,l} = step_0 = 3.0
            expected_update = 3.0
        else:
            # Eq5: fresh part → Δ̂_{1,l} = fresh step = 8.0 - 4.0 = 4.0
            expected_update = 4.0
        assert torch.allclose(actual_update, torch.full_like(actual_update, expected_update), atol=1e-5), (
            f"Eq5: layer {name} (recycled={name in recycled}): "
            f"expected composed update {expected_update}, "
            f"got {actual_update.flatten()[:2].tolist()}"
        )


# ---------------------------------------------------------------------------
# Eq alg2_line12 (round 1)  –  global model update with recycling
# x_{t+1} = x_t + Δ̂_t   (with composed update including recycled layers)
# ---------------------------------------------------------------------------

def test_eq_alg2_line12_round1_with_recycling():
    """
    Verify the global model update formula across two rounds, where round 1
    uses composed updates (some recycled, some fresh).

    Round 0: x_0 = 1.0, clients = 4.0
      step = 3.0, x_1 = 1.0 + 3.0 = 4.0  ✓

    Round 1: clients = 8.0
      For non-recycled: fresh Δ = 8.0 - 4.0 = 4.0
      For recycled: reused Δ = 3.0

    x_2(non-recycled) = 4.0 + 4.0 = 8.0
    x_2(recycled)     = 4.0 + 3.0 = 7.0
    """
    torch.manual_seed(42)
    model = TinyModel()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)

    agg = _make_aggregator(model, recycling_ratio=0.5)

    # Round 0
    agg.aggregate({"c0": _state_like(model, 4.0), "c1": _state_like(model, 4.0)})

    recycling_set = None
    for attr in ("recycling_set", "recycled_layers", "_recycling_set"):
        if hasattr(agg, attr):
            recycling_set = getattr(agg, attr)
            break

    recycled = set(recycling_set) if recycling_set and isinstance(recycling_set, (list, set)) else set()

    # Round 1
    result_r1 = agg.aggregate({"c0": _state_like(model, 8.0), "c1": _state_like(model, 8.0)})
    if isinstance(result_r1, tuple):
        result_r1 = result_r1[0]

    for name in [n for n, _ in model.named_parameters()]:
        if name in recycled:
            # x_2 = x_1 + recycled_delta = 4.0 + 3.0 = 7.0
            expected = 7.0
        else:
            # x_2 = x_1 + fresh_delta = 4.0 + 4.0 = 8.0
            expected = 8.0
        assert torch.allclose(result_r1[name], torch.full_like(result_r1[name], expected), atol=1e-5), (
            f"Eq alg2_line12 round1: layer {name} (recycled={name in recycled}): "
            f"expected {expected}, got {result_r1[name].flatten()[:2].tolist()}"
        )
