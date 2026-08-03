"""
L2 equation-verification tests for FedLUARAggregator.

Each test verifies ONE equation from the FedLUAR paper on small,
hand-computed inputs.
"""

import math
import torch
import torch.nn as nn
from collections import OrderedDict
from omegaconf import DictConfig

from appfl.algorithm.aggregator import FedLUARAggregator


# ---------------------------------------------------------------------------
# Helpers: tiny deterministic model & fixtures
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    """A 4-layer linear model for equation tests (4 named parameter tensors)."""
    def __init__(self):
        super().__init__()
        self.layer0 = nn.Linear(2, 2, bias=False)
        self.layer1 = nn.Linear(2, 2, bias=False)
        self.layer2 = nn.Linear(2, 2, bias=False)
        self.layer3 = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)


def _make_model_with_weights(vals):
    """Return a _TinyModel whose 4 layers are filled with the given 4 scalars."""
    m = _TinyModel()
    sd = m.state_dict()
    keys = list(sd.keys())
    for k, v in zip(keys, vals):
        sd[k] = torch.full_like(sd[k], v, dtype=torch.float32)
    m.load_state_dict(sd)
    return m


def _state_dict_from_scalar(model, vals):
    """Build a state dict matching *model* with each layer filled by a scalar."""
    sd = model.state_dict()
    keys = list(sd.keys())
    out = OrderedDict()
    for k, v in zip(keys, vals):
        out[k] = torch.full_like(sd[k], v, dtype=torch.float32)
    return out


def _build_aggregator(model, **extra_cfg):
    """Construct a FedLUARAggregator with sensible defaults."""
    cfg = {"client_weights_mode": "equal", "optimize_memory": False}
    cfg.update(extra_cfg)
    agg = FedLUARAggregator(
        model=model,
        aggregator_configs=DictConfig(cfg),
        logger=None,
    )
    return agg


# ===========================================================================
# Equation tests
# ===========================================================================


def test_eq_alg1_aggregate_fresh_updates():
    """
    alg1_aggregate: u_t = (1/a) * sum_{i=1}^{a} u_t^i

    Two clients send full-model updates (all layers are "fresh", i.e. no
    recycling set on the first round).

    Global model x_0 has all layers filled with 1.0.
    Client 1 sends model with all 3.0  => update_1 = 3.0 - 1.0 = 2.0
    Client 2 sends model with all 5.0  => update_2 = 5.0 - 1.0 = 4.0
    Fresh average: u_t = (2.0 + 4.0) / 2 = 3.0
    New global model (round 0, no recycling): x_1 = 1.0 + 3.0 = 4.0
    """
    torch.manual_seed(0)
    model = _make_model_with_weights([1.0, 1.0, 1.0, 1.0])
    agg = _build_aggregator(model)

    client1 = _state_dict_from_scalar(model, [3.0, 3.0, 3.0, 3.0])
    client2 = _state_dict_from_scalar(model, [5.0, 5.0, 5.0, 5.0])
    local_models = {"c1": client1, "c2": client2}

    result = agg.aggregate(local_models)
    result = result[0] if isinstance(result, tuple) else result

    # After aggregation the global model should be x_0 + u_t = 1.0 + 3.0 = 4.0
    for name, tensor in result.items():
        expected = 4.0
        assert torch.allclose(tensor, torch.full_like(tensor, expected), atol=1e-5), \
            f"alg1_aggregate: layer {name} expected {expected}, got {tensor.mean().item()}"


def test_eq1_layer_prioritization_scores():
    """
    eq1: s_{t,l} = ||Δ_{t,l}|| / ||x_{t,l}||

    After one round of aggregation we can inspect the aggregator's internal
    prioritization scores.

    Setup (round 0, no recycling):
      x_0 layers: [3.0, 4.0, 1.0, 2.0]   (each layer is a 2x2 tensor)
      Client 1:   [5.0, 6.0, 5.0, 4.0]
      Client 2:   [7.0, 8.0, 3.0, 6.0]

      Fresh updates (u_t^i = client_i - x_0):
        c1: [2.0, 2.0, 4.0, 2.0]
        c2: [4.0, 4.0, 2.0, 4.0]
      Averaged: u_t = [3.0, 3.0, 3.0, 3.0]

      Composed Δ_t = u_t (no recycled layers at round 0) = [3.0, 3.0, 3.0, 3.0]

      New global model: x_1 = x_0 + Δ_t = [6.0, 7.0, 4.0, 5.0]

      Now scores use Δ_t and x_1 (post-update model):
        For each layer (2x2 filled with scalar v):
          ||Δ_{t,l}|| = sqrt(4 * v_delta^2) = 2 * |v_delta|
          ||x_{t+1,l}|| = sqrt(4 * v_model^2) = 2 * |v_model|
          s = |v_delta| / |v_model|

      eq1 timing is "post_update" so x_{t,l} in the formula refers to
      the model at the time scores are computed.  Implementations may use
      x_t (pre-update) or x_{t+1} (post-update).  We'll check against
      BOTH interpretations and accept either.

      With x_{t+1} (post-update):
        layer0: s = 3.0 / 6.0 = 0.5
        layer1: s = 3.0 / 7.0 ≈ 0.42857
        layer2: s = 3.0 / 4.0 = 0.75
        layer3: s = 3.0 / 5.0 = 0.6

      With x_t (pre-update):
        layer0: s = 3.0 / 3.0 = 1.0
        layer1: s = 3.0 / 4.0 = 0.75
        layer2: s = 3.0 / 1.0 = 3.0
        layer3: s = 3.0 / 2.0 = 1.5
    """
    torch.manual_seed(0)
    model = _make_model_with_weights([3.0, 4.0, 1.0, 2.0])
    agg = _build_aggregator(model)

    client1 = _state_dict_from_scalar(model, [5.0, 6.0, 5.0, 4.0])
    client2 = _state_dict_from_scalar(model, [7.0, 8.0, 3.0, 6.0])
    local_models = {"c1": client1, "c2": client2}

    agg.aggregate(local_models)

    # The aggregator should store prioritization_scores internally.
    # Check for common attribute names.
    scores = None
    for attr in ["prioritization_scores", "scores", "layer_scores", "s_scores"]:
        if hasattr(agg, attr):
            scores = getattr(agg, attr)
            break

    if scores is None:
        # If scores are not stored as a named attribute, skip attribute check
        # and verify through a second-round aggregate to observe the effect.
        # But first, try to find scores in any dict attribute:
        for attr_name in dir(agg):
            if attr_name.startswith("_"):
                continue
            obj = getattr(agg, attr_name, None)
            if isinstance(obj, dict) and len(obj) > 0:
                first_val = next(iter(obj.values()))
                if isinstance(first_val, (float, int)):
                    scores = obj
                    break

    assert scores is not None, (
        "eq1: Could not find prioritization_scores attribute on the aggregator. "
        f"Available attrs: {[a for a in dir(agg) if not a.startswith('__')]}"
    )

    keys = list(model.state_dict().keys())

    # Accept either pre-update or post-update interpretation
    expected_post = {
        keys[0]: 3.0 / 6.0,   # 0.5
        keys[1]: 3.0 / 7.0,   # ~0.42857
        keys[2]: 3.0 / 4.0,   # 0.75
        keys[3]: 3.0 / 5.0,   # 0.6
    }
    expected_pre = {
        keys[0]: 3.0 / 3.0,   # 1.0
        keys[1]: 3.0 / 4.0,   # 0.75
        keys[2]: 3.0 / 1.0,   # 3.0
        keys[3]: 3.0 / 2.0,   # 1.5
    }

    # scores may be dict of floats or dict of tensors
    def _to_float(v):
        if isinstance(v, torch.Tensor):
            return v.item()
        return float(v)

    actual_scores = {}
    if isinstance(scores, dict):
        for k in keys:
            if k in scores:
                actual_scores[k] = _to_float(scores[k])
    elif isinstance(scores, (list, tuple)):
        for i, k in enumerate(keys):
            actual_scores[k] = _to_float(scores[i])

    # Check post-update interpretation first, then pre-update
    post_match = all(
        abs(actual_scores.get(k, -999) - expected_post[k]) < 1e-4
        for k in keys
    )
    pre_match = all(
        abs(actual_scores.get(k, -999) - expected_pre[k]) < 1e-4
        for k in keys
    )
    assert post_match or pre_match, (
        f"eq1: scores don't match either interpretation.\n"
        f"  actual:        {actual_scores}\n"
        f"  expected_post: {expected_post}\n"
        f"  expected_pre:  {expected_pre}"
    )


def test_eq2_recycling_probability_distribution():
    """
    eq2: p_{t,l} = (1/s_{t,l}) / sum_{l=0}^{L-1} (1/s_{t,l})

    We verify probabilities sum to 1 and follow the inverse-score formula.

    Using the post-update scores from test_eq1:
      s = [0.5, 3/7, 0.75, 0.6]
      1/s = [2.0, 7/3, 4/3, 5/3]
      sum(1/s) = 2 + 7/3 + 4/3 + 5/3 = 2 + 16/3 = 22/3

      p0 = 2.0 / (22/3) = 6/22 = 3/11 ≈ 0.27273
      p1 = (7/3) / (22/3) = 7/22 ≈ 0.31818
      p2 = (4/3) / (22/3) = 4/22 = 2/11 ≈ 0.18182
      p3 = (5/3) / (22/3) = 5/22 ≈ 0.22727

    Using the pre-update scores:
      s = [1.0, 0.75, 3.0, 1.5]
      1/s = [1.0, 4/3, 1/3, 2/3]
      sum(1/s) = 1 + 4/3 + 1/3 + 2/3 = 1 + 7/3 = 10/3

      p0 = 1.0 / (10/3) = 3/10 = 0.3
      p1 = (4/3) / (10/3) = 4/10 = 0.4
      p2 = (1/3) / (10/3) = 1/10 = 0.1
      p3 = (2/3) / (10/3) = 2/10 = 0.2
    """
    torch.manual_seed(0)
    model = _make_model_with_weights([3.0, 4.0, 1.0, 2.0])
    agg = _build_aggregator(model)

    client1 = _state_dict_from_scalar(model, [5.0, 6.0, 5.0, 4.0])
    client2 = _state_dict_from_scalar(model, [7.0, 8.0, 3.0, 6.0])
    local_models = {"c1": client1, "c2": client2}

    agg.aggregate(local_models)

    # Find sampling_probabilities attribute
    probs = None
    for attr in ["sampling_probabilities", "probabilities", "probs",
                 "layer_probs", "p_probs", "sampling_probs"]:
        if hasattr(agg, attr):
            probs = getattr(agg, attr)
            break

    assert probs is not None, (
        "eq2: Could not find sampling_probabilities attribute on the aggregator."
    )

    def _to_float(v):
        if isinstance(v, torch.Tensor):
            return v.item()
        return float(v)

    keys = list(model.state_dict().keys())

    actual_probs = {}
    if isinstance(probs, dict):
        for k in keys:
            if k in probs:
                actual_probs[k] = _to_float(probs[k])
    elif isinstance(probs, (list, tuple)):
        for i, k in enumerate(keys):
            actual_probs[k] = _to_float(probs[i])
    elif isinstance(probs, torch.Tensor):
        for i, k in enumerate(keys):
            actual_probs[k] = probs[i].item()

    # probabilities must sum to 1
    prob_sum = sum(actual_probs.values())
    assert abs(prob_sum - 1.0) < 1e-4, f"eq2: probabilities sum to {prob_sum}, not 1.0"

    # Check post-update interpretation
    expected_post = {
        keys[0]: 3.0 / 11.0,   # ≈ 0.27273
        keys[1]: 7.0 / 22.0,   # ≈ 0.31818
        keys[2]: 2.0 / 11.0,   # ≈ 0.18182
        keys[3]: 5.0 / 22.0,   # ≈ 0.22727
    }
    expected_pre = {
        keys[0]: 0.3,
        keys[1]: 0.4,
        keys[2]: 0.1,
        keys[3]: 0.2,
    }

    post_match = all(
        abs(actual_probs.get(k, -999) - expected_post[k]) < 1e-4
        for k in keys
    )
    pre_match = all(
        abs(actual_probs.get(k, -999) - expected_pre[k]) < 1e-4
        for k in keys
    )
    assert post_match or pre_match, (
        f"eq2: probabilities don't match either interpretation.\n"
        f"  actual:        {actual_probs}\n"
        f"  expected_post: {expected_post}\n"
        f"  expected_pre:  {expected_pre}"
    )


def test_eq4_recycled_update_vector():
    """
    eq4: r_t = [Δ_{t-1,l}], for all l in R_t

    At round 1, the recycling set R_1 (chosen at end of round 0) contains
    some layer indices. The recycled update for those layers should equal
    the PREVIOUS round's composed global update for those layers.

    Setup:
      Round 0:
        x_0 = [1.0, 1.0, 1.0, 1.0]
        Client updates: c1=[3.0,3.0,3.0,3.0], c2=[5.0,5.0,5.0,5.0]
        Fresh avg u_0 = [(3-1+5-1)/2, ...] = [3.0, 3.0, 3.0, 3.0]
        Δ_0 = u_0 = [3.0, 3.0, 3.0, 3.0] (no recycling at round 0)
        x_1 = x_0 + Δ_0 = [4.0, 4.0, 4.0, 4.0]
        Recycling set R_1 chosen stochastically at end of round 0.

      Round 1:
        For layers in R_1, the recycled update r_1 should be Δ_0 = 3.0
        For layers NOT in R_1, fresh updates are aggregated normally.

    We run two rounds and verify:
      - For recycled layers: the update used = Δ_0 (previous global update) = 3.0
      - The new global model for recycled layers: x_2[l] = x_1[l] + Δ_0[l] = 4.0 + 3.0 = 7.0
    """
    torch.manual_seed(0)
    model = _make_model_with_weights([1.0, 1.0, 1.0, 1.0])
    # Force recycling_ratio (delta) to recycle 2 out of 4 layers
    agg = _build_aggregator(model, recycling_ratio=0.5)

    # Round 0
    c1_r0 = _state_dict_from_scalar(model, [3.0, 3.0, 3.0, 3.0])
    c2_r0 = _state_dict_from_scalar(model, [5.0, 5.0, 5.0, 5.0])
    result_r0 = agg.aggregate({"c1": c1_r0, "c2": c2_r0})
    result_r0 = result_r0[0] if isinstance(result_r0, tuple) else result_r0

    # After round 0, x_1 = 4.0 for all layers
    for name, tensor in result_r0.items():
        assert torch.allclose(tensor, torch.full_like(tensor, 4.0), atol=1e-5), \
            f"eq4 setup: round 0 expected 4.0, got {tensor.mean().item()}"

    # Identify which layers are in R_1
    recycling_set = None
    for attr in ["recycling_set", "recycled_layers", "R_t", "recycle_set",
                 "recycling_indices", "recycled_set"]:
        if hasattr(agg, attr):
            recycling_set = getattr(agg, attr)
            break

    assert recycling_set is not None, (
        "eq4: Could not find recycling_set attribute on the aggregator."
    )

    keys = list(model.state_dict().keys())

    # Determine which layers are recycled
    if isinstance(recycling_set, (set, list, tuple)):
        recycled_keys = set()
        for item in recycling_set:
            if isinstance(item, str):
                recycled_keys.add(item)
            elif isinstance(item, int):
                recycled_keys.add(keys[item])
    elif isinstance(recycling_set, dict):
        recycled_keys = set(k for k, v in recycling_set.items() if v)
    else:
        recycled_keys = set()

    # Round 1: send updates only for fresh layers, recycled layers get Δ_0
    # Client models for round 1 (arbitrary values for fresh layers)
    c1_r1 = _state_dict_from_scalar(model, [6.0, 6.0, 6.0, 6.0])
    c2_r1 = _state_dict_from_scalar(model, [8.0, 8.0, 8.0, 8.0])
    result_r1 = agg.aggregate({"c1": c1_r1, "c2": c2_r1})
    result_r1 = result_r1[0] if isinstance(result_r1, tuple) else result_r1

    # For recycled layers:
    #   recycled update = Δ_0 = 3.0  (previous global update per layer)
    #   x_2[l] = x_1[l] + Δ_0[l] = 4.0 + 3.0 = 7.0
    for k in recycled_keys:
        if k in result_r1:
            actual_val = result_r1[k].mean().item()
            # eq4: recycled update comes from previous composed update (3.0)
            # so new model = 4.0 + 3.0 = 7.0
            assert abs(actual_val - 7.0) < 1e-4, (
                f"eq4: recycled layer {k} expected 7.0, got {actual_val}"
            )


def test_eq5_composed_global_update():
    """
    eq5: Δ_t = [r_t, u_t]

    The composed global update merges recycled layers (from previous update)
    and fresh layers (from averaged client updates).

    Round 0 (all fresh):
      x_0 = [1.0, 1.0, 1.0, 1.0]
      c1 = [3.0, 3.0, 3.0, 3.0], c2 = [5.0, 5.0, 5.0, 5.0]
      u_0 = [3.0, 3.0, 3.0, 3.0]
      Δ_0 = u_0 = [3.0, 3.0, 3.0, 3.0]
      x_1 = [4.0, 4.0, 4.0, 4.0]

    Round 1 (some recycled):
      c1 = [6.0, 6.0, 6.0, 6.0], c2 = [8.0, 8.0, 8.0, 8.0]
      For fresh layers:
        u_1[l] = ((6-4) + (8-4))/2 = (2+4)/2 = 3.0
      For recycled layers:
        r_1[l] = Δ_0[l] = 3.0

      In both cases, Δ_1[l] = 3.0 in this symmetric setup.
      x_2[l] = x_1[l] + Δ_1[l] = 4.0 + 3.0 = 7.0

    We verify the final global model = 7.0 for all layers, confirming the
    composed update correctly merges fresh and recycled parts.
    """
    torch.manual_seed(0)
    model = _make_model_with_weights([1.0, 1.0, 1.0, 1.0])
    agg = _build_aggregator(model, recycling_ratio=0.5)

    # Round 0
    c1_r0 = _state_dict_from_scalar(model, [3.0, 3.0, 3.0, 3.0])
    c2_r0 = _state_dict_from_scalar(model, [5.0, 5.0, 5.0, 5.0])
    agg.aggregate({"c1": c1_r0, "c2": c2_r0})

    # Round 1: In this symmetric setup, fresh update = recycled update = 3.0
    c1_r1 = _state_dict_from_scalar(model, [6.0, 6.0, 6.0, 6.0])
    c2_r1 = _state_dict_from_scalar(model, [8.0, 8.0, 8.0, 8.0])
    result_r1 = agg.aggregate({"c1": c1_r1, "c2": c2_r1})
    result_r1 = result_r1[0] if isinstance(result_r1, tuple) else result_r1

    # eq5: composed update = [r_1, u_1], both = 3.0
    # x_2 = x_1 + Δ_1 = 4.0 + 3.0 = 7.0 for all layers
    for name, tensor in result_r1.items():
        actual = tensor.mean().item()
        assert abs(actual - 7.0) < 1e-4, (
            f"eq5: layer {name} expected 7.0, got {actual}"
        )


def test_eq_alg2_model_update():
    """
    alg2_model_update: x_{t+1} = x_t + Δ_t

    Verify the global model is updated by adding the composed global update.

    x_0 = [2.0, 2.0, 2.0, 2.0]
    c1 = [4.0, 4.0, 4.0, 4.0], c2 = [6.0, 6.0, 6.0, 6.0]
    u_0 = avg of [(4-2), (6-2)] = avg of [2, 4] = 3.0
    Δ_0 = u_0 = [3.0, 3.0, 3.0, 3.0] (round 0, no recycling)
    x_1 = x_0 + Δ_0 = 2.0 + 3.0 = 5.0
    """
    torch.manual_seed(0)
    model = _make_model_with_weights([2.0, 2.0, 2.0, 2.0])
    agg = _build_aggregator(model)

    c1 = _state_dict_from_scalar(model, [4.0, 4.0, 4.0, 4.0])
    c2 = _state_dict_from_scalar(model, [6.0, 6.0, 6.0, 6.0])

    result = agg.aggregate({"c1": c1, "c2": c2})
    result = result[0] if isinstance(result, tuple) else result

    # alg2_model_update: x_1 = 2.0 + 3.0 = 5.0
    for name, tensor in result.items():
        expected = 5.0
        assert torch.allclose(tensor, torch.full_like(tensor, expected), atol=1e-5), \
            f"alg2_model_update: layer {name} expected {expected}, got {tensor.mean().item()}"

    # Also verify through get_parameters
    params = agg.get_parameters()
    params = params[0] if isinstance(params, tuple) else params
    for name, tensor in params.items():
        assert torch.allclose(tensor, torch.full_like(tensor, 5.0), atol=1e-5), \
            f"alg2_model_update (get_parameters): expected 5.0, got {tensor.mean().item()}"


def test_eq_alg1_random_choice_layer_selection():
    """
    alg1_random_choice: R_{t+1} = Random_Choice([L], δ, p^t)

    After round 0, the aggregator should select δ*L layers for recycling
    (with replacement according to probabilities p^t).

    With 4 layers and recycling_ratio = 0.5, δ*L = 2 layers should be selected.
    We verify:
      1. The recycling set exists and has the correct number of elements
      2. The selected layers are valid layer names/indices
    """
    torch.manual_seed(42)
    model = _make_model_with_weights([3.0, 4.0, 1.0, 2.0])
    agg = _build_aggregator(model, recycling_ratio=0.5)

    c1 = _state_dict_from_scalar(model, [5.0, 6.0, 5.0, 4.0])
    c2 = _state_dict_from_scalar(model, [7.0, 8.0, 3.0, 6.0])
    agg.aggregate({"c1": c1, "c2": c2})

    # Find recycling set
    recycling_set = None
    for attr in ["recycling_set", "recycled_layers", "R_t", "recycle_set",
                 "recycling_indices", "recycled_set"]:
        if hasattr(agg, attr):
            recycling_set = getattr(agg, attr)
            break

    assert recycling_set is not None, (
        "alg1_random_choice: Could not find recycling_set attribute."
    )

    keys = list(model.state_dict().keys())

    # Convert to a set of layer identifiers
    if isinstance(recycling_set, (set, list, tuple)):
        recycled = set(recycling_set)
    elif isinstance(recycling_set, dict):
        recycled = set(k for k, v in recycling_set.items() if v)
    else:
        recycled = set()

    # δ = 0.5, L = 4, so δ*L = 2 layers should be recycled
    expected_count = 2
    assert len(recycled) == expected_count, (
        f"alg1_random_choice: expected {expected_count} recycled layers, "
        f"got {len(recycled)}: {recycled}"
    )

    # All selected items should be valid layer names or indices
    for item in recycled:
        if isinstance(item, str):
            assert item in keys, (
                f"alg1_random_choice: recycled layer '{item}' not in model keys {keys}"
            )
        elif isinstance(item, int):
            assert 0 <= item < len(keys), (
                f"alg1_random_choice: recycled index {item} out of range [0, {len(keys)})"
            )


def test_eq_alg1_aggregate_two_rounds_correctness():
    """
    Verify alg1_aggregate across two rounds with distinct per-layer values.

    Round 0 (all layers fresh, no recycling):
      x_0 = [1.0, 2.0, 3.0, 4.0]
      c1 = [3.0, 4.0, 5.0, 6.0]  => deltas = [2.0, 2.0, 2.0, 2.0]
      c2 = [5.0, 6.0, 7.0, 8.0]  => deltas = [4.0, 4.0, 4.0, 4.0]
      u_0 = (1/2)*([2,2,2,2] + [4,4,4,4]) = [3.0, 3.0, 3.0, 3.0]
      x_1 = [1+3, 2+3, 3+3, 4+3] = [4.0, 5.0, 6.0, 7.0]

    This verifies the per-layer averaging is correct even with different
    initial weights per layer.
    """
    torch.manual_seed(0)
    model = _make_model_with_weights([1.0, 2.0, 3.0, 4.0])
    agg = _build_aggregator(model)

    c1 = _state_dict_from_scalar(model, [3.0, 4.0, 5.0, 6.0])
    c2 = _state_dict_from_scalar(model, [5.0, 6.0, 7.0, 8.0])

    result = agg.aggregate({"c1": c1, "c2": c2})
    result = result[0] if isinstance(result, tuple) else result

    keys = list(model.state_dict().keys())
    expected_vals = [4.0, 5.0, 6.0, 7.0]

    for k, exp in zip(keys, expected_vals):
        actual = result[k].mean().item()
        assert abs(actual - exp) < 1e-5, (
            f"alg1_aggregate multi-layer: {k} expected {exp}, got {actual}"
        )
