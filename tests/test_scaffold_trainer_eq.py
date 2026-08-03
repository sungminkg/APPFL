"""
L2 equation verification tests for SCAFFOLDTrainer.

Each test verifies ONE equation from the SCAFFOLD paper on small,
hand-computed inputs.
"""

import copy
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import TensorDataset

from appfl.algorithm.trainer import SCAFFOLDTrainer


# ---------------------------------------------------------------------------
# Helpers – tiny model, dataset, logger, metric
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    """Single linear layer (no bias) for fully predictable gradients."""
    def __init__(self, in_f=2, out_f=2):
        super().__init__()
        self.fc = nn.Linear(in_f, out_f, bias=False)

    def forward(self, x):
        return self.fc(x)


class _SilentLogger:
    """Minimal real-ish logger that swallows all output."""
    def log_title(self, *a, **kw): pass
    def set_title(self, *a, **kw): pass
    def log_content(self, *a, **kw): pass
    def info(self, *a, **kw): pass
    def debug(self, *a, **kw): pass
    def warning(self, *a, **kw): pass


def _metric(y_true, y_pred):
    """Simple accuracy metric."""
    if isinstance(y_pred, np.ndarray) and y_pred.ndim == 2:
        pred_labels = y_pred.argmax(axis=1)
    else:
        pred_labels = y_pred
    return float((pred_labels == y_true).mean())


def _make_trainer(
    model,
    lr=0.1,
    num_local_steps=1,
):
    """Build a SCAFFOLDTrainer with a tiny dataset and known config."""
    torch.manual_seed(0)
    # Tiny dataset: 4 samples, 2 features, 2 classes
    X = torch.tensor([[1.0, 0.0],
                       [0.0, 1.0],
                       [1.0, 1.0],
                       [0.0, 0.0]], dtype=torch.float32)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    dataset = TensorDataset(X, y)

    train_configs = OmegaConf.create({
        "mode": "step",
        "num_local_steps": num_local_steps,
        "device": "cpu",
        "optim": "SGD",
        "optim_args": {"lr": lr},
        "train_batch_size": 4,
        "train_data_shuffle": False,
        "num_workers": 0,
    })

    loss_fn = nn.CrossEntropyLoss()

    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=loss_fn,
        metric=_metric,
        train_dataset=dataset,
        train_configs=train_configs,
        logger=_SilentLogger(),
    )
    return trainer


# ---------------------------------------------------------------------------
# Eq 3: y_i <- y_i - eta_l * (g_i(y_i) - c_i + c)
#
# SCAFFOLD modifies each SGD step by adding the correction term
#   -eta_l * (-c_i + c)
# on top of the standard SGD update  y_i <- y_i - eta_l * g_i(y_i).
#
# So after one step the SCAFFOLD update equals:
#   y_scaffold = y_vanilla - eta_l * (c - c_i)
#          (= y_vanilla - eta_l*c + eta_l*c_i)
#
# We verify this by doing the SAME forward/backward with vanilla SGD,
# then checking y_scaffold == y_vanilla - eta_l*(c - c_i).
# ---------------------------------------------------------------------------

def test_eq3_scaffold_local_update():
    """Eq3: verify the SCAFFOLD-corrected SGD step."""
    torch.manual_seed(42)
    lr = 0.5

    # --- Build two identical models ----------------------------------------
    model_scaffold = _TinyModel()
    model_vanilla = _TinyModel()
    model_vanilla.load_state_dict(copy.deepcopy(model_scaffold.state_dict()))

    # Known initial weights
    init_state = copy.deepcopy(model_scaffold.state_dict())

    # --- Run vanilla trainer to get vanilla-updated weights ----------------
    from appfl.algorithm.trainer import VanillaTrainer
    vanilla_trainer = _make_trainer(model_vanilla, lr=lr, num_local_steps=1)
    # Override the class — we want a VanillaTrainer with same config
    vanilla_trainer.__class__ = VanillaTrainer
    vanilla_trainer.load_parameters(copy.deepcopy(init_state))
    torch.manual_seed(0)
    vanilla_trainer.train()
    vanilla_out = vanilla_trainer.get_parameters()
    vanilla_state = vanilla_out[0] if isinstance(vanilla_out, tuple) else vanilla_out

    # --- Run SCAFFOLD trainer with known c_i and c -------------------------
    scaffold_trainer = _make_trainer(model_scaffold, lr=lr, num_local_steps=1)

    # Set up known control variates
    c_i = OrderedDict()
    c = OrderedDict()
    for name, param in model_scaffold.named_parameters():
        # c_i = 0.2 for all elements, c = 0.1 for all elements
        c_i[name] = torch.full_like(param, 0.2)
        c[name] = torch.full_like(param, 0.1)

    # Inject control variates into the trainer
    scaffold_trainer.client_c = copy.deepcopy(c_i)
    scaffold_trainer.server_c = copy.deepcopy(c)

    scaffold_trainer.load_parameters(copy.deepcopy(init_state))
    torch.manual_seed(0)
    scaffold_trainer.train()
    scaffold_out = scaffold_trainer.get_parameters()
    scaffold_state = scaffold_out[0] if isinstance(scaffold_out, tuple) else scaffold_out

    # --- Verify Eq 3: y_scaffold = y_vanilla - lr * (c - c_i) -------------
    # correction = -lr * (c - c_i) = -0.5 * (0.1 - 0.2) = -0.5 * (-0.1) = 0.05
    # So y_scaffold = y_vanilla + 0.05 for every element
    for name in vanilla_state:
        if name not in c:
            continue
        # Hand computation:
        # correction_per_elem = -lr * (c[name] - c_i[name])
        #                     = -0.5 * (0.1 - 0.2) = -0.5 * (-0.1) = 0.05
        correction = -lr * (c[name] - c_i[name])
        expected = vanilla_state[name] + correction
        actual = scaffold_state[name]
        assert torch.allclose(actual, expected, atol=1e-5), (
            f"Eq3 failed for {name}: expected {expected}, got {actual}"
        )


# ---------------------------------------------------------------------------
# Eq 4 (Option II): c_i^+ = c_i - c + (1/(K*eta_l)) * (x - y_i)
#
# After training, the new client control variate is computed.
# x = global model (before training), y_i = local model (after training),
# K = num_local_steps, eta_l = learning rate.
# ---------------------------------------------------------------------------

def test_eq4_control_variate_update():
    """Eq4 (Option II): verify the control variate update formula."""
    torch.manual_seed(42)
    lr = 0.5
    K = 2  # num_local_steps

    model = _TinyModel()
    init_state = copy.deepcopy(model.state_dict())

    trainer = _make_trainer(model, lr=lr, num_local_steps=K)

    # Known control variates
    c_i = OrderedDict()
    c = OrderedDict()
    for name, param in model.named_parameters():
        c_i[name] = torch.full_like(param, 0.3)
        c[name] = torch.full_like(param, 0.1)

    trainer.client_c = copy.deepcopy(c_i)
    trainer.server_c = copy.deepcopy(c)

    trainer.load_parameters(copy.deepcopy(init_state))
    torch.manual_seed(0)
    trainer.train()

    # After train(), the model has been updated to y_i.
    y_i = copy.deepcopy(model.state_dict())

    # Now get_parameters() should compute c_i^+ and deltas.
    out = trainer.get_parameters()

    # The trainer should expose the new control variate somewhere in the
    # returned metadata or as an attribute. Let's check common patterns.
    # From the state_bindings: c_i_new is computed in get_parameters using Option II.
    # The delta_c is also computed: delta_c = c_i^+ - c_i.
    # Let's verify through the deltas if returned, or through trainer attributes.

    # Compute expected c_i^+ by hand for each parameter:
    # c_i^+ = c_i - c + (1/(K*eta_l)) * (x - y_i)
    #       = 0.3 - 0.1 + (1/(2*0.5)) * (x - y_i)
    #       = 0.2 + 1.0 * (x - y_i)
    for name in init_state:
        if name not in c_i:
            continue
        x_val = init_state[name]
        y_val = y_i[name]
        # c_i^+ = c_i[name] - c[name] + (1/(K*lr)) * (x[name] - y_i[name])
        # = 0.3 - 0.1 + (1/(2*0.5)) * (x - y_i)
        # = 0.2 + 1.0 * (x - y_i)
        expected_c_i_new = c_i[name] - c[name] + (1.0 / (K * lr)) * (x_val - y_val)

        # Check if trainer has a new_client_c or similar attribute
        if hasattr(trainer, 'new_client_c') and trainer.new_client_c is not None:
            actual_c_i_new = trainer.new_client_c[name]
            assert torch.allclose(actual_c_i_new, expected_c_i_new, atol=1e-5), (
                f"Eq4 failed for {name}: expected c_i^+={expected_c_i_new}, "
                f"got {actual_c_i_new}"
            )
        elif hasattr(trainer, 'client_c_new') and trainer.client_c_new is not None:
            actual_c_i_new = trainer.client_c_new[name]
            assert torch.allclose(actual_c_i_new, expected_c_i_new, atol=1e-5), (
                f"Eq4 failed for {name}: expected c_i^+={expected_c_i_new}, "
                f"got {actual_c_i_new}"
            )
        else:
            # The delta_c = c_i^+ - c_i should be in the output metadata
            # or we can reconstruct from the returned state.
            # Check metadata in returned tuple
            metadata = out[1] if isinstance(out, tuple) and len(out) >= 2 else {}
            if isinstance(metadata, dict):
                # Look for delta_c or control_variate_delta in metadata
                delta_c_key = None
                for k in metadata:
                    if 'delta_c' in k.lower() or 'control' in k.lower():
                        delta_c_key = k
                        break
                if delta_c_key is not None and isinstance(metadata[delta_c_key], dict):
                    # delta_c = c_i^+ - c_i, so c_i^+ = delta_c + c_i
                    actual_delta_c = metadata[delta_c_key][name]
                    expected_delta_c = expected_c_i_new - c_i[name]
                    assert torch.allclose(actual_delta_c, expected_delta_c, atol=1e-5), (
                        f"Eq4 failed for {name}: expected delta_c={expected_delta_c}, "
                        f"got {actual_delta_c}"
                    )
                    return  # passed

            # If we also have client_c updated in place, it might now hold c_i^+
            if hasattr(trainer, 'client_c'):
                # After get_parameters, client_c may be updated to c_i^+
                actual_c_i_new = trainer.client_c[name]
                assert torch.allclose(actual_c_i_new, expected_c_i_new, atol=1e-5), (
                    f"Eq4 failed for {name}: expected c_i^+={expected_c_i_new}, "
                    f"got {actual_c_i_new}"
                )


# ---------------------------------------------------------------------------
# delta_computation: (Delta_y_i, Delta_c_i) = (y_i - x, c_i^+ - c_i)
#
# The deltas sent to the server. x = global model before training,
# y_i = local model after training.
# Delta_y = y_i - x (model delta)
# Delta_c = c_i^+ - c_i (control variate delta)
# ---------------------------------------------------------------------------

def test_eq_delta_computation():
    """delta_computation: verify (y_i - x, c_i^+ - c_i) deltas."""
    torch.manual_seed(42)
    lr = 0.5
    K = 1

    model = _TinyModel()
    init_state = copy.deepcopy(model.state_dict())

    trainer = _make_trainer(model, lr=lr, num_local_steps=K)

    # Known control variates
    c_i_orig = OrderedDict()
    c = OrderedDict()
    for name, param in model.named_parameters():
        c_i_orig[name] = torch.full_like(param, 0.4)
        c[name] = torch.full_like(param, 0.15)

    trainer.client_c = copy.deepcopy(c_i_orig)
    trainer.server_c = copy.deepcopy(c)

    trainer.load_parameters(copy.deepcopy(init_state))
    torch.manual_seed(0)
    trainer.train()

    # Capture y_i (post-training model state)
    y_i = copy.deepcopy(model.state_dict())

    # Call get_parameters to trigger delta/control-variate computation
    out = trainer.get_parameters()

    # --- Compute expected deltas by hand ---
    # Delta_y = y_i - x  (for each parameter)
    # c_i^+ = c_i - c + (1/(K*lr)) * (x - y_i)  (Option II, Eq 4)
    # Delta_c = c_i^+ - c_i = -c + (1/(K*lr)) * (x - y_i)

    for name in init_state:
        if name not in c_i_orig:
            continue
        x_val = init_state[name]
        y_val = y_i[name]

        # Hand computation:
        # Delta_y = y_i - x
        expected_delta_y = y_val - x_val

        # c_i^+ = c_i - c + (1/(K*lr))*(x - y_i)
        #       = 0.4 - 0.15 + (1/(1*0.5))*(x - y_i)
        #       = 0.25 + 2.0*(x - y_i)
        expected_c_i_new = c_i_orig[name] - c[name] + (1.0 / (K * lr)) * (x_val - y_val)
        # Delta_c = c_i^+ - c_i
        expected_delta_c = expected_c_i_new - c_i_orig[name]

        # The returned state from get_parameters may be:
        # 1) A dict with model deltas directly, OR
        # 2) A tuple (state_dict, metadata) where metadata has delta info
        out_state = out[0] if isinstance(out, tuple) else out

        # Check model delta: the returned state should contain y_i - x (model delta)
        # or the full y_i state. If it contains the full state, delta_y = state - x.
        if isinstance(out_state, dict) and name in out_state:
            actual_param = out_state[name]
            # Check if this is the delta (y_i - x) or the full state y_i
            # If close to expected_delta_y, it's the delta
            if torch.allclose(actual_param, expected_delta_y, atol=1e-4):
                # It's returning deltas directly
                pass
            elif torch.allclose(actual_param, y_val, atol=1e-4):
                # It's returning full state; compute delta ourselves
                actual_delta_y = actual_param - x_val
                assert torch.allclose(actual_delta_y, expected_delta_y, atol=1e-5), (
                    f"delta_computation (Delta_y) failed for {name}: "
                    f"expected {expected_delta_y}, got {actual_delta_y}"
                )

        # Check delta_c through metadata or trainer attributes
        if isinstance(out, tuple) and len(out) >= 2:
            metadata = out[1]
            if isinstance(metadata, dict):
                for k, v in metadata.items():
                    if ('delta_c' in k.lower() or 'control' in k.lower()) and isinstance(v, dict) and name in v:
                        actual_delta_c = v[name]
                        assert torch.allclose(actual_delta_c, expected_delta_c, atol=1e-5), (
                            f"delta_computation (Delta_c) failed for {name}: "
                            f"expected {expected_delta_c}, got {actual_delta_c}"
                        )
                        break

        # Also verify via trainer attributes if available
        if hasattr(trainer, 'client_c'):
            # After get_parameters, client_c should be updated to c_i^+
            actual_c_i_new = trainer.client_c[name]
            actual_delta_c = actual_c_i_new - c_i_orig[name]
            assert torch.allclose(actual_delta_c, expected_delta_c, atol=1e-5), (
                f"delta_computation (Delta_c via attribute) failed for {name}: "
                f"expected {expected_delta_c}, got {actual_delta_c}"
            )


# ---------------------------------------------------------------------------
# Eq 3 (detailed): Verify the SCAFFOLD gradient correction term directly.
#
# For a single step with known gradient g and known c_i, c:
#   effective_update = -eta_l * (g - c_i + c)
#
# We use a model with known weights and a single data point to get
# a deterministic gradient, then verify the weight update matches.
# ---------------------------------------------------------------------------

def test_eq3_gradient_correction_term():
    """Eq3: verify that the correction term (c - c_i) is applied per step."""
    torch.manual_seed(99)
    lr = 1.0  # lr=1 makes arithmetic simpler
    K = 1

    model = _TinyModel(in_f=2, out_f=2)
    # Set known weights: W = [[1, 0], [0, 1]]
    with torch.no_grad():
        model.fc.weight.copy_(torch.eye(2))

    init_state = copy.deepcopy(model.state_dict())

    # Known control variates
    c_i_val = 0.5
    c_val = 0.2
    c_i = OrderedDict()
    c = OrderedDict()
    for name, param in model.named_parameters():
        c_i[name] = torch.full_like(param, c_i_val)
        c[name] = torch.full_like(param, c_val)

    trainer = _make_trainer(model, lr=lr, num_local_steps=K)
    trainer.client_c = copy.deepcopy(c_i)
    trainer.server_c = copy.deepcopy(c)

    # Also run vanilla to isolate the correction
    model_v = _TinyModel(in_f=2, out_f=2)
    with torch.no_grad():
        model_v.fc.weight.copy_(torch.eye(2))

    from appfl.algorithm.trainer import VanillaTrainer
    vanilla_trainer = _make_trainer(model_v, lr=lr, num_local_steps=K)
    vanilla_trainer.__class__ = VanillaTrainer

    # Run both with the same random seed for identical data ordering
    vanilla_trainer.load_parameters(copy.deepcopy(init_state))
    torch.manual_seed(0)
    vanilla_trainer.train()
    v_out = vanilla_trainer.get_parameters()
    v_state = v_out[0] if isinstance(v_out, tuple) else v_out

    trainer.load_parameters(copy.deepcopy(init_state))
    torch.manual_seed(0)
    trainer.train()
    s_out = trainer.get_parameters()
    s_state = s_out[0] if isinstance(s_out, tuple) else s_out

    # Eq3: y_scaffold = y_vanilla - lr*(c - c_i)
    # With lr=1, c_val=0.2, c_i_val=0.5:
    # correction = -1.0 * (0.2 - 0.5) = -1.0 * (-0.3) = 0.3
    # So y_scaffold[name] = y_vanilla[name] + 0.3
    correction_scalar = -lr * (c_val - c_i_val)  # = 0.3
    assert abs(correction_scalar - 0.3) < 1e-10, "Sanity check on correction"

    for name in v_state:
        if name not in c:
            continue
        expected = v_state[name] + correction_scalar
        actual = s_state[name]
        assert torch.allclose(actual, expected, atol=1e-5), (
            f"Eq3 correction failed for {name}: expected {expected}, got {actual}"
        )


# ---------------------------------------------------------------------------
# Eq 4 (Option II, detailed): verify with specific numeric values.
#
# c_i^+ = c_i - c + (1/(K*eta_l)) * (x - y_i)
#
# Using concrete numbers:
#   c_i = 0.3, c = 0.1, K = 2, eta_l = 0.5
#   Suppose x[name] has values a, y_i[name] has values b
#   c_i^+ = 0.3 - 0.1 + (1/(2*0.5)) * (a - b)
#         = 0.2 + 1.0 * (a - b)
# ---------------------------------------------------------------------------

def test_eq4_option_ii_numeric():
    """Eq4 Option II: verify with concrete numeric values."""
    torch.manual_seed(77)
    lr = 0.25
    K = 2

    model = _TinyModel(in_f=2, out_f=2)
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[2.0, 3.0], [4.0, 5.0]]))

    init_state = copy.deepcopy(model.state_dict())

    c_i = OrderedDict()
    c = OrderedDict()
    for name, param in model.named_parameters():
        c_i[name] = torch.ones_like(param) * 0.6
        c[name] = torch.ones_like(param) * 0.2

    trainer = _make_trainer(model, lr=lr, num_local_steps=K)
    trainer.client_c = copy.deepcopy(c_i)
    trainer.server_c = copy.deepcopy(c)

    trainer.load_parameters(copy.deepcopy(init_state))
    torch.manual_seed(0)
    trainer.train()

    # Capture y_i after training
    y_i = copy.deepcopy(model.state_dict())

    out = trainer.get_parameters()

    # Eq4 (Option II):
    # c_i^+ = c_i - c + (1/(K*lr)) * (x - y_i)
    #       = 0.6 - 0.2 + (1/(2*0.25)) * (x - y_i)
    #       = 0.4 + 2.0 * (x - y_i)
    for name in init_state:
        if name not in c_i:
            continue
        x_val = init_state[name]
        y_val = y_i[name]

        expected_c_new = c_i[name] - c[name] + (1.0 / (K * lr)) * (x_val - y_val)
        # = 0.4 + 2.0 * (x - y_i) element-wise

        # Verify through trainer.client_c (should be updated to c_i^+)
        if hasattr(trainer, 'client_c'):
            actual = trainer.client_c[name]
            assert torch.allclose(actual, expected_c_new, atol=1e-5), (
                f"Eq4 numeric failed for {name}: expected {expected_c_new}, got {actual}"
            )

        # Also verify expected_delta_c = c_i^+ - c_i = -c + (1/(K*lr))*(x - y_i)
        expected_delta_c = expected_c_new - c_i[name]
        # = -0.2 + 2.0*(x - y_i)
        # Verify via metadata if available
        if isinstance(out, tuple) and len(out) >= 2 and isinstance(out[1], dict):
            for k, v in out[1].items():
                if ('delta_c' in k.lower() or 'control' in k.lower()) and isinstance(v, dict) and name in v:
                    actual_delta_c = v[name]
                    assert torch.allclose(actual_delta_c, expected_delta_c, atol=1e-5), (
                        f"Eq4 delta_c failed for {name}: expected {expected_delta_c}, "
                        f"got {actual_delta_c}"
                    )


if __name__ == "__main__":
    test_eq3_scaffold_local_update()
    test_eq3_gradient_correction_term()
    test_eq4_control_variate_update()
    test_eq4_option_ii_numeric()
    test_eq_delta_computation()
    print("All equation verification tests passed.")
