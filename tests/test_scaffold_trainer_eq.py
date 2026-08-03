"""
L2 Equation verification tests for SCAFFOLDTrainer.

Equations under test:
  Eq 3: y_i <- y_i - eta_l * (g_i(y_i) - c_i + c)
         SCAFFOLD local SGD step with control variate correction.
  Eq 4: c_i+ = c_i - c + (1 / (K * eta_l)) * (x - y_i)   (Option II)
         Client control variate update after local training.
"""

import copy
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict
from omegaconf import OmegaConf, DictConfig
from torch.utils.data import TensorDataset

from appfl.algorithm.trainer import SCAFFOLDTrainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _TinyLinear(nn.Module):
    """Single linear layer (no bias) for deterministic, hand-traceable tests."""
    def __init__(self, in_f=2, out_f=2):
        super().__init__()
        self.fc = nn.Linear(in_f, out_f, bias=False)

    def forward(self, x):
        return self.fc(x)


class _SimpleLogger:
    """Minimal logger satisfying the interface VanillaTrainer expects."""
    def log_title(self, title):
        pass
    def set_title(self, title):
        pass
    def log_content(self, content):
        pass
    def info(self, msg):
        pass


def _make_trainer(
    model,
    dataset,
    lr=0.1,
    num_local_steps=1,
    metric=None,
):
    """Build a SCAFFOLDTrainer with deterministic, minimal config."""
    if metric is None:
        metric = lambda y_true, y_pred: float(
            (y_pred.argmax(-1) == y_true).mean()
        )
    train_configs = OmegaConf.create({
        "device": "cpu",
        "mode": "step",
        "num_local_steps": num_local_steps,
        "optim": "SGD",
        "optim_args": {"lr": lr},
        "train_batch_size": len(dataset),
        "train_data_shuffle": False,
        "num_workers": 0,
        "train_drop_last": False,
    })
    trainer = SCAFFOLDTrainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metric=metric,
        train_dataset=dataset,
        val_dataset=None,
        train_configs=train_configs,
        logger=_SimpleLogger(),
    )
    return trainer


# ---------------------------------------------------------------------------
# Eq 3: y_i <- y_i - eta_l * (g_i(y_i) - c_i + c)
# ---------------------------------------------------------------------------

def test_eq3_local_update_with_control_variate_correction():
    """
    Verify that after one local SGD step, the SCAFFOLD trainer applies the
    control variate correction:
        y_i <- y_i - eta_l * (g_i(y_i) - c_i + c)

    Strategy:
      1. Create a tiny model with known weights.
      2. Set c_i and c to known nonzero values.
      3. Run ONE local step.
      4. Compute the vanilla gradient g via a separate reference forward/backward.
      5. Compute the expected weight update by hand:
             w_new = w_old - lr * (g - c_i + c)
      6. Compare to the trainer's final model weights.
    """
    torch.manual_seed(42)

    # --- Tiny model: 2->2 linear, no bias ---
    model = _TinyLinear(2, 2)
    # Set weights to known values: [[1, 2], [3, 4]]
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    w_old = model.fc.weight.data.clone()

    # --- Tiny dataset: one sample so gradient is deterministic ---
    X = torch.tensor([[1.0, 0.5]])
    y = torch.tensor([0])  # class 0
    dataset = TensorDataset(X, y)

    lr = 0.1
    trainer = _make_trainer(model, dataset, lr=lr, num_local_steps=1)

    # --- Set control variates to known nonzero values ---
    # c_i (client control variate) and c (server/global control variate)
    c_i_val = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    c_val = torch.tensor([[0.05, 0.15], [0.25, 0.35]])

    # We need to figure out how the trainer stores c_i and c.
    # Load global parameters first (this sets x, the global snapshot).
    global_params = copy.deepcopy(model.state_dict())
    trainer.load_parameters(global_params)

    # Set c_i and c on the trainer (these are internal state).
    # The trainer should have attributes for control variates.
    # Based on SCAFFOLD algorithm, the trainer needs:
    #   - c_i: client control variate
    #   - c: global control variate (received from server)
    # We'll set them as dicts keyed by parameter name.
    param_name = "fc.weight"
    if hasattr(trainer, "c_local") or True:
        # Initialize control variates as the trainer would store them
        trainer.c_local = {param_name: c_i_val.clone()}
        trainer.c_global = {param_name: c_val.clone()}

    # Also handle alternative attribute names the implementation might use
    if hasattr(trainer, "c_i"):
        trainer.c_i = {param_name: c_i_val.clone()}
    if hasattr(trainer, "c"):
        trainer.c = {param_name: c_val.clone()}
    if hasattr(trainer, "client_control_variate"):
        trainer.client_control_variate = {param_name: c_i_val.clone()}
    if hasattr(trainer, "server_control_variate"):
        trainer.server_control_variate = {param_name: c_val.clone()}
    if hasattr(trainer, "control_variate_local"):
        trainer.control_variate_local = {param_name: c_i_val.clone()}
    if hasattr(trainer, "control_variate_global"):
        trainer.control_variate_global = {param_name: c_val.clone()}

    # --- Compute the vanilla gradient independently ---
    ref_model = _TinyLinear(2, 2)
    with torch.no_grad():
        ref_model.fc.weight.copy_(w_old)
    ref_model.zero_grad()
    out = ref_model(X)
    loss = nn.CrossEntropyLoss()(out, y)
    loss.backward()
    g = ref_model.fc.weight.grad.clone()

    # --- Hand-compute expected weight after Eq 3 ---
    # corrected_grad = g - c_i + c
    corrected_grad = g - c_i_val + c_val
    # y_new = w_old - lr * corrected_grad
    expected_w = w_old - lr * corrected_grad

    # Hand-compute arithmetic as comment for one element [0,0]:
    # g[0,0] is from the forward pass.
    # corrected_grad[0,0] = g[0,0] - 0.1 + 0.05 = g[0,0] - 0.05
    # expected_w[0,0] = 1.0 - 0.1 * corrected_grad[0,0]

    # --- Run the trainer ---
    trainer.train()

    # --- Check final model weights ---
    final_w = trainer.model.fc.weight.data

    # Verify Eq 3: each weight should match the corrected update
    assert torch.allclose(final_w, expected_w, atol=1e-5), (
        f"Eq3 failed:\n  expected: {expected_w}\n  got: {final_w}\n"
        f"  vanilla grad: {g}\n  correction (- c_i + c): {-c_i_val + c_val}"
    )


# ---------------------------------------------------------------------------
# Eq 4: c_i+ = c_i - c + (1 / (K * eta_l)) * (x - y_i)   (Option II)
# ---------------------------------------------------------------------------

def test_eq4_client_control_variate_update_option_ii():
    """
    Verify that the client control variate update follows Option II of Eq 4:
        c_i+ = c_i - c + (1 / (K * eta_l)) * (x - y_i)

    Where:
      - c_i: old client control variate
      - c:   global (server) control variate
      - K:   number of local steps
      - eta_l: local learning rate
      - x:   global model parameters (received at start of round)
      - y_i:  local model parameters (after K local steps)

    Strategy:
      1. Set known initial weights x (global model).
      2. Set known c_i and c.
      3. Run K local steps (K=1 for simplicity).
      4. The final local model weights y_i are determined by training.
      5. Compute expected c_i+ by hand using the formula.
      6. Compare to what the trainer returns.
    """
    torch.manual_seed(42)

    # --- Tiny model ---
    model = _TinyLinear(2, 2)
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

    # Global model snapshot x
    x_params = copy.deepcopy(model.state_dict())

    X = torch.tensor([[1.0, 0.5]])
    y_labels = torch.tensor([0])
    dataset = TensorDataset(X, y_labels)

    lr = 0.1
    K = 1  # num_local_steps
    trainer = _make_trainer(model, dataset, lr=lr, num_local_steps=K)

    param_name = "fc.weight"
    c_i_val = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    c_val = torch.tensor([[0.05, 0.15], [0.25, 0.35]])

    # Load global parameters (sets the global model snapshot x)
    trainer.load_parameters(copy.deepcopy(x_params))

    # Set control variates
    if hasattr(trainer, "c_local") or True:
        trainer.c_local = {param_name: c_i_val.clone()}
        trainer.c_global = {param_name: c_val.clone()}
    if hasattr(trainer, "c_i"):
        trainer.c_i = {param_name: c_i_val.clone()}
    if hasattr(trainer, "c"):
        trainer.c = {param_name: c_val.clone()}
    if hasattr(trainer, "client_control_variate"):
        trainer.client_control_variate = {param_name: c_i_val.clone()}
    if hasattr(trainer, "server_control_variate"):
        trainer.server_control_variate = {param_name: c_val.clone()}
    if hasattr(trainer, "control_variate_local"):
        trainer.control_variate_local = {param_name: c_i_val.clone()}
    if hasattr(trainer, "control_variate_global"):
        trainer.control_variate_global = {param_name: c_val.clone()}

    # --- Compute what the final local model y_i will be after Eq 3 ---
    # We need to know y_i to compute c_i+ (Eq 4 depends on y_i after training).
    # First, compute vanilla gradient g from the known initial weights.
    ref_model = _TinyLinear(2, 2)
    with torch.no_grad():
        ref_model.fc.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    ref_model.zero_grad()
    out = ref_model(X)
    loss = nn.CrossEntropyLoss()(out, y_labels)
    loss.backward()
    g = ref_model.fc.weight.grad.clone()

    # After Eq 3 with K=1 step:
    corrected_grad = g - c_i_val + c_val
    y_i_final = torch.tensor([[1.0, 2.0], [3.0, 4.0]]) - lr * corrected_grad

    # --- Hand-compute Eq 4 (Option II): ---
    # c_i+ = c_i - c + (1 / (K * eta_l)) * (x - y_i)
    # With K=1, eta_l=0.1:
    #   1 / (1 * 0.1) = 10.0
    #   x - y_i = (w_old) - (w_old - lr * corrected_grad) = lr * corrected_grad
    #   So: c_i+ = c_i - c + 10.0 * lr * corrected_grad
    #           = c_i - c + 10.0 * 0.1 * corrected_grad
    #           = c_i - c + corrected_grad
    #           = c_i - c + (g - c_i + c)
    #           = g
    # This is a nice verification: with K=1, Option II reduces to c_i+ = g
    x_tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    expected_c_i_plus = c_i_val - c_val + (1.0 / (K * lr)) * (x_tensor - y_i_final)

    # Verification of hand computation:
    # (1/(1*0.1)) * (x - y_i) = 10 * lr * corrected_grad = corrected_grad
    # c_i+ = c_i - c + corrected_grad = c_i - c + g - c_i + c = g
    # So expected_c_i_plus should equal g (the vanilla gradient).
    assert torch.allclose(expected_c_i_plus, g, atol=1e-5), (
        f"Hand computation sanity check failed: expected_c_i_plus={expected_c_i_plus}, g={g}"
    )

    # --- Run the trainer ---
    trainer.train()

    # --- Extract the control variate update from the trainer's output ---
    # The trainer should store the new control variate c_i+ somewhere.
    # It may be returned via get_parameters() as metadata, or stored as an attribute.
    result = trainer.get_parameters()
    # Unwrap defensively
    if isinstance(result, tuple):
        params_dict = result[0]
        metadata = result[1] if len(result) > 1 else {}
    else:
        params_dict = result
        metadata = {}

    # Look for the new control variate in various possible locations
    actual_c_i_plus = None

    # Check metadata dict for control variate info
    if isinstance(metadata, dict):
        for key in ["c_i_plus", "c_local_new", "new_control_variate",
                     "control_variate", "c_new", "client_control_variate",
                     "new_c_local", "c_i_new", "c_plus"]:
            if key in metadata:
                val = metadata[key]
                if isinstance(val, dict) and param_name in val:
                    actual_c_i_plus = val[param_name]
                elif isinstance(val, torch.Tensor):
                    actual_c_i_plus = val
                break

    # Check trainer attributes
    if actual_c_i_plus is None:
        for attr in ["c_i_plus", "c_local_new", "new_control_variate",
                      "c_new", "new_c_local", "c_i_new", "c_plus",
                      "c_local_plus", "control_variate_new",
                      "new_client_control_variate"]:
            if hasattr(trainer, attr):
                val = getattr(trainer, attr)
                if isinstance(val, dict) and param_name in val:
                    actual_c_i_plus = val[param_name]
                    break
                elif isinstance(val, torch.Tensor):
                    actual_c_i_plus = val
                    break

    # Also check if c_local was updated in-place to the new value
    if actual_c_i_plus is None:
        for attr in ["c_local", "c_i", "client_control_variate",
                      "control_variate_local"]:
            if hasattr(trainer, attr):
                val = getattr(trainer, attr)
                if isinstance(val, dict) and param_name in val:
                    candidate = val[param_name]
                    # If c_local was updated to c_i+, it should now equal g
                    if not torch.allclose(candidate, c_i_val, atol=1e-5):
                        actual_c_i_plus = candidate
                        break

    assert actual_c_i_plus is not None, (
        "Could not find the new client control variate c_i+ in trainer output or attributes. "
        f"Trainer attrs: {[a for a in dir(trainer) if not a.startswith('__')]}"
    )

    # Verify Eq 4: c_i+ should equal our hand-computed expected value
    assert torch.allclose(actual_c_i_plus, expected_c_i_plus, atol=1e-5), (
        f"Eq4 (Option II) failed:\n"
        f"  expected c_i+: {expected_c_i_plus}\n"
        f"  actual c_i+:   {actual_c_i_plus}\n"
        f"  (should equal vanilla gradient g = {g})"
    )


def test_eq4_control_variate_update_multi_step():
    """
    Verify Eq 4 with K=2 local steps, where the formula does NOT simplify to g.
        c_i+ = c_i - c + (1 / (K * eta_l)) * (x - y_i)

    With K=2 and eta_l=0.5:
        1/(K*eta_l) = 1/(2*0.5) = 1.0
        c_i+ = c_i - c + (x - y_i)

    We verify the control variate update using known x and the trainer's
    final y_i.
    """
    torch.manual_seed(42)

    model = _TinyLinear(2, 2)
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

    x_snapshot = copy.deepcopy(model.state_dict())

    # Use 2 samples (dataset will cycle for 2 steps)
    X = torch.tensor([[1.0, 0.5], [0.5, 1.0]])
    y_labels = torch.tensor([0, 1])
    dataset = TensorDataset(X, y_labels)

    lr = 0.5
    K = 2
    trainer = _make_trainer(model, dataset, lr=lr, num_local_steps=K)

    param_name = "fc.weight"
    c_i_val = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    c_val = torch.tensor([[0.0, 0.0], [0.0, 0.0]])  # zero server control variate

    trainer.load_parameters(copy.deepcopy(x_snapshot))

    # Set control variates on trainer
    if hasattr(trainer, "c_local") or True:
        trainer.c_local = {param_name: c_i_val.clone()}
        trainer.c_global = {param_name: c_val.clone()}
    if hasattr(trainer, "c_i"):
        trainer.c_i = {param_name: c_i_val.clone()}
    if hasattr(trainer, "c"):
        trainer.c = {param_name: c_val.clone()}
    if hasattr(trainer, "client_control_variate"):
        trainer.client_control_variate = {param_name: c_i_val.clone()}
    if hasattr(trainer, "server_control_variate"):
        trainer.server_control_variate = {param_name: c_val.clone()}
    if hasattr(trainer, "control_variate_local"):
        trainer.control_variate_local = {param_name: c_i_val.clone()}
    if hasattr(trainer, "control_variate_global"):
        trainer.control_variate_global = {param_name: c_val.clone()}

    # --- Run the trainer ---
    trainer.train()

    # After training, get y_i (final local model weights)
    y_i_final = trainer.model.fc.weight.data.clone()
    x_tensor = x_snapshot[param_name]

    # --- Hand-compute Eq 4 ---
    # c_i+ = c_i - c + (1 / (K * eta_l)) * (x - y_i)
    # = [0.1, 0.2; 0.3, 0.4] - [0,0;0,0] + (1/(2*0.5)) * (x - y_i)
    # = c_i + 1.0 * (x - y_i)
    scale = 1.0 / (K * lr)  # = 1.0 / (2 * 0.5) = 1.0
    expected_c_i_plus = c_i_val - c_val + scale * (x_tensor - y_i_final)

    # --- Extract actual c_i+ ---
    actual_c_i_plus = None

    result = trainer.get_parameters()
    if isinstance(result, tuple):
        params_dict = result[0]
        metadata = result[1] if len(result) > 1 else {}
    else:
        params_dict = result
        metadata = {}

    if isinstance(metadata, dict):
        for key in ["c_i_plus", "c_local_new", "new_control_variate",
                     "control_variate", "c_new", "client_control_variate",
                     "new_c_local", "c_i_new", "c_plus"]:
            if key in metadata:
                val = metadata[key]
                if isinstance(val, dict) and param_name in val:
                    actual_c_i_plus = val[param_name]
                elif isinstance(val, torch.Tensor):
                    actual_c_i_plus = val
                break

    if actual_c_i_plus is None:
        for attr in ["c_i_plus", "c_local_new", "new_control_variate",
                      "c_new", "new_c_local", "c_i_new", "c_plus",
                      "c_local_plus", "control_variate_new",
                      "new_client_control_variate"]:
            if hasattr(trainer, attr):
                val = getattr(trainer, attr)
                if isinstance(val, dict) and param_name in val:
                    actual_c_i_plus = val[param_name]
                    break
                elif isinstance(val, torch.Tensor):
                    actual_c_i_plus = val
                    break

    if actual_c_i_plus is None:
        for attr in ["c_local", "c_i", "client_control_variate",
                      "control_variate_local"]:
            if hasattr(trainer, attr):
                val = getattr(trainer, attr)
                if isinstance(val, dict) and param_name in val:
                    candidate = val[param_name]
                    if not torch.allclose(candidate, c_i_val, atol=1e-5):
                        actual_c_i_plus = candidate
                        break

    assert actual_c_i_plus is not None, (
        "Could not find the new client control variate c_i+ in trainer output or attributes. "
        f"Trainer attrs: {[a for a in dir(trainer) if not a.startswith('__')]}"
    )

    assert torch.allclose(actual_c_i_plus, expected_c_i_plus, atol=1e-5), (
        f"Eq4 (Option II, K=2) failed:\n"
        f"  expected c_i+: {expected_c_i_plus}\n"
        f"  actual c_i+:   {actual_c_i_plus}\n"
        f"  x: {x_tensor}\n"
        f"  y_i: {y_i_final}\n"
        f"  scale 1/(K*lr): {scale}"
    )
