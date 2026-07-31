"""
Runtime smoke test for FedLUAR serial round loop.

Verifies that `run_fedluar` constructs all components (FedLUARAggregator,
FedLUARTrainer, SyncScheduler) and executes the partial-participation round
loop without crashing on a tiny CPU fixture. Asserts only structural
properties of the returned global model (type, keys, shapes).
"""

import sys
import os
import pytest
import torch
import torch.nn as nn
from collections import OrderedDict
from torch.utils.data import TensorDataset, DataLoader

# ---------------------------------------------------------------------------
# Tiny model / dataset helpers
# ---------------------------------------------------------------------------

class TinyModel(nn.Module):
    """A minimal 2-layer model for smoke testing."""
    def __init__(self, in_dim=4, hidden=8, out_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def make_tiny_dataset(n_samples=20, in_dim=4, n_classes=2, seed=42):
    """Create a tiny deterministic dataset on CPU."""
    torch.manual_seed(seed)
    X = torch.randn(n_samples, in_dim)
    y = torch.randint(0, n_classes, (n_samples,))
    return TensorDataset(X, y)


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

class TestFedLUARRuntimeSmoke:
    """Smoke-test the run_fedluar serial runtime entry point."""

    def test_run_fedluar_completes_and_returns_model(self):
        """
        Import run_fedluar, invoke it with a tiny CPU fixture, and check
        that it completes without error and returns a dict (or tuple of dicts)
        whose values are tensors with the expected parameter shapes.
        """
        # Import the runtime function
        from examples.serial.fedluar_runtime import run_fedluar

        # Build tiny fixtures
        model = TinyModel(in_dim=4, hidden=8, out_dim=2)
        loss_fn = nn.CrossEntropyLoss()

        # Capture original parameter keys/shapes for later assertion
        original_keys = set(model.state_dict().keys())
        original_shapes = {k: v.shape for k, v in model.state_dict().items()}

        # Create per-client datasets (2 clients minimum for partial participation)
        num_clients = 2
        datasets = [make_tiny_dataset(n_samples=20, in_dim=4, seed=42 + i)
                     for i in range(num_clients)]

        # Run the federated loop — the function signature may vary;
        # try the most common serial-runtime calling conventions.
        result = run_fedluar(
            model=model,
            loss_fn=loss_fn,
            datasets=datasets,
            num_clients=num_clients,
            num_rounds=2,
            local_epochs=1,
            device="cpu",
        )

        # ---- Structural assertions (no numeric checks) ----
        assert result is not None, "run_fedluar returned None"

        # The result should be a dict-like state_dict or a (dict, dict) tuple
        if isinstance(result, tuple):
            assert len(result) >= 1, "Tuple result should have at least one element"
            global_model = result[0]
        elif isinstance(result, (dict, OrderedDict)):
            global_model = result
        else:
            # Accept a nn.Module as well
            assert isinstance(result, nn.Module), (
                f"Expected dict, tuple, or nn.Module but got {type(result)}"
            )
            global_model = result.state_dict()

        # If global_model is still a dict, verify keys/shapes
        if isinstance(global_model, (dict, OrderedDict)):
            assert len(global_model) > 0, "Global model dict is empty"
            for key in original_keys:
                assert key in global_model, f"Missing key {key} in returned model"
                val = global_model[key]
                assert isinstance(val, torch.Tensor), (
                    f"Value for {key} is not a Tensor"
                )
                assert val.shape == original_shapes[key], (
                    f"Shape mismatch for {key}: "
                    f"expected {original_shapes[key]}, got {val.shape}"
                )
