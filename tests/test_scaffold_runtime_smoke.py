"""
Integration smoke test for the SCAFFOLD serial runtime.

Verifies that run_scaffold() constructs persistent trainers and aggregator,
runs the round loop for 2 rounds on a tiny model with 4 clients and
2 clients_per_round on CPU TensorDataset data, and returns a model state
dict with the expected parameter keys.
"""

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from examples.serial.scaffold_runtime import run_scaffold


# --------------- tiny model ---------------
class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


# --------------- fixtures ---------------
def _make_datasets(num_clients=4, num_samples=16):
    """Return a list of TensorDatasets, one per client."""
    torch.manual_seed(42)
    datasets = []
    for _ in range(num_clients):
        x = torch.randn(num_samples, 4)
        y = torch.randint(0, 2, (num_samples,))
        datasets.append(TensorDataset(x, y))
    return datasets


# --------------- test ---------------
def test_run_scaffold_smoke():
    """run_scaffold completes 2 rounds and returns a state dict with correct keys."""
    model = TinyModel()
    loss_fn = nn.CrossEntropyLoss()
    train_datasets = _make_datasets(num_clients=4, num_samples=16)

    expected_keys = set(model.state_dict().keys())

    result = run_scaffold(
        model=model,
        loss_fn=loss_fn,
        train_datasets=train_datasets,
        num_rounds=2,
        num_clients=4,
        clients_per_round=2,
        num_local_epochs=1,
        lr=0.01,
        device="cpu",
    )

    # result must be a dict (state_dict) with the expected parameter keys
    assert isinstance(result, dict), (
        f"Expected dict from run_scaffold, got {type(result)}"
    )
    assert set(result.keys()) == expected_keys, (
        f"Key mismatch: got {set(result.keys())} vs expected {expected_keys}"
    )

    # Each value should be a tensor with the correct shape
    ref_state = TinyModel().state_dict()
    for key in expected_keys:
        assert isinstance(result[key], torch.Tensor), (
            f"Value for '{key}' is not a Tensor"
        )
        assert result[key].shape == ref_state[key].shape, (
            f"Shape mismatch for '{key}': {result[key].shape} vs {ref_state[key].shape}"
        )


if __name__ == "__main__":
    test_run_scaffold_smoke()
    print("PASSED: test_run_scaffold_smoke")
