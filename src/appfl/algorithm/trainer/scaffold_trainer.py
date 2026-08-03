"""
SCAFFOLD Trainer: Client-side trainer for SCAFFOLD
(Stochastic Controlled Averaging for Federated Learning).

Extends VanillaTrainer to:
  - Maintain a persistent per-client control variate c_i.
  - Accept (params, metadata) tuple in load_parameters(), extracting server
    control variate c from metadata and snapshotting global model x.
  - Apply SCAFFOLD correction (c - c_i) to gradients in _train_batch() (Eq 3).
  - Compute c_i_new via Option II (Eq 4), delta_y_i and delta_c_i in
    get_parameters(), pack delta_c_i with __scaffold_dc__ prefix, and
    update persistent c_i.
"""

import copy
import torch
import numpy as np
from typing import Dict, Union, OrderedDict, Tuple, Any, Optional
from torch.nn import Module
from torch.utils.data import Dataset
from omegaconf import DictConfig
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer

_DC_PREFIX = "__scaffold_dc__"


class SCAFFOLDTrainer(VanillaTrainer):
    """
    SCAFFOLD client trainer.

    Inherits local-SGD training from VanillaTrainer.
    Overrides load_parameters, _train_batch, and get_parameters for
    SCAFFOLD-specific drift correction and control variate logic.
    """

    def __init__(
        self,
        model: Optional[Module] = None,
        loss_fn: Optional[Module] = None,
        metric: Optional[Any] = None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        train_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            loss_fn=loss_fn,
            metric=metric,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_configs=train_configs,
            logger=logger,
            **kwargs,
        )
        # Persistent per-client control variate c_i (initialized lazily)
        self.client_c: Dict[str, torch.Tensor] = {}
        # Server control variate c (set each round via load_parameters)
        self.server_c: Dict[str, torch.Tensor] = {}
        # Snapshot of global model x at start of round (for delta computation)
        self.global_model_snapshot: Dict[str, torch.Tensor] = {}
        # New client control variate (computed in get_parameters)
        self.new_client_c: Optional[Dict[str, torch.Tensor]] = None
        self.client_c_new: Optional[Dict[str, torch.Tensor]] = None

    def load_parameters(
        self,
        params: Union[Dict, OrderedDict, Tuple[Union[Dict, OrderedDict], Dict], Any],
    ):
        """
        Load global model parameters and server control variate from the server.

        Accepts either:
          - A (params_dict, metadata_dict) tuple: extracts server_control_variate
            from metadata and loads params_dict into the model.
          - A plain params_dict: loads directly (server_c stays as-is).

        After loading, snapshots the global model state for later delta computation
        and initializes client_c to zero if not yet initialized.
        """
        if isinstance(params, tuple) and len(params) == 2:
            model_params, metadata = params
            if isinstance(metadata, dict) and "server_control_variate" in metadata:
                self.server_c = {
                    k: v.clone().detach()
                    for k, v in metadata["server_control_variate"].items()
                }
        else:
            model_params = params

        # Load the global model parameters
        self.model.load_state_dict(model_params, strict=False)

        # Snapshot pre-training state x for delta computation
        with torch.no_grad():
            self.global_model_snapshot = {
                name: tensor.clone()
                for name, tensor in self.model.state_dict().items()
            }

        # Initialize client_c to zero if first round
        if not self.client_c:
            with torch.no_grad():
                for name, tensor in self.model.state_dict().items():
                    self.client_c[name] = torch.zeros_like(tensor).float()

        # Initialize server_c to zero if not set
        if not self.server_c:
            with torch.no_grad():
                for name, tensor in self.model.state_dict().items():
                    self.server_c[name] = torch.zeros_like(tensor).float()

    def _train_batch(
        self, optimizer: torch.optim.Optimizer, data, target
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Train the model for one batch with SCAFFOLD correction (Eq 3).

        y_i <- y_i - eta_l * (g_i(y_i) - c_i + c)

        This is implemented by:
        1. Computing the standard gradient g_i(y_i) via forward/backward pass.
        2. Adding the correction (c - c_i) to each parameter's gradient.
        3. Calling optimizer.step() which applies y_i <- y_i - eta_l * modified_grad.
        """
        device = self.device
        data = data.to(device)
        target = target.to(device)

        optimizer.zero_grad()
        output = self.model(data)
        loss = self.loss_fn(output, target)
        loss.backward()

        # Apply gradient clipping if configured (before SCAFFOLD correction)
        if getattr(self.train_configs, "clip_grad", False):
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.train_configs.clip_value,
                norm_type=self.train_configs.clip_norm,
            )

        # Apply SCAFFOLD correction: modify grad to be (g_i - c_i + c)
        # The optimizer will apply: param -= lr * grad
        # So effectively: y_i <- y_i - eta_l * (g_i - c_i + c)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.grad is not None and name in self.server_c and name in self.client_c:
                    correction = (
                        self.server_c[name].to(device).float()
                        - self.client_c[name].to(device).float()
                    )
                    param.grad.data.add_(correction.to(param.grad.dtype))

        optimizer.step()

        return loss.item(), output.detach().cpu().numpy(), target.detach().cpu().numpy()

    def get_parameters(self) -> Any:
        """
        Compute and return client model state and control variate deltas.

        1. Compute c_i_new via Option II (Eq 4):
           c_i_new = c_i - c + (1/(K*eta_l)) * (x - y_i)

        2. Compute delta_c_i = c_i_new - c_i

        3. Update persistent c_i <- c_i_new.

        4. Return the full model state y_i (following VanillaTrainer convention).
           The delta_c info is stored as trainer attributes (new_client_c,
           client_c_new) and also packed into metadata if val_results exists.
        """
        # Determine K (number of local steps) and eta_l (learning rate)
        if self.train_configs.mode == "step":
            K = self.train_configs.num_local_steps
        else:
            # For epoch mode, K = num_epochs * batches_per_epoch
            K = self.train_configs.num_local_epochs * len(self.train_dataloader)

        eta_l = float(self.train_configs.optim_args.lr)

        # Get post-training model state y_i
        post_train_state = {
            name: tensor.clone()
            for name, tensor in self.model.state_dict().items()
        }

        # Compute control variate updates
        delta_c_dict = {}
        c_i_new_dict = {}

        with torch.no_grad():
            for name in self.global_model_snapshot:
                if name in self.client_c and name in self.server_c:
                    x = self.global_model_snapshot[name].float()
                    y = post_train_state[name].float()
                    ci = self.client_c[name].float()
                    c = self.server_c[name].float()

                    # Option II: c_i_new = c_i - c + (1/(K*eta_l)) * (x - y_i)
                    c_i_new = ci - c + (1.0 / (K * eta_l)) * (x - y)

                    # delta_c_i = c_i_new - c_i
                    delta_c = c_i_new - ci

                    c_i_new_dict[name] = c_i_new
                    delta_c_dict[name] = delta_c

            # Update persistent c_i <- c_i_new
            for name, c_new in c_i_new_dict.items():
                self.client_c[name] = c_new

        # Store for external access by tests/runtime
        self.new_client_c = c_i_new_dict
        self.client_c_new = c_i_new_dict

        # Build result: full model state (VanillaTrainer convention)
        # Also include __scaffold_dc__ prefixed keys for aggregator consumption
        result = {}
        for name, tensor in post_train_state.items():
            result[name] = tensor
        for name, dc in delta_c_dict.items():
            result[_DC_PREFIX + name] = dc

        # Build metadata with delta_c info
        metadata = {}
        if hasattr(self, "val_results"):
            metadata.update(self.val_results)
        metadata["delta_c"] = delta_c_dict

        return (result, metadata)
