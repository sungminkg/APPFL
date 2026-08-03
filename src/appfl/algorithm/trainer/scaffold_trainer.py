"""
SCAFFOLD Trainer: Client-side training for SCAFFOLD
(Stochastic Controlled Averaging for Federated Learning).

Maintains persistent client control variate c_i across rounds.
Receives global model x and server control variate c via load_parameters.

Local SGD step with variance-reduction correction (Eq. 3):
    y_i <- y_i - eta_l * (g_i(y_i) - c_i + c)

New control variate via Option II (Eq. 4):
    c_i+ = c_i - c + (1 / (K * eta_l)) * (x - y_i)

Returns model delta (y_i - x) and control variate delta (c_i+ - c_i).
"""

import copy
import torch
import numpy as np
from typing import Dict, Tuple, Optional, Any, Union, OrderedDict
from torch.nn import Module
from torch.utils.data import Dataset
from omegaconf import DictConfig
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer


class SCAFFOLDTrainer(VanillaTrainer):
    """
    SCAFFOLD client trainer extending VanillaTrainer.

    Maintains persistent client control variate c_i across rounds.
    Applies variance-reduction gradient correction during local training.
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
        # Persistent client control variate c_i (initialized lazily)
        self.client_control_variate = None
        # Server control variate c (received each round)
        self.server_control_variate = None
        # Snapshot of global model x at start of round
        self.global_model_snapshot = None
        # New control variate c_i+ (computed after training)
        self.new_control_variate = None

    def load_parameters(
        self,
        params: Union[Dict, OrderedDict, Tuple[Union[Dict, OrderedDict], Dict], Any],
    ):
        """
        Load global model parameters and server control variate from the server.

        Args:
            params: Either a plain state dict or a tuple of
                    (global_model_dict, metadata_dict) where metadata contains
                    the server control variate c.
        """
        if isinstance(params, tuple) and len(params) == 2:
            global_model_params, metadata = params
        else:
            global_model_params = params
            metadata = {}

        # Load global model into self.model
        self.model.load_state_dict(global_model_params, strict=False)

        # Store snapshot of global model x for computing deltas later
        with torch.no_grad():
            self.global_model_snapshot = {
                name: param.clone().detach()
                for name, param in global_model_params.items()
            }

        # Store server control variate c
        if metadata and isinstance(metadata, dict):
            # Check if metadata contains tensors (server control variate)
            first_val = next(iter(metadata.values()), None)
            if isinstance(first_val, torch.Tensor):
                self.server_control_variate = {
                    name: val.clone().detach() for name, val in metadata.items()
                }

        # Initialize client control variate c_i to zeros on first round
        if self.client_control_variate is None:
            with torch.no_grad():
                self.client_control_variate = {}
                for name, param in self.model.state_dict().items():
                    self.client_control_variate[name] = torch.zeros_like(
                        param, dtype=torch.float32
                    )

        # Initialize server control variate to zeros if not received
        if self.server_control_variate is None:
            with torch.no_grad():
                self.server_control_variate = {}
                for name, param in self.model.state_dict().items():
                    self.server_control_variate[name] = torch.zeros_like(
                        param, dtype=torch.float32
                    )

    def _train_batch(
        self, optimizer: torch.optim.Optimizer, data, target
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Train the model for one batch with SCAFFOLD variance-reduction correction.

        Eq. 3: The effective gradient is g_i(y_i) - c_i + c
        We apply the correction by modifying .grad after backward():
            param.grad = param.grad - c_i[name] + c[name]

        Args:
            optimizer: torch optimizer
            data: input data
            target: target label

        Returns:
            (loss, prediction, label)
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

        # Apply SCAFFOLD variance-reduction correction to gradients (Eq. 3)
        # Corrected gradient: g_i(y_i) + (c - c_i)
        # i.e., param.grad += c[name] - c_i[name]
        if self.server_control_variate is not None and self.client_control_variate is not None:
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if param.grad is not None and name in self.server_control_variate:
                        correction = (
                            self.server_control_variate[name].to(device).float()
                            - self.client_control_variate[name].to(device).float()
                        )
                        param.grad.data.add_(correction.to(param.grad.dtype))

        optimizer.step()

        return loss.item(), output.detach().cpu().numpy(), target.detach().cpu().numpy()

    def train(self, **kwargs):
        """
        Train the model using the parent VanillaTrainer.train(), then compute
        the new control variate c_i+ via Option II (Eq. 4).
        """
        # Call parent train which handles epochs/steps, dataloader, optimizer, etc.
        super().train(**kwargs)

        # After training, compute c_i+ via Option II (Eq. 4):
        # c_i+ = c_i - c + (1/(K * eta_l)) * (x - y_i)
        # where x = global_model_snapshot, y_i = current model state after training

        # Determine K (number of local steps) and eta_l (learning rate)
        if self.train_configs.mode == "step":
            K = self.train_configs.num_local_steps
        else:
            # For epoch mode, K = num_epochs * batches_per_epoch
            K = self.train_configs.num_local_epochs * len(self.train_dataloader)

        eta_l = float(self.train_configs.optim_args.lr)

        with torch.no_grad():
            self.new_control_variate = {}
            current_state = self.model.state_dict()
            for name in current_state:
                if name in self.global_model_snapshot:
                    c_i = self.client_control_variate.get(
                        name, torch.zeros_like(current_state[name], dtype=torch.float32)
                    ).float()
                    c = self.server_control_variate.get(
                        name, torch.zeros_like(current_state[name], dtype=torch.float32)
                    ).float()
                    x = self.global_model_snapshot[name].float()
                    y_i = current_state[name].float()

                    # c_i+ = c_i - c + (1/(K*eta_l)) * (x - y_i)
                    self.new_control_variate[name] = (
                        c_i - c + (1.0 / (K * eta_l)) * (x - y_i)
                    )

    def get_parameters(self) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Return model delta and control variate delta.

        Returns:
            (delta_y_dict, metadata_dict) where:
                - delta_y_dict contains y_i - x (model delta) for each parameter
                - metadata_dict has key "delta_c_i" mapping to a Dict[str, Tensor]
                  containing control variate deltas (c_i+ - c_i) for each parameter.
                  The single "delta_c_i" key ensures SyncScheduler transposes it as
                  aggregation_kwargs["delta_c_i"][client_id] = {name: tensor, ...}.
        """
        with torch.no_grad():
            current_state = self.model.state_dict()

            # Compute delta_y = y_i - x
            delta_y = {}
            for name in current_state:
                if name in self.global_model_snapshot:
                    delta_y[name] = (
                        current_state[name].float()
                        - self.global_model_snapshot[name].float()
                    ).cpu()

            # Compute delta_c = c_i+ - c_i
            delta_c = {}
            if self.new_control_variate is not None:
                for name in self.new_control_variate:
                    c_i = self.client_control_variate.get(
                        name,
                        torch.zeros_like(self.new_control_variate[name]),
                    ).float()
                    delta_c[name] = (
                        self.new_control_variate[name].float() - c_i
                    ).cpu()

            # Update c_i <- c_i+ for persistence across rounds
            if self.new_control_variate is not None:
                self.client_control_variate = {
                    name: val.clone().detach()
                    for name, val in self.new_control_variate.items()
                }

        return (delta_y, {"delta_c_i": delta_c})
