"""
SCAFFOLD Trainer (Karimireddy et al., 2020).

Client-side trainer that maintains a per-client persistent control variate c_i.
Inherits from VanillaTrainer and overrides:

- load_parameters: accept (params, metadata) tuple, store server control variate c,
  load global model x into self.model, and snapshot x for delta computation.
- _train_batch: apply corrected gradient  y_i <- y_i - eta_l*(g_i(y_i) - c_i + c)
  (equation 3).
- train: call super().train() then update c_i via Option II (equation 4).
- get_parameters: return (Delta_y_i, {'delta_c_i': Delta_c_i}).
"""

import copy
import torch
import numpy as np
from typing import Any, Dict, Optional, OrderedDict, Tuple, Union
from torch.nn import Module
from torch.utils.data import Dataset
from omegaconf import DictConfig
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer


class SCAFFOLDTrainer(VanillaTrainer):
    """
    SCAFFOLD client trainer extending VanillaTrainer.

    Additional train_configs keys:
        (none beyond VanillaTrainer defaults – eta_l comes from optim_args.lr,
         K from num_local_steps / num_local_epochs)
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
        # Persistent across rounds – initialised lazily on first load_parameters
        self.client_control_variate: Optional[Dict[str, torch.Tensor]] = None

        # Set per-round by load_parameters
        self.server_control_variate: Optional[Dict[str, torch.Tensor]] = None

        # Snapshot of x (global model) at the start of the round
        self._global_model_snapshot: Optional[Dict[str, torch.Tensor]] = None

        # Counter for local steps executed in this round (needed for Option II)
        self._local_step_count = 0

    # ------------------------------------------------------------------
    # load_parameters – consumer hook for server_broadcast
    # ------------------------------------------------------------------
    def load_parameters(
        self,
        params: Union[
            Dict,
            OrderedDict,
            Tuple[Union[Dict, OrderedDict], Dict],
            Any,
        ],
    ):
        """
        Accept (global_model_state_dict, metadata) tuple from aggregator.
        metadata must contain 'server_control_variate'.
        """
        if isinstance(params, tuple) and len(params) == 2:
            model_params, metadata = params
            self.server_control_variate = metadata.get("server_control_variate", {})
        else:
            model_params = params
            # Degenerate – initialise server CV to zeros
            self.server_control_variate = {
                k: torch.zeros_like(v) for k, v in model_params.items()
            }

        # Load global model x into local model
        self.model.load_state_dict(model_params, strict=False)

        # Snapshot x for delta computation and Option-II c_i update
        with torch.no_grad():
            self._global_model_snapshot = {
                k: v.clone() for k, v in self.model.state_dict().items()
            }

        # Lazily initialise client control variate to zeros
        if self.client_control_variate is None:
            with torch.no_grad():
                self.client_control_variate = {
                    k: torch.zeros_like(v) for k, v in self._global_model_snapshot.items()
                }

        # Move server & client CVs to the training device
        device = self.device
        with torch.no_grad():
            for k in self.server_control_variate:
                self.server_control_variate[k] = self.server_control_variate[k].to(device)
            for k in self.client_control_variate:
                self.client_control_variate[k] = self.client_control_variate[k].to(device)

        # Reset step counter for the new round
        self._local_step_count = 0

    # ------------------------------------------------------------------
    # _train_batch – equation 3 corrected local SGD step
    # ------------------------------------------------------------------
    def _train_batch(
        self, optimizer: torch.optim.Optimizer, data, target
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Corrected local SGD step:
            y_i <- y_i - eta_l * (g_i(y_i) - c_i + c)

        Standard SGD computes y_i <- y_i - eta_l * g_i(y_i).
        We add the correction  (c - c_i) to the gradient before the step so
        the optimizer effectively applies g_i(y_i) + (c - c_i).
        """
        device = self.device
        data = data.to(device)
        target = target.to(device)

        optimizer.zero_grad()
        output = self.model(data)
        loss = self.loss_fn(output, target)
        loss.backward()

        if getattr(self.train_configs, "clip_grad", False):
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.train_configs.clip_value,
                norm_type=self.train_configs.clip_norm,
            )

        # Apply SCAFFOLD correction to gradients: g_corrected = g + (c - c_i)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.grad is not None and name in self.server_control_variate:
                    correction = (
                        self.server_control_variate[name].float()
                        - self.client_control_variate[name].float()
                    )
                    param.grad.data.add_(correction)

        optimizer.step()
        self._local_step_count += 1

        return loss.item(), output.detach().cpu().numpy(), target.detach().cpu().numpy()

    # ------------------------------------------------------------------
    # train – run local SGD then update c_i (Option II, equation 4)
    # ------------------------------------------------------------------
    def train(self, **kwargs):
        """
        Run VanillaTrainer.train() (which calls _train_batch for each step),
        then update c_i via Option II:
            c_i^+ = c_i - c + (1 / (K * eta_l)) * (x - y_i)
        """
        # Run the standard training loop (epoch or step mode)
        super().train(**kwargs)

        # Compute K (number of local steps executed) and eta_l
        K = self._local_step_count
        if K == 0:
            # Fallback – estimate from config
            if self.train_configs.mode == "step":
                K = self.train_configs.num_local_steps
            else:
                K = self.train_configs.num_local_epochs * len(self.train_dataloader)
        eta_l = float(self.train_configs.optim_args.lr)

        # Current local model state after training y_i
        current_state = self.model.state_dict()

        # Compute new c_i via Option II and the delta
        old_ci = {k: v.clone() for k, v in self.client_control_variate.items()}

        with torch.no_grad():
            for name in self.client_control_variate:
                ci = self.client_control_variate[name].float()
                c = self.server_control_variate[name].float()
                x = self._global_model_snapshot[name].float().to(ci.device)
                yi = current_state[name].float().to(ci.device)

                # c_i^+ = c_i - c + (1/(K*eta_l))*(x - y_i)
                self.client_control_variate[name] = ci - c + (1.0 / (K * eta_l)) * (x - yi)

        # Store old_ci and new_ci for delta computation in get_parameters
        self._old_client_cv = old_ci

    # ------------------------------------------------------------------
    # get_parameters – producer hook for client_update_message
    # ------------------------------------------------------------------
    def get_parameters(self) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Return (Delta_y_i, {'delta_c_i': Delta_c_i}) where:
            Delta_y_i = y_i - x
            Delta_c_i = c_i^+ - c_i
        """
        current_state = self.model.state_dict()

        with torch.no_grad():
            # Delta_y_i = y_i - x
            delta_y: Dict[str, torch.Tensor] = {}
            for name in current_state:
                if name in self._global_model_snapshot:
                    delta_y[name] = (
                        current_state[name].float().cpu()
                        - self._global_model_snapshot[name].float().cpu()
                    )
                else:
                    delta_y[name] = current_state[name].cpu()

            # Delta_c_i = c_i^+ - c_i_old
            delta_c: Dict[str, torch.Tensor] = {}
            for name in self.client_control_variate:
                if name in self._old_client_cv:
                    delta_c[name] = (
                        self.client_control_variate[name].float().cpu()
                        - self._old_client_cv[name].float().cpu()
                    )
                else:
                    delta_c[name] = self.client_control_variate[name].float().cpu()

        metadata = {"delta_c_i": delta_c}
        return (delta_y, metadata)
