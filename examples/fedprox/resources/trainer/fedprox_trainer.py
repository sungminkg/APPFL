"""
FedProx Trainer for the APPFL framework.

Extends VanillaTrainer to add the proximal term  mu/2 * ||w - w^t||^2
to every local SGD step (Algorithm 2 of the FedProx paper).

When mu=0 this reduces exactly to FedAvg.

The proximal coefficient is read from ``train_configs.mu`` (default 0.0).
"""

import copy
import torch
import numpy as np
from typing import Tuple, Optional, Any, Dict
from torch.nn import Module
from omegaconf import DictConfig
from torch.utils.data import Dataset
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer


class FedProxTrainer(VanillaTrainer):
    """VanillaTrainer + FedProx proximal term."""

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
        self.global_state: Optional[Dict[str, torch.Tensor]] = None

    # ------------------------------------------------------------------
    # Override load_parameters to snapshot the global model w^t
    # ------------------------------------------------------------------
    def load_parameters(self, params) -> None:
        if isinstance(params, tuple):
            params = params[0]
        self.model.load_state_dict(params)
        # Keep a frozen copy of w^t for the proximal term
        self.global_state = {
            k: v.clone().detach() for k, v in params.items()
        }

    # ------------------------------------------------------------------
    # Override _train_batch to inject the proximal term into the loss
    # ------------------------------------------------------------------
    def _train_batch(
        self, optimizer: torch.optim.Optimizer, data, target
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        device = self.device
        data = data.to(device)
        target = target.to(device)

        optimizer.zero_grad()
        output = self.model(data)
        loss = self.loss_fn(output, target)

        # ---- FedProx proximal term: mu/2 * ||w - w^t||^2 ----
        mu = float(getattr(self.train_configs, "mu", 0.0))
        if mu > 0.0 and self.global_state is not None:
            prox = torch.tensor(0.0, device=device)
            for name, param in self.model.named_parameters():
                if name in self.global_state:
                    ref = self.global_state[name].to(device)
                    prox = prox + ((param - ref) ** 2).sum()
            loss = loss + (mu / 2.0) * prox

        loss.backward()

        if getattr(self.train_configs, "clip_grad", False):
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.train_configs.clip_value,
                norm_type=self.train_configs.clip_norm,
            )
        optimizer.step()

        return (
            loss.item(),
            output.detach().cpu().numpy(),
            target.detach().cpu().numpy(),
        )
