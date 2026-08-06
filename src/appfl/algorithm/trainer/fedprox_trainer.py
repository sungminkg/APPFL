import copy
import time
import torch
import numpy as np
from torch.nn import Module
from omegaconf import DictConfig
from typing import Tuple, Dict, Optional, Any
from torch.utils.data import Dataset
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer

import logging

logging.getLogger().handlers.clear()
logging.getLogger().setLevel(logging.WARNING)


class FedProxTrainer(VanillaTrainer):
    """
    FedProxTrainer:
        Implements the FedProx algorithm (Li et al., 2020) for federated learning
        in heterogeneous networks.

        FedProx generalizes FedAvg by adding a proximal term to the local objective:
            h_k(w; w^t) = F_k(w) + (mu / 2) * ||w - w^t||^2

        This proximal term helps to:
        1. Address statistical heterogeneity by restricting local updates to be
           closer to the global model.
        2. Safely incorporate variable amounts of local work resulting from
           systems heterogeneity.

        The proximal penalty coefficient `mu` is specified via
        ``train_configs.fedprox_mu`` (default ``0.0``, which reduces to FedAvg).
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
        # FedProx proximal term coefficient mu (default 0 => FedAvg)
        self.mu = self.train_configs.get("fedprox_mu", 0.0)

    def train(self, **kwargs):
        """
        Train the model locally with a proximal term penalising deviation from
        the current global model.

        Before the optimisation loop begins we snapshot the global model
        parameters (``w^t`` in the paper).  During each ``_train_batch`` call
        the proximal term ``(mu/2)||w - w^t||^2`` is added to the task loss.
        """
        # Snapshot the global model *before* any local SGD steps.
        # We keep it on the same device the model will be trained on so the
        # proximal-term computation does not require cross-device copies.
        self._global_model_params = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
        }
        # Delegate the rest to VanillaTrainer.train which calls _train_batch
        super().train(**kwargs)
        # Free the snapshot after training is done
        del self._global_model_params

    # ------------------------------------------------------------------
    # Override _train_batch to inject the proximal term into the loss
    # ------------------------------------------------------------------
    def _train_batch(
        self, optimizer: torch.optim.Optimizer, data, target
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Train the model for one batch of data, adding the FedProx proximal
        penalty to the loss:

            loss_total = loss_task + (mu / 2) * sum_i ||w_i - w_i^t||^2

        :param optimizer: torch optimizer
        :param data: input data
        :param target: target label
        :return: (loss value, prediction, label)
        """
        device = self.device
        data = data.to(device)
        target = target.to(device)

        optimizer.zero_grad()
        output = self.model(data)
        loss = self.loss_fn(output, target)

        # ---- FedProx proximal term ----
        if self.mu > 0.0:
            proximal_term = 0.0
            for name, param in self.model.named_parameters():
                global_param = self._global_model_params[name].to(device)
                proximal_term += torch.sum((param - global_param) ** 2)
            loss = loss + (self.mu / 2.0) * proximal_term

        loss.backward()

        if getattr(self.train_configs, "clip_grad", False):
            assert hasattr(self.train_configs, "clip_value"), (
                "Gradient clipping value must be specified"
            )
            assert hasattr(self.train_configs, "clip_norm"), (
                "Gradient clipping norm must be specified"
            )
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.train_configs.clip_value,
                norm_type=self.train_configs.clip_norm,
            )

        optimizer.step()

        return loss.item(), output.detach().cpu().numpy(), target.detach().cpu().numpy()
