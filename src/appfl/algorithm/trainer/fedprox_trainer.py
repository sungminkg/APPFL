import copy
import torch
import numpy as np
from typing import Tuple, Optional, Any
from torch.nn import Module
from omegaconf import DictConfig
from torch.utils.data import Dataset
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer


class FedProxTrainer(VanillaTrainer):
    """
    FedProxTrainer:
        Trainer implementing the FedProx algorithm (Li et al., 2020).
        Extends VanillaTrainer by adding a proximal term (mu/2)||w - w^t||^2
        to the local objective during training, where w^t is the global model
        received at the beginning of each round.

        The proximal penalty coefficient `mu` is read from
        ``train_configs.fedprox_mu`` (default 0.01).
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
        self.mu = self.train_configs.get("fedprox_mu", 0.01)

    def train(self, **kwargs):
        """
        Snapshot the current (global) model parameters before local training
        begins, then delegate to the parent VanillaTrainer.train().
        """
        # Deep-copy the global model weights so the proximal term can
        # reference them throughout the local epochs / steps.
        self._global_state = copy.deepcopy(
            {n: p.data.clone() for n, p in self.model.named_parameters()}
        )
        super().train(**kwargs)

    # ------------------------------------------------------------------
    # Override the per-batch training to inject the proximal term
    # ------------------------------------------------------------------
    def _train_batch(
        self, optimizer: torch.optim.Optimizer, data, target
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Train one mini-batch with the FedProx proximal term:
            loss = F_k(w) + (mu / 2) * ||w - w^t||^2
        """
        device = self.device
        data = data.to(device)
        target = target.to(device)

        optimizer.zero_grad()
        output = self.model(data)
        loss = self.loss_fn(output, target)

        # --- Proximal term: (mu/2) * sum_p ||p - p_global||^2 ---
        if self.mu > 0.0:
            proximal_term = torch.tensor(0.0, device=device)
            for name, param in self.model.named_parameters():
                global_param = self._global_state[name].to(device)
                proximal_term = proximal_term + torch.sum(
                    (param - global_param) ** 2
                )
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
