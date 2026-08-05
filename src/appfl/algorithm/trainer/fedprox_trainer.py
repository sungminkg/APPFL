import copy
import torch
from torch.nn import Module
from omegaconf import DictConfig
from typing import Dict, Optional, Any
from torch.utils.data import Dataset

from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer


class FedProxTrainer(VanillaTrainer):
    """
    Client-side trainer implementing the FedProx local proximal subproblem:

        min_w h_k(w; w^t) = F_k(w) + (mu / 2) * ||w - w^t||^2

    This subclasses `VanillaTrainer`, preserving its dataloader, optimizer,
    epoch/step loop and logging path unchanged. It overrides `train()` to
    snapshot the received global model as a fixed reference `w^t` (stored in
    `self.reference_model`) before local SGD begins, and overrides
    `_train_batch()` to add the proximal penalty term to the local loss
    before calling `backward()`.

    The proximal coefficient `mu` is read from `train_configs.mu` (default
    `0.0`, which reduces the objective back to plain `F_k(w)`, i.e. FedAvg's
    local objective).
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
        self.mu = float(self.train_configs.get("mu", 0.0))
        self.reference_model: Optional[Dict[str, torch.Tensor]] = None

    def train(self, **kwargs):
        """
        Snapshot the current model parameters (the just-received global model
        w^t, set via `load_parameters` prior to this call) as a fixed
        reference model used for the proximal penalty, then delegate to
        `VanillaTrainer.train` to run the actual local SGD epochs/steps on
        the proximal objective h_k(w; w^t) via the overridden `_train_batch`.
        The reference model remains frozen throughout all local SGD steps
        within this round.
        """
        with torch.no_grad():
            self.reference_model = {
                name: param.detach().clone()
                for name, param in self.model.state_dict().items()
            }
        super().train(**kwargs)

    def get_parameters(self) -> Dict:
        """
        Return the locally trained model parameters w_k^{t+1} after
        (approximate) proximal minimization, for sending to the server.
        Inherited unchanged from `VanillaTrainer.get_parameters`.
        """
        return super().get_parameters()

    def load_parameters(self, params):
        """
        Load global model parameters received from the server broadcast
        into the local model. Inherited unchanged from `BaseTrainer` via
        `VanillaTrainer`/`BaseTrainer`.
        """
        return super().load_parameters(params)

    def _train_batch(self, optimizer, data, target):
        """
        Train the model for one batch on the proximal objective:

            h_k(w) = F_k(w) + (mu / 2) * ||w - w^t||^2

        Reuses the framework's real dataloader batch, forward pass, loss
        function, and optimizer step from `VanillaTrainer`, only adding the
        proximal penalty term to the loss before `backward()`.
        """
        device = self.device
        data = data.to(device)
        target = target.to(device)
        optimizer.zero_grad()
        output = self.model(data)
        loss = self.loss_fn(output, target)

        if self.mu > 0.0 and self.reference_model is not None:
            proximal_term = 0.0
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                ref_param = self.reference_model[name].to(param.device)
                proximal_term = proximal_term + torch.sum((param - ref_param) ** 2)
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
        return (
            loss.item(),
            output.detach().cpu().numpy(),
            target.detach().cpu().numpy(),
        )
