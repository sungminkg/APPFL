import copy
from omegaconf import DictConfig
from torch.utils.data import Dataset
from typing import Dict, Optional, Any
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer


class FedBuffTrainer(VanillaTrainer):
    """
    FedBuff client trainer: performs Q steps of local SGD on private data
    (reusing `VanillaTrainer`'s dataloader/loss/backward/optimizer path) and
    returns the pseudo-gradient delta

        Delta = y_0 - y_Q

    rather than the trained model parameters, where y_0 is the model
    received from the server (loaded via `load_parameters`) and y_Q is the
    model after Q local SGD steps.
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        loss_fn: Optional[Any] = None,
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
        self.initial_params: Optional[Dict] = None
        self.delta_state: Optional[Dict] = None

    def train(self, **kwargs) -> Dict:
        """
        Saves initial model parameters y_0, performs Q local SGD steps by
        delegating to `VanillaTrainer.train()` (preserving its dataloader,
        loss, backward, and optimizer path), then computes the pseudo
        -gradient delta = y_0 - y_Q and stores it for retrieval via
        `get_parameters()`.
        """
        # y_0: snapshot of the model parameters as received from the server
        self.initial_params = {
            name: tensor.detach().clone()
            for name, tensor in self.model.state_dict().items()
        }

        # Run Q local SGD steps using VanillaTrainer's real training loop
        # (dataloader, loss, backward, optimizer all preserved).
        super().train(**kwargs)

        # y_Q: model state after local training, produced by VanillaTrainer
        # and stored in self.model_state.
        final_params = self.model_state

        delta = {}
        for name, y0_tensor in self.initial_params.items():
            if name not in final_params:
                continue
            yq_tensor = final_params[name]
            if y0_tensor.dtype.is_floating_point:
                delta[name] = (
                    y0_tensor.float().cpu() - yq_tensor.float().cpu()
                ).to(y0_tensor.dtype)
            else:
                # Non-float (e.g. integer buffers): keep the final value
                # rather than a meaningless delta so plain-averaging by the
                # aggregator still behaves correctly.
                delta[name] = yq_tensor.clone()

        self.delta_state = delta

        return self.val_results if hasattr(self, "val_results") else {}

    def get_parameters(self) -> Dict:
        """
        Returns the pseudo-gradient delta (y_0 - y_Q) as an OrderedDict,
        rather than the raw trained model parameters. This delta is the
        `client_update` message payload sent to the server.
        """
        if self.delta_state is None:
            # train() has not been called yet; fall back to a zero delta
            # matching the current model shapes to avoid crashing callers
            # that inspect parameters before training.
            self.delta_state = {
                name: tensor.detach().clone().zero_()
                for name, tensor in self.model.state_dict().items()
            }
        return copy.deepcopy(self.delta_state)
