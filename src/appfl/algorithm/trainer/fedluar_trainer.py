import copy
import torch
from typing import Any, Dict, List, Optional, OrderedDict, Tuple, Union
from omegaconf import DictConfig
from torch.nn import Module
from torch.utils.data import Dataset
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer


class FedLUARTrainer(VanillaTrainer):
    """
    FedLUAR Trainer extending VanillaTrainer.

    Overrides:
    - load_parameters: accepts (params, metadata) tuple, extracts recycled_layer_indices,
      loads the global model into self.model, and snapshots x_{t,0}^i.
    - get_parameters: computes Delta^i_t = x_{t,tau}^i - x_{t,0}^i and returns only the
      layer updates for layers NOT in R_t.

    Inherits train() from VanillaTrainer for local SGD steps.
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
        # Recycled layer indices from server
        self.recycled_layer_indices: List[int] = []
        # Snapshot of model state before local training: x_{t,0}^i
        self.client_local_model: Optional[Dict[str, torch.Tensor]] = None
        # Layer name mapping (index -> name)
        self._layer_names: Optional[List[str]] = None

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
        Load model parameters from the server.

        Accepts either:
        - A (params, metadata) tuple where metadata contains 'recycled_layer_ids'
        - A plain state dict (for backward compatibility / degenerate FedAvg case)

        After loading, snapshots the initial model state x_{t,0}^i.
        """
        if isinstance(params, tuple) and len(params) == 2:
            model_params, metadata = params
            # Extract recycled layer indices from metadata
            self.recycled_layer_indices = metadata.get("recycled_layer_ids", [])
        else:
            model_params = params
            self.recycled_layer_indices = []

        # Load global model parameters into local model
        self.model.load_state_dict(model_params, strict=False)

        # Initialize layer name mapping
        if self._layer_names is None:
            self._layer_names = list(self.model.state_dict().keys())

        # Snapshot the initial model state x_{t,0}^i (deep copy)
        self.client_local_model = copy.deepcopy(self.model.state_dict())

    def get_parameters(self) -> Dict[str, torch.Tensor]:
        """
        Compute Delta^i_t = x_{t,tau}^i - x_{t,0}^i and return only the
        layer updates for layers NOT in the recycled set R_t.

        If load_parameters has not been called yet (no snapshot available),
        returns the full current model state dict (degenerate case).

        Returns:
            Dict[str, Tensor] containing partial local updates for non-recycled layers.
        """
        # Get current model state after training: x_{t,tau}^i
        current_state = self.model.state_dict()

        # Build layer names list if not yet done
        if self._layer_names is None:
            self._layer_names = list(current_state.keys())

        # If load_parameters was never called, return the full state dict
        if self.client_local_model is None:
            result = {}
            with torch.no_grad():
                for name in self._layer_names:
                    result[name] = current_state[name].clone()
            return result

        # Determine which layer names are recycled
        recycled_names = set()
        for idx in self.recycled_layer_indices:
            if idx < len(self._layer_names):
                recycled_names.add(self._layer_names[idx])

        # Compute Delta^i_t = x_{t,tau}^i - x_{t,0}^i for non-recycled layers
        partial_update = {}
        with torch.no_grad():
            for name in self._layer_names:
                if name not in recycled_names:
                    partial_update[name] = (
                        current_state[name].float() - self.client_local_model[name].float()
                    )

        return partial_update
