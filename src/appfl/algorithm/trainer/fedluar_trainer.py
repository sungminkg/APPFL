"""
FedLUAR Trainer: Client-side trainer for FedLUAR.

Extends VanillaTrainer to:
  - Accept a (params, metadata) tuple in load_parameters(), extracting the
    recycling layer indices from metadata and snapshotting pre-training weights.
  - Perform standard local SGD training (inherited from VanillaTrainer).
  - In get_parameters(), compute the local update delta = post_train - pre_train,
    and return only the layers NOT in the recycling set R_t.
"""

import copy
import torch
from typing import Dict, Union, OrderedDict, Tuple, Any, Optional, List
from torch.nn import Module
from torch.utils.data import Dataset
from omegaconf import DictConfig
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer


class FedLUARTrainer(VanillaTrainer):
    """
    FedLUAR client trainer.

    Inherits full local-SGD training from VanillaTrainer.
    Overrides load_parameters and get_parameters for FedLUAR-specific
    partial-update logic.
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
        # Recycling layer indices for this round (set by load_parameters)
        self.recycling_layer_indices: List[int] = []
        # Snapshot of pre-training model weights (set by load_parameters)
        self.pre_train_snapshot: Dict[str, torch.Tensor] = {}

    def load_parameters(
        self,
        params: Union[Dict, OrderedDict, Tuple[Union[Dict, OrderedDict], Dict], Any],
    ):
        """
        Load global model parameters and recycling set metadata from the server.

        Accepts either:
          - A (params_dict, metadata_dict) tuple: extracts recycling_layer_indices
            from metadata and loads params_dict into the model.
          - A plain params_dict: loads directly (no recycling).

        After loading, snapshots the pre-training model state for later delta
        computation.
        """
        if isinstance(params, tuple) and len(params) == 2:
            model_params, metadata = params
            if isinstance(metadata, dict):
                self.recycling_layer_indices = list(
                    metadata.get("recycling_layer_indices", [])
                )
            else:
                self.recycling_layer_indices = []
        else:
            model_params = params
            self.recycling_layer_indices = []

        # Load the global model parameters
        self.model.load_state_dict(model_params, strict=False)

        # Snapshot pre-training state for delta computation
        with torch.no_grad():
            self.pre_train_snapshot = {
                name: tensor.clone().cpu()
                for name, tensor in self.model.state_dict().items()
            }

    def get_parameters(self) -> Dict:
        """
        Compute the local update delta and return only the non-recycled layers.

        Delta^i_t = x^i_{t,tau} - x^i_{t,0}  (post-train minus pre-train)

        Returns only the keys whose layer indices are NOT in
        self.recycling_layer_indices, as those will be recycled from the
        previous round on the server side.
        """
        # Get post-training model state (train() stores it in self.model_state)
        if not hasattr(self, "model_state") or self.model_state is None:
            post_train_state = {
                name: tensor.clone().cpu()
                for name, tensor in self.model.state_dict().items()
            }
        else:
            # model_state may be a masked payload or contain val_results
            if isinstance(self.model_state, dict) and "type" not in self.model_state:
                post_train_state = self.model_state
            else:
                post_train_state = {
                    name: tensor.clone().cpu()
                    for name, tensor in self.model.state_dict().items()
                }

        # Build ordered layer name list
        layer_names = list(self.pre_train_snapshot.keys())

        # Build set of layer names to recycle (skip in upload)
        recycled_names = set()
        for idx in self.recycling_layer_indices:
            if 0 <= idx < len(layer_names):
                recycled_names.add(layer_names[idx])

        # Compute delta and filter out recycled layers
        partial_update: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name in layer_names:
                if name in recycled_names:
                    continue
                pre = self.pre_train_snapshot[name]
                post = post_train_state.get(name, pre)
                # Ensure both on CPU for subtraction
                if post.device.type != "cpu":
                    post = post.cpu()
                delta = post.float() - pre.float()
                partial_update[name] = delta.to(pre.dtype)

        return partial_update
