import copy
import torch
from typing import Dict, Union, OrderedDict, Tuple, Any, Optional, Set, List
from omegaconf import DictConfig
from torch.nn import Module
from torch.utils.data import Dataset
from appfl.algorithm.trainer.vanilla_trainer import VanillaTrainer


class FedLUARTrainer(VanillaTrainer):
    """
    FedLUAR Trainer: client-side trainer for FedLUAR.

    Inherits from VanillaTrainer and performs standard local SGD training.
    Overrides:
    - load_parameters: accepts (parameters, metadata) tuple from the server,
      extracts the recycling set R_t, loads model parameters, and snapshots
      the pre-training model state.
    - get_parameters: computes the local update Delta^i_t = x^i_{t,tau} - x^i_{t,0}
      and returns only updates for layers NOT in the recycling set R_t.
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
        self.recycling_set: Set[int] = set()
        self.layer_names: Optional[List[str]] = None
        self.pre_train_state: Optional[Dict[str, torch.Tensor]] = None

    # ------------------------------------------------------------------
    # load_parameters  (consumer_hook for server_broadcast)
    # ------------------------------------------------------------------
    def load_parameters(
        self,
        params: Union[Dict, OrderedDict, Tuple[Union[Dict, OrderedDict], Dict], Any],
    ):
        """
        Load model parameters and recycling set metadata from server.
        Accepts either:
        - A plain state_dict (falls back to base behaviour, no recycling set)
        - A (state_dict, metadata) tuple where metadata contains 'recycling_set'
          and optionally 'layer_names'
        """
        if isinstance(params, tuple) and len(params) == 2:
            model_params, metadata = params
            if isinstance(metadata, dict):
                self.recycling_set = set(metadata.get("recycling_set", set()))
                if "layer_names" in metadata:
                    self.layer_names = list(metadata["layer_names"])
            else:
                self.recycling_set = set()
        else:
            model_params = params
            self.recycling_set = set()

        # Load model parameters
        self.model.load_state_dict(model_params, strict=False)

        # Snapshot pre-training model state for computing local update later
        with torch.no_grad():
            self.pre_train_state = {
                k: v.clone().detach().cpu() for k, v in self.model.state_dict().items()
            }

    # ------------------------------------------------------------------
    # get_parameters  (producer_hook for client_upload)
    # ------------------------------------------------------------------
    def get_parameters(self) -> Union[Dict, Tuple[Dict, Dict]]:
        """
        Compute local update Delta^i_t = x^i_{t,tau} - x^i_{t,0} and return
        only updates for layers NOT in the recycling set R_t.

        Returns a tuple (partial_update_dict, val_results) if val_results exist,
        otherwise just the partial_update_dict.
        """
        # Get post-training model state
        post_train_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}

        # Build the set of recycled layer names
        recycled_names = set()
        if self.layer_names is not None and self.recycling_set:
            for idx in self.recycling_set:
                if idx < len(self.layer_names):
                    recycled_names.add(self.layer_names[idx])

        # Compute local update Delta^i_t for non-recycled layers (alg2_compute_delta + eq3)
        partial_update: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name in post_train_state:
                if name in recycled_names:
                    continue  # omit recycled layers
                if self.pre_train_state is not None and name in self.pre_train_state:
                    delta = post_train_state[name].float() - self.pre_train_state[name].float()
                    partial_update[name] = delta
                else:
                    # If no pre-train state for this key, send the raw value
                    partial_update[name] = post_train_state[name]

        # Return in the same format VanillaTrainer uses: (model_state, val_results)
        if hasattr(self, "val_results"):
            return (partial_update, self.val_results)
        return partial_update
