import math
import torch
import numpy as np
from omegaconf import DictConfig
from collections import OrderedDict
from typing import Union, Dict, Any, Optional, List
from appfl.algorithm.aggregator.fedavg_aggregator import FedAvgAggregator


class FedLUARAggregator(FedAvgAggregator):
    """
    FedLUAR Aggregator implementing Layer Update Approximation and Recycling.

    Extends FedAvgAggregator to:
    - Aggregate only fresh (non-recycled) layer updates from clients
    - Extract recycled updates from the previous round's global update
    - Compose the full global update by combining fresh and recycled updates (eq5)
    - Compute per-layer prioritization scores (eq1) and sampling probabilities (eq2)
    - Stochastically select layers for recycling in the next round (alg1_random_choice)
    - Apply the composed update to the global model (alg2_model_update)
    - Return both model parameters and the recycling set to clients via get_parameters

    Config fields (under aggregator_configs):
        recycling_ratio (float): Fraction delta of layers to recycle. Default 0.0.
        num_recycling_layers (int): Explicit number of layers to recycle (overrides recycling_ratio if set).
        epsilon (float): Small constant to avoid division by zero in prioritization scores. Default 1e-10.
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        aggregator_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
    ):
        super().__init__(model=model, aggregator_configs=aggregator_configs, logger=logger)
        self._recycling_ratio = float(aggregator_configs.get("recycling_ratio", 0.0))
        self._num_recycling_layers_override = aggregator_configs.get("num_recycling_layers", None)
        self.num_recycling_layers = 0  # Will be computed once we know number of layers
        self.eps = float(aggregator_configs.get("epsilon", 1e-10))
        self.recycling_set: set = set()  # set of layer indices to recycle
        self.previous_global_update: Dict[str, torch.Tensor] = {}
        self.prioritization_scores: Dict[str, float] = {}
        self.sampling_probabilities: Dict[str, float] = {}
        # Ordered list of layer names (parameter keys that are trainable floats).
        # Built on first aggregate call once global_state is available.
        self._layer_names: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _build_layer_names(self):
        """Build the ordered list of aggregatable layer names from global_state."""
        self._layer_names = []
        for name in self.global_state:
            # Skip integer params (same logic as compute_steps)
            if self.global_state[name].dtype in (torch.int32, torch.int64):
                continue
            if self.named_parameters is not None and name not in self.named_parameters:
                continue
            self._layer_names.append(name)
        # Compute num_recycling_layers from ratio if not explicitly set
        if self._num_recycling_layers_override is not None:
            self.num_recycling_layers = int(self._num_recycling_layers_override)
        else:
            n_layers = len(self._layer_names)
            self.num_recycling_layers = int(round(self._recycling_ratio * n_layers))

    def _recycled_layer_names(self) -> set:
        """Return the set of parameter-key names that correspond to the recycled layer indices."""
        if not self._layer_names:
            return set()
        return {self._layer_names[i] for i in self.recycling_set if i < len(self._layer_names)}

    # ------------------------------------------------------------------
    # aggregate  (overrides FedAvgAggregator.aggregate)
    # ------------------------------------------------------------------
    def aggregate(
        self, local_models: Dict[Union[str, int], Union[Dict, OrderedDict]], **kwargs
    ) -> Dict:
        """
        FedLUAR server-side aggregation (Algorithm 1 + parts of Algorithm 2).

        local_models: dict mapping client_id -> state_dict (full model parameters
                      from clients). The aggregator computes updates as
                      client_model - global_state for fresh (non-recycled) layers.
        """
        # --- 1. Initialise global_state on first call ---
        if self.global_state is None:
            if self.model is not None:
                model_state = self.model.state_dict()
                self.global_state = {}
                with torch.no_grad():
                    for name in model_state:
                        self.global_state[name] = model_state[name].clone().detach()
            else:
                first_model = list(local_models.values())[0]
                self.global_state = {
                    name: tensor.detach().clone()
                    for name, tensor in first_model.items()
                }

        # Build layer names list on first call
        if self._layer_names is None:
            self._build_layer_names()

        # Initialise previous_global_update to zeros if empty
        if not self.previous_global_update:
            with torch.no_grad():
                for name in self._layer_names:
                    self.previous_global_update[name] = torch.zeros_like(self.global_state[name])

        recycled_names = self._recycled_layer_names()

        # --- 2. Aggregate fresh updates (eq3 / alg1_aggregate) ---
        # Clients send full models. For fresh layers:
        #   u^i_t[l] = client_model[l] - global_state[l]
        #   u_t[l] = (1/a) * sum_i u^i_t[l]
        num_clients = len(local_models)
        aggregated_fresh_update: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name in self._layer_names:
                if name in recycled_names:
                    continue  # skip recycled layers
                aggregated_fresh_update[name] = torch.zeros_like(self.global_state[name])
                count = 0
                for client_id, client_model in local_models.items():
                    if name in client_model:
                        # Compute the delta: client_model - global_state
                        delta = client_model[name].float() - self.global_state[name].float()
                        aggregated_fresh_update[name] = aggregated_fresh_update[name] + delta
                        count += 1
                if count > 0:
                    aggregated_fresh_update[name] = aggregated_fresh_update[name] / count

        # --- 3. Extract recycled updates (eq4) ---
        # r_t = [hat{Delta}_{t-1,l}] for l in R_t
        recycled_update: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name in recycled_names:
                recycled_update[name] = self.previous_global_update[name].clone()

        # --- 4. Compose global update (eq5) ---
        # hat{Delta}_t = [r_t, u_t]
        composed_global_update: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name in self._layer_names:
                if name in recycled_names:
                    composed_global_update[name] = recycled_update[name]
                else:
                    composed_global_update[name] = aggregated_fresh_update[name]

        # --- 5. Apply global update (alg2_model_update) ---
        # x_{t+1} = x_t + hat{Delta}_t
        with torch.no_grad():
            for name in self._layer_names:
                self.global_state[name] = self.global_state[name] + composed_global_update[name]
            # For layers not in _layer_names (integer params etc), plain-average from clients
            for name in self.global_state:
                if name not in set(self._layer_names):
                    vals = [m[name].float() for m in local_models.values() if name in m]
                    if vals:
                        self.global_state[name] = (sum(vals) / len(vals)).to(self.global_state[name].dtype)

        # Store the composed update as previous_global_update for next round
        with torch.no_grad():
            for name in self._layer_names:
                self.previous_global_update[name] = composed_global_update[name].clone()

        # --- 6. Compute prioritization scores (eq1) ---
        # s_{t,l} = ||Delta_{t,l}|| / ||x_{t+1,l}||
        self.prioritization_scores = {}
        with torch.no_grad():
            for name in self._layer_names:
                update_norm = torch.norm(composed_global_update[name].float()).item()
                weight_norm = torch.norm(self.global_state[name].float()).item()
                score = update_norm / (weight_norm + self.eps)
                self.prioritization_scores[name] = score

        # --- 7. Compute sampling probabilities (eq2) ---
        # p_{t,l} = (1/s_{t,l}) / sum_{l} (1/s_{t,l})
        self.sampling_probabilities = {}
        inv_scores = {}
        for name in self._layer_names:
            s = self.prioritization_scores[name]
            inv_scores[name] = 1.0 / (s + self.eps)
        total_inv = sum(inv_scores.values())
        if total_inv > 0:
            for name in self._layer_names:
                self.sampling_probabilities[name] = inv_scores[name] / total_inv
        else:
            n_layers = len(self._layer_names)
            for name in self._layer_names:
                self.sampling_probabilities[name] = 1.0 / n_layers

        # --- 8. Select recycling layers (alg1_random_choice) ---
        # R_{t+1} <- Random_Choice([L], delta, p^t)
        n_layers = len(self._layer_names)
        delta = min(self.num_recycling_layers, n_layers)
        if delta > 0:
            probs = np.array([self.sampling_probabilities[name] for name in self._layer_names], dtype=np.float64)
            probs = probs / probs.sum()  # renormalise for numerical safety
            chosen_indices = np.random.choice(n_layers, size=delta, replace=False, p=probs)
            self.recycling_set = set(int(i) for i in chosen_indices)
        else:
            self.recycling_set = set()

        # --- 9. Sync model ---
        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        return {k: v.clone() for k, v in self.global_state.items()}

    # ------------------------------------------------------------------
    # get_parameters  (overrides FedAvgAggregator.get_parameters)
    # ------------------------------------------------------------------
    def get_parameters(self, **kwargs) -> tuple:
        """
        Return (global_model_params, metadata) where metadata contains the recycling set.
        This tuple is consumed by FedLUARTrainer.load_parameters.
        """
        if self.global_state is None:
            if self.model is not None:
                params = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                raise ValueError("Model is not provided to the aggregator.")
        else:
            params = {k: v.clone() for k, v in self.global_state.items()}

        metadata = {
            "recycling_set": set(self.recycling_set),
        }
        # Build layer_names -> index mapping for clients
        if self._layer_names is not None:
            metadata["layer_names"] = list(self._layer_names)

        return (params, metadata)
