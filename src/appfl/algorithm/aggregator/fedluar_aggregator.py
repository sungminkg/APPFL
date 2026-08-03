"""
FedLUAR Aggregator: Layer-wise Update Approximation and Recycling.

Implements Algorithm 1 (LUAR) and the server-side logic of Algorithm 2 (FedLUAR).
Receives local models (absolute parameters for non-recycled layers), computes
pseudo-gradients, composes the full update by combining fresh aggregated updates
with recycled previous-round updates for layers in R_t, applies the composed
update to the global model, computes per-layer prioritization scores and
recycling probabilities, and samples the next round's recycling set.
"""

import torch
import numpy as np
from typing import Union, Dict, OrderedDict, Any, Optional, List
from omegaconf import DictConfig
from appfl.algorithm.aggregator.fedavg_aggregator import FedAvgAggregator


class FedLUARAggregator(FedAvgAggregator):
    """
    FedLUAR aggregator extending FedAvgAggregator.

    Hyperparameters (set in aggregator_configs):
        - recycling_ratio (float): fraction of layers to recycle each round.
          Default 0.0 (reduces to FedAvg).
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        aggregator_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
    ):
        super().__init__(model=model, aggregator_configs=aggregator_configs, logger=logger)
        # recycling_ratio: fraction of layers to recycle
        self.recycling_ratio = float(
            aggregator_configs.get("recycling_ratio", 0.0)
        )
        # R_0 = {} (empty set at round 0)
        self.recycling_set: List[str] = []
        # Previous round's full composed update (per-layer tensors)
        self.previous_aggregated_update: Dict[str, torch.Tensor] = {}
        # Per-layer prioritization scores and sampling probabilities
        self.prioritization_scores: Dict[str, float] = {}
        self.layer_sampling_probabilities: List[float] = []
        # Ordered list of layer names (established on first aggregate call)
        self._layer_names: List[str] = []
        # Round counter
        self._round = 0

    def get_parameters(self, **kwargs) -> Any:
        """
        Return the global model parameters along with recycling set metadata.

        Returns a tuple (global_params_dict, metadata_dict) where metadata_dict
        contains 'recycling_layer_indices' — a list of integer layer indices
        that clients should omit from their uploads.
        """
        # Delegate to parent for the parameter dict (handles chunked transfer etc.)
        params = super().get_parameters(**kwargs)

        # If parent already returned a tuple (e.g. chunked transfer), don't double-wrap
        if isinstance(params, tuple):
            return params

        # Convert layer names to indices for the metadata
        recycling_indices = []
        for layer_name in self.recycling_set:
            if layer_name in self._layer_names:
                recycling_indices.append(self._layer_names.index(layer_name))

        metadata = {"recycling_layer_indices": recycling_indices}
        return (params, metadata)

    def aggregate(
        self,
        local_models: Dict[Union[str, int], Union[Dict, OrderedDict]],
        **kwargs,
    ) -> Dict:
        """
        Aggregate local models following the FedLUAR algorithm.

        Clients send absolute model parameters (like FedAvg) for non-recycled
        layers. The aggregator:
          1. Initializes global_state on first call.
          2. Computes pseudo-gradients step_l = sum_i w_i * (local_i_l - x_t_l)
             for non-recycled layers (Eq 3 — u_t).
          3. Composes the full update hat{Delta}_t by combining fresh u_t with
             recycled previous-round updates r_t for layers in R_t (Eqs 4-5).
          4. Applies x_{t+1} = x_t + hat{Delta}_t (Alg 2 line 12).
          5. Computes prioritization scores s_{t,l} = ||Delta_{t,l}|| / ||x_{t,l}||
             using pre-update weights (Eq 1).
          6. Computes recycling probabilities p_{t,l} (Eq 2).
          7. Samples delta layers for the next round's recycling set.
        """
        # --- Step 0: Initialize global_state on first call ---
        if self.global_state is None:
            if self.model is not None:
                model_sd = self.model.state_dict()
                first_model = list(local_models.values())[0]
                self.global_state = {}
                with torch.no_grad():
                    for name in first_model:
                        if name in model_sd:
                            self.global_state[name] = model_sd[name].clone().detach()
                        else:
                            self.global_state[name] = first_model[name].detach().clone()
            else:
                first_model = list(local_models.values())[0]
                self.global_state = {
                    name: tensor.detach().clone()
                    for name, tensor in first_model.items()
                }

        # Establish the ordered layer name list on first call
        if not self._layer_names:
            self._layer_names = list(self.global_state.keys())
            # Initialize previous_aggregated_update to zeros
            with torch.no_grad():
                for name in self._layer_names:
                    self.previous_aggregated_update[name] = torch.zeros_like(
                        self.global_state[name]
                    )

        # Determine current recycled layer names (set before this round)
        recycled_layer_name_set = set(self.recycling_set)

        # --- Step 1: Compute pseudo-gradients for non-recycled layers (Eq 3: u_t) ---
        # local_models contain absolute parameters. Step = weighted avg of (local - global).
        num_active = len(local_models)
        aggregated_step: Dict[str, torch.Tensor] = {}

        with torch.no_grad():
            # Collect the set of keys present in any client submission
            all_client_keys = set()
            for model in local_models.values():
                all_client_keys.update(model.keys())

            for name in all_client_keys:
                accum = torch.zeros_like(self.global_state[name]).float()
                for client_id, model in local_models.items():
                    if name not in model:
                        continue
                    # Determine weight
                    if (
                        self.client_weights_mode == "sample_size"
                        and hasattr(self, "client_sample_size")
                        and client_id in self.client_sample_size
                    ):
                        weight = self.client_sample_size[client_id] / sum(
                            self.client_sample_size.values()
                        )
                    else:
                        weight = 1.0 / num_active

                    # Pseudo-gradient: local - global (like FedAvg compute_steps)
                    diff = model[name].float() - self.global_state[name].float()
                    accum = accum + weight * diff
                aggregated_step[name] = accum

        # --- Step 2: Save pre-update global state for score computation ---
        pre_update_global: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name in self._layer_names:
                pre_update_global[name] = self.global_state[name].clone()

        # --- Step 3: Compose full update hat{Delta}_t (Eqs 4-5) ---
        # For layers NOT in R_t: use fresh aggregated step u_t
        # For layers IN R_t: recycle previous round's update r_t = hat{Delta}_{t-1,l}
        full_update: Dict[str, torch.Tensor] = {}

        with torch.no_grad():
            for name in self._layer_names:
                if name in recycled_layer_name_set:
                    # Eq 4: r_t — recycle from previous round
                    full_update[name] = self.previous_aggregated_update[name].clone()
                elif name in aggregated_step:
                    # Eq 3/5: u_t — fresh aggregated step
                    full_update[name] = aggregated_step[name].clone()
                else:
                    # Layer exists in global state but wasn't sent by any client
                    # and isn't in recycling set — use zero update
                    full_update[name] = torch.zeros_like(self.global_state[name])

        # --- Step 4: Apply global update x_{t+1} = x_t + hat{Delta}_t (Alg 2 line 12) ---
        with torch.no_grad():
            for name in self._layer_names:
                self.global_state[name] = (
                    self.global_state[name].float() + full_update[name].float()
                ).to(self.global_state[name].dtype)

        # --- Step 5: Store hat{Delta}_t as previous_aggregated_update ---
        with torch.no_grad():
            for name in self._layer_names:
                self.previous_aggregated_update[name] = full_update[name].clone()

        # --- Step 6: Compute prioritization scores s_{t,l} (Eq 1) ---
        # s_{t,l} = ||Delta_{t,l}|| / ||x_{t,l}||
        # Uses the full_update for Delta and pre-update weights for x_t
        scores: Dict[str, float] = {}
        with torch.no_grad():
            for name in self._layer_names:
                update_norm = torch.norm(full_update[name].float()).item()
                weight_norm = torch.norm(pre_update_global[name].float()).item()
                if weight_norm > 0:
                    scores[name] = update_norm / weight_norm
                else:
                    # If the weight norm is zero, assign a large score so the layer
                    # is unlikely to be recycled (inverse score → low probability).
                    scores[name] = float("inf")
        self.prioritization_scores = scores

        # --- Step 7: Compute recycling probabilities p_{t,l} (Eq 2) ---
        # p_{t,l} = (1/s_{t,l}) / sum(1/s_{t,l})
        num_layers = len(self._layer_names)
        num_to_recycle = int(self.recycling_ratio * num_layers)

        if num_to_recycle > 0 and num_layers > 0:
            inverse_scores = []
            for name in self._layer_names:
                s = scores[name]
                if s == float("inf") or s == 0.0:
                    inverse_scores.append(0.0)
                else:
                    inverse_scores.append(1.0 / s)

            total_inv = sum(inverse_scores)
            if total_inv > 0:
                self.layer_sampling_probabilities = [
                    inv / total_inv for inv in inverse_scores
                ]
            else:
                # Uniform fallback when all scores are degenerate
                self.layer_sampling_probabilities = [1.0 / num_layers] * num_layers

            # --- Step 8: Sample delta layers for next round's recycling set R_{t+1} ---
            num_to_recycle = min(num_to_recycle, num_layers)
            if num_to_recycle > 0:
                probs = np.array(self.layer_sampling_probabilities, dtype=np.float64)
                # Ensure probabilities sum to 1 (numerical safety)
                probs = probs / probs.sum()
                chosen_indices = np.random.choice(
                    num_layers,
                    size=num_to_recycle,
                    replace=False,
                    p=probs,
                )
                self.recycling_set = [self._layer_names[i] for i in chosen_indices.tolist()]
            else:
                self.recycling_set = []
        else:
            self.layer_sampling_probabilities = []
            self.recycling_set = []

        self._round += 1

        # Sync model object with global_state
        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        # Return a clone of global_state
        return {k: v.clone() for k, v in self.global_state.items()}
