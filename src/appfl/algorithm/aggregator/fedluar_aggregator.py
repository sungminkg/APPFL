import copy
import random
import torch
from omegaconf import DictConfig
from typing import Any, Dict, List, Optional, OrderedDict, Tuple, Union
from appfl.algorithm.aggregator.base_aggregator import BaseAggregator


class FedLUARAggregator(BaseAggregator):
    """
    FedLUAR Aggregator implementing Layer-aware Update Recycling.

    Implements the server-side logic of FedLUAR:
    - Aggregates partial client updates for non-recycled layers (eq3)
    - Extracts recycled updates from previous round's global update (eq4)
    - Composes the full global update (eq5)
    - Computes layer prioritization scores (eq1)
    - Computes layer sampling probabilities (eq2)
    - Samples recycled layer set for the next round
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        aggregator_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
        *,
        aggregator_config: Optional[DictConfig] = None,
    ):
        # Accept both aggregator_configs and aggregator_config (alias)
        if aggregator_config is not None and (aggregator_configs is None or len(aggregator_configs) == 0):
            aggregator_configs = aggregator_config
        self.model = model
        self.logger = logger
        self.aggregator_configs = aggregator_configs
        self.client_sample_size: Dict[Union[str, int], int] = {}
        self.client_weights_mode = aggregator_configs.get(
            "client_weights_mode", "equal"
        )

        # FedLUAR hyperparameter: number of layers to recycle
        self.delta = int(aggregator_configs.get("delta", 0))

        # Global model state: initialized on first aggregate() call
        self.global_state = None

        # Build layer name mapping from model
        if self.model is not None:
            self.named_parameters = set()
            for name, _ in self.model.named_parameters():
                self.named_parameters.add(name)
        else:
            self.named_parameters = None

        # Layer indexing: will be set up on first aggregate() call
        self._layer_names = None  # List[str] mapping index -> name
        self._name_to_idx = None  # Dict[str, int] mapping name -> index

        # Persistent state across rounds
        self.recycled_update_history = None  # Dict[str, Tensor] - previous global update hat{Delta}_{t-1}
        self.recycling_set = []  # List[int] - R_t, layer indices to recycle

        # Per-round transient state
        self.recycling_scores = []  # List[float] - s_{t,l}
        self.recycling_probabilities = []  # List[float] - p_{t,l}

    def _init_layer_mapping(self, state_dict_keys):
        """Initialize the layer index <-> name mapping from state dict keys."""
        self._layer_names = list(state_dict_keys)
        self._name_to_idx = {name: idx for idx, name in enumerate(self._layer_names)}

    def get_parameters(self, **kwargs) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Return (params, metadata) tuple.
        params: full global model state dict x_t
        metadata: dict with 'recycled_layer_ids' -> List[int]
        """
        if self.global_state is None:
            if self.model is not None:
                params = copy.deepcopy(self.model.state_dict())
            else:
                raise ValueError("Model is not provided to the aggregator.")
        else:
            params = {k: v.clone() for k, v in self.global_state.items()}

        metadata = {
            "recycled_layer_ids": list(self.recycling_set),
        }
        return (params, metadata)

    def aggregate(
        self,
        local_models: Dict[Union[str, int], Union[Dict, OrderedDict]],
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate partial client updates implementing FedLUAR algorithm.

        local_models: Dict mapping client_id -> Dict[str, Tensor] containing
                      only the layer updates for non-recycled layers.
        """
        # Initialize global state on first call
        if self.global_state is None:
            if self.model is not None:
                self.global_state = {
                    name: tensor.clone().detach()
                    for name, tensor in self.model.state_dict().items()
                }
            else:
                raise ValueError("Model is not provided to the aggregator.")

        # Initialize layer mapping on first call
        if self._layer_names is None:
            self._init_layer_mapping(self.global_state.keys())

        # Initialize recycled_update_history to zeros on first call
        if self.recycled_update_history is None:
            self.recycled_update_history = {}
            with torch.no_grad():
                for name, tensor in self.global_state.items():
                    self.recycled_update_history[name] = torch.zeros_like(tensor)

        num_layers = len(self._layer_names)

        # Determine which layer names are recycled vs fresh
        recycled_names = set()
        for idx in self.recycling_set:
            if idx < num_layers:
                recycled_names.add(self._layer_names[idx])
        fresh_names = set(self._layer_names) - recycled_names

        # --- Step 1: Aggregate partial client updates for non-recycled layers (eq3) ---
        # u_t = (1/a) * sum_{i=1}^{a} u^i_t
        aggregated_partial_updates = {}
        num_clients = len(local_models)

        with torch.no_grad():
            for name in fresh_names:
                aggregated_partial_updates[name] = torch.zeros_like(
                    self.global_state[name]
                )

            for client_id, client_update in local_models.items():
                if (
                    self.client_weights_mode == "sample_size"
                    and hasattr(self, "client_sample_size")
                    and client_id in self.client_sample_size
                ):
                    weight = self.client_sample_size[client_id] / sum(
                        self.client_sample_size.values()
                    )
                else:
                    weight = 1.0 / num_clients

                for name in client_update:
                    if name in fresh_names:
                        aggregated_partial_updates[name] += weight * client_update[name].float()

        # --- Step 2: Extract recycled updates from previous global update (eq4) ---
        # r_t = [hat{Delta}_{t-1,l}] for l in R_t
        recycled_updates = {}
        with torch.no_grad():
            for name in recycled_names:
                recycled_updates[name] = self.recycled_update_history[name].clone()

        # --- Step 3: Compose full global update (eq5) ---
        # hat{Delta}_t = [r_t, u_t]
        composed_global_update = {}
        with torch.no_grad():
            for name in self._layer_names:
                if name in recycled_names:
                    composed_global_update[name] = recycled_updates[name]
                else:
                    composed_global_update[name] = aggregated_partial_updates[name]

        # --- Step 4: Apply global update ---
        # x_{t+1} = x_t + hat{Delta}_t
        with torch.no_grad():
            for name in self._layer_names:
                self.global_state[name] = (
                    self.global_state[name] + composed_global_update[name]
                )

        # --- Step 5: Compute prioritization scores (eq1) ---
        # s_{t,l} = ||Delta_{t,l}|| / ||x_{t,l}||
        self.recycling_scores = []
        with torch.no_grad():
            for name in self._layer_names:
                update_norm = torch.norm(composed_global_update[name].float()).item()
                weight_norm = torch.norm(self.global_state[name].float()).item()
                if weight_norm > 0:
                    score = update_norm / weight_norm
                else:
                    # If weight norm is zero, assign a large score (high priority, low recycling prob)
                    score = float("inf")
                self.recycling_scores.append(score)

        # --- Step 6: Compute sampling probabilities (eq2) ---
        # p_{t,l} = (1/s_{t,l}) / sum(1/s_{t,l})
        self.recycling_probabilities = []
        inv_scores = []
        with torch.no_grad():
            for score in self.recycling_scores:
                if score > 0 and score != float("inf"):
                    inv_scores.append(1.0 / score)
                else:
                    # score is 0 (no update) or inf (zero weight): assign high recycling probability
                    inv_scores.append(float("inf"))

            # Handle inf values: if any inv_score is inf, set those to very large but finite
            has_inf = any(v == float("inf") for v in inv_scores)
            if has_inf:
                max_finite = max((v for v in inv_scores if v != float("inf")), default=1.0)
                large_val = max_finite * 1e6 if max_finite > 0 else 1.0
                inv_scores = [large_val if v == float("inf") else v for v in inv_scores]

            total_inv = sum(inv_scores)
            if total_inv > 0:
                self.recycling_probabilities = [v / total_inv for v in inv_scores]
            else:
                # Uniform if all scores are the same
                self.recycling_probabilities = [1.0 / num_layers] * num_layers

        # --- Step 7: Sample recycled layers for next round ---
        # R_{t+1} = Random_Choice([L], delta, p_t)
        self._sample_recycled_layers()

        # --- Step 8: Store composed update as previous global update for next round ---
        with torch.no_grad():
            for name in self._layer_names:
                self.recycled_update_history[name] = composed_global_update[name].clone()

        # Update the model if provided
        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        return {k: v.clone() for k, v in self.global_state.items()}

    def _sample_recycled_layers(self):
        """
        Sample delta layers without replacement using the probability distribution p_t
        to form R_{t+1}.
        """
        num_layers = len(self._layer_names)
        actual_delta = min(self.delta, num_layers)

        if actual_delta <= 0:
            self.recycling_set = []
            return

        # Weighted sampling without replacement
        indices = list(range(num_layers))
        weights = list(self.recycling_probabilities)

        selected = []
        remaining_indices = list(indices)
        remaining_weights = list(weights)

        for _ in range(actual_delta):
            if not remaining_indices:
                break
            # Normalize weights for remaining indices
            total_w = sum(remaining_weights)
            if total_w <= 0:
                # Fallback to uniform
                normalized = [1.0 / len(remaining_indices)] * len(remaining_indices)
            else:
                normalized = [w / total_w for w in remaining_weights]

            # Use random.choices for weighted sampling (single pick)
            chosen_local_idx = random.choices(
                range(len(remaining_indices)), weights=normalized, k=1
            )[0]
            selected.append(remaining_indices[chosen_local_idx])
            remaining_indices.pop(chosen_local_idx)
            remaining_weights.pop(chosen_local_idx)

        self.recycling_set = selected
