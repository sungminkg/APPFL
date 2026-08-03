"""
SCAFFOLD Aggregator: Server-side aggregator for SCAFFOLD
(Stochastic Controlled Averaging for Federated Learning).

Maintains the global model x and server control variate c.
In aggregate(), receives client local models y_i and control variate
deltas (via kwargs), computes the averaged model update with global
step-size eta_g, and updates the server control variate c using
the (|S|/N) scaling factor.
In get_parameters(), returns (params, metadata) where metadata contains the
server control variate tensors for broadcast to clients.
"""

import torch
from typing import Union, Dict, OrderedDict, Any, Optional
from omegaconf import DictConfig
from appfl.algorithm.aggregator.base_aggregator import BaseAggregator

_DC_PREFIX = "__scaffold_dc__"


class SCAFFOLDAggregator(BaseAggregator):
    """
    SCAFFOLD server-side aggregator.

    Hyperparameters (set in aggregator_configs):
        - eta_g / global_learning_rate / server_learning_rate (float):
          Global step-size for model update. Default 1.0.
        - num_clients_total / num_clients (int): Total number of clients N
          in the federation. Used for the (|S|/N) scaling factor in the
          server control variate update.
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        aggregator_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
    ):
        self.model = model
        self.logger = logger
        self.aggregator_configs = aggregator_configs

        # Global step-size eta_g — check multiple config key names
        self.eta_g = float(
            aggregator_configs.get(
                "eta_g",
                aggregator_configs.get(
                    "global_learning_rate",
                    aggregator_configs.get("server_learning_rate", 1.0),
                ),
            )
        )

        # Total number of clients N (for |S|/N scaling)
        self.num_clients_total = int(
            aggregator_configs.get(
                "num_clients_total",
                aggregator_configs.get("num_clients", 0),
            )
        )

        # Global model state — initialized on first aggregate() call
        self.global_state: Optional[Dict[str, torch.Tensor]] = None

        # Server control variate c — initialized on first aggregate() call
        self.server_c: Optional[Dict[str, torch.Tensor]] = None

        # Client sample sizes (for compatibility with framework)
        self._client_sample_sizes: Dict[str, int] = {}

    def set_client_sample_size(self, client_id: str, sample_size: int):
        """Record a client's sample size."""
        self._client_sample_sizes[client_id] = sample_size

    def get_parameters(self, **kwargs) -> Any:
        """
        Return (params, metadata) tuple where:
          - params: Dict[str, Tensor] of global model parameters
          - metadata: Dict containing 'server_control_variate' with
            per-parameter control variate tensors
        """
        if self.global_state is None:
            if self.model is not None:
                params = {k: v.clone().detach() for k, v in self.model.state_dict().items()}
            else:
                raise ValueError("Model is not provided to the aggregator.")
        else:
            params = {k: v.clone() for k, v in self.global_state.items()}

        # Build metadata with server control variate
        if self.server_c is not None:
            sc = {k: v.clone() for k, v in self.server_c.items()}
        else:
            # Before first aggregate, server_c is zero — create zeros from params
            sc = {k: torch.zeros_like(v) for k, v in params.items()}

        metadata = {"server_control_variate": sc}
        return (params, metadata)

    def aggregate(
        self,
        local_models: Dict[Union[str, int], Union[Dict, OrderedDict]],
        **kwargs,
    ) -> Dict:
        """
        Aggregate client models following SCAFFOLD (Eq 5).

        local_models maps client_id -> y_i (full local model state after training).

        Control variate deltas can be provided via:
          - kwargs['client_control_variates_delta']: dict of client_id -> {name: delta_c tensor}
          - Or packed into local_models with __scaffold_dc__ prefix keys.

        Updates:
          x <- x + (eta_g / |S|) * sum_{i in S}(y_i - x)
          c <- c + (1/N) * sum_{i in S}(delta_c_i)
        """
        # --- Extract control variate deltas from kwargs or from prefixed keys ---
        cv_delta_from_kwargs = kwargs.get("client_control_variates_delta", None)

        # Separate model params and any prefixed delta_c from local_models
        client_models: Dict[Union[str, int], Dict[str, torch.Tensor]] = {}
        client_delta_c_from_prefix: Dict[Union[str, int], Dict[str, torch.Tensor]] = {}

        for client_id, model in local_models.items():
            params = {}
            dc = {}
            for key, tensor in model.items():
                if key.startswith(_DC_PREFIX):
                    param_name = key[len(_DC_PREFIX):]
                    dc[param_name] = tensor
                else:
                    params[key] = tensor
            client_models[client_id] = params
            if dc:
                client_delta_c_from_prefix[client_id] = dc

        # Use kwargs delta if provided, otherwise use prefix-extracted ones
        client_delta_c = cv_delta_from_kwargs if cv_delta_from_kwargs is not None else client_delta_c_from_prefix

        num_active = len(local_models)  # |S|
        N = self.num_clients_total if self.num_clients_total > 0 else num_active

        # --- Initialize global_state on first call ---
        if self.global_state is None:
            if self.model is not None:
                model_sd = self.model.state_dict()
                first_model = list(client_models.values())[0]
                self.global_state = {}
                with torch.no_grad():
                    for name in first_model:
                        if name in model_sd:
                            self.global_state[name] = model_sd[name].clone().detach()
                        else:
                            self.global_state[name] = first_model[name].detach().clone()
            else:
                first_model = list(client_models.values())[0]
                self.global_state = {
                    name: torch.zeros_like(tensor)
                    for name, tensor in first_model.items()
                }

        # --- Initialize server control variate on first call ---
        if self.server_c is None:
            self.server_c = {}
            with torch.no_grad():
                for name, tensor in self.global_state.items():
                    self.server_c[name] = torch.zeros_like(tensor).float()

        # --- Compute model and control variate updates ---
        with torch.no_grad():
            # Eq 5 model update: x <- x + (eta_g / |S|) * sum(y_i - x)
            for name in self.global_state:
                x = self.global_state[name].float()
                sum_delta = torch.zeros_like(x)
                for client_id, model_params in client_models.items():
                    if name in model_params:
                        y_i = model_params[name].float()
                        sum_delta = sum_delta + (y_i - x)
                self.global_state[name] = (
                    x + (self.eta_g / num_active) * sum_delta
                ).to(self.global_state[name].dtype)

            # Eq 5 control variate update: c <- c + (1/N) * sum(delta_c_i)
            if client_delta_c:
                for name in self.server_c:
                    sum_dc = torch.zeros_like(self.server_c[name])
                    for client_id, dc in client_delta_c.items():
                        if name in dc:
                            sum_dc = sum_dc + dc[name].float()
                    self.server_c[name] = self.server_c[name] + (1.0 / N) * sum_dc

        # Sync model object with global_state
        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        return {k: v.clone() for k, v in self.global_state.items()}
