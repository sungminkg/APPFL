"""
SCAFFOLD Aggregator: Server-side aggregation for SCAFFOLD
(Stochastic Controlled Averaging for Federated Learning).

Maintains global model x and server control variate c.

Update rules (Eq. 5):
    x <- x + (eta_g / |S|) * sum_{i in S} (y_i - x)
    c <- c + (1/N) * sum_{i in S} (c_i+ - c_i)

Clients may send their updates in several formats:
  - A dict with keys "local_model", "control_variate_new", "control_variate_old"
  - A plain state dict (parameter name -> tensor) representing model deltas
  - A tuple of (state_dict, metadata_dict)
"""

import copy
import torch
from omegaconf import DictConfig
from typing import Union, Dict, OrderedDict, Any, Optional, Tuple
from appfl.algorithm.aggregator.base_aggregator import BaseAggregator


class SCAFFOLDAggregator(BaseAggregator):
    """
    SCAFFOLD server aggregator.

    Config fields (via aggregator_configs):
        - global_lr (float): Server learning rate eta_g, default 1.0
        - num_clients (int): Total number of clients N in the federation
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

        # Support both "global_lr"/"eta_g" and "num_clients"/"total_clients"
        self.eta_g = float(aggregator_configs.get("global_lr",
                           aggregator_configs.get("eta_g", 1.0)))
        self.total_clients = int(aggregator_configs.get("num_clients",
                                 aggregator_configs.get("total_clients", 1)))

        self.global_state = None  # Will be initialized on first aggregate call

        # Initialize server control variate from model if available
        self.server_control_variate = {}
        if self.model is not None:
            with torch.no_grad():
                for name, param in self.model.state_dict().items():
                    self.server_control_variate[name] = torch.zeros_like(
                        param, dtype=torch.float32
                    )

        # Client sample sizes for potential weighted averaging
        self._client_sample_sizes = {}

    def set_client_sample_size(self, client_id, sample_size):
        """Record the dataset size for a client."""
        self._client_sample_sizes[client_id] = sample_size

    def get_parameters(
        self, **kwargs
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Return the global model parameters and server control variate as a tuple.

        Returns:
            (global_model_dict, metadata_dict) where metadata contains
            the server control variate c tensors keyed by parameter name.
        """
        if self.global_state is not None:
            global_model = {k: v.clone() for k, v in self.global_state.items()}
        elif self.model is not None:
            global_model = copy.deepcopy(self.model.state_dict())
        else:
            raise ValueError("Model is not provided to the aggregator.")

        metadata = {k: v.clone() for k, v in self.server_control_variate.items()}
        return (global_model, metadata)

    def _parse_client_entry(self, client_data):
        """
        Parse a single client's submission into (local_model, cv_new, cv_old).

        Supports three formats:
        1. Dict with keys "local_model", "control_variate_new", "control_variate_old"
        2. Tuple of (state_dict, metadata_dict)
        3. Plain state dict (parameter name -> tensor)

        Returns:
            (local_model_state_dict, control_variate_new_or_None, control_variate_old_or_None)
        """
        if isinstance(client_data, dict):
            # Check if it's a structured dict with SCAFFOLD keys
            if "local_model" in client_data:
                local_model = client_data["local_model"]
                cv_new = client_data.get("control_variate_new", None)
                cv_old = client_data.get("control_variate_old", None)
                return local_model, cv_new, cv_old
            else:
                # Plain state dict (param_name -> tensor)
                return client_data, None, None
        elif isinstance(client_data, (tuple, list)):
            # Tuple of (state_dict, metadata)
            local_model = client_data[0]
            metadata = client_data[1] if len(client_data) > 1 else {}
            cv_delta = metadata.get("control_variate_delta", None) if isinstance(metadata, dict) else None
            return local_model, None, None
        else:
            return client_data, None, None

    def aggregate(
        self,
        local_models: Dict[Union[str, int], Any],
        **kwargs,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """
        Aggregate client updates and update global model and server control variate.

        Equation 5:
            x <- x + (eta_g / |S|) * sum_{i in S} (y_i - x)
            c <- c + (1/N) * sum_{i in S} (c_i+ - c_i)

        Args:
            local_models: Dict mapping client_id -> client submission.
            **kwargs: Additional keyword arguments from scheduler.

        Returns:
            Tuple of (global_model_dict, metadata_dict) where metadata
            contains the server_control_variate.
        """
        num_active = len(local_models)

        # Initialize global_state on first call
        if self.global_state is None:
            if self.model is not None:
                with torch.no_grad():
                    self.global_state = {
                        name: param.clone().detach()
                        for name, param in self.model.state_dict().items()
                    }
            else:
                raise ValueError("Model is not provided to the aggregator.")

        # Initialize server control variate if empty
        if not self.server_control_variate:
            with torch.no_grad():
                for name in self.global_state:
                    self.server_control_variate[name] = torch.zeros_like(
                        self.global_state[name], dtype=torch.float32
                    )

        # Parse all client submissions
        parsed = {}
        for client_id, client_data in local_models.items():
            parsed[client_id] = self._parse_client_entry(client_data)

        # Also check kwargs for control variate deltas (from SyncScheduler transpose)
        delta_c_per_client = kwargs.get("delta_c_i", {})

        with torch.no_grad():
            for name in self.global_state:
                # ---- Model update: x <- x + (eta_g / |S|) * sum(y_i - x) ----
                sum_delta_y = torch.zeros_like(self.global_state[name]).float()
                for client_id, (local_model, _, _) in parsed.items():
                    if name in local_model:
                        # y_i - x
                        delta = local_model[name].float() - self.global_state[name].float()
                        sum_delta_y.add_(delta)

                self.global_state[name] = (
                    self.global_state[name].float()
                    + (self.eta_g / num_active) * sum_delta_y
                ).to(self.global_state[name].dtype)

                # ---- Control variate update: c <- c + (1/N) * sum(c_i+ - c_i) ----
                has_cv_from_parsed = any(
                    cv_new is not None for _, (_, cv_new, _) in parsed.items()
                )
                has_cv_from_kwargs = bool(delta_c_per_client)

                if has_cv_from_parsed:
                    sum_delta_c = torch.zeros_like(
                        self.server_control_variate[name]
                    ).float()
                    for client_id, (_, cv_new, cv_old) in parsed.items():
                        if cv_new is not None and cv_old is not None:
                            if name in cv_new and name in cv_old:
                                delta_c = cv_new[name].float() - cv_old[name].float()
                                sum_delta_c.add_(delta_c)
                    # c <- c + (1/N) * sum(c_i+ - c_i)
                    self.server_control_variate[name] = (
                        self.server_control_variate[name].float()
                        + (1.0 / self.total_clients) * sum_delta_c
                    )
                elif has_cv_from_kwargs:
                    # Control variate deltas provided via kwargs (already as deltas)
                    sum_delta_c = torch.zeros_like(
                        self.server_control_variate[name]
                    ).float()
                    for client_id, delta_c in delta_c_per_client.items():
                        if name in delta_c:
                            sum_delta_c.add_(delta_c[name].float())
                    # c <- c + (|S|/N) * (1/|S|) * sum(delta_c_i)
                    # = c + (1/N) * sum(delta_c_i)
                    self.server_control_variate[name] = (
                        self.server_control_variate[name].float()
                        + (1.0 / self.total_clients) * sum_delta_c
                    )

        # Update the model if provided
        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        # Return tuple of (global_model, metadata with server control variate)
        global_model = {k: v.clone() for k, v in self.global_state.items()}
        metadata = {
            "server_control_variate": {
                k: v.clone() for k, v in self.server_control_variate.items()
            }
        }
        return (global_model, metadata)
