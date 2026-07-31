"""
SCAFFOLD Aggregator (Karimireddy et al., 2020).

Server-side aggregator that maintains the global model x and server control
variate c.  Aggregates client model deltas (Delta_y_i) and control variate
deltas (Delta_c_i), updates:

    x  <- x  + eta_g * (1/|S|) * sum Delta_y_i          (equation 5, part 1)
    c  <- c  + (|S|/N) * (1/|S|) * sum Delta_c_i        (equation 5, part 2)

Returns (global_model, {'server_control_variate': c}) via get_parameters.
"""

import copy
import torch
from omegaconf import DictConfig
from typing import Any, Dict, Optional, OrderedDict, Tuple, Union
from appfl.algorithm.aggregator.base_aggregator import BaseAggregator


class SCAFFOLDAggregator(BaseAggregator):
    """
    SCAFFOLD aggregator extending BaseAggregator directly.

    Config keys (aggregator_configs):
        server_lr       (float): global step-size eta_g, default 1.0
        num_clients     (int):   total client population N (not per-round S)
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        aggregator_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
        aggregator_config: Optional[DictConfig] = None,
    ):
        # Accept both aggregator_configs (framework convention) and
        # aggregator_config (singular, used by some callers).
        if aggregator_config is not None and not aggregator_configs:
            aggregator_configs = aggregator_config
        self.model = model
        self.logger = logger
        self.aggregator_configs = aggregator_configs
        self.client_sample_size: Dict[Union[str, int], int] = {}

        # SCAFFOLD hyper-parameters – accept both key spellings
        server_lr_val = aggregator_configs.get(
            "server_lr",
            aggregator_configs.get("server_learning_rate", 1.0),
        )
        self.server_lr = float(server_lr_val)
        self.total_num_clients = int(aggregator_configs.get("num_clients", 1))

        # Persistent state – lazily initialised on first aggregate()
        self.global_state: Optional[Dict[str, torch.Tensor]] = None
        self.server_control_variate: Optional[Dict[str, torch.Tensor]] = None

        # Collect named_parameters set for dtype awareness
        if self.model is not None:
            self.named_parameters = set()
            for name, _ in self.model.named_parameters():
                self.named_parameters.add(name)
        else:
            self.named_parameters = None

    # ------------------------------------------------------------------
    # get_parameters  ->  (global_model_state, metadata)
    # ------------------------------------------------------------------
    def get_parameters(
        self, **kwargs
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        if self.global_state is None:
            if self.model is not None:
                params = copy.deepcopy(self.model.state_dict())
            else:
                raise ValueError("Model is not provided to the aggregator.")
        else:
            with torch.no_grad():
                params = {k: v.clone() for k, v in self.global_state.items()}

        # Server control variate – zeros until first aggregate
        if self.server_control_variate is not None:
            with torch.no_grad():
                cv = {k: v.clone() for k, v in self.server_control_variate.items()}
        else:
            # Before the first round, return zeros matching model shape
            with torch.no_grad():
                cv = {k: torch.zeros_like(v) for k, v in params.items()}

        metadata = {"server_control_variate": cv}
        return (params, metadata)

    # ------------------------------------------------------------------
    # aggregate
    # ------------------------------------------------------------------
    def aggregate(
        self,
        local_models: Dict[Union[str, int], Union[Dict, OrderedDict]],
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client deltas.

        Args:
            local_models: {client_id: Delta_y_i} – model deltas from clients
            **kwargs:     must contain 'delta_c_i' -> {client_id: Dict[str,Tensor]}
        """
        # ----- lazy-init global state from model -----
        if self.global_state is None:
            if self.model is not None:
                with torch.no_grad():
                    self.global_state = {
                        name: tensor.clone().detach()
                        for name, tensor in self.model.state_dict().items()
                    }
            else:
                raise ValueError("Model is not provided to the aggregator.")

        # ----- lazy-init server control variate to zeros -----
        if self.server_control_variate is None:
            with torch.no_grad():
                self.server_control_variate = {
                    name: torch.zeros_like(tensor)
                    for name, tensor in self.global_state.items()
                }

        num_active = len(local_models)  # |S|
        N = self.total_num_clients       # N

        # Retrieve per-client delta_c_i from kwargs (accept multiple key names)
        delta_c_dict = kwargs.get("delta_c_i", kwargs.get("delta_c", kwargs.get("client_delta_controls", {})))

        with torch.no_grad():
            # ---- compute Delta_x = (1/|S|) * sum Delta_y_i ----
            delta_x: Dict[str, torch.Tensor] = {}
            for name in self.global_state:
                delta_x[name] = torch.zeros_like(self.global_state[name])

            for client_id, delta_y_i in local_models.items():
                for name in delta_y_i:
                    if name in delta_x:
                        delta_x[name].add_(delta_y_i[name].float())

            for name in delta_x:
                delta_x[name].div_(float(num_active))

            # ---- compute Delta_c = (1/|S|) * sum Delta_c_i ----
            delta_c: Dict[str, torch.Tensor] = {}
            for name in self.server_control_variate:
                delta_c[name] = torch.zeros_like(self.server_control_variate[name])

            for client_id, dc_i in delta_c_dict.items():
                for name in dc_i:
                    if name in delta_c:
                        delta_c[name].add_(dc_i[name].float())

            for name in delta_c:
                delta_c[name].div_(float(num_active))

            # ---- update global model: x <- x + eta_g * Delta_x ----
            for name in self.global_state:
                self.global_state[name].add_(
                    delta_x[name], alpha=self.server_lr
                )

            # ---- update server control variate: c <- c + (|S|/N) * Delta_c ----
            ratio = float(num_active) / float(N)
            for name in self.server_control_variate:
                self.server_control_variate[name].add_(
                    delta_c[name], alpha=ratio
                )

        # sync model object if available
        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        return {k: v.clone() for k, v in self.global_state.items()}
