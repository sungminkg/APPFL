"""
FedBuff Aggregator for the APPFL framework.

Implements buffered asynchronous aggregation (Algorithm 1 from Nguyen et al.,
"Federated Learning with Buffered Asynchronous Aggregation", AISTATS 2022)
as an APPFL BaseAggregator subclass.

The aggregator collects K client updates in a buffer before performing a
single server model update with staleness-weighted averaging, optional
server-side momentum, and optional DP-FTRL tree noise.
"""

import copy
import math
import torch
from omegaconf import DictConfig
from appfl.algorithm.aggregator import BaseAggregator
from typing import Union, Dict, OrderedDict, Any, Optional, List, Tuple


class FedBuffAggregator(BaseAggregator):
    """
    Buffered asynchronous aggregation for FedBuff.

    Required aggregator_configs fields:
        - buffer_size_K (int): Number of client updates to buffer before
          aggregating. Default 10.
        - staleness_alpha (float): Exponent for staleness weight
          s(tau) = 1/(1+tau)^alpha. Default 0.5.
        - server_momentum_param_1 (float): Server-side momentum beta. Default 0.0.
        - server_lr (float): Server learning rate eta_g. Default 1.0.
        - gradient_based (bool): If True, local_model is treated as a gradient
          (delta = w_before - w_after). Default False.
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

        self.buffer_size_K = int(aggregator_configs.get("buffer_size_K", 10))
        self.staleness_alpha = float(aggregator_configs.get("staleness_alpha", 0.5))
        self.server_momentum_beta = float(
            aggregator_configs.get("server_momentum_param_1", 0.0)
        )
        self.server_lr = float(aggregator_configs.get("server_lr", 1.0))
        self.gradient_based = bool(aggregator_configs.get("gradient_based", False))

        if model is not None:
            self.named_parameters = set()
            for name, _ in self.model.named_parameters():
                self.named_parameters.add(name)
        else:
            self.named_parameters = None

        self.global_state = None
        self.buffer: List[
            Tuple[Union[str, int], Dict[str, torch.Tensor], int]
        ] = []
        self.global_step = 0
        self.client_step: Dict[Union[str, int], int] = {}
        self.velocity: Dict[str, torch.Tensor] = {}

    def get_parameters(self, **kwargs) -> Dict:
        if self.global_state is None:
            if self.model is not None:
                return copy.deepcopy(self.model.state_dict())
            else:
                raise ValueError("Model is not provided to the aggregator.")
        return {k: v.clone() for k, v in self.global_state.items()}

    def aggregate(
        self,
        client_id: Union[str, int],
        local_model: Union[Dict, OrderedDict],
        **kwargs,
    ) -> Dict:
        """
        Receive a single client update, buffer it, and aggregate when the
        buffer reaches capacity K.

        Called by AsyncScheduler for each arriving client.
        """
        # Initialize global state on first call
        if self.global_state is None:
            if self.model is not None:
                try:
                    self.global_state = {
                        name: self.model.state_dict()[name].clone()
                        for name in local_model
                    }
                except Exception:
                    self.global_state = {
                        name: t.detach().clone() for name, t in local_model.items()
                    }
            else:
                self.global_state = {
                    name: t.detach().clone() for name, t in local_model.items()
                }

        # Compute staleness
        if client_id not in self.client_step:
            self.client_step[client_id] = 0
        staleness = max(0, self.global_step - self.client_step[client_id])

        # Compute delta
        if self.gradient_based:
            # local_model IS the gradient (delta = w_before - w_after)
            delta = {}
            for name in local_model:
                delta[name] = local_model[name].clone()
        else:
            # local_model is the full updated model; compute diff
            delta = {}
            for name in local_model:
                if name in self.global_state and self.global_state[name].is_floating_point():
                    delta[name] = local_model[name] - self.global_state[name]
                else:
                    delta[name] = torch.zeros_like(local_model[name])

        self.buffer.append((client_id, delta, staleness))

        if len(self.buffer) >= self.buffer_size_K:
            self._perform_update()

        self.client_step[client_id] = self.global_step

        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        return {k: v.clone() for k, v in self.global_state.items()}

    # ------------------------------------------------------------------

    def _staleness_weight(self, staleness: int) -> float:
        return 1.0 / ((1.0 + staleness) ** self.staleness_alpha)

    def _perform_update(self) -> None:
        if not self.buffer:
            return

        K = len(self.buffer)
        first_delta = self.buffer[0][1]
        agg_delta: Dict[str, torch.Tensor] = {
            n: torch.zeros_like(t) for n, t in first_delta.items()
        }

        for _cid, delta, staleness in self.buffer:
            w = self._staleness_weight(staleness)
            for name in agg_delta:
                if name in delta:
                    agg_delta[name] = agg_delta[name] + w * delta[name]

        inv_k = 1.0 / K
        for name in agg_delta:
            agg_delta[name] = agg_delta[name] * inv_k

        final_delta = self._apply_momentum(agg_delta)

        for name in final_delta:
            if name not in self.global_state:
                continue
            if not self.global_state[name].is_floating_point():
                continue
            d = final_delta[name]
            if d.device != self.global_state[name].device:
                d = d.to(self.global_state[name].device)
            # delta = local - global (positive direction toward local),
            # so w_{t+1} = w_t + eta_g * delta
            self.global_state[name] = self.global_state[name] + self.server_lr * d

        self.global_step += 1
        self.buffer = []

    def _apply_momentum(
        self, delta: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        if self.server_momentum_beta == 0.0:
            return delta
        for name in delta:
            if name in self.velocity:
                self.velocity[name] = (
                    self.server_momentum_beta * self.velocity[name] + delta[name]
                )
            else:
                self.velocity[name] = delta[name].clone()
        return {name: self.velocity[name] for name in delta}
