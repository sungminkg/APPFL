"""
FedBuff Aggregator – Buffered Asynchronous Aggregation.

Implements the server-side aggregation logic from:
    "Federated Learning with Buffered Asynchronous Aggregation"
    (Nguyen et al., AISTATS 2022)

The aggregator collects exactly *K* client pseudo-gradients (deltas) in a
buffer. Once the buffer is full it:

1. (Optionally) down-weights each delta by a staleness factor
       s(τ) = 1 / (1 + τ)^α          (default α = 0.5)
2. Averages the (weighted) deltas:  Δ̄ = (1/K) Σ w_i · Δ_i
3. Applies the server update with learning rate η_g and optional momentum β:
       m^{t+1} = β · m^t + Δ̄
       w^{t+1} = w^t − η_g · m^{t+1}
4. Resets the buffer.

The aggregator is **agnostic to the client optimizer**: clients are free to
use any local SGD variant; all the aggregator sees is the resulting
pseudo-gradient  Δ_i = w_server − w_client  (or  w_client − w_server  when
``gradient_based=True``).
"""

import copy
import gc
import torch
from omegaconf import DictConfig
from appfl.algorithm.aggregator import BaseAggregator
from typing import Union, Dict, OrderedDict, Any, Optional, List
from appfl.misc.memory_utils import (
    clone_state_dict_optimized,
    safe_inplace_operation,
    optimize_memory_cleanup,
)


class FedBuffAggregator(BaseAggregator):
    """
    Buffered Asynchronous Federated Aggregator (FedBuff).

    Aggregator-level configuration (passed via ``aggregator_kwargs`` in the
    YAML config) supports:

    * ``server_lr`` (float, default 1.0) – server learning rate η_g.
    * ``server_momentum`` (float, default 0.0) – momentum coefficient β.
    * ``buffer_size`` (int, default 10) – number of client updates *K* that
      must accumulate before the server performs a model step.
    * ``staleness_alpha`` (float, default 0.5) – exponent *α* used in the
      polynomial staleness function  s(τ) = 1/(1+τ)^α.
    * ``gradient_based`` (bool, default False) – if ``True`` the client
      sends a gradient (to be *subtracted*), otherwise it sends the trained
      model state (the aggregator computes the pseudo-gradient internally).
    * ``client_weights_mode`` (str, ``"equal"`` | ``"sample_size"``) – how
      to weight individual client contributions inside a buffer.
    * ``lr_normalize`` (bool, default False) – enable the learning-rate
      normalisation trick from Section 5 of the paper.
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

        # ---- hyper-parameters from the paper ----
        self.server_lr: float = float(aggregator_configs.get("server_lr", 1.0))
        self.server_momentum: float = float(
            aggregator_configs.get("server_momentum", 0.0)
        )
        self.buffer_size: int = int(aggregator_configs.get("buffer_size", 10))
        self.staleness_alpha: float = float(
            aggregator_configs.get("staleness_alpha", 0.5)
        )
        self.gradient_based: bool = bool(
            aggregator_configs.get("gradient_based", False)
        )
        self.client_weights_mode: str = str(
            aggregator_configs.get("client_weights_mode", "equal")
        )
        self.lr_normalize: bool = bool(
            aggregator_configs.get("lr_normalize", False)
        )
        self.optimize_memory: bool = getattr(aggregator_configs, "optimize_memory", True)

        # ---- internal bookkeeping ----
        if model is not None:
            self.named_parameters = set()
            for name, _ in self.model.named_parameters():
                self.named_parameters.add(name)
        else:
            self.named_parameters = None

        self.global_state: Optional[Dict[str, torch.Tensor]] = None
        self.momentum_state: Optional[Dict[str, torch.Tensor]] = None

        # Buffer: accumulated (weighted) sum of pseudo-gradients
        self._buffer: Optional[Dict[str, torch.Tensor]] = None
        self._buffer_count: int = 0
        self._buffer_weights: float = 0.0

        # Staleness tracking
        self.global_step: int = 0  # number of server updates performed
        self.client_step: Dict[Union[str, int], int] = {}  # last server step seen by each client

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_parameters(self, **kwargs) -> Dict:
        if self.global_state is None:
            if self.model is not None:
                if self.optimize_memory:
                    with torch.no_grad():
                        return copy.deepcopy(self.model.state_dict())
                else:
                    return copy.deepcopy(self.model.state_dict())
            else:
                raise ValueError("Model is not provided to the aggregator.")
        if self.optimize_memory:
            return clone_state_dict_optimized(self.global_state)
        else:
            return {k: v.clone() for k, v in self.global_state.items()}

    def aggregate(
        self,
        client_id: Union[str, int],
        local_model: Union[Dict, OrderedDict],
        **kwargs,
    ) -> Optional[Dict]:
        """
        Add a single client update to the buffer.  When the buffer reaches
        ``buffer_size`` updates the method performs the server model step and
        returns the new global model.  Otherwise it returns ``None`` (no
        update yet).
        """

        # ----- initialise global state on the very first call -----
        if self.global_state is None:
            self._init_global_state(local_model)

        # ----- compute staleness weight -----
        if client_id not in self.client_step:
            self.client_step[client_id] = 0
        staleness = self.global_step - self.client_step[client_id]
        staleness_weight = self._staleness_fn(staleness)

        # ----- compute client weight (sample-size or equal) -----
        if (
            self.client_weights_mode == "sample_size"
            and hasattr(self, "client_sample_size")
            and client_id in self.client_sample_size
        ):
            client_weight = self.client_sample_size[client_id] / max(
                sum(self.client_sample_size.values()), 1
            )
        else:
            client_weight = 1.0  # will be normalised by K later

        combined_weight = staleness_weight * client_weight

        # ----- accumulate pseudo-gradient into the buffer -----
        self._accumulate(local_model, combined_weight)
        self._buffer_count += 1
        self._buffer_weights += combined_weight

        # ----- check if the buffer is full -----
        if self._buffer_count >= self.buffer_size:
            self._apply_server_update()

            # update bookkeeping
            self.client_step[client_id] = self.global_step

            if self.optimize_memory:
                optimize_memory_cleanup(local_model, force_gc=True)

            return self.get_parameters()

        # Buffer not yet full – record the client step and return None
        self.client_step[client_id] = self.global_step

        if self.optimize_memory:
            optimize_memory_cleanup(local_model, force_gc=True)

        return None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _init_global_state(self, local_model: Union[Dict, OrderedDict]):
        """Initialise global state from model or first client payload."""
        if self.model is not None:
            try:
                model_sd = self.model.state_dict()
                self.global_state = {
                    name: model_sd[name].detach().clone() for name in local_model
                }
            except Exception:
                self.global_state = {
                    name: tensor.detach().clone()
                    for name, tensor in local_model.items()
                }
        else:
            self.global_state = {
                name: tensor.detach().clone()
                for name, tensor in local_model.items()
            }

    def _accumulate(
        self,
        local_model: Union[Dict, OrderedDict],
        weight: float,
    ):
        """Accumulate a (weighted) pseudo-gradient into the buffer."""
        if self._buffer is None:
            self._buffer = {}

        with torch.no_grad():
            for name in self.global_state:
                # Skip non-trainable / integer params
                if self._should_skip(name):
                    continue

                if self.gradient_based:
                    # Client already sends the gradient (delta)
                    delta = local_model[name]
                else:
                    # Client sends trained model: delta = global - local
                    delta = self.global_state[name] - local_model[name]

                weighted_delta = delta * weight

                if name not in self._buffer:
                    self._buffer[name] = weighted_delta.clone()
                else:
                    self._buffer[name] = safe_inplace_operation(
                        self._buffer[name], "add", weighted_delta
                    )

    def _apply_server_update(self):
        """Average the buffer and step the global model."""
        assert self._buffer is not None and self._buffer_count > 0

        with torch.no_grad():
            # Average: Δ̄ = buffer / K  (or by total weight if sample_size mode)
            if self.client_weights_mode == "sample_size":
                divisor = self._buffer_weights if self._buffer_weights > 0 else 1.0
            else:
                divisor = float(self._buffer_count)

            for name in self._buffer:
                self._buffer[name] = self._buffer[name] / divisor

            # Momentum:  m = β·m + Δ̄
            if self.server_momentum > 0:
                if self.momentum_state is None:
                    self.momentum_state = {
                        name: self._buffer[name].clone() for name in self._buffer
                    }
                else:
                    for name in self._buffer:
                        self.momentum_state[name] = (
                            self.server_momentum * self.momentum_state[name]
                            + self._buffer[name]
                        )
                update = self.momentum_state
            else:
                update = self._buffer

            # Server step:  w = w − η_g · update
            for name in self.global_state:
                if name in update:
                    self.global_state[name] = safe_inplace_operation(
                        self.global_state[name],
                        "sub",
                        update[name],
                        alpha=self.server_lr,
                    )

        # Sync back to the nn.Module if we have one
        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        self.global_step += 1

        # Reset buffer
        self._buffer = None
        self._buffer_count = 0
        self._buffer_weights = 0.0

    def _staleness_fn(self, tau: int) -> float:
        """Polynomial staleness function  s(τ) = 1/(1+τ)^α."""
        return 1.0 / ((1.0 + tau) ** self.staleness_alpha)

    def _should_skip(self, name: str) -> bool:
        """Return True for parameters that should not be aggregated."""
        if (
            self.named_parameters is not None
            and name not in self.named_parameters
        ):
            return True
        if name in self.global_state and (
            self.global_state[name].dtype == torch.int64
            or self.global_state[name].dtype == torch.int32
        ):
            return True
        return False
