import copy
import torch
from omegaconf import DictConfig
from appfl.algorithm.aggregator import BaseAggregator
from typing import Union, Dict, OrderedDict, Any, Optional


class FedBuffAggregator(BaseAggregator):
    """
    FedBuff aggregator: buffers K client pseudo-gradient deltas, averages them,
    and applies the server learning rate `eta_g` to update the global model:

        bar{Delta}^t = (1/K) sum_{i in S^t} Delta_i          (buffer averaging)
        w^{t+1} = w^t - eta_g * bar{Delta}^t                 (server update)

    Optionally applies staleness scaling s(tau) = 1 / (1 + tau)^alpha to
    down-weight stale client updates before they are accumulated into the
    buffer.

    :param `model`: An optional instance of the model to be trained, used to
        initialize the global model state before the first client update
        arrives.
    :param `aggregator_configs`: Configuration for the aggregator. Recognized
        fields (all optional unless noted):
        - `buffer_size` (K, default 10): number of client deltas to
          accumulate before performing a server update.
        - `server_learning_rate` (eta_g, default 1.0): learning rate applied
          to the averaged buffer when updating the global model.
        - `staleness_alpha` (alpha, default None): exponent for the
          staleness scaling function. If not set (or `use_staleness=False`),
          no staleness scaling is applied.
        - `use_staleness` (default False): whether to apply staleness
          scaling.
        - `gradient_based` (default True): the incoming `local_model` is
          treated as the pseudo-gradient delta (y_0 - y_Q) rather than
          absolute parameters.
    :param `logger`: An optional instance of the logger to be used for
        logging.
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

        self.buffer_size = int(aggregator_configs.get("buffer_size", 10))
        assert self.buffer_size >= 1, "buffer_size (K) must be >= 1"
        self.server_learning_rate = float(
            aggregator_configs.get("server_learning_rate", 1.0)
        )
        self.use_staleness = bool(aggregator_configs.get("use_staleness", False))
        self.staleness_alpha = float(aggregator_configs.get("staleness_alpha", 0.5))
        self.gradient_based = bool(aggregator_configs.get("gradient_based", True))

        if self.model is not None:
            self.named_parameters = set()
            for name, _ in self.model.named_parameters():
                self.named_parameters.add(name)
        else:
            self.named_parameters = None

        # Global model state; unknown until the first client delta arrives
        # (or until initialized from `self.model`).
        self.global_state: Optional[Dict[str, torch.Tensor]] = None
        if self.model is not None:
            self.global_state = {
                name: tensor.detach().clone()
                for name, tensor in self.model.state_dict().items()
            }

        # Buffer accumulator and counter (reset every K updates)
        self.buffer_accumulator: Dict[str, torch.Tensor] = {}
        self.buffer_counter: int = 0

        # Server step counter t (number of completed server updates)
        self.server_step: int = 0

    def _staleness_scale(self, staleness: int) -> float:
        """s(tau) = 1 / (1 + tau)^alpha"""
        if not self.use_staleness:
            return 1.0
        return 1.0 / ((1.0 + max(0, staleness)) ** self.staleness_alpha)

    def _init_global_state_from_delta(
        self, local_model: Union[Dict, OrderedDict]
    ) -> None:
        if self.global_state is None:
            if self.model is not None:
                self.global_state = {
                    name: tensor.detach().clone()
                    for name, tensor in self.model.state_dict().items()
                }
            else:
                # No model reference: initialize global state as zeros with
                # the same shape/dtype as the incoming delta. This is a
                # degenerate fallback only used when no model is provided.
                self.global_state = {
                    name: torch.zeros_like(tensor)
                    for name, tensor in local_model.items()
                }

    def aggregate(
        self,
        client_id: Union[str, int],
        local_model: Union[Dict, OrderedDict],
        **kwargs,
    ) -> Dict:
        """
        Receive a single client pseudo-gradient delta, accumulate it into the
        buffer, and, once `buffer_size` (K) deltas have been accumulated,
        perform the server model update.

        :param client_id: unique identifier of the submitting client.
        :param local_model: the client's pseudo-gradient delta
            Delta_i = y_0 - y_Q (an OrderedDict of tensors).
        :param kwargs: optional `staleness` (int, default 0), the number of
            server steps that have elapsed since the client received its
            copy of the global model.
        :return: the (possibly just-updated) global model state dict.
        """
        self._init_global_state_from_delta(local_model)

        staleness = int(kwargs.get("staleness", 0))
        scale = self._staleness_scale(staleness)

        with torch.no_grad():
            for name, tensor in local_model.items():
                if name not in self.global_state:
                    continue
                if (
                    self.named_parameters is not None
                    and name not in self.named_parameters
                ) or (
                    self.global_state[name].dtype == torch.int64
                    or self.global_state[name].dtype == torch.int32
                ):
                    # Integer buffers: plain accumulate/average, no scaling
                    contribution = tensor.detach().clone().float()
                else:
                    contribution = tensor.detach().clone().float() * scale

                if name in self.buffer_accumulator:
                    self.buffer_accumulator[name] = (
                        self.buffer_accumulator[name] + contribution
                    )
                else:
                    self.buffer_accumulator[name] = contribution

        self.buffer_counter += 1

        if self.buffer_counter >= self.buffer_size:
            self._server_update()

        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        return {k: v.clone() for k, v in self.global_state.items()}

    def _server_update(self) -> None:
        """
        bar{Delta}^t = (1/K) sum Delta_i
        w^{t+1} = w^t - eta_g * bar{Delta}^t
        Resets the buffer/counter and increments the server step counter.
        """
        with torch.no_grad():
            for name in self.global_state:
                if name not in self.buffer_accumulator:
                    continue
                averaged = self.buffer_accumulator[name] / float(self.buffer_size)
                if (
                    self.named_parameters is not None
                    and name not in self.named_parameters
                ) or (
                    self.global_state[name].dtype == torch.int64
                    or self.global_state[name].dtype == torch.int32
                ):
                    # Integer params: plain-average (no server LR applied)
                    self.global_state[name] = averaged.to(
                        self.global_state[name].dtype
                    )
                else:
                    update = self.server_learning_rate * averaged
                    self.global_state[name] = (
                        self.global_state[name].float() - update
                    ).to(self.global_state[name].dtype)

        self.buffer_accumulator = {}
        self.buffer_counter = 0
        self.server_step += 1

    def get_parameters(self, **kwargs) -> Dict:
        """
        Return the current global model parameters as an OrderedDict for
        dispatch to clients.
        """
        if self.global_state is None:
            if self.model is not None:
                return copy.deepcopy(self.model.state_dict())
            else:
                raise ValueError("Model is not provided to the aggregator.")
        return {k: v.clone() for k, v in self.global_state.items()}

    def get_global_step(self) -> int:
        """
        Return the current server step counter t, used by the scheduler to
        track convergence and compute staleness.
        """
        return self.server_step
