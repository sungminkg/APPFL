import threading
from omegaconf import DictConfig
from concurrent.futures import Future
from appfl.algorithm.scheduler import BaseScheduler
from appfl.algorithm.aggregator import BaseAggregator
from typing import Any, Union, Dict, OrderedDict, Tuple


class FedBuffScheduler(BaseScheduler):
    """
    FedBuff scheduler: receives individual asynchronous client updates via
    `schedule()` and forwards each to the `FedBuffAggregator`. Tracks the
    number of completed server update steps (global epochs) based on the
    aggregator's `get_global_step()` counter. Provides `get_parameters()` to
    dispatch the current global model to clients.

    Clients arrive asynchronously (no synchronization barrier); the server
    simply forwards whatever arrives to the aggregator, which internally
    manages the K-sized buffer and triggers a server model update once the
    buffer is full. Records each client's submission timestamp (server step
    at dispatch time) for staleness tracking.
    """

    def __init__(
        self, scheduler_configs: DictConfig, aggregator: BaseAggregator, logger: Any
    ):
        super().__init__(scheduler_configs, aggregator, logger)
        self._access_lock = threading.Lock()
        # client_id -> server step at which the client last received the
        # global model; used to compute staleness on submission.
        self._dispatch_step: Dict[Union[str, int], int] = {}

    def schedule(
        self,
        client_id: Union[int, str],
        local_model: Union[Dict, OrderedDict],
        **kwargs,
    ) -> Union[Dict, OrderedDict, Tuple[Union[Dict, OrderedDict], Dict]]:
        """
        Receives a single client update (pseudo-gradient delta) and forwards
        it to the aggregator's `aggregate()` method. Computes the client's
        staleness as the number of server steps that have elapsed since the
        client last received the global model, and passes it through to the
        aggregator via `kwargs['staleness']`.

        :param client_id: unique identifier of the submitting client.
        :param local_model: the client's pseudo-gradient delta.
        :return: the updated global model state dict.
        """
        with self._access_lock:
            dispatch_step = self._dispatch_step.get(client_id, 0)
            current_step = self.aggregator.get_global_step()
            staleness = max(0, current_step - dispatch_step)
            kwargs["staleness"] = kwargs.get("staleness", staleness)
            global_model = self.aggregator.aggregate(client_id, local_model, **kwargs)
        return global_model

    def get_parameters(
        self, **kwargs
    ) -> Union[Future, Dict, OrderedDict, Tuple[Union[Dict, OrderedDict], Dict]]:
        """
        Returns current global model parameters by delegating to
        `aggregator.get_parameters()`. Records the server step at which each
        client is dispatched the global model, for later staleness
        computation.
        """
        client_id = kwargs.get("client_id", None)
        with self._access_lock:
            if client_id is not None:
                self._dispatch_step[client_id] = self.aggregator.get_global_step()
        return self.aggregator.get_parameters(**kwargs)

    def get_num_global_epochs(self) -> int:
        """
        Returns the number of completed server update steps (global epochs)
        from the aggregator's step counter, used for convergence checking.
        """
        with self._access_lock:
            return self.aggregator.get_global_step()
