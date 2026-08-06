"""
FedBuff Scheduler – Buffered Asynchronous Scheduling.

Implements the scheduling logic for FedBuff (Nguyen et al., AISTATS 2022).

Clients arrive asynchronously and submit their local model updates.  The
scheduler feeds each update to the ``FedBuffAggregator`` which maintains an
internal buffer of size *K*.  Two possible outcomes:

* **Buffer not yet full** – the aggregator returns ``None``.  The scheduler
  immediately returns the *current* global model to the client so it can
  start a new round of local training without waiting.
* **Buffer full** – the aggregator performs the server model step and returns
  the new global model.  The scheduler returns this updated model.

This mirrors Algorithm 1 in the paper: the server samples a client, sends it
the current model, and when the client returns its update the server
accumulates it.  Every *K* updates the server steps.
"""

import threading
from omegaconf import DictConfig
from appfl.algorithm.scheduler import BaseScheduler
from appfl.algorithm.aggregator import BaseAggregator
from typing import Any, Union, Dict, OrderedDict, Tuple
from appfl.misc.memory_utils import optimize_memory_cleanup


class FedBuffScheduler(BaseScheduler):
    """
    Asynchronous scheduler with buffered aggregation for FedBuff.

    Scheduler-level configuration (``scheduler_kwargs`` in YAML):

    * ``num_clients`` (int) – total number of FL clients.
    * ``same_init_model`` (bool, default True) – block until every client
      has requested the initial model so they all start from the same
      checkpoint.
    """

    def __init__(
        self,
        scheduler_configs: DictConfig,
        aggregator: BaseAggregator,
        logger: Any,
    ):
        super().__init__(scheduler_configs, aggregator, logger)
        self._num_global_epochs: int = 0
        self._access_lock = threading.Lock()
        self.optimize_memory: bool = getattr(
            scheduler_configs, "optimize_memory", True
        )

    def schedule(
        self,
        client_id: Union[int, str],
        local_model: Union[Dict, OrderedDict],
        **kwargs,
    ) -> Union[Dict, OrderedDict, Tuple[Union[Dict, OrderedDict], Dict]]:
        """
        Accept a client update, add it to the aggregator's buffer, and return
        the (possibly updated) global model.

        :param client_id: identifier of the reporting client.
        :param local_model: the local model / pseudo-gradient from the client.
        :param kwargs: forwarded to ``aggregator.aggregate``.
        :return: the current global model (updated if the buffer triggered a
                 server step).
        """
        with self._access_lock:
            result = self.aggregator.aggregate(
                client_id, local_model, **kwargs
            )

            if result is not None:
                # Buffer was full → server stepped → new global model
                self._num_global_epochs += 1
                global_model = result
            else:
                # Buffer still accumulating → return current global model
                global_model = self.aggregator.get_parameters(**kwargs)

            if self.optimize_memory:
                optimize_memory_cleanup(local_model, force_gc=True)

        return global_model

    def get_num_global_epochs(self) -> int:
        """Return how many server-side model updates have been performed."""
        with self._access_lock:
            return self._num_global_epochs
