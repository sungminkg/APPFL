import torch
from omegaconf import DictConfig
from typing import Union, Dict, OrderedDict, Any, Optional
from appfl.algorithm.aggregator.fedavg_aggregator import FedAvgAggregator
from appfl.misc.memory_utils import safe_inplace_operation, optimize_memory_cleanup


class FedProxAggregator(FedAvgAggregator):
    """
    Server-side aggregator implementing the FedProx uniform averaging rule:

        w^{t+1} = (1 / K) * sum_{k in S_t} w_k^{t+1}

    This subclasses `FedAvgAggregator` and overrides `compute_steps` to force
    equal (1/K) weighting for every participating client in the current round,
    regardless of local sample sizes (i.e. ignoring `client_weights_mode`).
    The rest of the aggregation pipeline (state initialization, application of
    `self.step` to `self.global_state`, and model synchronization) is reused
    unchanged from `FedAvgAggregator.aggregate`.
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        aggregator_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
    ):
        super().__init__(model=model, aggregator_configs=aggregator_configs, logger=logger)

    def compute_steps(
        self, local_models: Dict[Union[str, int], Union[Dict, OrderedDict]]
    ):
        """
        Compute the pseudo-gradient step for each parameter using uniform
        1/K averaging across the K participating clients, where K is the
        number of entries in `local_models` for this round (the active
        participants selected by the server), overriding the sample-size
        weighted averaging that `FedAvgAggregator.compute_steps` would
        otherwise apply when `client_weights_mode == "sample_size"`.
        """
        num_clients = len(local_models)
        assert num_clients > 0, "No local models provided for aggregation."

        if self.optimize_memory:
            with torch.no_grad():
                for name in self.global_state:
                    if (
                        self.named_parameters is not None
                        and name not in self.named_parameters
                    ) or (
                        self.global_state[name].dtype == torch.int64
                        or self.global_state[name].dtype == torch.int32
                    ):
                        continue
                    self.step[name] = torch.zeros_like(self.global_state[name])

                weight = 1.0 / num_clients
                for _, model in local_models.items():
                    for name in model:
                        if name in self.step:
                            diff = model[name] - self.global_state[name]
                            weighted_diff = diff * weight
                            self.step[name] = safe_inplace_operation(
                                self.step[name], "add", weighted_diff
                            )
                            optimize_memory_cleanup(diff, weighted_diff, force_gc=False)
        else:
            for name in self.global_state:
                if (
                    self.named_parameters is not None
                    and name not in self.named_parameters
                ) or (
                    self.global_state[name].dtype == torch.int64
                    or self.global_state[name].dtype == torch.int32
                ):
                    continue
                self.step[name] = torch.zeros_like(self.global_state[name])

            weight = 1.0 / num_clients
            for _, model in local_models.items():
                for name in model:
                    if name in self.step:
                        self.step[name] += weight * (
                            model[name] - self.global_state[name]
                        )
