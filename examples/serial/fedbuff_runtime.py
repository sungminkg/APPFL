"""
Serial orchestration driver simulating FedBuff's asynchronous client-server
workflow (Algorithm 1 / Algorithm 2 of the FedBuff paper) on a single
process.

The full client population is created once with persistent identity. The
main loop then repeatedly:
  1. samples one available client (uniformly at random, simulating
     asynchronous arrival),
  2. dispatches the current global model to that client via
     `ServerAgent.get_parameters()`,
  3. runs Q steps of local SGD via `ClientAgent.train()` and retrieves the
     pseudo-gradient delta via `ClientAgent.get_parameters()`,
  4. submits the delta to the server via `ServerAgent.global_update()`,
     which forwards it through the `FedBuffScheduler` to the
     `FedBuffAggregator`. The aggregator buffers the delta and performs a
     server model update once K updates have accumulated.

The loop continues until `num_server_steps` server updates (buffer-fills)
have completed.
"""

import random
from collections import OrderedDict
from typing import List, Optional

from appfl.agent import ServerAgent, ClientAgent
from appfl.config import ServerAgentConfig, ClientAgentConfig


def run_fedbuff(
    server_agent_config: ServerAgentConfig,
    client_agent_configs: List[ClientAgentConfig],
    num_server_steps: int = 100,
    seed: Optional[int] = None,
) -> OrderedDict:
    """
    Main entry point for serial FedBuff simulation.

    :param server_agent_config: server-side configuration, including the
        `FedBuffAggregator` / `FedBuffScheduler` wiring under
        `server_configs`.
    :param client_agent_configs: one configuration per client in the
        persistent client population.
    :param num_server_steps: number of server update steps T (i.e. number
        of buffer-fills) to run before terminating the simulation.
    :param seed: optional random seed for deterministic client sampling.
    :return: the final trained global model parameters (OrderedDict).
    """
    if seed is not None:
        random.seed(seed)

    # `server_configs.num_global_epochs` gates `ServerAgent.training_finished()`,
    # which compares it against `FedBuffScheduler.get_num_global_epochs()`
    # (the aggregator's completed server-step counter).
    server_agent_config.server_configs.num_global_epochs = num_server_steps

    server_agent = ServerAgent(server_agent_config=server_agent_config)

    # Create the full persistent client population.
    client_agents = [
        ClientAgent(client_agent_config=config) for config in client_agent_configs
    ]
    client_ids = [client_agent.get_id() for client_agent in client_agents]

    global_model = None
    while not server_agent.training_finished():
        # Sample one available client asynchronously (uniform random choice
        # over the full persistent population, simulating a client becoming
        # available at this point in time).
        idx = random.randrange(len(client_agents))
        client_agent = client_agents[idx]
        client_id = client_ids[idx]

        # 1. Server dispatch: send the current global model to the client.
        dispatched_model = server_agent.get_parameters(
            client_id=client_id, serial_run=True, blocking=True
        )
        client_agent.load_parameters(dispatched_model)

        # 2. Client local training: Q steps of local SGD.
        client_agent.train()
        local_model = client_agent.get_parameters()

        # 3. Client submits its pseudo-gradient update; the server buffers
        #    it and performs a model update once K updates have arrived.
        global_model = server_agent.global_update(
            client_id=client_id, local_model=local_model, blocking=True
        )
        if isinstance(global_model, tuple):
            global_model = global_model[0]

    if global_model is None:
        global_model = server_agent.get_parameters(blocking=True)
        if isinstance(global_model, tuple):
            global_model = global_model[0]

    return global_model
