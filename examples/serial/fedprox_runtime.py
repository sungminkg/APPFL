"""
Serial orchestration driver for FedProx (Algorithm 2 in the FedProx paper).

Each round:
  1. Server selects K out of N clients uniformly at random (partial
     participation) and broadcasts the current global model w^t to each
     selected client via `ServerAgent.get_parameters` / `ClientAgent.load_parameters`.
  2. Each selected client runs local proximal optimization
     (`ClientAgent.train`, backed by `FedProxTrainer`) to approximately
     minimize h_k(w; w^t) = F_k(w) + mu/2 ||w - w^t||^2, then returns its
     updated parameters via `ClientAgent.get_parameters`.
  3. The server submits exactly K client updates through
     `ServerAgent.global_update`, which the `SyncScheduler` collects and
     forwards to `FedProxAggregator.aggregate` once all K updates for the
     round have arrived, producing w^{t+1} via uniform 1/K averaging.

`server_agent.server_agent_config.server_configs.num_clients` must be set to
`num_clients_per_round` (K) so that the `SyncScheduler` triggers aggregation
after exactly K client submissions per round, while the full persistent
population of N clients (`client_agents`) is kept separately and sampled
from each round.
"""

import random
from typing import List

from appfl.agent.server import ServerAgent
from appfl.agent.client import ClientAgent


def run_fedprox(
    server_agent: ServerAgent,
    client_agents: List[ClientAgent],
    num_rounds: int,
    num_clients_per_round: int,
) -> None:
    """
    Main FedProx training loop.

    :param server_agent: the `ServerAgent` holding the persistent global
        model and `FedProxAggregator`/`SyncScheduler` state.
    :param client_agents: the full, persistent population of N `ClientAgent`
        instances (only K of which participate in any given round).
    :param num_rounds: total number of communication rounds T.
    :param num_clients_per_round: number of clients K sampled uniformly at
        random (without replacement) from the population each round.
    """
    num_total_clients = len(client_agents)
    assert 0 < num_clients_per_round <= num_total_clients, (
        "num_clients_per_round (K) must be in (0, N]."
    )

    for round_idx in range(num_rounds):
        if server_agent.training_finished():
            break

        # --- Phase 1: server selects K clients and broadcasts w^t ---
        selected_clients = random.sample(client_agents, num_clients_per_round)

        global_model = server_agent.get_parameters(serial_run=True, blocking=True)
        for client_agent in selected_clients:
            client_agent.load_parameters(global_model)

        # --- Phase 2: each selected client runs local proximal optimization ---
        for client_agent in selected_clients:
            client_agent.train()
            local_model = client_agent.get_parameters()

            # --- Phase 3: submit update; server aggregates once K arrive ---
            new_global_model = server_agent.global_update(
                client_id=client_agent.get_id(),
                local_model=local_model,
                blocking=True,
            )

        if server_agent.training_finished():
            break

    return None
