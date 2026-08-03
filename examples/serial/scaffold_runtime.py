"""
Serial simulation of SCAFFOLD (Stochastic Controlled Averaging for Federated Learning).

This runtime handles partial client participation by sampling `clients_per_round`
clients per round uniformly without replacement from the total population of N clients.
SyncScheduler.num_clients is set to `clients_per_round` (the active count) so that
aggregation triggers after receiving exactly that many submissions each round.

The server aggregator's get_parameters() returns a (params, metadata) tuple containing
the global model and the server control variate c. This metadata is forwarded to each
active client's load_parameters() so clients can apply SCAFFOLD drift correction.
The aggregator config receives total num_clients N for the (|S|/N) scaling factor
in the server control variate update.
"""

import random
import argparse
from omegaconf import OmegaConf
from appfl.agent import ClientAgent, ServerAgent


def run_scaffold(
    server_config_path: str,
    client_config_path: str,
    num_clients: int = 10,
    clients_per_round: int = 10,
):
    """
    Run SCAFFOLD in serial mode with (optional) partial participation.

    Args:
        server_config_path: Path to server YAML config.
        client_config_path: Path to base client YAML config.
        num_clients: Total number of clients (N).
        clients_per_round: Number of active clients per round (|S|).
    """
    # --- Server setup ---
    server_agent_config = OmegaConf.load(server_config_path)
    # Set num_clients to clients_per_round so SyncScheduler triggers correctly
    server_agent_config.server_configs.num_clients = clients_per_round

    # Pass total num_clients N to aggregator config for (|S|/N) scaling
    if not OmegaConf.is_missing(server_agent_config, "server_configs.aggregator_kwargs"):
        server_agent_config.server_configs.aggregator_kwargs.num_clients_total = num_clients
    else:
        server_agent_config.server_configs.aggregator_kwargs = OmegaConf.create(
            {"num_clients_total": num_clients}
        )

    server_agent = ServerAgent(server_agent_config=server_agent_config)

    # --- Client setup ---
    client_agent_configs = [
        OmegaConf.load(client_config_path) for _ in range(num_clients)
    ]
    for i in range(num_clients):
        client_agent_configs[i].client_id = f"Client{i + 1}"
        client_agent_configs[i].data_configs.dataset_kwargs.num_clients = num_clients
        client_agent_configs[i].data_configs.dataset_kwargs.client_id = i
        client_agent_configs[i].data_configs.dataset_kwargs.visualization = (
            True if i == 0 else False
        )

    client_agents = [
        ClientAgent(client_agent_config=client_agent_configs[i])
        for i in range(num_clients)
    ]

    # Get additional client configurations from the server
    client_config_from_server = server_agent.get_client_configs()
    for client_agent in client_agents:
        client_agent.load_config(client_config_from_server)

    # Load initial global model and server control variate from the server
    # get_parameters returns (params_dict, metadata_dict) for SCAFFOLD
    init_global_model = server_agent.get_parameters(serial_run=True)
    for client_agent in client_agents:
        client_agent.load_parameters(init_global_model)

    # [Optional] Set number of local data to the server
    for i in range(num_clients):
        sample_size = client_agents[i].get_sample_size()
        server_agent.set_sample_size(
            client_id=client_agents[i].get_id(), sample_size=sample_size
        )

    # --- Training loop with partial participation ---
    all_client_indices = list(range(num_clients))

    while not server_agent.training_finished():
        # Sample active clients uniformly without replacement
        active_indices = random.sample(all_client_indices, clients_per_round)
        active_clients = [client_agents[i] for i in active_indices]

        # Get global model + server control variate metadata from server
        global_params_and_meta = server_agent.get_parameters(serial_run=True)

        # Distribute to active clients (tuple with server_control_variate)
        for client_agent in active_clients:
            client_agent.load_parameters(global_params_and_meta)

        new_global_models = []
        for client_agent in active_clients:
            # Client local training
            client_agent.train()
            local_model = client_agent.get_parameters()
            # SCAFFOLD trainer returns (delta_dict, val_results) or just delta_dict
            if isinstance(local_model, tuple):
                local_model, metadata = local_model[0], local_model[1]
            else:
                metadata = {}
            # "Send" local deltas (delta_y_i + __scaffold_dc__ delta_c_i) to server
            new_global_model_future = server_agent.global_update(
                client_id=client_agent.get_id(),
                local_model=local_model,
                blocking=False,
                **metadata,
            )
            new_global_models.append(new_global_model_future)

        # After aggregation, distribute the updated global model + control variate
        # to ALL clients so all have updated parameters for next round
        updated_global = server_agent.get_parameters(serial_run=True)
        for client_agent in client_agents:
            client_agent.load_parameters(updated_global)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--server_config",
        type=str,
        default="./resources/configs/mnist/server_fedavg.yaml",
    )
    argparser.add_argument(
        "--client_config",
        type=str,
        default="./resources/configs/mnist/client_1.yaml",
    )
    argparser.add_argument("--num_clients", type=int, default=10)
    argparser.add_argument("--clients_per_round", type=int, default=10)
    args = argparser.parse_args()

    run_scaffold(
        server_config_path=args.server_config,
        client_config_path=args.client_config,
        num_clients=args.num_clients,
        clients_per_round=args.clients_per_round,
    )
