"""
Serial simulation of FedProx federated learning using the APPFL framework.

This script reproduces the FedProx paper experiments by running a serial
(single-process) FL simulation. It replaces the custom training loop from the
original repository with the APPFL ServerAgent / ClientAgent APIs.

Usage examples:
  # Run FedProx on Synthetic(1,1) with mu=1.0 and 30 clients (paper default)
  python run_serial.py \\
      --server_config ./configs/synthetic_1_1/server_fedprox.yaml \\
      --client_config ./configs/synthetic_1_1/client.yaml \\
      --num_clients 30

  # Run FedProx on MNIST with mu=1.0 and 10 clients
  python run_serial.py \\
      --server_config ./configs/mnist/server_fedprox.yaml \\
      --client_config ./configs/mnist/client.yaml \\
      --num_clients 10

  # Run FedAvg baseline (mu=0) on Synthetic(1,1)
  python run_serial.py \\
      --server_config ./configs/synthetic_1_1/server_fedprox.yaml \\
      --client_config ./configs/synthetic_1_1/client.yaml \\
      --num_clients 30 \\
      --mu 0.0
"""

import argparse
from omegaconf import OmegaConf
from appfl.agent import ClientAgent, ServerAgent


def main():
    parser = argparse.ArgumentParser(description="FedProx serial simulation on APPFL")
    parser.add_argument(
        "--server_config",
        type=str,
        default="./configs/synthetic_1_1/server_fedprox.yaml",
        help="Path to server YAML config",
    )
    parser.add_argument(
        "--client_config",
        type=str,
        default="./configs/synthetic_1_1/client.yaml",
        help="Path to base client YAML config",
    )
    parser.add_argument(
        "--num_clients",
        type=int,
        default=30,
        help="Number of federated clients",
    )
    parser.add_argument(
        "--mu",
        type=float,
        default=None,
        help="Override proximal term coefficient mu (default: use config value)",
    )
    args = parser.parse_args()

    # ----------------------------------------------------------------
    # 1. Load server config and set number of clients
    # ----------------------------------------------------------------
    server_agent_config = OmegaConf.load(args.server_config)
    server_agent_config.server_configs.num_clients = args.num_clients

    # Override mu if requested from CLI
    if args.mu is not None:
        server_agent_config.client_configs.train_configs.mu = args.mu

    # ----------------------------------------------------------------
    # 2. Create server agent
    # ----------------------------------------------------------------
    server_agent = ServerAgent(server_agent_config=server_agent_config)

    # ----------------------------------------------------------------
    # 3. Prepare per-client configs
    # ----------------------------------------------------------------
    client_agent_configs = [
        OmegaConf.load(args.client_config) for _ in range(args.num_clients)
    ]
    for i in range(args.num_clients):
        client_agent_configs[i].client_id = f"Client{i + 1}"
        client_agent_configs[i].data_configs.dataset_kwargs.num_clients = args.num_clients
        client_agent_configs[i].data_configs.dataset_kwargs.client_id = i

    # ----------------------------------------------------------------
    # 4. Create client agents
    # ----------------------------------------------------------------
    client_agents = [
        ClientAgent(client_agent_config=client_agent_configs[i])
        for i in range(args.num_clients)
    ]

    # ----------------------------------------------------------------
    # 5. Distribute server configs and initial global model
    # ----------------------------------------------------------------
    client_config_from_server = server_agent.get_client_configs()
    for client_agent in client_agents:
        client_agent.load_config(client_config_from_server)

    init_global_model = server_agent.get_parameters(serial_run=True)
    for client_agent in client_agents:
        client_agent.load_parameters(init_global_model)

    # Report sample sizes so the aggregator can weight correctly
    for i in range(args.num_clients):
        sample_size = client_agents[i].get_sample_size()
        server_agent.set_sample_size(
            client_id=client_agents[i].get_id(), sample_size=sample_size
        )

    # ----------------------------------------------------------------
    # 6. Federated training loop
    # ----------------------------------------------------------------
    round_num = 0
    while not server_agent.training_finished():
        round_num += 1
        new_global_models = []
        for client_agent in client_agents:
            # Local training (FedProx proximal term is inside the trainer)
            client_agent.train()
            local_model = client_agent.get_parameters()
            if isinstance(local_model, tuple):
                local_model, metadata = local_model[0], local_model[1]
            else:
                metadata = {}

            # Send local model to server; get Future for new global model
            new_global_model_future = server_agent.global_update(
                client_id=client_agent.get_id(),
                local_model=local_model,
                blocking=False,
                **metadata,
            )
            new_global_models.append(new_global_model_future)

        # Distribute the new global model to all clients
        for client_agent, new_global_model_future in zip(
            client_agents, new_global_models
        ):
            client_agent.load_parameters(new_global_model_future.result())

    print(f"\nTraining complete after {round_num} rounds.")


if __name__ == "__main__":
    main()
