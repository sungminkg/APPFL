"""
Serial simulation of FedBuff on APPFL.

Reproduces the core FedBuff algorithm (Nguyen et al., AISTATS 2022)
using the APPFL framework with FedBuffAggregator + AsyncScheduler.

Usage:
    python run_fedbuff_serial.py
"""

import os
import sys
import copy
import argparse
import numpy as np
import torch

from omegaconf import OmegaConf

# Ensure the example directory is on sys.path so model/dataset/metric/loss
# files can be imported by APPFL utilities.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from appfl.agent import ServerAgent, ClientAgent
from appfl.config import ServerAgentConfig, ClientAgentConfig


def parse_args():
    p = argparse.ArgumentParser(description="FedBuff serial simulation on APPFL")
    p.add_argument("--server_config", type=str, default=os.path.join(SCRIPT_DIR, "server_fedbuff.yaml"))
    p.add_argument("--num_clients", type=int, default=10)
    p.add_argument("--num_rounds", type=int, default=100)
    p.add_argument("--buffer_size_K", type=int, default=10)
    p.add_argument("--staleness_alpha", type=float, default=0.5)
    p.add_argument("--server_lr", type=float, default=1.0)
    p.add_argument("--server_momentum", type=float, default=0.0)
    p.add_argument("--client_lr", type=float, default=0.01)
    p.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "celeba", "sent140"])
    p.add_argument("--data_dir", type=str, default="./data/cifar10")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load server config
    server_cfg = OmegaConf.load(args.server_config)

    # Override with CLI args
    server_cfg.server_configs.num_clients = args.num_clients
    server_cfg.server_configs.num_global_epochs = args.num_rounds
    server_cfg.server_configs.aggregator_kwargs.buffer_size_K = args.buffer_size_K
    server_cfg.server_configs.aggregator_kwargs.staleness_alpha = args.staleness_alpha
    server_cfg.server_configs.aggregator_kwargs.server_lr = args.server_lr
    server_cfg.server_configs.aggregator_kwargs.server_momentum_param_1 = args.server_momentum
    server_cfg.server_configs.device = args.device
    server_cfg.client_configs.train_configs.device = args.device
    server_cfg.client_configs.train_configs.optim_args.lr = args.client_lr

    # Select model based on dataset
    model_fn_map = {
        "cifar10": "get_cifar10_model",
        "celeba": "get_celeba_model",
        "sent140": "get_sent140_model",
    }
    server_cfg.client_configs.model_configs.model_name = model_fn_map[args.dataset]
    server_cfg.client_configs.model_configs.model_path = os.path.join(SCRIPT_DIR, "model.py")

    # Metric and loss
    server_cfg.client_configs.train_configs.metric_path = os.path.join(SCRIPT_DIR, "metric.py")
    server_cfg.client_configs.train_configs.metric_name = "accuracy"
    server_cfg.client_configs.train_configs.loss_fn_path = os.path.join(SCRIPT_DIR, "loss.py")
    server_cfg.client_configs.train_configs.loss_fn_name = "CELoss"

    # Fix val_data path
    if hasattr(server_cfg.server_configs, "val_data_configs"):
        server_cfg.server_configs.val_data_configs.dataset_path = os.path.join(
            SCRIPT_DIR, "val_dataset.py"
        )

    # Create server agent config
    server_agent_config = ServerAgentConfig(
        server_configs=server_cfg.server_configs,
        client_configs=server_cfg.client_configs,
    )
    server_agent = ServerAgent(server_agent_config=server_agent_config)

    # Create client agents
    client_agents = []
    for i in range(args.num_clients):
        client_cfg = OmegaConf.create({
            "client_id": f"client_{i}",
            "train_configs": OmegaConf.to_container(server_cfg.client_configs.train_configs, resolve=True),
            "model_configs": OmegaConf.to_container(server_cfg.client_configs.model_configs, resolve=True),
            "data_configs": {
                "dataset_path": os.path.join(SCRIPT_DIR, "dataset.py"),
                "dataset_name": "get_cifar10",
                "dataset_kwargs": {
                    "client_id": i,
                    "num_clients": args.num_clients,
                    "alpha": 0.1,
                    "data_dir": args.data_dir,
                    "seed": 0,
                },
            },
        })
        client_agent_config = ClientAgentConfig(**OmegaConf.to_container(client_cfg, resolve=True))
        client_agent = ClientAgent(client_agent_config=client_agent_config)
        client_agents.append(client_agent)

    # Get initial global model
    init_model = server_agent.get_parameters(init_model=True, serial_run=True)

    # Distribute initial model to all clients
    for ca in client_agents:
        ca.load_parameters(copy.deepcopy(init_model))

    # Set sample sizes
    for ca in client_agents:
        server_agent.set_sample_size(ca.get_id(), ca.get_sample_size())

    # Asynchronous simulation loop
    # We simulate asynchronous arrivals by randomly selecting clients
    rng = np.random.RandomState(args.seed)
    total_trips = 0
    max_trips = args.num_rounds * args.buffer_size_K  # total client trips

    print(f"Starting FedBuff simulation: {args.num_clients} clients, "
          f"K={args.buffer_size_K}, {max_trips} total client trips")

    while not server_agent.training_finished() and total_trips < max_trips:
        # Pick a random client
        idx = rng.randint(0, args.num_clients)
        ca = client_agents[idx]

        # Train locally
        ca.train()

        # Get local model
        local_params = ca.get_parameters()
        if isinstance(local_params, tuple):
            local_params = local_params[0]

        # Send to server (async: returns immediately with current global model)
        global_model = server_agent.global_update(
            ca.get_id(), local_params, blocking=False
        )

        # Resolve future if needed
        from concurrent.futures import Future
        if isinstance(global_model, Future):
            global_model = global_model.result()
        if isinstance(global_model, tuple):
            global_model = global_model[0]

        # Load updated global model back to this client
        ca.load_parameters(copy.deepcopy(global_model))

        total_trips += 1

        if total_trips % (args.buffer_size_K * 10) == 0:
            # Periodic server-side validation
            val_result = server_agent.server_validate()
            if val_result is not None:
                val_loss, val_acc = val_result
                print(f"  Trips={total_trips}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
            else:
                print(f"  Trips={total_trips}")

    print(f"Simulation complete after {total_trips} client trips.")

    # Final validation
    val_result = server_agent.server_validate()
    if val_result is not None:
        val_loss, val_acc = val_result
        print(f"Final: Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")

    # Clean up
    for ca in client_agents:
        server_agent.close_connection(ca.get_id())


if __name__ == "__main__":
    main()
