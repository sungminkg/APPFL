# FedBuff on APPFL

This example reproduces the FedBuff algorithm from:

> Nguyen et al., "Federated Learning with Buffered Asynchronous Aggregation", AISTATS 2022.

## Structure

- `model.py` — LSTM (Sent140) and CNN (CelebA/CIFAR-10) architectures
- `dataset.py` — CIFAR-10 data loading with Dirichlet non-IID partition
- `loss.py` — Cross-entropy loss wrapper
- `metric.py` — Classification accuracy metric
- `server_fedbuff.yaml` — Server-side APPFL configuration
- `client_fedbuff.yaml` — Client-side APPFL configuration
- `run_fedbuff_serial.py` — Serial simulation entry point

## Key Components

### FedBuffAggregator

A new APPFL aggregator (`appfl.algorithm.aggregator.FedBuffAggregator`) that
implements the buffered asynchronous aggregation from Algorithm 1 of the paper:

1. Collects K client updates in a buffer
2. Applies staleness weighting `s(τ) = 1/(1+τ)^α`
3. Averages the K scaled deltas
4. Applies server-side momentum (optional)
5. Updates the global model with server learning rate η_g

### Mapping to APPFL

| FedBuff Concept | APPFL Component |
|---|---|
| Buffered async aggregation | `FedBuffAggregator` (new) |
| Async scheduling | `AsyncScheduler` |
| Local SGD training | `VanillaTrainer` |
| FedProx proximal term | `FedProxTrainer` |
| Synchronous baselines | `FedAvgAggregator` + `SyncScheduler` |
| FedAvgM momentum | `FedAvgMAggregator` + `SyncScheduler` |
| FedAsync | `FedAsyncAggregator` + `AsyncScheduler` |

## Usage

```bash
# Default CIFAR-10 with 10 clients, K=10
python run_fedbuff_serial.py

# Custom settings
python run_fedbuff_serial.py \
    --num_clients 20 \
    --buffer_size_K 5 \
    --server_lr 1.0 \
    --client_lr 0.01 \
    --num_rounds 200 \
    --device cuda
```
