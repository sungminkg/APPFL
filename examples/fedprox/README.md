# FedProx on APPFL

This example reproduces the [FedProx paper](https://arxiv.org/abs/1812.06127)
experiments using the **APPFL** federated learning framework.

## Structure

```
examples/fedprox/
├── run_serial.py                        # Main serial FL simulation script
├── configs/
│   ├── synthetic_1_1/
│   │   ├── server_fedprox.yaml          # Server config (Synthetic α=1,β=1)
│   │   └── client.yaml                  # Client config template
│   └── mnist/
│       ├── server_fedprox.yaml          # Server config (MNIST)
│       └── client.yaml                  # Client config template
└── resources/
    ├── model/fedprox_models.py          # LogisticRegression, CharLSTM, SentLSTM
    ├── trainer/fedprox_trainer.py       # FedProxTrainer (proximal term)
    ├── dataset/
    │   ├── synthetic_dataset.py         # Synthetic data generator
    │   └── mnist_dataset.py             # MNIST non-IID partitioner
    ├── loss/celoss.py                   # Cross-entropy loss
    └── metric/acc.py                    # Accuracy metric
```

## How it maps to the original repository

| Original File     | APPFL Equivalent                              |
|--------------------|-----------------------------------------------|
| `models.py`        | `resources/model/fedprox_models.py`           |
| `fed_trainer.py`   | `resources/trainer/fedprox_trainer.py` + APPFL `SyncScheduler` + `FedAvgAggregator` |
| `data_utils.py`    | `resources/dataset/synthetic_dataset.py`, `mnist_dataset.py` |
| `evaluation.py`    | APPFL's built-in validation in `VanillaTrainer` |
| `config.py/yaml`   | `configs/*/server_fedprox.yaml` + `client.yaml` |
| `main.py`          | `run_serial.py`                               |

### Key design decisions

1. **FedProxTrainer** extends APPFL's `VanillaTrainer`. The only override is
   `_train_batch()`, which adds `mu/2 * ||w - w^t||^2` to the loss before
   `backward()`. The global reference `w^t` is captured in `load_parameters()`.

2. **FedAvg is a special case**: set `mu: 0.0` in the server config (or pass
   `--mu 0.0` on the command line) and FedProxTrainer reduces to FedAvg.

3. **Aggregation** uses APPFL's built-in `FedAvgAggregator` with
   `client_weights_mode: sample_size` for weighted averaging by dataset size.

4. **Datasets** are provided as APPFL-compatible loader functions that return
   `(train_dataset, val_dataset)` per client. Each client calls the function
   with its own `client_id`.

## Quick start

```bash
cd examples/fedprox

# FedProx on Synthetic(1,1) — 30 clients, mu=1.0, 200 rounds
python run_serial.py \
    --server_config ./configs/synthetic_1_1/server_fedprox.yaml \
    --client_config ./configs/synthetic_1_1/client.yaml \
    --num_clients 30

# FedAvg baseline (mu=0)
python run_serial.py \
    --server_config ./configs/synthetic_1_1/server_fedprox.yaml \
    --client_config ./configs/synthetic_1_1/client.yaml \
    --num_clients 30 \
    --mu 0.0

# FedProx on MNIST — 10 clients, mu=1.0
python run_serial.py \
    --server_config ./configs/mnist/server_fedprox.yaml \
    --client_config ./configs/mnist/client.yaml \
    --num_clients 10
```

## Reproducing specific paper figures

- **Figure 1 (systems heterogeneity)**: Run with `--mu 0.0` (FedAvg) and
  `--mu 1.0` (FedProx) on each dataset and compare training loss curves.
- **Figure 2 (statistical heterogeneity)**: Use the synthetic configs with
  different `alpha`/`beta` values in the client config.
- **Figure 3 (adaptive mu)**: Implement adaptive mu scheduling on top of
  FedProxTrainer by adjusting `mu` between rounds in `run_serial.py`.
