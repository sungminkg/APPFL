"""
Neural network architectures for FedBuff experiments, packaged for APPFL.
Sent140 LSTM, CelebA CNN, CIFAR-10 CNN from Nguyen et al. AISTATS 2022.
"""
import torch
import torch.nn as nn
from typing import List


class LSTMModel(nn.Module):
    def __init__(self, vocab_size=10000, embed_dim=300, hidden_dim=100,
                 num_layers=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.ReLU(),
            nn.Dropout(p=dropout), nn.Linear(128, 2))

    def forward(self, x):
        embedded = self.embedding(x)
        _, (h_n, _) = self.lstm(embedded)
        return self.fc(h_n[-1])


class CNNModel(nn.Module):
    _DEFAULT_CHANNELS: List[int] = [32, 64, 64, 64]

    def __init__(self, num_classes=2, in_channels=3, dropout=0.1,
                 use_group_norm=False, input_size=32):
        super().__init__()
        channels = list(self._DEFAULT_CHANNELS)
        layers: List[nn.Module] = []
        prev = in_channels
        for out_ch in channels:
            layers.append(nn.Conv2d(prev, out_ch, 3, stride=1, padding=2))
            if use_group_norm:
                layers.append(nn.GroupNorm(min(32, out_ch), out_ch))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2, 2))
            prev = out_ch
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_size, input_size)
            dim = self.features(dummy).view(1, -1).size(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(dim, 128), nn.ReLU(),
            nn.Dropout(p=dropout), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def get_sent140_model(**kwargs):
    return LSTMModel(
        vocab_size=kwargs.get("vocab_size", 10000),
        embed_dim=kwargs.get("embed_dim", 300),
        hidden_dim=kwargs.get("hidden_dim", 100),
        num_layers=kwargs.get("num_layers", 2),
        dropout=kwargs.get("dropout", 0.1),
    )


def get_celeba_model(**kwargs):
    return CNNModel(num_classes=2, in_channels=3, dropout=0.1,
                    use_group_norm=True, input_size=32)


def get_cifar10_model(**kwargs):
    return CNNModel(num_classes=10, in_channels=3, dropout=0.1,
                    use_group_norm=False, input_size=32)
