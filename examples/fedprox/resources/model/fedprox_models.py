"""
Neural network models for FedProx experiments.
Ported from the FedProx paper repository to work with the APPFL framework.

Models:
  - LogisticRegression: For Synthetic, MNIST, FEMNIST datasets
  - CharLSTM: For Shakespeare next-character prediction
  - SentLSTM: For Sent140 binary sentiment classification
"""

from typing import Optional
import torch
import torch.nn as nn


class LogisticRegression(nn.Module):
    """Multinomial logistic regression (single linear layer)."""

    def __init__(self, input_dim: int = 784, num_classes: int = 10) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class CharLSTM(nn.Module):
    """Two-layer LSTM for Shakespeare next-character prediction."""

    def __init__(
        self,
        vocab_size: int = 80,
        embedding_dim: int = 8,
        hidden_dim: int = 100,
        num_classes: int = 80,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        return self.fc(lstm_out[:, -1, :])


class SentLSTM(nn.Module):
    """Two-layer LSTM for Sent140 binary sentiment classification."""

    def __init__(
        self,
        vocab_size: int = 10000,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_classes: int = 2,
        num_layers: int = 2,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = False
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        return self.fc(lstm_out[:, -1, :])
