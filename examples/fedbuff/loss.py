"""Loss function for FedBuff experiments."""
import torch.nn as nn


class CELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, output, target):
        return self.loss_fn(output, target)
