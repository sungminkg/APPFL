"""Accuracy metric for FedProx experiments."""
import numpy as np


def accuracy(y_true, y_pred):
    """Compute classification accuracy from raw logits/probabilities."""
    if len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    return float(np.mean(y_true == y_pred))
