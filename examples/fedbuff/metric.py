"""Accuracy metric for FedBuff experiments."""
import numpy as np


def accuracy(y_true, y_pred):
    """
    Compute classification accuracy.
    y_true: numpy array of true labels (int)
    y_pred: numpy array of logits or probabilities (batch, num_classes)
    """
    if y_pred.ndim == 2:
        y_pred = np.argmax(y_pred, axis=1)
    return float(np.mean(y_true == y_pred))
