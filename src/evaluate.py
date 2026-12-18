"""Evaluation over a cached-feature split."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from .utils.metrics import Metrics, compute_metrics


@torch.no_grad()
def predict(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (labels, class probabilities of shape examples x classes)."""
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []

    for image_features, text_features, knowledge, batch_labels in loader:
        logits = model(
            image_features.to(device), text_features.to(device), knowledge.to(device)
        )
        probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
        labels.append(batch_labels.numpy())

    return np.concatenate(labels), np.concatenate(probabilities)


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: tuple[str, ...],
) -> Metrics:
    labels, probabilities = predict(model, loader, device)
    return compute_metrics(labels, probabilities, class_names)
