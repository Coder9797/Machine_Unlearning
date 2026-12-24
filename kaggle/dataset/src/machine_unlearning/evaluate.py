"""Accuracy evaluation for CIFAR-100 classifiers."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def evaluate_accuracy(
    model: nn.Module,
    images: torch.Tensor | "np.ndarray",
    labels: torch.Tensor | "np.ndarray",
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, float | int]:
    import numpy as np

    if not torch.is_tensor(images):
        images = torch.from_numpy(np.asarray(images, dtype=np.float32))
    if not torch.is_tensor(labels):
        labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))

    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=False,
    )
    model = model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_images, batch_labels in loader:
            batch_images = batch_images.to(device=device, dtype=torch.float32)
            batch_labels = batch_labels.to(device)
            logits = model(batch_images)
            preds = logits.argmax(dim=1)
            correct += int((preds == batch_labels).sum().item())
            total += int(batch_labels.size(0))

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    accuracy = 100.0 * correct / total if total else 0.0
    return {"correct": correct, "total": total, "accuracy_percent": accuracy}
