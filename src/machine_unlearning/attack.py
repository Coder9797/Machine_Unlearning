"""Shadow-model membership-inference attack helpers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


ATTACK_THRESHOLD = 0.5
ATTACK_EPOCHS = 100
ATTACK_BATCH_SIZE = 128
ATTACK_LR = 0.001
ATTACK_VAL_FRACTION = 0.10
PHASE5_TPR_MIN = 0.60
PHASE5_TNR_MIN = 0.60


class MembershipAttack(nn.Module):
    def __init__(self, num_classes: int = 100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_classes, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def sorted_posteriors(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    sorted_probs, _ = torch.sort(probs, dim=1, descending=True)
    return sorted_probs


@torch.no_grad()
def collect_sorted_posteriors(
    model: nn.Module,
    images: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    model = model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(images, dtype=np.float32))),
        batch_size=batch_size,
        shuffle=False,
    )
    outputs = []
    for (batch_images,) in loader:
        batch_images = batch_images.to(device=device, dtype=torch.float32)
        logits = model(batch_images)
        outputs.append(sorted_posteriors(logits).cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def stratified_attack_split(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int,
    val_fraction: float = ATTACK_VAL_FRACTION,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []
    for label in (0, 1):
        idx = np.flatnonzero(labels == label)
        idx = rng.permutation(idx)
        n_val = int(round(val_fraction * len(idx)))
        if n_val <= 0 or n_val >= len(idx):
            raise ValueError(f"Attack validation size is invalid for label {label}")
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    train_idx = np.sort(np.concatenate(train_idx))
    val_idx = np.sort(np.concatenate(val_idx))
    if len(np.intersect1d(train_idx, val_idx)) != 0:
        raise AssertionError("Attack train and validation indices overlap")
    return {
        "train_indices": train_idx.astype(np.int64),
        "val_indices": val_idx.astype(np.int64),
        "X_train": features[train_idx],
        "y_train": labels[train_idx],
        "X_val": features[val_idx],
        "y_val": labels[val_idx],
    }


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose a decision threshold on shadow validation data only."""
    y_prob = np.asarray(y_prob, dtype=np.float64)
    candidates = np.unique(np.concatenate([y_prob, np.asarray([0.5], dtype=np.float64)]))
    best_key = None
    best_threshold = 0.5
    for threshold in candidates:
        metrics = binary_metrics(y_true, y_prob, float(threshold))
        key = (
            min(metrics["tpr"], metrics["tnr"]),
            metrics["balanced_accuracy"],
            -abs(float(threshold) - 0.5),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = (np.asarray(y_prob) >= threshold).astype(np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    fnr = fn / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / max(len(y_true), 1)
    balanced_accuracy = 0.5 * (tpr + tnr)
    return {
        "confusion_matrix": {
            "labels": {
                "rows": ["actual_member", "actual_nonmember"],
                "columns": ["predicted_member", "predicted_nonmember"],
            },
            "counts": {
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "tn": tn,
            },
            "table": [[tp, fn], [fp, tn]],
        },
        "tpr": float(tpr),
        "tnr": float(tnr),
        "fnr": float(fnr),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "n_member": int(np.sum(y_true == 1)),
        "n_nonmember": int(np.sum(y_true == 0)),
        "threshold": float(threshold),
    }


def roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    # Mann-Whitney U / rank AUC, ties get half credit.
    total = 0.0
    for score in pos:
        total += np.sum(score > neg) + 0.5 * np.sum(score == neg)
    return float(total / (len(pos) * len(neg)))
