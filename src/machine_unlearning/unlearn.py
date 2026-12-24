"""WGAN-GP posterior unlearning helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from machine_unlearning.attack import sorted_posteriors


UNLEARN_EPOCHS = 30
UNLEARN_BATCH_SIZE = 64
UNLEARN_LR = 1e-4
PHASE5_ATTACK_THRESHOLD = 0.5780748128890991


class PosteriorCritic(nn.Module):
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


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_module(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def gradient_penalty(
    critic: PosteriorCritic,
    real_features: torch.Tensor,
    fake_features: torch.Tensor,
) -> torch.Tensor:
    batch_size = real_features.size(0)
    epsilon = torch.rand(batch_size, 1, device=real_features.device, dtype=real_features.dtype)
    interpolates = epsilon * real_features + (1.0 - epsilon) * fake_features
    interpolates = interpolates.requires_grad_(True)
    scores = critic(interpolates)
    gradients = torch.autograd.grad(
        outputs=scores,
        inputs=interpolates,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradient_norm = gradients.reshape(batch_size, -1).norm(2, dim=1)
    return ((gradient_norm - 1.0) ** 2).mean()


@torch.no_grad()
def collect_sorted_posterior_matrix(
    model: nn.Module,
    images: np.ndarray,
    device: torch.device,
    batch_size: int = UNLEARN_BATCH_SIZE,
) -> np.ndarray:
    model = model.to(device)
    model.eval()
    outputs = []
    tensor = torch.from_numpy(np.asarray(images, dtype=np.float32))
    for start in range(0, len(tensor), batch_size):
        batch = tensor[start : start + batch_size].to(device=device, dtype=torch.float32)
        outputs.append(sorted_posteriors(model(batch)).cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def mean_sorted_posterior_l2(forget_features: np.ndarray, reference_features: np.ndarray) -> float:
    forget_mean = np.asarray(forget_features, dtype=np.float64).mean(axis=0)
    reference_mean = np.asarray(reference_features, dtype=np.float64).mean(axis=0)
    return float(np.linalg.norm(forget_mean - reference_mean, ord=2))


class CyclingIndexLoader:
    def __init__(self, n_items: int, batch_size: int, seed: int):
        if n_items <= 0:
            raise ValueError("Cycling loader needs at least one item")
        self.n_items = n_items
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(n_items)
        self.cursor = 0

    def next_indices(self, batch_size: int | None = None) -> np.ndarray:
        batch_size = self.batch_size if batch_size is None else batch_size
        collected = []
        while len(collected) < batch_size:
            if self.cursor >= self.n_items:
                self.order = self.rng.permutation(self.n_items)
                self.cursor = 0
            take = min(batch_size - len(collected), self.n_items - self.cursor)
            collected.extend(self.order[self.cursor : self.cursor + take].tolist())
            self.cursor += take
        return np.asarray(collected, dtype=np.int64)
