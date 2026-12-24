"""Checkpoint save and load helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def save_checkpoint(model: nn.Module, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> nn.Module:
    state = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(state)
    return model
