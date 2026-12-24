"""Official CIFAR-100 zip loading, reshape, and normalization."""

from __future__ import annotations

import pickle
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CIFAR100_KEYS = {"filenames", "batch_label", "fine_labels", "coarse_labels", "data"}


@dataclass(frozen=True)
class CifarBatch:
    images: np.ndarray
    labels: np.ndarray
    filenames: list[str]
    source: Path

    def __len__(self) -> int:
        return int(self.labels.shape[0])


def _load_cifar_payload(path: Path, inner_name: str | None = None) -> dict:
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if inner_name is None:
                if len(names) != 1:
                    raise ValueError(f"{path} must contain exactly one pickle, found {names}")
                inner_name = names[0]
            if inner_name not in names:
                raise ValueError(f"{path} is missing {inner_name}: {names}")
            with archive.open(inner_name) as handle:
                payload = pickle.load(handle, encoding="latin1")
        return payload
    if path.is_file():
        with path.open("rb") as handle:
            return pickle.load(handle, encoding="latin1")
    raise FileNotFoundError(f"CIFAR-100 source not found: {path}")


def load_cifar100_zip(zip_path: str | Path, inner_name: str | None = None) -> CifarBatch:
    zip_path = Path(zip_path)
    payload = _load_cifar_payload(zip_path, inner_name=inner_name)

    if not isinstance(payload, dict):
        raise TypeError(f"{zip_path} pickle must be a dict")
    missing = CIFAR100_KEYS - set(payload)
    if missing:
        raise KeyError(f"{zip_path} is missing CIFAR-100 keys: {sorted(missing)}")
    if "fine_labels" not in payload:
        raise KeyError("CIFAR-100 labels must come from fine_labels")

    data = np.asarray(payload["data"])
    labels = np.asarray(payload["fine_labels"], dtype=np.int64)
    filenames = [str(name) for name in payload["filenames"]]
    if data.ndim != 2 or data.shape[1] != 3072:
        raise ValueError(f"Expected data shape (N, 3072), got {data.shape}")
    if not (len(data) == len(labels) == len(filenames)):
        raise ValueError("Image, label, and filename counts do not match")

    images = data.reshape(-1, 3, 32, 32).astype(np.float32)
    return CifarBatch(images=images, labels=labels, filenames=filenames, source=zip_path)


def channel_mean_std(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected NCHW images, got {images.shape}")
    images = images.astype(np.float32, copy=False)
    mean = images.mean(axis=(0, 2, 3), dtype=np.float64)
    std = images.std(axis=(0, 2, 3), dtype=np.float64)
    return mean, std


def normalize_images(images: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    images = images.astype(np.float32, copy=False)
    mean = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    return ((images - mean) / (std + 1e-8)).astype(np.float32)


def save_normalization_stats(path: str | Path, mean: np.ndarray, std: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=np.asarray(mean, dtype=np.float64), std=np.asarray(std, dtype=np.float64))


def load_normalization_stats(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    stats = np.load(path)
    return np.asarray(stats["mean"], dtype=np.float64), np.asarray(stats["std"], dtype=np.float64)
