import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from machine_unlearning.checkpoint import load_checkpoint, save_checkpoint
from machine_unlearning.config import load_config
from machine_unlearning.data import (
    channel_mean_std,
    load_cifar100_zip,
    normalize_images,
)
from machine_unlearning.evaluate import evaluate_accuracy
from machine_unlearning.model import build_cifar_resnet18, pick_device
from machine_unlearning.seed import set_seed


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def train_batch(config):
    return load_cifar100_zip(config.train_zip, inner_name="train")


@pytest.fixture(scope="module")
def test_batch(config):
    return load_cifar100_zip(config.test_zip, inner_name="test")


def test_train_loader_contract(train_batch):
    assert len(train_batch) == 50000
    assert train_batch.images.shape == (50000, 3, 32, 32)
    assert train_batch.images.dtype == np.float32
    assert train_batch.labels.shape == (50000,)
    assert train_batch.labels.min() == 0
    assert train_batch.labels.max() == 99
    assert len(np.unique(train_batch.labels)) == 100
    assert train_batch.filenames[0] == "bos_taurus_s_000507.png"


def test_test_loader_contract(test_batch):
    assert len(test_batch) == 10000
    assert test_batch.images.shape == (10000, 3, 32, 32)
    assert test_batch.labels.min() == 0
    assert test_batch.labels.max() == 99
    assert len(np.unique(test_batch.labels)) == 100
    assert test_batch.filenames[0] == "volcano_s_000012.png"


def test_loader_rejects_labels_key_instead_of_fine_labels(tmp_path):
    payload = {
        "filenames": ["a.png"],
        "batch_label": "testing",
        "labels": [1],
        "coarse_labels": [0],
        "data": np.zeros((1, 3072), dtype=np.uint8),
    }
    zip_path = tmp_path / "bad.zip"
    pickle_path = tmp_path / "bad"
    pickle_path.write_bytes(pickle.dumps(payload))
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.write(pickle_path, arcname="bad")
    with pytest.raises(KeyError, match="fine_labels"):
        load_cifar100_zip(zip_path)


def test_normalization_uses_float32_and_epsilon():
    images = np.arange(2 * 3 * 32 * 32, dtype=np.float32).reshape(2, 3, 32, 32)
    mean, std = channel_mean_std(images)
    normed = normalize_images(images, mean, std)
    assert mean.shape == (3,)
    assert std.shape == (3,)
    assert normed.dtype == np.float32
    assert np.isfinite(normed).all()


def test_model_architecture_matches_spec():
    model = build_cifar_resnet18(num_classes=100)
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert model.conv1.padding == (1, 1)
    assert isinstance(model.maxpool, torch.nn.Identity)
    assert model.layer4[0].conv1.stride == (1, 1)
    assert model.fc.out_features == 100
    dummy = torch.zeros(2, 3, 32, 32)
    logits = model(dummy)
    assert logits.shape == (2, 100)


def test_checkpoint_roundtrip(tmp_path):
    set_seed(42)
    model = build_cifar_resnet18(100)
    path = save_checkpoint(model, tmp_path / "roundtrip.pt")
    restored = build_cifar_resnet18(100)
    load_checkpoint(restored, path)
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])


def test_existing_checkpoint_loads_without_label_remap(config):
    model = build_cifar_resnet18(config.num_classes)
    load_checkpoint(model, config.existing_checkpoint)
    assert model.fc.out_features == 100
    assert tuple(model.fc.weight.shape) == (100, 512)


def test_existing_checkpoint_evaluates_official_test_without_remap(config, test_batch):
    from machine_unlearning.data import load_cifar100_zip, normalize_images, channel_mean_std

    train_batch = load_cifar100_zip(config.train_zip, inner_name="train")
    mean, std = channel_mean_std(train_batch.images)
    images = normalize_images(test_batch.images, mean, std)
    labels = test_batch.labels.copy()
    assert labels.min() == 0 and labels.max() == 99

    model = build_cifar_resnet18(100)
    load_checkpoint(model, config.existing_checkpoint)
    device = pick_device(config.device)
    result = evaluate_accuracy(model, images, labels, device, batch_size=config.batch_size)
    assert result["total"] == 10000
    assert 60.0 <= result["accuracy_percent"] <= 90.0
    # Phase 1 recorded 71.47% with the same full-train normalization.
    assert abs(result["accuracy_percent"] - 71.47) < 0.05


def test_seed_control_is_reproducible():
    set_seed(42)
    a = torch.randn(4)
    set_seed(42)
    b = torch.randn(4)
    assert torch.equal(a, b)
