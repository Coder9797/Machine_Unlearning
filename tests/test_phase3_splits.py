import json

import numpy as np
import pytest

from machine_unlearning.config import load_config
from machine_unlearning.data import load_cifar100_zip, load_normalization_stats
from machine_unlearning.phase3 import run_phase3
from machine_unlearning.splits import (
    assert_split_invariants,
    create_design_a_indices,
    load_split,
)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def train_batch(config):
    return load_cifar100_zip(config.train_zip, inner_name="train")


@pytest.fixture(scope="module")
def phase3_summary(config):
    return run_phase3(config)


def test_split_sizes_and_invariants(config, train_batch, phase3_summary):
    split = load_split(config.split_path)
    assert_split_invariants(split, len(train_batch), config)
    assert phase3_summary["sizes"]["D_t"] == 25000
    assert phase3_summary["sizes"]["D_shadow"] == 25000
    assert phase3_summary["sizes"]["D_in"] == 20000
    assert phase3_summary["sizes"]["D_out"] == 5000
    assert phase3_summary["sizes"]["D_f"] == 500
    assert phase3_summary["sizes"]["D_r"] == 24500


def test_reload_reproduces_same_indices(config, train_batch):
    first = create_design_a_indices(len(train_batch), config)
    second = create_design_a_indices(len(train_batch), config)
    saved = load_split(config.split_path)
    for key in ("D_t", "D_shadow", "D_in", "D_out", "D_f", "D_r"):
        assert np.array_equal(first[key], second[key])
        assert np.array_equal(first[key], saved[key])


def test_target_and_shadow_cover_train_and_are_disjoint(config, train_batch):
    split = load_split(config.split_path)
    assert len(np.intersect1d(split["D_t"], split["D_shadow"])) == 0
    covered = np.union1d(split["D_t"], split["D_shadow"])
    assert np.array_equal(covered, np.arange(len(train_batch)))


def test_forget_set_is_subset_of_target(config):
    split = load_split(config.split_path)
    assert np.isin(split["D_f"], split["D_t"]).all()
    assert len(np.intersect1d(split["D_f"], split["D_r"])) == 0


def test_class_coverage_on_main_splits(config, train_batch, phase3_summary):
    for key in ("D_t", "D_shadow", "D_in", "D_r"):
        assert phase3_summary["class_coverage"][key]["n_classes"] == 100
        labels = train_batch.labels[load_split(config.split_path)[key]]
        assert labels.min() >= 0 and labels.max() <= 99


def test_normalization_stats_saved(config):
    target_mean, target_std = load_normalization_stats(config.target_stats_path)
    shadow_mean, shadow_std = load_normalization_stats(config.shadow_stats_path)
    for array in (target_mean, target_std, shadow_mean, shadow_std):
        assert array.shape == (3,)
        assert np.isfinite(array).all()
    assert np.all(target_std > 0)
    assert np.all(shadow_std > 0)


def test_phase3_does_not_use_official_test_data(config, phase3_summary):
    split = load_split(config.split_path)
    assert phase3_summary["official_test_used"] is False
    assert "D_test" not in split
    assert "D_nonmember_mia" not in split
    summary_path = config.metrics_dir / "phase3_split_summary.json"
    saved = json.loads(summary_path.read_text())
    assert saved["official_test_used"] is False
    assert saved["invariants"]["official_test_unused"] is True


def test_split_indices_are_not_test_set_indices(config):
    split = load_split(config.split_path)
    # Train indices are in 0..49999; official test has only 10000 images.
    assert split["D_t"].max() < 50000
    assert split["n_train"] == 50000
