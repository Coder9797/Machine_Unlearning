import json
from pathlib import Path

import numpy as np
import pytest
import torch

from machine_unlearning.checkpoint import load_checkpoint
from machine_unlearning.config import load_config
from machine_unlearning.data import load_normalization_stats
from machine_unlearning.model import build_cifar_resnet18
from machine_unlearning.splits import (
    assert_val_split_invariants,
    create_val_indices,
    load_split,
    load_val_split,
)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def summary(config):
    path = config.metrics_dir / "phase4_training_summary.json"
    if not path.exists():
        pytest.fail("Phase 4 summary is missing; training has not completed")
    payload = json.loads(path.read_text())
    if payload.get("run") != "scratch_val10":
        pytest.fail("Phase 4 val-accuracy training has not completed")
    return payload


def test_val_split_invariants(config):
    split = load_split(config.split_path)
    if config.val_split_path.exists():
        val_split = load_val_split(config.val_split_path)
    else:
        val_split = create_val_indices(split, config.seed)
    assert_val_split_invariants(split, val_split)
    assert np.isin(split["D_f"], val_split["D_t_train"]).all()
    assert len(np.intersect1d(split["D_f"], val_split["D_t_val"])) == 0
    recreated = create_val_indices(split, config.seed)
    for key in ("D_t_train", "D_t_val", "D_in_train", "D_in_val", "D_r_train", "D_r_val"):
        assert np.array_equal(val_split[key], recreated[key])


def test_phase4_epoch_budget(config, summary):
    expected = {"M_init": 100, "M_shadow": 100, "M_retrain": 100}
    assert summary["epochs"] == expected
    assert summary["checkpoint_metric"] == "val_accuracy"
    for name, epochs in expected.items():
        assert summary["models"][name]["epochs"] == epochs
        assert summary["models"][name]["timing"]["number_of_epochs"] == epochs
        history = json.loads((config.metrics_dir / f"phase4_{name}_history.json").read_text())
        assert len(history) == epochs
        assert "val_accuracy_percent" in history[-1]


def test_three_checkpoints_exist_and_load(config, summary):
    for name in ("M_init", "M_shadow", "M_retrain"):
        path = Path(summary["models"][name]["checkpoint_path"])
        assert path.exists()
        model = build_cifar_resnet18(100)
        load_checkpoint(model, path)
        assert model.fc.out_features == 100
        dummy = torch.zeros(1, 3, 32, 32)
        assert model(dummy).shape == (1, 100)


def test_retrain_uses_own_normalization_stats(config, summary):
    assert config.retrain_stats_path.exists()
    retrain_mean, retrain_std = load_normalization_stats(config.retrain_stats_path)
    target_mean, target_std = load_normalization_stats(config.target_stats_path)
    for array in (retrain_mean, retrain_std):
        assert array.shape == (3,)
        assert np.isfinite(array).all()
    assert np.all(retrain_std > 0)
    assert not np.allclose(retrain_mean, target_mean)
    assert Path(summary["normalization"]["M_retrain"]).name == "normalization_retrain.npz"
    assert summary["resumed_from"]["M_retrain"] is None
    assert summary["resumed_from"]["M_init"] is None
    assert summary["resumed_from"]["M_shadow"] is None


def test_metrics_and_timing_are_saved(config, summary):
    timing_log = json.loads((config.metrics_dir / "timing_log.json").read_text())
    job_names = {job["job_name"] for job in timing_log["jobs"]}
    expected_jobs = {
        "phase4_M_init_scratch_training": 100,
        "phase4_M_shadow_scratch_training": 100,
        "phase4_M_retrain_scratch_training": 100,
    }
    for job_name, epochs in expected_jobs.items():
        assert job_name in job_names
        job = next(item for item in timing_log["jobs"] if item["job_name"] == job_name)
        assert job["total_seconds"] > 0
        assert job["number_of_epochs"] == epochs
        assert len(job["per_epoch_seconds"]) == epochs
        assert job["average_seconds_per_epoch"] > 0
        assert job["hardware_name"]
        assert job["start_timestamp"]
        assert job["end_timestamp"]
        assert str(job["device"]).startswith("cuda")


def test_reported_accuracies_and_sample_counts(summary):
    expected_n = {"M_init": 22500, "M_shadow": 18000, "M_retrain": 22050}
    expected_val = {"M_init": 2500, "M_shadow": 2000, "M_retrain": 2450}
    for name, n_train in expected_n.items():
        model = summary["models"][name]
        assert model["n_train"] == n_train
        assert model["n_val"] == expected_val[name]
        assert 0.0 <= model["test_accuracy_percent"] <= 100.0
        assert 0.0 <= model["final_train_accuracy_percent"] <= 100.0
        assert 0.0 <= model["final_val_accuracy_percent"] <= 100.0
        assert model["timing"]["number_of_training_samples"] == n_train


def test_target_forget_membership_is_true(config, summary):
    split = load_split(config.split_path)
    val_split = load_val_split(config.val_split_path)
    assert summary["forget_membership"]["all_forget_samples_in_D_t"] is True
    assert summary["forget_membership"]["all_forget_samples_in_M_init_train"] is True
    assert np.isin(split["D_f"], split["D_t"]).all()
    assert np.isin(split["D_f"], val_split["D_t_train"]).all()
    assert len(split["D_f"]) == 500
    assert len(np.intersect1d(split["D_f"], split["D_r"])) == 0
    assert len(np.intersect1d(split["D_f"], val_split["D_t_val"])) == 0


def test_target_shows_train_test_gap(summary):
    target = summary["models"]["M_init"]
    assert target["final_train_accuracy_percent"] >= 90.0
    assert target["train_test_gap_percent"] >= 10.0


def test_phase5_was_not_started(config, summary):
    assert summary["phase5_started"] is False
    assert not (config.metrics_dir / "phase5_mia_original.json").exists()
    assert not (config.checkpoints_dir / "mia_attack.pt").exists()
