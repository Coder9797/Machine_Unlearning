import json
from pathlib import Path

import numpy as np
import pytest
import torch

from machine_unlearning.checkpoint import load_checkpoint
from machine_unlearning.config import load_config
from machine_unlearning.data import load_cifar100_zip
from machine_unlearning.model import build_cifar_resnet18
from machine_unlearning.splits import (
    assert_unlearn_split_invariants,
    create_unlearn_indices,
    load_mia_split,
    load_split,
    load_unlearn_split,
    load_val_split,
)
from machine_unlearning.unlearn import (
    PHASE5_ATTACK_THRESHOLD,
    PosteriorCritic,
    file_sha256,
    mean_sorted_posterior_l2,
)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def summary(config):
    path = config.metrics_dir / "phase6_unlearning.json"
    if not path.exists():
        pytest.fail("Phase 6 summary is missing; unlearning has not completed")
    return json.loads(path.read_text())


def test_unlearn_split_membership_and_separation(config):
    split = load_split(config.split_path)
    val_split = load_val_split(config.val_split_path)
    mia_split = load_mia_split(config.mia_split_path)
    test = load_cifar100_zip(config.test_zip, inner_name="test")
    assert config.unlearn_split_path.exists()
    unlearn_split = load_unlearn_split(config.unlearn_split_path)
    assert_unlearn_split_invariants(split, val_split, unlearn_split, mia_split)
    recreated = create_unlearn_indices(split, val_split, config.seed)
    for key in (
        "D_nonmember_unlearn",
        "D_unlearn_ref_train",
        "D_unlearn_ref_eval",
        "D_retain_ce",
    ):
        assert np.array_equal(unlearn_split[key], recreated[key])
    assert np.isin(split["D_f"], val_split["D_t_train"]).all()
    assert len(np.intersect1d(val_split["D_t_val"], val_split["D_t_train"])) == 0
    assert mia_split["D_nonmember_mia"].max() < len(test)
    assert "D_nonmember_mia" not in unlearn_split


def test_distance_metric_was_locked(config, summary):
    locked = json.loads((config.metrics_dir / "phase6_distance_metric.json").read_text())
    assert locked["locked_before_training"] is True
    assert locked["name"] == "l2_mean_sorted_posterior"
    assert locked["reference_split"] == "D_unlearn_ref_eval"
    assert summary["distance_metric"]["name"] == locked["name"]


def test_posterior_distance_helper():
    forget = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]], dtype=np.float32)
    reference = np.array([[0.4, 0.3, 0.3], [0.5, 0.3, 0.2]], dtype=np.float32)
    distance = mean_sorted_posterior_l2(forget, reference)
    assert distance > 0.0


def test_unlearned_checkpoint_reloads(config, summary):
    path = Path(summary["generator_checkpoint"])
    assert path.exists()
    model = build_cifar_resnet18(100)
    load_checkpoint(model, path)
    logits = model(torch.zeros(1, 3, 32, 32))
    assert logits.shape == (1, 100)
    critic = PosteriorCritic(100)
    load_checkpoint(critic, summary["critic_checkpoint"])
    scores = critic(torch.zeros(2, 100))
    assert scores.shape == (2,)


def test_m_init_and_phase5_attack_unchanged(config, summary):
    assert summary["m_init_unchanged"] is True
    assert summary["phase5_attack_unchanged"] is True
    assert file_sha256(config.checkpoints_dir / "M_init.pt") == summary["m_init_sha256_after"]
    assert file_sha256(config.checkpoints_dir / "mia_attack.pt") == summary["phase5_attack_sha256_after"]
    phase5 = json.loads((config.metrics_dir / "phase5_mia_original.json").read_text())
    assert abs(phase5["decision_threshold"] - PHASE5_ATTACK_THRESHOLD) < 1e-12
    assert abs(summary["phase5_attack_threshold"] - PHASE5_ATTACK_THRESHOLD) < 1e-12


def test_posterior_distance_decreased(summary):
    assert summary["distance_metric"]["locked_before_training"] is True
    assert summary["posterior_distance_after"] < summary["posterior_distance_before"]
    assert summary["posterior_distance_decreased"] is True


def test_test_accuracy_and_timing_saved(config, summary):
    assert 0.0 <= summary["init_test_accuracy_percent"] <= 100.0
    assert 0.0 <= summary["unlearned_test_accuracy_percent"] <= 100.0
    timing = summary["timing"]
    config_record = json.loads((config.metrics_dir / "phase6_unlearn_config.json").read_text())
    history = json.loads((config.metrics_dir / "phase6_unlearn_history.json").read_text())
    assert timing["job_name"] == "phase6_wgan_gp_unlearning"
    assert timing["total_seconds"] > 0
    assert timing["number_of_epochs"] == config_record["epochs"]
    assert len(timing["per_epoch_seconds"]) == config_record["epochs"]
    assert len(history) == config_record["epochs"]
    for key in (
        "critic_loss",
        "gradient_penalty",
        "generator_adv_loss",
        "retain_cross_entropy",
        "posterior_distance",
        "test_accuracy_percent",
        "seconds",
    ):
        assert key in history[-1]
    log = json.loads((config.metrics_dir / "timing_log.json").read_text())
    job_names = {job["job_name"] for job in log["jobs"]}
    assert "phase6_wgan_gp_unlearning" in job_names
    assert config_record["mia_holdout_used_for_training"] is False
    assert summary["membership"]["D_nonmember_mia_used_for_training"] is False


def test_phase7_was_not_started(config, summary):
    assert summary["phase7_started"] is False
    assert not (config.metrics_dir / "phase7_comparison.json").exists()
