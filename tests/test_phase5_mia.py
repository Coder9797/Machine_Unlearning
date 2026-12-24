import json
from pathlib import Path

import numpy as np
import pytest
import torch

from machine_unlearning.attack import (
    MembershipAttack,
    PHASE5_TNR_MIN,
    PHASE5_TPR_MIN,
    binary_metrics,
    select_threshold,
    sorted_posteriors,
)
from machine_unlearning.checkpoint import load_checkpoint
from machine_unlearning.config import load_config
from machine_unlearning.data import load_cifar100_zip
from machine_unlearning.splits import (
    assert_mia_split_invariants,
    create_mia_indices,
    load_mia_split,
    load_split,
    load_val_split,
)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def summary(config):
    path = config.metrics_dir / "phase5_mia_original.json"
    if not path.exists():
        pytest.fail("Phase 5 summary is missing; membership inference has not completed")
    return json.loads(path.read_text())


def test_sorted_posterior_features_are_descending():
    logits = torch.tensor([[0.1, 2.0, -1.0, 0.5]], dtype=torch.float32)
    features = sorted_posteriors(logits)
    assert features.shape == (1, 4)
    assert torch.all(features[0, :-1] >= features[0, 1:])
    assert torch.isclose(features.sum(), torch.tensor(1.0), atol=1e-6)


def test_confusion_matrix_convention():
    y_true = np.array([1, 1, 0, 0])
    y_prob = np.array([0.9, 0.1, 0.8, 0.2])
    metrics = binary_metrics(y_true, y_prob, 0.5)
    counts = metrics["confusion_matrix"]["counts"]
    assert counts == {"tp": 1, "fn": 1, "fp": 1, "tn": 1}
    assert metrics["tpr"] == 0.5
    assert metrics["tnr"] == 0.5
    assert metrics["fnr"] == 0.5


def test_threshold_is_chosen_from_validation_scores():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.4, 0.7, 0.3, 0.2])
    threshold = select_threshold(y_true, y_prob)
    metrics = binary_metrics(y_true, y_prob, threshold)
    assert metrics["tpr"] >= 0.6
    assert metrics["tnr"] >= 0.6


def test_mia_split_is_saved_and_covers_test(config):
    test = load_cifar100_zip(config.test_zip, inner_name="test")
    assert config.mia_split_path.exists()
    mia_split = load_mia_split(config.mia_split_path)
    assert_mia_split_invariants(mia_split, len(test), config)
    recreated = create_mia_indices(len(test), config)
    assert np.array_equal(mia_split["D_nonmember_mia"], recreated["D_nonmember_mia"])
    train_split = load_split(config.split_path)
    assert "D_nonmember_mia" not in train_split


def test_shadow_and_target_membership_sets(config, summary):
    split = load_split(config.split_path)
    val_split = load_val_split(config.val_split_path)
    mia_split = load_mia_split(config.mia_split_path)
    assert summary["membership"]["D_shadow_in"] == "D_in_train"
    assert summary["membership"]["n_shadow_in"] == len(val_split["D_in_train"]) == 18000
    assert len(val_split["D_in_val"]) == 2000
    assert summary["membership"]["n_shadow_out"] == len(split["D_out"])
    assert summary["membership"]["n_forget"] == 500
    assert summary["membership"]["n_nonmember_mia"] == 500
    assert np.isin(split["D_f"], val_split["D_t_train"]).all()
    assert len(np.intersect1d(val_split["D_in_train"], split["D_t"])) == 0
    assert len(np.intersect1d(split["D_out"], split["D_t"])) == 0
    assert len(np.intersect1d(val_split["D_in_train"], split["D_out"])) == 0
    assert mia_split["D_nonmember_mia"].max() < 10000
    assert summary["membership"]["target_eval_excluded_from_attack_training"] is True
    assert summary["membership"]["attack_train_val_disjoint"] is True


def test_attack_checkpoint_reloads(config, summary):
    path = Path(summary["checkpoint_path"])
    assert path.exists()
    model = MembershipAttack(100)
    load_checkpoint(model, path)
    logits = model(torch.zeros(2, 100))
    assert logits.shape == (2,)


def test_attack_config_and_history_saved(config, summary):
    config_record = json.loads((config.metrics_dir / "phase5_attack_config.json").read_text())
    history = json.loads((config.metrics_dir / "phase5_attack_history.json").read_text())
    assert 0.0 < config_record["threshold"] < 1.0
    assert "shadow attack-validation" in config_record["threshold_selection"]
    assert "not tuned on target evaluation" in config_record["threshold_selection"]
    assert config_record["exit_criterion"]["locked_before_target_evaluation"] is True
    assert len(history) == config_record["epochs"]
    assert summary["attack_validation"]["n_member"] > 0
    assert summary["attack_validation"]["n_nonmember"] > 0


def test_target_metrics_and_confusion_matrix(summary):
    target = summary["target_evaluation"]
    counts = target["confusion_matrix"]["counts"]
    assert counts["tp"] + counts["fn"] == 500
    assert counts["fp"] + counts["tn"] == 500
    assert target["n_member"] == 500
    assert target["n_nonmember"] == 500
    assert 0.0 <= target["tpr"] <= 1.0
    assert 0.0 <= target["tnr"] <= 1.0
    assert abs(target["fnr"] - (1.0 - target["tpr"])) < 1e-12
    assert target["threshold"] == summary["decision_threshold"]
    assert target["threshold"] == summary["attack_validation"]["threshold"]
    labels = target["confusion_matrix"]["labels"]
    assert labels["rows"] == ["actual_member", "actual_nonmember"]
    assert labels["columns"] == ["predicted_member", "predicted_nonmember"]


def test_attack_training_time_saved(config, summary):
    timing = summary["timing"]
    assert timing["job_name"] == "phase5_mia_attack_training"
    assert timing["total_seconds"] > 0
    config_record = json.loads((config.metrics_dir / "phase5_attack_config.json").read_text())
    assert timing["number_of_epochs"] == config_record["epochs"]
    assert timing["number_of_epochs"] == 100
    assert len(timing["per_epoch_seconds"]) == 100
    log = json.loads((config.metrics_dir / "timing_log.json").read_text())
    job_names = {job["job_name"] for job in log["jobs"]}
    assert "phase5_mia_attack_training" in job_names


def test_exit_criterion_was_predefined_and_checked(config, summary):
    locked = json.loads((config.metrics_dir / "phase5_exit_criterion.json").read_text())
    assert locked["locked_before_target_evaluation"] is True
    assert locked["tpr_min"] == PHASE5_TPR_MIN
    assert locked["tnr_min"] == PHASE5_TNR_MIN
    assert "shadow attack-validation" in locked["threshold_selection"]
    criterion = summary["exit_criterion"]
    assert criterion["tpr_min"] == PHASE5_TPR_MIN
    assert criterion["tnr_min"] == PHASE5_TNR_MIN
    target = summary["target_evaluation"]
    expected = target["tpr"] >= PHASE5_TPR_MIN and target["tnr"] >= PHASE5_TNR_MIN
    assert criterion["passed"] is expected
    if not expected:
        pytest.fail(
            "Phase 5 attack did not meet the predefined TPR/TNR criterion: "
            f"TPR={target['tpr']:.4f} TNR={target['tnr']:.4f}"
        )


def test_phase6_was_not_started(config, summary):
    assert summary["phase6_started"] is False
    assert not (config.checkpoints_dir / "unlearned_G.pt").exists()
    assert not (config.metrics_dir / "phase6_unlearning.json").exists()
