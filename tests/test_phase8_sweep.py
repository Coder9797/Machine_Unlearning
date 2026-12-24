import json
from pathlib import Path

import pytest

from machine_unlearning.config import load_config
from machine_unlearning.unlearn import PHASE5_ATTACK_THRESHOLD, file_sha256


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def summary(config):
    path = config.metrics_dir / "phase8_alpha_sweep.json"
    if not path.exists():
        pytest.fail("Phase 8 summary is missing; the alpha sweep has not completed")
    return json.loads(path.read_text())


def test_selection_rule_was_locked(config, summary):
    locked = json.loads((config.metrics_dir / "phase8_selection_rule.json").read_text())
    assert locked["locked_before_sweep"] is True
    assert locked["score"] == summary["selection_rule"]["score"]


def test_sweep_covers_required_alphas(summary):
    assert summary["alphas"] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert [row["alpha"] for row in summary["rows"]] == [0.2, 0.4, 0.6, 0.8, 1.0]
    for row in summary["rows"]:
        assert 0.0 <= row["test_accuracy_percent"] <= 100.0
        assert 0.0 <= row["forget_accuracy_percent"] <= 100.0
        assert 0.0 <= row["fnr_percent"] <= 100.0
        assert row["unlearning_time_percent_of_retrain"] > 0.0
        assert Path(row["checkpoint"]).exists()
        expected = 0.5 * row["fnr_percent"] + 0.5 * row["test_accuracy_percent"]
        assert abs(row["score"] - expected) < 1e-9


def test_chosen_alpha_matches_locked_rule(summary):
    chosen = max(
        summary["rows"],
        key=lambda row: (row["score"], row["fnr_percent"], row["test_accuracy_percent"]),
    )
    assert summary["chosen_alpha"] == chosen["alpha"]
    assert abs(summary["chosen_score"] - chosen["score"]) < 1e-9


def test_percentage_reporting_and_artifacts(config, summary):
    assert summary["reporting"]["accuracy"] == "percentage"
    assert summary["reporting"]["time"] == "percentage of retrain-from-scratch time"
    assert Path(summary["figure_path"]).exists()
    note = Path(summary["results_note"]).read_text()
    assert "Test accuracy" in note
    assert "%" in note
    assert Path(summary["kaggle_steps_path"]).exists()
    assert abs(summary["attack_threshold"] - PHASE5_ATTACK_THRESHOLD) < 1e-12
    phase6 = json.loads((config.metrics_dir / "phase6_unlearning.json").read_text())
    assert file_sha256(config.checkpoints_dir / "mia_attack.pt") == phase6["phase5_attack_sha256_after"]
    assert file_sha256(config.checkpoints_dir / "M_init.pt") == phase6["m_init_sha256_after"]
    assert (config.checkpoints_dir / "unlearned_G.pt").exists()


def test_requirements_are_pinned():
    text = Path("requirements.txt").read_text()
    assert "numpy==" in text
    assert "torch==" in text
    assert "pytest==" in text
