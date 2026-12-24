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
    path = config.metrics_dir / "phase7_comparison.json"
    if not path.exists():
        pytest.fail("Phase 7 summary is missing; final comparison has not completed")
    return json.loads(path.read_text())


def test_phase7_reuses_saved_attack(config, summary):
    phase5 = json.loads((config.metrics_dir / "phase5_mia_original.json").read_text())
    assert summary["attack_retrained"] is False
    assert abs(summary["attack_threshold"] - PHASE5_ATTACK_THRESHOLD) < 1e-12
    assert abs(phase5["decision_threshold"] - PHASE5_ATTACK_THRESHOLD) < 1e-12
    phase6 = json.loads((config.metrics_dir / "phase6_unlearning.json").read_text())
    assert file_sha256(config.checkpoints_dir / "mia_attack.pt") == phase6["phase5_attack_sha256_after"]


def test_three_models_have_required_metrics(summary):
    for name in ("M_init", "G", "M_retrain"):
        model = summary["models"][name]
        assert 0.0 <= model["test_accuracy_percent"] <= 100.0
        assert 0.0 <= model["forget_accuracy_percent"] <= 100.0
        assert 0.0 <= model["forget_mean_max_posterior"] <= 1.0
        mia = model["mia"]
        counts = mia["confusion_matrix"]["counts"]
        assert counts["tp"] + counts["fn"] == 500
        assert counts["fp"] + counts["tn"] == 500
        assert abs(mia["fnr"] - (1.0 - mia["tpr"])) < 1e-12
        assert mia["threshold"] == summary["attack_threshold"]
        assert Path(model["figure_path"]).exists()
        assert model["runtime_seconds"] > 0
        assert model["runtime_hardware"]


def test_timing_table_and_retrain_comparison(config, summary):
    table = summary["timing_table"]
    for key in (
        "M_init_training",
        "M_shadow_training",
        "M_retrain_training",
        "attack_training",
        "unlearning",
    ):
        assert table[key]["total_seconds"] > 0
        assert table[key]["human_readable_duration"]
        assert table[key]["hardware_name"]
    comparison = table["unlearning_vs_retrain"]
    assert comparison["unlearning_seconds"] == table["unlearning"]["total_seconds"]
    assert comparison["retrain_seconds"] == table["M_retrain_training"]["total_seconds"]
    log = json.loads((config.metrics_dir / "timing_log.json").read_text())
    job_names = {job["job_name"] for job in log["jobs"]}
    assert "phase6_wgan_gp_unlearning" in job_names
    assert "phase4_M_retrain_scratch_training" in job_names


def test_results_note_and_figures_saved(config, summary):
    note = Path(summary["results_note"])
    assert note.exists()
    text = note.read_text()
    assert "Phase 7 results" in text
    assert "`M_init`" in text and "`G`" in text and "`M_retrain`" in text
    for path in summary["figures"].values():
        assert Path(path).exists()
    assert (config.metrics_dir / "phase7_comparison.json").exists()


def test_phase8_was_not_started(config, summary):
    assert summary["phase8_started"] is False
    assert not (config.metrics_dir / "phase8_alpha_sweep.json").exists()
