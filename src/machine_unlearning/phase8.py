"""Phase 8: alpha sweep, percentage reporting, and cleanup."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from machine_unlearning.attack import MembershipAttack, binary_metrics, collect_sorted_posteriors
from machine_unlearning.checkpoint import load_checkpoint
from machine_unlearning.config import Config, load_config
from machine_unlearning.data import (
    channel_mean_std,
    load_cifar100_zip,
    load_normalization_stats,
    normalize_images,
)
from machine_unlearning.evaluate import evaluate_accuracy
from machine_unlearning.model import build_cifar_resnet18, pick_device
from machine_unlearning.phase6 import run_phase6
from machine_unlearning.phase7 import _predict_attack_proba
from machine_unlearning.seed import set_seed
from machine_unlearning.splits import load_mia_split, load_split
from machine_unlearning.unlearn import PHASE5_ATTACK_THRESHOLD, file_sha256


ALPHAS = (0.2, 0.4, 0.6, 0.8, 1.0)
SELECTION_RULE = {
    "locked_before_sweep": True,
    "utility": "official test accuracy percentage",
    "deletion": "FNR percentage",
    "score": "0.5 * FNR_percent + 0.5 * test_accuracy_percent",
    "choice": "alpha with the highest score",
}


def _percent(value: float) -> float:
    return float(value)


def _fnr_percent(fnr: float) -> float:
    return float(fnr) * 100.0


def _time_percent(seconds: float, retrain_seconds: float) -> float:
    return 100.0 * float(seconds) / float(retrain_seconds)


def _evaluate_unlearned(
    *,
    checkpoint: Path,
    attack: MembershipAttack,
    threshold: float,
    forget_images: np.ndarray,
    forget_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    nonmember_images: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict:
    model = build_cifar_resnet18(100)
    load_checkpoint(model, checkpoint, map_location=device)
    model = model.to(device)
    model.eval()
    test_eval = evaluate_accuracy(model, test_images, test_labels, device, batch_size=batch_size)
    forget_eval = evaluate_accuracy(
        model, forget_images, forget_labels, device, batch_size=batch_size
    )
    forget_feat = collect_sorted_posteriors(model, forget_images, device, batch_size)
    nonmember_feat = collect_sorted_posteriors(model, nonmember_images, device, batch_size)
    features = np.concatenate([forget_feat, nonmember_feat], axis=0)
    labels = np.concatenate(
        [
            np.ones(len(forget_feat), dtype=np.int64),
            np.zeros(len(nonmember_feat), dtype=np.int64),
        ]
    )
    probs = _predict_attack_proba(attack, features, device)
    mia = binary_metrics(labels, probs, threshold)
    return {
        "test_accuracy_percent": _percent(test_eval["accuracy_percent"]),
        "forget_accuracy_percent": _percent(forget_eval["accuracy_percent"]),
        "fnr": float(mia["fnr"]),
        "fnr_percent": _fnr_percent(mia["fnr"]),
        "tpr_percent": _fnr_percent(mia["tpr"]),
        "tnr_percent": _fnr_percent(mia["tnr"]),
        "mia": mia,
    }


def _save_sweep_plot(path: Path, rows: list[dict]) -> None:
    fig, axis = plt.subplots(figsize=(6.4, 4.6))
    xs = [row["test_accuracy_percent"] for row in rows]
    ys = [row["fnr_percent"] for row in rows]
    axis.plot(xs, ys, marker="o")
    offsets = {
        0.2: (-28, 8),
        0.4: (6, -12),
        0.6: (6, 4),
        0.8: (6, -12),
        1.0: (6, 4),
    }
    for row in rows:
        axis.annotate(
            f"α={row['alpha']:.1f}",
            (row["test_accuracy_percent"], row["fnr_percent"]),
            textcoords="offset points",
            xytext=offsets.get(row["alpha"], (6, 4)),
        )
    axis.set_xlabel("Test accuracy (%)")
    axis.set_ylabel("FNR (%)")
    axis.set_title("Phase 8: FNR vs test accuracy")
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _write_kaggle_steps(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "# Kaggle run steps",
                "",
                "1. Create or reuse the private dataset `adi271/machine-unlearning-cifar100` with `train.zip`, `test.zip`, the Design A splits, and the Phase 4 normalization stats.",
                "2. Create a GPU notebook and attach that dataset.",
                "3. Set `KAGGLE_MODE=1` and point `DATA_TRAIN_ZIP`, `DATA_TEST_ZIP`, and `ARTIFACTS_DIR` at the Kaggle input/working directories.",
                "4. Run Phase 4 on the Kaggle GPU. Record the GPU name with every timed training job.",
                "5. Copy the saved checkpoints, splits, stats, metrics, and `timing_log.json` back into the local `artifacts/` folder.",
                "6. Later evaluation phases can run locally if CUDA is unavailable.",
                "",
            ]
        )
        + "\n"
    )


def run_phase8(config: Config | None = None) -> dict:
    config = config or load_config()
    set_seed(config.seed)
    device = pick_device(config.device)

    config.metrics_dir.mkdir(parents=True, exist_ok=True)
    rule_path = config.metrics_dir / "phase8_selection_rule.json"
    rule_path.write_text(json.dumps(SELECTION_RULE, indent=2) + "\n")

    attack_ckpt = config.checkpoints_dir / "mia_attack.pt"
    init_ckpt = config.checkpoints_dir / "M_init.pt"
    phase6_g = config.checkpoints_dir / "unlearned_G.pt"
    attack_hash_before = file_sha256(attack_ckpt)
    init_hash_before = file_sha256(init_ckpt)
    phase6_g_hash_before = file_sha256(phase6_g)

    phase5 = json.loads((config.metrics_dir / "phase5_mia_original.json").read_text())
    threshold = float(phase5["decision_threshold"])
    if abs(threshold - PHASE5_ATTACK_THRESHOLD) > 1e-12:
        raise AssertionError("Phase 8 must reuse the saved Phase 5 threshold")

    train = load_cifar100_zip(config.train_zip, inner_name="train")
    test = load_cifar100_zip(config.test_zip, inner_name="test")
    split = load_split(config.split_path)
    mia_split = load_mia_split(config.mia_split_path)
    target_mean, target_std = load_normalization_stats(config.target_stats_path)
    from machine_unlearning.splits import load_val_split

    expected_mean, expected_std = channel_mean_std(
        train.images[load_val_split(config.val_split_path)["D_t_train"]]
    )
    if not np.allclose(target_mean, expected_mean) or not np.allclose(target_std, expected_std):
        raise AssertionError("Phase 8 must use D_t_train normalization")

    forget_images = normalize_images(train.images[split["D_f"]], target_mean, target_std)
    test_images = normalize_images(test.images, target_mean, target_std)
    nonmember_images = normalize_images(
        test.images[mia_split["D_nonmember_mia"]], target_mean, target_std
    )

    attack = MembershipAttack(config.num_classes).to(device)
    load_checkpoint(attack, attack_ckpt, map_location=device)
    attack.eval()

    timing_log = json.loads((config.metrics_dir / "timing_log.json").read_text())
    retrain_job = next(
        job for job in timing_log["jobs"] if job["job_name"] == "phase4_M_retrain_scratch_training"
    )
    retrain_seconds = float(retrain_job["total_seconds"])
    phase6_summary = json.loads((config.metrics_dir / "phase6_unlearning.json").read_text())

    rows = []
    for alpha in ALPHAS:
        alpha_tag = f"{alpha:.1f}"
        generator_path = config.checkpoints_dir / f"unlearned_G_alpha_{alpha_tag}.pt"
        critic_path = config.checkpoints_dir / f"unlearn_critic_alpha_{alpha_tag}.pt"
        history_path = config.metrics_dir / f"phase8_alpha_{alpha_tag}_history.json"
        config_path = config.metrics_dir / f"phase8_alpha_{alpha_tag}_config.json"

        if abs(alpha - 0.6) < 1e-12:
            generator_path.write_bytes(phase6_g.read_bytes())
            critic_src = config.checkpoints_dir / "unlearn_critic.pt"
            if critic_src.exists():
                critic_path.write_bytes(critic_src.read_bytes())
            timing = phase6_summary["timing"]
            reused_phase6 = True
        else:
            result = run_phase6(
                config,
                alpha=alpha,
                generator_path=generator_path,
                critic_path=critic_path,
                job_name=f"phase8_unlearning_alpha_{alpha_tag}",
                write_canonical_summary=False,
                history_path=history_path,
                config_path=config_path,
                log_prefix=f"phase8_alpha_{alpha_tag}",
            )
            timing = result["timing"]
            reused_phase6 = False

        metrics = _evaluate_unlearned(
            checkpoint=generator_path,
            attack=attack,
            threshold=threshold,
            forget_images=forget_images,
            forget_labels=train.labels[split["D_f"]],
            test_images=test_images,
            test_labels=test.labels,
            nonmember_images=nonmember_images,
            device=device,
            batch_size=config.batch_size,
        )
        time_percent = _time_percent(timing["total_seconds"], retrain_seconds)
        score = 0.5 * metrics["fnr_percent"] + 0.5 * metrics["test_accuracy_percent"]
        row = {
            "alpha": alpha,
            "reused_phase6_checkpoint": reused_phase6,
            "checkpoint": str(generator_path),
            "test_accuracy_percent": metrics["test_accuracy_percent"],
            "forget_accuracy_percent": metrics["forget_accuracy_percent"],
            "fnr_percent": metrics["fnr_percent"],
            "tpr_percent": metrics["tpr_percent"],
            "tnr_percent": metrics["tnr_percent"],
            "unlearning_time_percent_of_retrain": time_percent,
            "unlearning_seconds": timing["total_seconds"],
            "score": score,
            "timing": timing,
            "mia": metrics["mia"],
        }
        rows.append(row)
        print(
            f"phase8 alpha={alpha:.1f} "
            f"test={metrics['test_accuracy_percent']:.2f}% "
            f"forget={metrics['forget_accuracy_percent']:.2f}% "
            f"FNR={metrics['fnr_percent']:.2f}% "
            f"time={time_percent:.2f}% of retrain "
            f"score={score:.2f}",
            flush=True,
        )

    chosen = max(rows, key=lambda row: (row["score"], row["fnr_percent"], row["test_accuracy_percent"]))
    figure_path = config.artifacts_dir / "figures" / "phase8_fnr_vs_test_accuracy.png"
    _save_sweep_plot(figure_path, rows)

    if file_sha256(attack_ckpt) != attack_hash_before:
        raise AssertionError("Phase 5 attack checkpoint changed during Phase 8")
    if file_sha256(init_ckpt) != init_hash_before:
        raise AssertionError("M_init checkpoint changed during Phase 8")
    if file_sha256(phase6_g) != phase6_g_hash_before:
        raise AssertionError("Phase 6 unlearned_G.pt changed during Phase 8")

    kaggle_path = config.metrics_dir / "phase8_kaggle_run_steps.md"
    _write_kaggle_steps(kaggle_path)
    note_path = config.metrics_dir / "phase8_results.md"
    summary = {
        "phase": 8,
        "alphas": list(ALPHAS),
        "selection_rule": SELECTION_RULE,
        "attack_threshold": threshold,
        "retrain_seconds": retrain_seconds,
        "retrain_hardware": retrain_job["hardware_name"],
        "rows": rows,
        "chosen_alpha": chosen["alpha"],
        "chosen_score": chosen["score"],
        "figure_path": str(figure_path),
        "kaggle_steps_path": str(kaggle_path),
        "results_note": str(note_path),
        "reporting": {
            "accuracy": "percentage",
            "time": "percentage of retrain-from-scratch time",
            "fnr": "percentage",
        },
    }
    note_path.write_text(_results_note(summary))
    summary_path = config.metrics_dir / "phase8_alpha_sweep.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    summary["summary_path"] = str(summary_path)
    return summary


def _results_note(summary: dict) -> str:
    lines = [
        "# Phase 8 results",
        "",
        "Alpha sweep for WGAN-GP unlearning. Accuracy, FNR, and time are reported as percentages.",
        "Time is the unlearning wall time as a percentage of retrain-from-scratch time.",
        "",
        "| α | Test accuracy | Forget accuracy | FNR | Unlearning time | Score |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| {row['alpha']:.1f} | {row['test_accuracy_percent']:.2f}% | "
            f"{row['forget_accuracy_percent']:.2f}% | {row['fnr_percent']:.2f}% | "
            f"{row['unlearning_time_percent_of_retrain']:.2f}% | {row['score']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"Chosen operating point: α = {summary['chosen_alpha']:.1f} "
            f"with score {summary['chosen_score']:.2f}.",
            f"Selection rule: {summary['selection_rule']['score']}.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    result = run_phase8()
    print(f"chosen_alpha={result['chosen_alpha']}")
    print(f"Wrote {result['summary_path']}")
