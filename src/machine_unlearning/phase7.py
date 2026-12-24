"""Phase 7: compare original, unlearned, and retrained models."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from machine_unlearning.attack import (
    ATTACK_BATCH_SIZE,
    MembershipAttack,
    binary_metrics,
    collect_sorted_posteriors,
    roc_auc,
)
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
from machine_unlearning.seed import set_seed
from machine_unlearning.splits import (
    assert_mia_split_invariants,
    load_mia_split,
    load_split,
    load_val_split,
)
from machine_unlearning.unlearn import PHASE5_ATTACK_THRESHOLD, file_sha256


def _predict_attack_proba(
    attack: MembershipAttack, features: np.ndarray, device: torch.device
) -> np.ndarray:
    attack.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(features, dtype=np.float32))),
        batch_size=ATTACK_BATCH_SIZE,
        shuffle=False,
    )
    probs = []
    with torch.no_grad():
        for (batch,) in loader:
            logits = attack(batch.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def _mean_max_posterior(
    model: torch.nn.Module,
    images: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> float:
    features = collect_sorted_posteriors(model, images, device, batch_size)
    return float(features[:, 0].mean())


def _save_confusion_figure(path: Path, title: str, counts: dict) -> None:
    matrix = np.array(
        [[counts["tp"], counts["fn"]], [counts["fp"], counts["tn"]]], dtype=np.int64
    )
    fig, axis = plt.subplots(figsize=(6.2, 4.6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], ["Predicted member", "Predicted nonmember"])
    axis.set_yticks([0, 1], ["Actual forget/member", "Actual nonmember"])
    axis.tick_params(axis="x", labelrotation=15)
    axis.set_title(title)
    for row in range(2):
        for col in range(2):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _timing_job(timing_log: dict, job_name: str) -> dict:
    for job in timing_log["jobs"]:
        if job["job_name"] == job_name:
            return job
    raise KeyError(f"Missing timing job {job_name}")


def run_phase7(config: Config | None = None) -> dict:
    config = config or load_config()
    set_seed(config.seed)
    device = pick_device(config.device)

    attack_ckpt = config.checkpoints_dir / "mia_attack.pt"
    attack_hash_before = file_sha256(attack_ckpt)
    phase5 = json.loads((config.metrics_dir / "phase5_mia_original.json").read_text())
    threshold = float(phase5["decision_threshold"])
    if abs(threshold - PHASE5_ATTACK_THRESHOLD) > 1e-12:
        raise AssertionError("Phase 7 must reuse the saved Phase 5 threshold")

    train = load_cifar100_zip(config.train_zip, inner_name="train")
    test = load_cifar100_zip(config.test_zip, inner_name="test")
    split = load_split(config.split_path)
    val_split = load_val_split(config.val_split_path)
    mia_split = load_mia_split(config.mia_split_path)
    assert_mia_split_invariants(mia_split, len(test), config)

    target_mean, target_std = load_normalization_stats(config.target_stats_path)
    retrain_mean, retrain_std = load_normalization_stats(config.retrain_stats_path)
    expected_target_mean, expected_target_std = channel_mean_std(
        train.images[val_split["D_t_train"]]
    )
    expected_retrain_mean, expected_retrain_std = channel_mean_std(
        train.images[val_split["D_r_train"]]
    )
    if not np.allclose(target_mean, expected_target_mean) or not np.allclose(
        target_std, expected_target_std
    ):
        raise AssertionError("Phase 7 must use D_t_train stats for M_init and G")
    if not np.allclose(retrain_mean, expected_retrain_mean) or not np.allclose(
        retrain_std, expected_retrain_std
    ):
        raise AssertionError("Phase 7 must use D_r_train stats for M_retrain")
    if np.isin(split["D_f"], val_split["D_r_train"]).any():
        raise AssertionError("D_f must be absent from M_retrain training data")

    d_f = split["D_f"]
    d_nonmember = mia_split["D_nonmember_mia"]
    forget_target = normalize_images(train.images[d_f], target_mean, target_std)
    forget_retrain = normalize_images(train.images[d_f], retrain_mean, retrain_std)
    test_target = normalize_images(test.images, target_mean, target_std)
    test_retrain = normalize_images(test.images, retrain_mean, retrain_std)
    nonmember_target = normalize_images(test.images[d_nonmember], target_mean, target_std)
    nonmember_retrain = normalize_images(test.images[d_nonmember], retrain_mean, retrain_std)

    models = {
        "M_init": {
            "checkpoint": config.checkpoints_dir / "M_init.pt",
            "forget_images": forget_target,
            "test_images": test_target,
            "nonmember_images": nonmember_target,
            "runtime_job": "phase4_M_init_scratch_training",
            "runtime_kind": "training",
        },
        "G": {
            "checkpoint": config.checkpoints_dir / "unlearned_G.pt",
            "forget_images": forget_target,
            "test_images": test_target,
            "nonmember_images": nonmember_target,
            "runtime_job": "phase6_wgan_gp_unlearning",
            "runtime_kind": "unlearning",
        },
        "M_retrain": {
            "checkpoint": config.checkpoints_dir / "M_retrain.pt",
            "forget_images": forget_retrain,
            "test_images": test_retrain,
            "nonmember_images": nonmember_retrain,
            "runtime_job": "phase4_M_retrain_scratch_training",
            "runtime_kind": "training",
        },
    }

    attack = MembershipAttack(config.num_classes).to(device)
    load_checkpoint(attack, attack_ckpt, map_location=device)
    attack.eval()
    for parameter in attack.parameters():
        parameter.requires_grad_(False)

    timing_log = json.loads((config.metrics_dir / "timing_log.json").read_text())
    figures_dir = config.artifacts_dir / "figures"
    results = {}

    for name, spec in models.items():
        model = build_cifar_resnet18(config.num_classes)
        load_checkpoint(model, spec["checkpoint"], map_location=device)
        model = model.to(device)
        model.eval()

        test_eval = evaluate_accuracy(
            model, spec["test_images"], test.labels, device, batch_size=config.batch_size
        )
        forget_eval = evaluate_accuracy(
            model, spec["forget_images"], train.labels[d_f], device, batch_size=config.batch_size
        )
        forget_confidence = _mean_max_posterior(
            model, spec["forget_images"], device, config.batch_size
        )
        forget_feat = collect_sorted_posteriors(
            model, spec["forget_images"], device, config.batch_size
        )
        nonmember_feat = collect_sorted_posteriors(
            model, spec["nonmember_images"], device, config.batch_size
        )
        features = np.concatenate([forget_feat, nonmember_feat], axis=0)
        labels = np.concatenate(
            [
                np.ones(len(forget_feat), dtype=np.int64),
                np.zeros(len(nonmember_feat), dtype=np.int64),
            ]
        )
        probs = _predict_attack_proba(attack, features, device)
        mia = binary_metrics(labels, probs, threshold)
        mia["roc_auc"] = roc_auc(labels, probs)
        figure_path = figures_dir / f"phase7_mia_{name}.png"
        _save_confusion_figure(figure_path, f"Phase 7 MIA: {name}", mia["confusion_matrix"]["counts"])
        runtime = _timing_job(timing_log, spec["runtime_job"])
        results[name] = {
            "checkpoint": str(spec["checkpoint"]),
            "test_accuracy_percent": test_eval["accuracy_percent"],
            "forget_accuracy_percent": forget_eval["accuracy_percent"],
            "forget_mean_max_posterior": forget_confidence,
            "mia": mia,
            "runtime_kind": spec["runtime_kind"],
            "runtime_seconds": runtime["total_seconds"],
            "runtime_human": runtime["human_readable_duration"],
            "runtime_hardware": runtime["hardware_name"],
            "runtime_device": runtime["device"],
            "figure_path": str(figure_path),
        }
        print(
            f"phase7 {name} test={test_eval['accuracy_percent']:.2f}% "
            f"forget={forget_eval['accuracy_percent']:.2f}% "
            f"FNR={mia['fnr']:.3f} conf={forget_confidence:.3f}",
            flush=True,
        )

    shadow_timing = _timing_job(timing_log, "phase4_M_shadow_scratch_training")
    attack_timing = _timing_job(timing_log, "phase5_mia_attack_training")
    unlearn_seconds = results["G"]["runtime_seconds"]
    retrain_seconds = results["M_retrain"]["runtime_seconds"]
    timing_table = {
        "M_init_training": _timing_job(timing_log, "phase4_M_init_scratch_training"),
        "M_shadow_training": shadow_timing,
        "M_retrain_training": _timing_job(timing_log, "phase4_M_retrain_scratch_training"),
        "attack_training": attack_timing,
        "unlearning": _timing_job(timing_log, "phase6_wgan_gp_unlearning"),
        "unlearning_vs_retrain": {
            "unlearning_seconds": unlearn_seconds,
            "retrain_seconds": retrain_seconds,
            "unlearning_faster_than_retrain": bool(unlearn_seconds < retrain_seconds),
            "speedup": float(retrain_seconds / unlearn_seconds) if unlearn_seconds else None,
            "note": (
                "Phase 4 retrain ran on Tesla T4; Phase 6 unlearning ran on Apple MPS. "
                "The recorded wall times are the project measurements."
            ),
        },
    }

    original_fnr = results["M_init"]["mia"]["fnr"]
    success_pattern = {
        "original_low_fnr": bool(original_fnr < results["G"]["mia"]["fnr"] and original_fnr < results["M_retrain"]["mia"]["fnr"]),
        "original_high_forget_confidence": bool(
            results["M_init"]["forget_mean_max_posterior"]
            > results["G"]["forget_mean_max_posterior"]
        ),
        "unlearned_fnr_higher_than_original": bool(results["G"]["mia"]["fnr"] > original_fnr),
        "retrain_fnr_higher_than_original": bool(results["M_retrain"]["mia"]["fnr"] > original_fnr),
        "unlearned_test_near_or_below_original": bool(
            results["G"]["test_accuracy_percent"] <= results["M_init"]["test_accuracy_percent"] + 1.0
        ),
        "unlearned_test_close_to_retrain": bool(
            abs(results["G"]["test_accuracy_percent"] - results["M_retrain"]["test_accuracy_percent"])
            <= 10.0
        ),
        "unlearning_faster_than_retrain": bool(unlearn_seconds < retrain_seconds),
    }

    attack_hash_after = file_sha256(attack_ckpt)
    if attack_hash_before != attack_hash_after:
        raise AssertionError("Phase 5 attack checkpoint changed during Phase 7")

    figures = {
        name: results[name]["figure_path"] for name in ("M_init", "G", "M_retrain")
    }
    summary = {
        "phase": 7,
        "device": str(device),
        "attack_checkpoint": str(attack_ckpt),
        "attack_threshold": threshold,
        "attack_retrained": False,
        "mia_protocol": {
            "forget_set": "D_f",
            "nonmember_set": "D_nonmember_mia",
            "feature": "sorted softmax posterior, descending",
            "threshold_source": "Phase 5 shadow validation",
        },
        "models": results,
        "timing_table": {
            key: (
                {
                    "job_name": value["job_name"],
                    "total_seconds": value["total_seconds"],
                    "human_readable_duration": value["human_readable_duration"],
                    "hardware_name": value["hardware_name"],
                    "device": value["device"],
                }
                if isinstance(value, dict) and "job_name" in value
                else value
            )
            for key, value in timing_table.items()
        },
        "success_pattern": success_pattern,
        "figures": figures,
        "phase8_started": False,
    }

    note_path = config.metrics_dir / "phase7_results.md"
    comparison_path = config.metrics_dir / "phase7_comparison.json"
    note = _results_note(summary)
    note_path.write_text(note)
    summary["results_note"] = str(note_path)
    comparison_path.write_text(json.dumps(summary, indent=2) + "\n")
    summary["summary_path"] = str(comparison_path)
    return summary


def _results_note(summary: dict) -> str:
    models = summary["models"]
    lines = [
        "# Phase 7 results",
        "",
        "Comparison of the original target, the unlearned generator, and the retrain baseline.",
        "The Phase 5 attack and threshold were reused without retraining.",
        "",
        "| Model | Test acc | Forget acc | Forget confidence | FNR | Runtime |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name in ("M_init", "G", "M_retrain"):
        model = models[name]
        lines.append(
            f"| `{name}` | {model['test_accuracy_percent']:.2f}% | "
            f"{model['forget_accuracy_percent']:.2f}% | "
            f"{model['forget_mean_max_posterior']:.3f} | "
            f"{model['mia']['fnr']:.3f} | "
            f"{model['runtime_human']} ({model['runtime_hardware']}) |"
        )
    timing = summary["timing_table"]["unlearning_vs_retrain"]
    lines.extend(
        [
            "",
            f"Unlearning time vs retrain time: {timing['unlearning_seconds']:.2f}s vs "
            f"{timing['retrain_seconds']:.2f}s.",
            timing["note"],
            "",
            "Success pattern:",
        ]
    )
    for key, value in summary["success_pattern"].items():
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    result = run_phase7()
    print(json.dumps({name: result["models"][name]["mia"]["fnr"] for name in result["models"]}, indent=2))
    print(f"Wrote {result['summary_path']}")
