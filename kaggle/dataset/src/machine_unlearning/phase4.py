"""Phase 4: train target, shadow, and retrain baseline from scratch."""

from __future__ import annotations

import json

import numpy as np

from machine_unlearning.config import Config, load_config
from machine_unlearning.data import (
    channel_mean_std,
    load_cifar100_zip,
    load_normalization_stats,
    normalize_images,
    save_normalization_stats,
)
from machine_unlearning.model import pick_device
from machine_unlearning.seed import set_seed
from machine_unlearning.splits import (
    create_val_indices,
    load_split,
    load_val_split,
    save_val_split,
)
from machine_unlearning.timing import upsert_timing_log
from machine_unlearning.train import train_classifier

PHASE4_EPOCHS = 100


def ensure_val_split(config: Config, split: dict) -> dict:
    if config.val_split_path.exists():
        val_split = load_val_split(config.val_split_path)
    else:
        val_split = create_val_indices(split, config.seed)
        save_val_split(config.val_split_path, val_split)
    return val_split


def save_train_slice_stats(path, images: np.ndarray, indices: np.ndarray) -> None:
    mean, std = channel_mean_std(images[indices])
    save_normalization_stats(path, mean, std)


def run_phase4(config: Config | None = None) -> dict:
    config = config or load_config()
    set_seed(config.seed)
    device = pick_device(config.device)
    if config.kaggle_mode and device.type != "cuda":
        raise RuntimeError(
            f"Phase 4 Kaggle runs require a CUDA GPU, found device={device}"
        )
    if device.type != "cuda":
        raise RuntimeError(
            "Phase 4 training must run on a Kaggle CUDA GPU. "
            "Local CPU/MPS training is disabled."
        )

    train = load_cifar100_zip(config.train_zip, inner_name="train")
    test = load_cifar100_zip(config.test_zip, inner_name="test")
    split = load_split(config.split_path)
    val_split = ensure_val_split(config, split)

    save_train_slice_stats(config.target_stats_path, train.images, val_split["D_t_train"])
    save_train_slice_stats(config.shadow_stats_path, train.images, val_split["D_in_train"])
    save_train_slice_stats(config.retrain_stats_path, train.images, val_split["D_r_train"])
    target_mean, target_std = load_normalization_stats(config.target_stats_path)
    shadow_mean, shadow_std = load_normalization_stats(config.shadow_stats_path)
    retrain_mean, retrain_std = load_normalization_stats(config.retrain_stats_path)

    jobs = [
        {
            "name": "M_init",
            "job_name": "phase4_M_init_scratch_training",
            "train_indices": val_split["D_t_train"],
            "val_indices": val_split["D_t_val"],
            "mean": target_mean,
            "std": target_std,
            "checkpoint": config.checkpoints_dir / "M_init.pt",
            "notes": "Phase 4 from-scratch M_init on D_t_train with D_t_train normalization",
        },
        {
            "name": "M_shadow",
            "job_name": "phase4_M_shadow_scratch_training",
            "train_indices": val_split["D_in_train"],
            "val_indices": val_split["D_in_val"],
            "mean": shadow_mean,
            "std": shadow_std,
            "checkpoint": config.checkpoints_dir / "M_shadow.pt",
            "notes": "Phase 4 from-scratch M_shadow on D_in_train with D_in_train normalization",
        },
        {
            "name": "M_retrain",
            "job_name": "phase4_M_retrain_scratch_training",
            "train_indices": val_split["D_r_train"],
            "val_indices": val_split["D_r_val"],
            "mean": retrain_mean,
            "std": retrain_std,
            "checkpoint": config.checkpoints_dir / "M_retrain.pt",
            "notes": "Phase 4 from-scratch M_retrain on D_r_train with D_r_train normalization",
        },
    ]

    results = {}
    for job in jobs:
        train_images = normalize_images(train.images[job["train_indices"]], job["mean"], job["std"])
        train_labels = train.labels[job["train_indices"]]
        val_images = normalize_images(train.images[job["val_indices"]], job["mean"], job["std"])
        val_labels = train.labels[job["val_indices"]]
        test_images = normalize_images(test.images, job["mean"], job["std"])
        result = train_classifier(
            train_images=train_images,
            train_labels=train_labels,
            val_images=val_images,
            val_labels=val_labels,
            test_images=test_images,
            test_labels=test.labels,
            device=device,
            checkpoint_path=job["checkpoint"],
            job_name=job["job_name"],
            epochs=PHASE4_EPOCHS,
            batch_size=config.batch_size,
            num_classes=config.num_classes,
            seed=config.seed,
            init_checkpoint=None,
            notes=job["notes"],
        )
        results[job["name"]] = result
        upsert_timing_log(config.metrics_dir / "timing_log.json", result["timing"])

    d_f = split["D_f"]
    membership_ok = bool(np.isin(d_f, val_split["D_t_train"]).all())
    summary = {
        "phase": 4,
        "run": "scratch_val10",
        "checkpoint_metric": "val_accuracy",
        "val_fraction": 0.10,
        "epochs": {
            "M_init": PHASE4_EPOCHS,
            "M_shadow": PHASE4_EPOCHS,
            "M_retrain": PHASE4_EPOCHS,
        },
        "device": str(device),
        "normalization": {
            "M_init": str(config.target_stats_path),
            "M_shadow": str(config.shadow_stats_path),
            "M_retrain": str(config.retrain_stats_path),
        },
        "resumed_from": {
            "M_init": None,
            "M_shadow": None,
            "M_retrain": None,
        },
        "split_sizes": {
            "D_t_train": int(len(val_split["D_t_train"])),
            "D_t_val": int(len(val_split["D_t_val"])),
            "D_in_train": int(len(val_split["D_in_train"])),
            "D_in_val": int(len(val_split["D_in_val"])),
            "D_r_train": int(len(val_split["D_r_train"])),
            "D_r_val": int(len(val_split["D_r_val"])),
        },
        "models": {
            name: {
                "checkpoint_path": result["checkpoint_path"],
                "n_train": result["n_train"],
                "n_val": result["n_val"],
                "epochs": result["epochs"],
                "final_train_accuracy_percent": result["final_train_accuracy_percent"],
                "final_val_accuracy_percent": result["final_val_accuracy_percent"],
                "best_val_accuracy_percent": result["best_val_accuracy_percent"],
                "test_accuracy_percent": result["test_accuracy_percent"],
                "train_test_gap_percent": (
                    result["final_train_accuracy_percent"] - result["test_accuracy_percent"]
                ),
                "timing": result["timing"],
            }
            for name, result in results.items()
        },
        "forget_membership": {
            "n_forget": int(len(d_f)),
            "all_forget_samples_in_D_t": bool(np.isin(d_f, split["D_t"]).all()),
            "all_forget_samples_in_M_init_train": membership_ok,
        },
        "phase5_started": False,
    }
    config.metrics_dir.mkdir(parents=True, exist_ok=True)
    for name, result in results.items():
        history_path = config.metrics_dir / f"phase4_{name}_history.json"
        history_path.write_text(json.dumps(result["history"], indent=2) + "\n")
    summary_path = config.metrics_dir / "phase4_training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    summary["summary_path"] = str(summary_path)
    return summary


if __name__ == "__main__":
    summary = run_phase4()
    print(json.dumps(summary["models"], indent=2))
    print(f"Wrote {summary['summary_path']}")
