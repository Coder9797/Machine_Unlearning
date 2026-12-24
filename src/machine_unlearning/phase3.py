"""Phase 3: persist the Design A split and normalization stats."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from machine_unlearning.config import Config, load_config
from machine_unlearning.data import (
    channel_mean_std,
    load_cifar100_zip,
    save_normalization_stats,
)
from machine_unlearning.seed import set_seed
from machine_unlearning.splits import (
    assert_split_invariants,
    create_design_a_split,
    load_split,
)


def _class_coverage(labels: np.ndarray, indices: np.ndarray) -> dict[str, int]:
    subset = labels[indices]
    unique = np.unique(subset)
    return {
        "n_samples": int(len(indices)),
        "n_classes": int(len(unique)),
        "min_class_count": int(np.min(np.bincount(subset, minlength=100))),
        "max_class_count": int(np.max(np.bincount(subset, minlength=100))),
    }


def run_phase3(config: Config | None = None) -> dict:
    config = config or load_config()
    set_seed(config.seed)

    train = load_cifar100_zip(config.train_zip, inner_name="train")
    split = create_design_a_split(len(train), config)
    assert_split_invariants(split, len(train), config)

    reloaded = load_split(config.split_path)
    for key in ("D_t", "D_shadow", "D_in", "D_out", "D_f", "D_r"):
        if not np.array_equal(split[key], reloaded[key]):
            raise AssertionError(f"Reloaded split mismatch for {key}")

    target_mean, target_std = channel_mean_std(train.images[split["D_t"]])
    shadow_mean, shadow_std = channel_mean_std(train.images[split["D_in"]])
    save_normalization_stats(config.target_stats_path, target_mean, target_std)
    save_normalization_stats(config.shadow_stats_path, shadow_mean, shadow_std)

    summary = {
        "phase": 3,
        "seed": config.seed,
        "n_train": len(train),
        "split_path": str(config.split_path),
        "target_stats_path": str(config.target_stats_path),
        "shadow_stats_path": str(config.shadow_stats_path),
        "official_test_used": False,
        "sizes": {key: int(len(split[key])) for key in ("D_t", "D_shadow", "D_in", "D_out", "D_f", "D_r")},
        "class_coverage": {
            key: _class_coverage(train.labels, split[key])
            for key in ("D_t", "D_shadow", "D_in", "D_out", "D_f", "D_r")
        },
        "target_normalization": {
            "mean": target_mean.tolist(),
            "std": target_std.tolist(),
        },
        "shadow_normalization": {
            "mean": shadow_mean.tolist(),
            "std": shadow_std.tolist(),
        },
        "invariants": {
            "reload_matches": True,
            "target_shadow_disjoint": True,
            "covers_all_train": True,
            "forget_subset_of_target": True,
            "official_test_unused": True,
        },
    }

    config.metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = config.metrics_dir / "phase3_split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    summary["summary_path"] = str(summary_path)
    return summary


if __name__ == "__main__":
    result = run_phase3()
    print(json.dumps(result["sizes"], indent=2))
    print(f"Wrote {result['summary_path']}")
