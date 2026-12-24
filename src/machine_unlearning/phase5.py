"""Phase 5: shadow-model membership inference on the original target."""

from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from machine_unlearning.attack import (
    ATTACK_BATCH_SIZE,
    ATTACK_EPOCHS,
    ATTACK_LR,
    ATTACK_THRESHOLD,
    PHASE5_TNR_MIN,
    PHASE5_TPR_MIN,
    MembershipAttack,
    binary_metrics,
    collect_sorted_posteriors,
    roc_auc,
    select_threshold,
    stratified_attack_split,
)
from machine_unlearning.checkpoint import load_checkpoint, save_checkpoint
from machine_unlearning.config import Config, load_config
from machine_unlearning.data import (
    channel_mean_std,
    load_cifar100_zip,
    load_normalization_stats,
    normalize_images,
)
from machine_unlearning.model import build_cifar_resnet18, hardware_name, pick_device
from machine_unlearning.seed import set_seed
from machine_unlearning.splits import (
    assert_mia_split_invariants,
    assert_val_split_invariants,
    create_mia_indices,
    load_mia_split,
    load_split,
    load_val_split,
    save_mia_split,
)
from machine_unlearning.timing import make_timing_record, upsert_timing_log, utc_now


def _predict_proba(model: MembershipAttack, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(features, dtype=np.float32))),
        batch_size=ATTACK_BATCH_SIZE,
        shuffle=False,
    )
    probs = []
    with torch.no_grad():
        for (batch,) in loader:
            logits = model(batch.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def ensure_mia_split(config: Config, n_test: int) -> dict:
    if config.mia_split_path.exists():
        mia_split = load_mia_split(config.mia_split_path)
    else:
        mia_split = create_mia_indices(n_test, config)
        save_mia_split(config.mia_split_path, mia_split)
    assert_mia_split_invariants(mia_split, n_test, config)
    recreated = create_mia_indices(n_test, config)
    for key in ("D_nonmember_mia", "D_test_acc"):
        if not np.array_equal(mia_split[key], recreated[key]):
            raise AssertionError(f"Saved MIA split mismatch for {key}")
    return mia_split


def run_phase5(config: Config | None = None) -> dict:
    config = config or load_config()
    set_seed(config.seed)
    device = pick_device(config.device)

    config.metrics_dir.mkdir(parents=True, exist_ok=True)
    criterion_lock = {
        "tpr_min": PHASE5_TPR_MIN,
        "tnr_min": PHASE5_TNR_MIN,
        "threshold_selection": (
            "Choose threshold on shadow attack-validation data by maximizing "
            "min(TPR, TNR), then balanced accuracy, then closeness to 0.5. "
            "Do not use the target evaluation set."
        ),
        "locked_before_target_evaluation": True,
        "rule": "Attack distinguishes members from nonmembers only if TPR >= 0.60 and TNR >= 0.60",
    }
    criterion_path = config.metrics_dir / "phase5_exit_criterion.json"
    criterion_path.write_text(json.dumps(criterion_lock, indent=2) + "\n")

    train = load_cifar100_zip(config.train_zip, inner_name="train")
    test = load_cifar100_zip(config.test_zip, inner_name="test")
    split = load_split(config.split_path)
    val_split = load_val_split(config.val_split_path)
    assert_val_split_invariants(split, val_split)
    mia_split = ensure_mia_split(config, len(test))

    d_shadow_in = val_split["D_in_train"]
    d_shadow_out = split["D_out"]
    d_f = split["D_f"]
    d_nonmember = mia_split["D_nonmember_mia"]

    if not np.isin(d_f, val_split["D_t_train"]).all():
        raise AssertionError("D_f must be members of M_init")
    if len(np.intersect1d(d_shadow_in, split["D_t"])) != 0:
        raise AssertionError("Shadow members overlap the target training set")
    if len(np.intersect1d(d_shadow_out, split["D_t"])) != 0:
        raise AssertionError("Shadow nonmembers overlap the target training set")
    if len(np.intersect1d(d_shadow_in, d_shadow_out)) != 0:
        raise AssertionError("Shadow members and nonmembers overlap")
    if len(np.intersect1d(d_shadow_in, val_split["D_in_val"])) != 0:
        raise AssertionError("D_in_val must not be labeled as shadow members")
    if len(d_shadow_in) != 18000 or len(d_shadow_out) != 5000:
        raise AssertionError("Shadow attack sets have unexpected sizes")
    if len(d_f) != 500 or len(d_nonmember) != 500:
        raise AssertionError("Target MIA evaluation sets have unexpected sizes")
    if np.isin(d_f, val_split["D_in_train"]).any() or np.isin(d_f, split["D_out"]).any():
        raise AssertionError("Target forget examples leaked into attack training data")

    target_mean, target_std = load_normalization_stats(config.target_stats_path)
    shadow_mean, shadow_std = load_normalization_stats(config.shadow_stats_path)
    expected_target_mean, expected_target_std = channel_mean_std(train.images[val_split["D_t_train"]])
    expected_shadow_mean, expected_shadow_std = channel_mean_std(train.images[val_split["D_in_train"]])
    if not np.allclose(target_mean, expected_target_mean) or not np.allclose(target_std, expected_target_std):
        raise AssertionError("Target stats must be the Phase 4 D_t_train normalization")
    if not np.allclose(shadow_mean, expected_shadow_mean) or not np.allclose(shadow_std, expected_shadow_std):
        raise AssertionError("Shadow stats must be the Phase 4 D_in_train normalization")

    shadow = build_cifar_resnet18(config.num_classes)
    load_checkpoint(shadow, config.checkpoints_dir / "M_shadow.pt", map_location=device)
    target = build_cifar_resnet18(config.num_classes)
    load_checkpoint(target, config.checkpoints_dir / "M_init.pt", map_location=device)

    shadow_in_images = normalize_images(train.images[d_shadow_in], shadow_mean, shadow_std)
    shadow_out_images = normalize_images(train.images[d_shadow_out], shadow_mean, shadow_std)
    forget_images = normalize_images(train.images[d_f], target_mean, target_std)
    nonmember_images = normalize_images(test.images[d_nonmember], target_mean, target_std)

    shadow_in_feat = collect_sorted_posteriors(shadow, shadow_in_images, device, config.batch_size)
    shadow_out_feat = collect_sorted_posteriors(shadow, shadow_out_images, device, config.batch_size)
    features = np.concatenate([shadow_in_feat, shadow_out_feat], axis=0)
    labels = np.concatenate(
        [
            np.ones(len(shadow_in_feat), dtype=np.int64),
            np.zeros(len(shadow_out_feat), dtype=np.int64),
        ]
    )
    attack_split = stratified_attack_split(features, labels, config.seed)

    n_member_train = int(np.sum(attack_split["y_train"] == 1))
    n_nonmember_train = int(np.sum(attack_split["y_train"] == 0))
    pos_weight = torch.tensor(
        [n_nonmember_train / max(n_member_train, 1)],
        dtype=torch.float32,
        device=device,
    )

    attack = MembershipAttack(config.num_classes).to(device)
    optimizer = torch.optim.Adam(attack.parameters(), lr=ATTACK_LR)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(attack_split["X_train"]),
            torch.from_numpy(attack_split["y_train"].astype(np.float32)),
        ),
        batch_size=ATTACK_BATCH_SIZE,
        shuffle=True,
    )

    checkpoint_path = config.checkpoints_dir / "mia_attack.pt"
    history = []
    per_epoch_seconds = []
    best_val_balanced = -1.0
    start_timestamp = utc_now()
    t0 = time.perf_counter()

    for epoch in range(1, ATTACK_EPOCHS + 1):
        epoch_t0 = time.perf_counter()
        attack.train()
        running_loss = 0.0
        running_total = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = attack(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * batch_y.size(0)
            running_total += int(batch_y.size(0))
        train_prob = _predict_proba(attack, attack_split["X_train"], device)
        val_prob = _predict_proba(attack, attack_split["X_val"], device)
        train_metrics = binary_metrics(attack_split["y_train"], train_prob, ATTACK_THRESHOLD)
        val_metrics = binary_metrics(attack_split["y_val"], val_prob, ATTACK_THRESHOLD)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        epoch_seconds = time.perf_counter() - epoch_t0
        per_epoch_seconds.append(epoch_seconds)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(running_total, 1),
                "train_balanced_accuracy": train_metrics["balanced_accuracy"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_tpr": val_metrics["tpr"],
                "val_tnr": val_metrics["tnr"],
                "seconds": epoch_seconds,
            }
        )
        print(
            f"phase5_mia_attack epoch {epoch:02d}/{ATTACK_EPOCHS} "
            f"loss={history[-1]['train_loss']:.4f} "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} "
            f"time={epoch_seconds:.2f}s",
            flush=True,
        )
        if val_metrics["balanced_accuracy"] >= best_val_balanced:
            best_val_balanced = float(val_metrics["balanced_accuracy"])
            save_checkpoint(attack, checkpoint_path)

    total_seconds = time.perf_counter() - t0
    end_timestamp = utc_now()
    load_checkpoint(attack, checkpoint_path, map_location=device)

    val_prob = _predict_proba(attack, attack_split["X_val"], device)
    threshold = select_threshold(attack_split["y_val"], val_prob)
    val_metrics = binary_metrics(attack_split["y_val"], val_prob, threshold)
    val_metrics["roc_auc"] = roc_auc(attack_split["y_val"], val_prob)
    val_metrics["threshold_selection"] = (
        "shadow attack-validation; maximize min(TPR, TNR), then balanced accuracy"
    )

    forget_feat = collect_sorted_posteriors(target, forget_images, device, config.batch_size)
    nonmember_feat = collect_sorted_posteriors(target, nonmember_images, device, config.batch_size)
    target_features = np.concatenate([forget_feat, nonmember_feat], axis=0)
    target_labels = np.concatenate(
        [
            np.ones(len(forget_feat), dtype=np.int64),
            np.zeros(len(nonmember_feat), dtype=np.int64),
        ]
    )
    target_prob = _predict_proba(attack, target_features, device)
    target_metrics = binary_metrics(target_labels, target_prob, threshold)
    target_metrics["roc_auc"] = roc_auc(target_labels, target_prob)
    criterion_passed = bool(
        target_metrics["tpr"] >= PHASE5_TPR_MIN and target_metrics["tnr"] >= PHASE5_TNR_MIN
    )

    timing = make_timing_record(
        job_name="phase5_mia_attack_training",
        device=str(device),
        hardware_name=hardware_name(device),
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        total_seconds=total_seconds,
        number_of_epochs=ATTACK_EPOCHS,
        number_of_training_samples=int(len(attack_split["y_train"])),
        per_epoch_seconds=per_epoch_seconds,
        notes="Phase 5 shadow-model membership attack training; feature extraction is excluded",
    )
    upsert_timing_log(config.metrics_dir / "timing_log.json", timing)

    config_record = {
        "architecture": "MLP 100-128-64-1",
        "optimizer": "Adam",
        "lr": ATTACK_LR,
        "batch_size": ATTACK_BATCH_SIZE,
        "epochs": ATTACK_EPOCHS,
        "stopping_rule": f"fixed {ATTACK_EPOCHS} epochs; keep best validation balanced accuracy",
        "threshold": float(threshold),
        "threshold_selection": (
            "shadow attack-validation; maximize min(TPR, TNR), then balanced accuracy; "
            "not tuned on target evaluation"
        ),
        "predefined_fallback_threshold": ATTACK_THRESHOLD,
        "seed": config.seed,
        "feature": "sorted softmax posterior, descending",
        "feature_construction": (
            "Put the classifier in eval mode, disable gradients, compute "
            "p(x)=softmax(logits), then S(p)=sort(p, descending). "
            "The same transform is applied to shadow attack features and target evaluation."
        ),
        "attack_split": "stratified 90/10 with seed 42; attack-train and attack-val are disjoint",
        "member_label": 1,
        "nonmember_label": 0,
        "pos_weight": float(pos_weight.item()),
        "shadow_checkpoint": str(config.checkpoints_dir / "M_shadow.pt"),
        "target_checkpoint": str(config.checkpoints_dir / "M_init.pt"),
        "split_path": str(config.split_path),
        "val_split_path": str(config.val_split_path),
        "mia_split_path": str(config.mia_split_path),
        "exit_criterion": {
            "tpr_min": PHASE5_TPR_MIN,
            "tnr_min": PHASE5_TNR_MIN,
            "locked_before_target_evaluation": True,
        },
    }
    config_path = config.metrics_dir / "phase5_attack_config.json"
    history_path = config.metrics_dir / "phase5_attack_history.json"
    metrics_path = config.metrics_dir / "phase5_mia_original.json"
    config.metrics_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config_record, indent=2) + "\n")
    history_path.write_text(json.dumps(history, indent=2) + "\n")

    summary = {
        "phase": 5,
        "device": str(device),
        "hardware_name": hardware_name(device),
        "membership": {
            "D_shadow_in": "D_in_train",
            "D_shadow_out": "D_out",
            "D_f": "member of M_init",
            "D_nonmember_mia": "nonmember of M_init",
            "n_shadow_in": int(len(d_shadow_in)),
            "n_shadow_out": int(len(d_shadow_out)),
            "n_forget": int(len(d_f)),
            "n_nonmember_mia": int(len(d_nonmember)),
            "attack_train_members": n_member_train,
            "attack_train_nonmembers": n_nonmember_train,
            "attack_val_members": int(np.sum(attack_split["y_val"] == 1)),
            "attack_val_nonmembers": int(np.sum(attack_split["y_val"] == 0)),
            "attack_train_val_disjoint": True,
            "target_eval_excluded_from_attack_training": True,
        },
        "attack_validation": val_metrics,
        "target_evaluation": target_metrics,
        "decision_threshold": float(threshold),
        "exit_criterion": {
            "tpr_min": PHASE5_TPR_MIN,
            "tnr_min": PHASE5_TNR_MIN,
            "passed": criterion_passed,
        },
        "timing": timing,
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_path),
        "history_path": str(history_path),
        "criterion_path": str(criterion_path),
        "run_identifiers": {
            "seed": config.seed,
            "target_checkpoint": str(config.checkpoints_dir / "M_init.pt"),
            "shadow_checkpoint": str(config.checkpoints_dir / "M_shadow.pt"),
            "attack_checkpoint": str(checkpoint_path),
            "split_path": str(config.split_path),
            "val_split_path": str(config.val_split_path),
            "mia_split_path": str(config.mia_split_path),
            "target_stats_path": str(config.target_stats_path),
            "shadow_stats_path": str(config.shadow_stats_path),
        },
        "phase6_started": False,
    }
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    summary["summary_path"] = str(metrics_path)
    return summary


if __name__ == "__main__":
    result = run_phase5()
    print(json.dumps(result["target_evaluation"], indent=2))
    print("criterion_passed", result["exit_criterion"]["passed"])
    print(f"Wrote {result['summary_path']}")
