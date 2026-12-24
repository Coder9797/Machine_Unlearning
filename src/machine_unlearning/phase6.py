"""Phase 6: WGAN-GP unlearning of the original target."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from machine_unlearning.attack import sorted_posteriors
from machine_unlearning.checkpoint import load_checkpoint, save_checkpoint
from machine_unlearning.config import Config, load_config
from machine_unlearning.data import (
    channel_mean_std,
    load_cifar100_zip,
    load_normalization_stats,
    normalize_images,
)
from machine_unlearning.evaluate import evaluate_accuracy
from machine_unlearning.model import build_cifar_resnet18, hardware_name, pick_device
from machine_unlearning.seed import set_seed
from machine_unlearning.splits import (
    assert_mia_split_invariants,
    assert_unlearn_split_invariants,
    assert_val_split_invariants,
    create_unlearn_indices,
    load_mia_split,
    load_split,
    load_unlearn_split,
    load_val_split,
    save_unlearn_split,
)
from machine_unlearning.timing import make_timing_record, upsert_timing_log, utc_now
from machine_unlearning.unlearn import (
    PHASE5_ATTACK_THRESHOLD,
    UNLEARN_BATCH_SIZE,
    UNLEARN_EPOCHS,
    UNLEARN_LR,
    CyclingIndexLoader,
    PosteriorCritic,
    collect_sorted_posterior_matrix,
    file_sha256,
    freeze_module,
    gradient_penalty,
    mean_sorted_posterior_l2,
    set_requires_grad,
)


DISTANCE_METRIC = {
    "name": "l2_mean_sorted_posterior",
    "definition": (
        "L2 distance between the mean sorted forget posterior and the mean "
        "sorted M_init posterior on D_unlearn_ref_eval"
    ),
    "forget_split": "D_f",
    "reference_split": "D_unlearn_ref_eval",
    "reference_model": "M_init",
    "locked_before_training": True,
}


def ensure_unlearn_split(config: Config, split: dict, val_split: dict) -> dict:
    if config.unlearn_split_path.exists():
        unlearn_split = load_unlearn_split(config.unlearn_split_path)
    else:
        unlearn_split = create_unlearn_indices(split, val_split, config.seed)
        save_unlearn_split(config.unlearn_split_path, unlearn_split)
    recreated = create_unlearn_indices(split, val_split, config.seed)
    for key in (
        "D_nonmember_unlearn",
        "D_unlearn_ref_train",
        "D_unlearn_ref_eval",
        "D_retain_ce",
    ):
        if not np.array_equal(unlearn_split[key], recreated[key]):
            raise AssertionError(f"Saved unlearn split mismatch for {key}")
    return unlearn_split


def _posterior_distance(
    forget_model: nn.Module,
    reference_model: nn.Module,
    forget_images: np.ndarray,
    reference_images: np.ndarray,
    device: torch.device,
) -> float:
    forget_features = collect_sorted_posterior_matrix(forget_model, forget_images, device)
    reference_features = collect_sorted_posterior_matrix(
        reference_model, reference_images, device
    )
    return mean_sorted_posterior_l2(forget_features, reference_features)


def run_phase6(
    config: Config | None = None,
    *,
    alpha: float | None = None,
    generator_path: Path | None = None,
    critic_path: Path | None = None,
    job_name: str = "phase6_wgan_gp_unlearning",
    write_canonical_summary: bool = True,
    history_path: Path | None = None,
    config_path: Path | None = None,
    log_prefix: str = "phase6_unlearn",
) -> dict:
    config = config or load_config()
    set_seed(config.seed)
    device = pick_device(config.device)
    alpha = config.unlearn_alpha if alpha is None else float(alpha)
    generator_path = Path(generator_path or (config.checkpoints_dir / "unlearned_G.pt"))
    critic_path = Path(critic_path or (config.checkpoints_dir / "unlearn_critic.pt"))

    init_ckpt = config.checkpoints_dir / "M_init.pt"
    attack_ckpt = config.checkpoints_dir / "mia_attack.pt"
    init_hash_before = file_sha256(init_ckpt)
    attack_hash_before = file_sha256(attack_ckpt)
    phase5_summary = json.loads((config.metrics_dir / "phase5_mia_original.json").read_text())
    if abs(float(phase5_summary["decision_threshold"]) - PHASE5_ATTACK_THRESHOLD) > 1e-12:
        raise AssertionError("Phase 5 attack threshold changed; Phase 6 must preserve 0.578")

    config.metrics_dir.mkdir(parents=True, exist_ok=True)
    metric_lock_path = config.metrics_dir / "phase6_distance_metric.json"
    metric_lock_path.write_text(json.dumps(DISTANCE_METRIC, indent=2) + "\n")

    train = load_cifar100_zip(config.train_zip, inner_name="train")
    test = load_cifar100_zip(config.test_zip, inner_name="test")
    split = load_split(config.split_path)
    val_split = load_val_split(config.val_split_path)
    mia_split = load_mia_split(config.mia_split_path)
    assert_val_split_invariants(split, val_split)
    assert_mia_split_invariants(mia_split, len(test), config)
    unlearn_split = ensure_unlearn_split(config, split, val_split)
    assert_unlearn_split_invariants(split, val_split, unlearn_split, mia_split)

    target_mean, target_std = load_normalization_stats(config.target_stats_path)
    expected_mean, expected_std = channel_mean_std(train.images[val_split["D_t_train"]])
    if not np.allclose(target_mean, expected_mean) or not np.allclose(target_std, expected_std):
        raise AssertionError("Phase 6 must use the Phase 4 D_t_train normalization")

    d_f = split["D_f"]
    d_ref_train = unlearn_split["D_unlearn_ref_train"]
    d_ref_eval = unlearn_split["D_unlearn_ref_eval"]
    d_retain_ce = unlearn_split["D_retain_ce"]

    forget_images = normalize_images(train.images[d_f], target_mean, target_std)
    ref_train_images = normalize_images(train.images[d_ref_train], target_mean, target_std)
    ref_eval_images = normalize_images(train.images[d_ref_eval], target_mean, target_std)
    retain_images = normalize_images(train.images[d_retain_ce], target_mean, target_std)
    retain_labels = train.labels[d_retain_ce]
    test_images = normalize_images(test.images, target_mean, target_std)

    m_init = build_cifar_resnet18(config.num_classes)
    load_checkpoint(m_init, init_ckpt, map_location=device)
    m_init = m_init.to(device)
    freeze_module(m_init)

    generator = build_cifar_resnet18(config.num_classes)
    generator.load_state_dict(copy.deepcopy(m_init.state_dict()))
    generator = generator.to(device)

    critic = PosteriorCritic(config.num_classes).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=UNLEARN_LR)
    opt_d = torch.optim.Adam(critic.parameters(), lr=UNLEARN_LR)
    ce_loss = nn.CrossEntropyLoss()

    distance_before = _posterior_distance(
        m_init, m_init, forget_images, ref_eval_images, device
    )
    init_test = evaluate_accuracy(
        m_init, test_images, test.labels, device, batch_size=config.batch_size
    )

    forget_loader_images = torch.from_numpy(forget_images)
    ref_loader_images = torch.from_numpy(ref_train_images)
    retain_loader_images = torch.from_numpy(retain_images)
    retain_loader_labels = torch.from_numpy(np.asarray(retain_labels, dtype=np.int64))
    ref_cycle = CyclingIndexLoader(len(ref_train_images), UNLEARN_BATCH_SIZE, config.seed)
    retain_cycle = CyclingIndexLoader(len(retain_images), UNLEARN_BATCH_SIZE, config.seed + 1)

    history = []
    per_epoch_seconds = []
    start_timestamp = utc_now()
    t0 = time.perf_counter()

    for epoch in range(1, UNLEARN_EPOCHS + 1):
        epoch_t0 = time.perf_counter()
        generator.train()
        critic.train()
        permutation = np.random.permutation(len(forget_images))
        critic_losses = []
        gp_values = []
        adv_losses = []
        retain_losses = []

        for start in range(0, len(permutation), UNLEARN_BATCH_SIZE):
            forget_idx = permutation[start : start + UNLEARN_BATCH_SIZE]
            batch_size = len(forget_idx)
            x_f = forget_loader_images[forget_idx].to(device=device, dtype=torch.float32)

            for _ in range(config.wgan_n_critic):
                ref_idx = ref_cycle.next_indices(batch_size)
                x_n = ref_loader_images[ref_idx].to(device=device, dtype=torch.float32)
                with torch.no_grad():
                    p_ref = sorted_posteriors(m_init(x_n))
                    p_forget_detached = sorted_posteriors(generator(x_f)).detach()
                set_requires_grad(critic, True)
                opt_d.zero_grad(set_to_none=True)
                d_real = critic(p_ref)
                d_fake = critic(p_forget_detached)
                gp = gradient_penalty(critic, p_ref, p_forget_detached)
                loss_d = -d_real.mean() + d_fake.mean() + config.wgan_lambda * gp
                loss_d.backward()
                opt_d.step()
                critic_losses.append(float(loss_d.item()))
                gp_values.append(float(gp.item()))

            retain_idx = retain_cycle.next_indices(batch_size)
            x_r = retain_loader_images[retain_idx].to(device=device, dtype=torch.float32)
            y_r = retain_loader_labels[retain_idx].to(device)
            set_requires_grad(critic, False)
            opt_g.zero_grad(set_to_none=True)
            p_forget = sorted_posteriors(generator(x_f))
            loss_adv = -critic(p_forget).mean()
            retain_logits = generator(x_r)
            loss_retain = ce_loss(retain_logits, y_r)
            loss_g = alpha * loss_adv + (1.0 - alpha) * loss_retain
            loss_g.backward()
            opt_g.step()
            set_requires_grad(critic, True)
            adv_losses.append(float(loss_adv.item()))
            retain_losses.append(float(loss_retain.item()))

        generator.eval()
        distance = _posterior_distance(
            generator, m_init, forget_images, ref_eval_images, device
        )
        test_eval = evaluate_accuracy(
            generator, test_images, test.labels, device, batch_size=config.batch_size
        )
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        epoch_seconds = time.perf_counter() - epoch_t0
        per_epoch_seconds.append(epoch_seconds)
        history.append(
            {
                "epoch": epoch,
                "critic_loss": float(np.mean(critic_losses)),
                "gradient_penalty": float(np.mean(gp_values)),
                "generator_adv_loss": float(np.mean(adv_losses)),
                "retain_cross_entropy": float(np.mean(retain_losses)),
                "posterior_distance": distance,
                "test_accuracy_percent": test_eval["accuracy_percent"],
                "seconds": epoch_seconds,
            }
        )
        print(
            f"{log_prefix} epoch {epoch:02d}/{UNLEARN_EPOCHS} "
            f"d_loss={history[-1]['critic_loss']:.4f} "
            f"gp={history[-1]['gradient_penalty']:.4f} "
            f"adv={history[-1]['generator_adv_loss']:.4f} "
            f"ce={history[-1]['retain_cross_entropy']:.4f} "
            f"dist={distance:.4f} "
            f"test_acc={test_eval['accuracy_percent']:.2f}% "
            f"time={epoch_seconds:.2f}s",
            flush=True,
        )

    total_seconds = time.perf_counter() - t0
    end_timestamp = utc_now()

    generator.eval()
    distance_after = _posterior_distance(
        generator, m_init, forget_images, ref_eval_images, device
    )
    unlearned_test = evaluate_accuracy(
        generator, test_images, test.labels, device, batch_size=config.batch_size
    )
    save_checkpoint(generator, generator_path)
    save_checkpoint(critic, critic_path)

    init_hash_after = file_sha256(init_ckpt)
    attack_hash_after = file_sha256(attack_ckpt)
    m_init_unchanged = init_hash_before == init_hash_after
    attack_unchanged = attack_hash_before == attack_hash_after
    if not m_init_unchanged:
        raise AssertionError("M_init checkpoint changed during unlearning")
    if not attack_unchanged:
        raise AssertionError("Phase 5 attack checkpoint changed during unlearning")

    distance_decreased = bool(distance_after < distance_before)
    timing = make_timing_record(
        job_name=job_name,
        device=str(device),
        hardware_name=hardware_name(device),
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        total_seconds=total_seconds,
        number_of_epochs=UNLEARN_EPOCHS,
        number_of_training_samples=int(len(d_f) + len(d_ref_train) + len(d_retain_ce)),
        per_epoch_seconds=per_epoch_seconds,
        notes=(
            "Phase 6 WGAN-GP unlearning training loop; per-epoch time includes "
            "critic/generator updates plus posterior-distance and test-accuracy "
            "measurement."
        ),
    )
    upsert_timing_log(config.metrics_dir / "timing_log.json", timing)

    config_record = {
        "alpha": alpha,
        "gradient_penalty_lambda": config.wgan_lambda,
        "n_critic": config.wgan_n_critic,
        "epochs": UNLEARN_EPOCHS,
        "stopping_rule": f"fixed {UNLEARN_EPOCHS} epochs",
        "batch_size": UNLEARN_BATCH_SIZE,
        "generator_optimizer": "Adam",
        "critic_optimizer": "Adam",
        "generator_lr": UNLEARN_LR,
        "critic_lr": UNLEARN_LR,
        "retain_subset_size": int(len(d_retain_ce)),
        "retain_subset_source": "D_r",
        "seed": config.seed,
        "critic_architecture": "MLP 100-128-64-1, unrestricted scalar, no sigmoid",
        "init_checkpoint": str(init_ckpt),
        "generator_checkpoint": str(generator_path),
        "critic_checkpoint": str(critic_path),
        "phase5_attack_checkpoint": str(attack_ckpt),
        "phase5_attack_threshold": PHASE5_ATTACK_THRESHOLD,
        "distance_metric": DISTANCE_METRIC,
        "normalization": "Phase 4 D_t_train stats",
        "mia_holdout_used_for_training": False,
    }
    config_path = Path(config_path or (config.metrics_dir / "phase6_unlearn_config.json"))
    history_path = Path(history_path or (config.metrics_dir / "phase6_unlearn_history.json"))
    metrics_path = config.metrics_dir / "phase6_unlearning.json"
    config_path.write_text(json.dumps(config_record, indent=2) + "\n")
    history_path.write_text(json.dumps(history, indent=2) + "\n")

    summary = {
        "phase": 6,
        "device": str(device),
        "hardware_name": hardware_name(device),
        "membership": {
            "D_f_in_M_init_train": bool(np.isin(d_f, val_split["D_t_train"]).all()),
            "D_nonmember_unlearn": "D_t_val",
            "D_nonmember_unlearn_never_trained_M_init": True,
            "D_unlearn_ref_train_eval_disjoint": True,
            "D_retain_ce_subset_of_D_r": True,
            "D_nonmember_mia_used_for_training": False,
            "n_forget": int(len(d_f)),
            "n_retain": int(len(split["D_r"])),
            "n_retain_ce": int(len(d_retain_ce)),
            "n_nonmember_unlearn": int(len(unlearn_split["D_nonmember_unlearn"])),
            "n_unlearn_ref_train": int(len(d_ref_train)),
            "n_unlearn_ref_eval": int(len(d_ref_eval)),
        },
        "distance_metric": DISTANCE_METRIC,
        "posterior_distance_before": distance_before,
        "posterior_distance_after": distance_after,
        "posterior_distance_decreased": distance_decreased,
        "init_test_accuracy_percent": init_test["accuracy_percent"],
        "unlearned_test_accuracy_percent": unlearned_test["accuracy_percent"],
        "m_init_sha256_before": init_hash_before,
        "m_init_sha256_after": init_hash_after,
        "m_init_unchanged": m_init_unchanged,
        "phase5_attack_sha256_before": attack_hash_before,
        "phase5_attack_sha256_after": attack_hash_after,
        "phase5_attack_unchanged": attack_unchanged,
        "phase5_attack_threshold": PHASE5_ATTACK_THRESHOLD,
        "timing": timing,
        "generator_checkpoint": str(generator_path),
        "critic_checkpoint": str(critic_path),
        "config_path": str(config_path),
        "history_path": str(history_path),
        "unlearn_split_path": str(config.unlearn_split_path),
        "phase7_started": False,
        "alpha": alpha,
    }
    if write_canonical_summary:
        metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
        summary["summary_path"] = str(metrics_path)
    else:
        summary["summary_path"] = str(history_path)
    return summary


if __name__ == "__main__":
    result = run_phase6()
    print(
        json.dumps(
            {
                "posterior_distance_before": result["posterior_distance_before"],
                "posterior_distance_after": result["posterior_distance_after"],
                "posterior_distance_decreased": result["posterior_distance_decreased"],
                "init_test_accuracy_percent": result["init_test_accuracy_percent"],
                "unlearned_test_accuracy_percent": result["unlearned_test_accuracy_percent"],
                "unlearn_time": result["timing"]["human_readable_duration"],
            },
            indent=2,
        )
    )
    print(f"Wrote {result['summary_path']}")
