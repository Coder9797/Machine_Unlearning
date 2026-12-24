"""Design A train-set splits and the Phase 5 MIA test holdout."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from machine_unlearning.config import Config


SPLIT_KEYS = ("D_t", "D_shadow", "D_in", "D_out", "D_f", "D_r")
VAL_SPLIT_KEYS = (
    "D_t_train",
    "D_t_val",
    "D_in_train",
    "D_in_val",
    "D_r_train",
    "D_r_val",
)
VAL_FRACTION = 0.10


def create_design_a_indices(n_train: int, config: Config) -> dict[str, np.ndarray]:
    if n_train != config.target_train_size + config.shadow_pool_size:
        raise ValueError(
            f"Train size {n_train} must equal "
            f"{config.target_train_size + config.shadow_pool_size}"
        )
    if config.shadow_train_size + config.shadow_out_size != config.shadow_pool_size:
        raise ValueError("Shadow train/out sizes must sum to the shadow pool size")
    if config.forget_size >= config.target_train_size:
        raise ValueError("Forget set must be smaller than the target training set")

    rng = np.random.default_rng(config.seed)
    permutation = rng.permutation(n_train)
    d_t = np.sort(permutation[: config.target_train_size])
    d_shadow = np.sort(permutation[config.target_train_size :])

    shadow_order = rng.permutation(d_shadow)
    d_in = np.sort(shadow_order[: config.shadow_train_size])
    d_out = np.sort(shadow_order[config.shadow_train_size :])

    forget_order = rng.permutation(d_t)
    d_f = np.sort(forget_order[: config.forget_size])
    d_r = np.setdiff1d(d_t, d_f, assume_unique=True)

    return {
        "D_t": d_t.astype(np.int64),
        "D_shadow": d_shadow.astype(np.int64),
        "D_in": d_in.astype(np.int64),
        "D_out": d_out.astype(np.int64),
        "D_f": d_f.astype(np.int64),
        "D_r": d_r.astype(np.int64),
        "seed": np.asarray(config.seed, dtype=np.int64),
        "n_train": np.asarray(n_train, dtype=np.int64),
    }


def save_split(path: str | Path, split: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **split)
    return path


def load_split(path: str | Path) -> dict[str, np.ndarray]:
    loaded = np.load(path)
    return {key: loaded[key] for key in loaded.files}


def create_design_a_split(n_train: int, config: Config) -> dict[str, np.ndarray]:
    split = create_design_a_indices(n_train, config)
    save_split(config.split_path, split)
    return split


def assert_split_invariants(split: dict[str, np.ndarray], n_train: int, config: Config) -> None:
    d_t = split["D_t"]
    d_shadow = split["D_shadow"]
    d_in = split["D_in"]
    d_out = split["D_out"]
    d_f = split["D_f"]
    d_r = split["D_r"]

    if len(d_t) != config.target_train_size:
        raise AssertionError(f"D_t size {len(d_t)} != {config.target_train_size}")
    if len(d_shadow) != config.shadow_pool_size:
        raise AssertionError(f"D_shadow size {len(d_shadow)} != {config.shadow_pool_size}")
    if len(d_in) != config.shadow_train_size:
        raise AssertionError(f"D_in size {len(d_in)} != {config.shadow_train_size}")
    if len(d_out) != config.shadow_out_size:
        raise AssertionError(f"D_out size {len(d_out)} != {config.shadow_out_size}")
    if len(d_f) != config.forget_size:
        raise AssertionError(f"D_f size {len(d_f)} != {config.forget_size}")
    if len(d_r) != config.target_train_size - config.forget_size:
        raise AssertionError("D_r size is incorrect")

    if len(np.intersect1d(d_t, d_shadow)) != 0:
        raise AssertionError("D_t and D_shadow overlap")
    if len(np.union1d(d_t, d_shadow)) != n_train:
        raise AssertionError("D_t and D_shadow do not cover the train set")
    if len(np.intersect1d(d_in, d_out)) != 0:
        raise AssertionError("D_in and D_out overlap")
    if not np.array_equal(np.union1d(d_in, d_out), d_shadow):
        raise AssertionError("D_in and D_out do not partition D_shadow")
    if len(np.intersect1d(d_f, d_r)) != 0:
        raise AssertionError("D_f and D_r overlap")
    if not np.array_equal(np.union1d(d_f, d_r), d_t):
        raise AssertionError("D_f and D_r do not partition D_t")
    if not np.isin(d_f, d_t).all():
        raise AssertionError("D_f is not a subset of D_t")
    if d_t.min() < 0 or d_shadow.max() >= n_train:
        raise AssertionError("Split indices are out of range")


def create_val_indices(split: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d_t = split["D_t"]
    d_r = split["D_r"]
    d_f = split["D_f"]
    d_in = split["D_in"]

    n_t_val = int(round(VAL_FRACTION * len(d_t)))
    if n_t_val <= 0 or n_t_val >= len(d_r):
        raise ValueError("Target validation size is invalid")
    r_for_target = rng.permutation(d_r)
    d_t_val = np.sort(r_for_target[:n_t_val])
    d_t_train = np.sort(np.setdiff1d(d_t, d_t_val, assume_unique=False))

    n_in_val = int(round(VAL_FRACTION * len(d_in)))
    in_order = rng.permutation(d_in)
    d_in_val = np.sort(in_order[:n_in_val])
    d_in_train = np.sort(in_order[n_in_val:])

    n_r_val = int(round(VAL_FRACTION * len(d_r)))
    r_order = rng.permutation(d_r)
    d_r_val = np.sort(r_order[:n_r_val])
    d_r_train = np.sort(r_order[n_r_val:])

    val_split = {
        "D_t_train": d_t_train.astype(np.int64),
        "D_t_val": d_t_val.astype(np.int64),
        "D_in_train": d_in_train.astype(np.int64),
        "D_in_val": d_in_val.astype(np.int64),
        "D_r_train": d_r_train.astype(np.int64),
        "D_r_val": d_r_val.astype(np.int64),
        "seed": np.asarray(seed, dtype=np.int64),
    }
    assert_val_split_invariants(split, val_split)
    if not np.isin(d_f, d_t_train).all():
        raise AssertionError("Forget samples must stay in the M_init training slice")
    return val_split


def save_val_split(path: str | Path, val_split: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **val_split)
    return path


def load_val_split(path: str | Path) -> dict[str, np.ndarray]:
    loaded = np.load(path)
    return {key: loaded[key] for key in loaded.files}


def create_mia_indices(n_test: int, config: Config) -> dict[str, np.ndarray]:
    if config.mia_nonmember_size <= 0 or config.mia_nonmember_size >= n_test:
        raise ValueError("MIA nonmember size is invalid")
    rng = np.random.default_rng(config.seed)
    order = rng.permutation(n_test)
    d_nonmember = np.sort(order[: config.mia_nonmember_size])
    d_test_acc = np.sort(order[config.mia_nonmember_size :])
    return {
        "D_nonmember_mia": d_nonmember.astype(np.int64),
        "D_test_acc": d_test_acc.astype(np.int64),
        "seed": np.asarray(config.seed, dtype=np.int64),
        "n_test": np.asarray(n_test, dtype=np.int64),
    }


def save_mia_split(path: str | Path, mia_split: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **mia_split)
    return path


def load_mia_split(path: str | Path) -> dict[str, np.ndarray]:
    loaded = np.load(path)
    return {key: loaded[key] for key in loaded.files}


def assert_mia_split_invariants(mia_split: dict[str, np.ndarray], n_test: int, config: Config) -> None:
    d_nonmember = mia_split["D_nonmember_mia"]
    d_test_acc = mia_split["D_test_acc"]
    if len(d_nonmember) != config.mia_nonmember_size:
        raise AssertionError("D_nonmember_mia size is incorrect")
    if len(d_test_acc) != n_test - config.mia_nonmember_size:
        raise AssertionError("D_test_acc size is incorrect")
    if len(np.intersect1d(d_nonmember, d_test_acc)) != 0:
        raise AssertionError("D_nonmember_mia and D_test_acc overlap")
    if not np.array_equal(np.union1d(d_nonmember, d_test_acc), np.arange(n_test)):
        raise AssertionError("MIA split does not cover the official test set")
    if d_nonmember.min() < 0 or d_test_acc.max() >= n_test:
        raise AssertionError("MIA split indices are out of range")


UNLEARN_REF_EVAL_SIZE = 500
RETAIN_CE_FRACTION = 0.01


def create_unlearn_indices(
    split: dict[str, np.ndarray],
    val_split: dict[str, np.ndarray],
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d_t_val = np.asarray(val_split["D_t_val"], dtype=np.int64)
    if len(d_t_val) <= UNLEARN_REF_EVAL_SIZE:
        raise ValueError("D_t_val is too small for unlearning reference splits")
    ref_order = rng.permutation(d_t_val)
    d_unlearn_ref_eval = np.sort(ref_order[:UNLEARN_REF_EVAL_SIZE])
    d_unlearn_ref_train = np.sort(ref_order[UNLEARN_REF_EVAL_SIZE:])

    d_r = np.asarray(split["D_r"], dtype=np.int64)
    n_retain_ce = max(1, int(round(RETAIN_CE_FRACTION * len(d_r))))
    d_retain_ce = np.sort(rng.choice(d_r, size=n_retain_ce, replace=False))
    return {
        "D_nonmember_unlearn": np.sort(d_t_val).astype(np.int64),
        "D_unlearn_ref_train": d_unlearn_ref_train.astype(np.int64),
        "D_unlearn_ref_eval": d_unlearn_ref_eval.astype(np.int64),
        "D_retain_ce": d_retain_ce.astype(np.int64),
        "seed": np.asarray(seed, dtype=np.int64),
        "n_retain_ce": np.asarray(n_retain_ce, dtype=np.int64),
    }


def save_unlearn_split(path: str | Path, unlearn_split: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **unlearn_split)
    return path


def load_unlearn_split(path: str | Path) -> dict[str, np.ndarray]:
    loaded = np.load(path)
    return {key: loaded[key] for key in loaded.files}


def assert_unlearn_split_invariants(
    split: dict[str, np.ndarray],
    val_split: dict[str, np.ndarray],
    unlearn_split: dict[str, np.ndarray],
    mia_split: dict[str, np.ndarray] | None = None,
) -> None:
    d_f = split["D_f"]
    d_r = split["D_r"]
    d_t_train = val_split["D_t_train"]
    d_t_val = val_split["D_t_val"]
    d_nonmember = unlearn_split["D_nonmember_unlearn"]
    d_ref_train = unlearn_split["D_unlearn_ref_train"]
    d_ref_eval = unlearn_split["D_unlearn_ref_eval"]
    d_retain_ce = unlearn_split["D_retain_ce"]

    if not np.array_equal(np.sort(d_nonmember), np.sort(d_t_val)):
        raise AssertionError("D_nonmember_unlearn must equal D_t_val")
    if len(np.intersect1d(d_nonmember, d_t_train)) != 0:
        raise AssertionError("D_nonmember_unlearn overlaps M_init training data")
    if len(np.intersect1d(d_nonmember, d_f)) != 0:
        raise AssertionError("D_nonmember_unlearn overlaps D_f")
    if not np.isin(d_nonmember, d_r).all():
        raise AssertionError("D_nonmember_unlearn must come from D_r")
    if len(np.intersect1d(d_ref_train, d_ref_eval)) != 0:
        raise AssertionError("Unlearn reference train/eval overlap")
    if not np.array_equal(np.union1d(d_ref_train, d_ref_eval), np.sort(d_t_val)):
        raise AssertionError("Unlearn reference splits must partition D_t_val")
    if len(d_ref_eval) != UNLEARN_REF_EVAL_SIZE:
        raise AssertionError("D_unlearn_ref_eval size is incorrect")
    if not np.isin(d_retain_ce, d_r).all():
        raise AssertionError("D_retain_ce must be a subset of D_r")
    if len(np.intersect1d(d_retain_ce, d_f)) != 0:
        raise AssertionError("D_retain_ce overlaps D_f")
    expected_retain = max(1, int(round(RETAIN_CE_FRACTION * len(d_r))))
    if len(d_retain_ce) != expected_retain:
        raise AssertionError("D_retain_ce size is incorrect")
    if mia_split is not None:
        # Official test indices are a different index space from train.zip.
        if "D_nonmember_mia" not in mia_split:
            raise AssertionError("MIA split is missing D_nonmember_mia")


def assert_val_split_invariants(
    split: dict[str, np.ndarray], val_split: dict[str, np.ndarray]
) -> None:
    pairs = (
        ("D_t", "D_t_train", "D_t_val"),
        ("D_in", "D_in_train", "D_in_val"),
        ("D_r", "D_r_train", "D_r_val"),
    )
    for full_key, train_key, val_key in pairs:
        full = split[full_key]
        train_idx = val_split[train_key]
        val_idx = val_split[val_key]
        if len(np.intersect1d(train_idx, val_idx)) != 0:
            raise AssertionError(f"{train_key} and {val_key} overlap")
        if not np.array_equal(np.union1d(train_idx, val_idx), full):
            raise AssertionError(f"{train_key} and {val_key} do not partition {full_key}")
        expected_val = int(round(VAL_FRACTION * len(full)))
        if len(val_idx) != expected_val:
            raise AssertionError(f"{val_key} size {len(val_idx)} != {expected_val}")
    if not np.isin(split["D_f"], val_split["D_t_train"]).all():
        raise AssertionError("D_f is not fully inside D_t_train")
    if len(np.intersect1d(split["D_f"], val_split["D_t_val"])) != 0:
        raise AssertionError("D_f leaked into D_t_val")
    if not np.isin(val_split["D_t_val"], split["D_r"]).all():
        raise AssertionError("D_t_val must come from D_r so forget samples stay members")
