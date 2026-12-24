"""Load project configuration from `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _project_root() -> Path:
    env_root = os.environ.get("PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    project_root: Path
    train_zip: Path
    test_zip: Path
    existing_checkpoint: Path
    artifacts_dir: Path
    seed: int
    num_classes: int
    image_size: int
    target_train_size: int
    shadow_pool_size: int
    shadow_train_size: int
    shadow_out_size: int
    forget_size: int
    mia_nonmember_size: int
    batch_size: int
    num_workers: int
    device: str
    unlearn_alpha: float
    wgan_lambda: float
    wgan_n_critic: int
    kaggle_mode: bool

    @property
    def splits_dir(self) -> Path:
        return self.artifacts_dir / "splits"

    @property
    def stats_dir(self) -> Path:
        return self.artifacts_dir / "stats"

    @property
    def checkpoints_dir(self) -> Path:
        return self.artifacts_dir / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        return self.artifacts_dir / "metrics"

    @property
    def split_path(self) -> Path:
        return self.splits_dir / f"split_seed{self.seed}.npz"

    @property
    def val_split_path(self) -> Path:
        return self.splits_dir / f"val_split_seed{self.seed}.npz"

    @property
    def mia_split_path(self) -> Path:
        return self.splits_dir / f"mia_split_seed{self.seed}.npz"

    @property
    def unlearn_split_path(self) -> Path:
        return self.splits_dir / f"unlearn_split_seed{self.seed}.npz"

    @property
    def target_stats_path(self) -> Path:
        return self.stats_dir / "normalization_target.npz"

    @property
    def shadow_stats_path(self) -> Path:
        return self.stats_dir / "normalization_shadow.npz"

    @property
    def retrain_stats_path(self) -> Path:
        return self.stats_dir / "normalization_retrain.npz"


def load_config(env_file: str | Path | None = None) -> Config:
    root = _project_root()
    load_dotenv(env_file or (root / ".env"), override=False)
    root = Path(os.environ.get("PROJECT_ROOT", root)).expanduser().resolve()

    def path_from_env(name: str, default: str) -> Path:
        value = Path(os.environ.get(name, default))
        return value if value.is_absolute() else (root / value)

    artifacts = path_from_env("ARTIFACTS_DIR", "artifacts")
    return Config(
        project_root=root,
        train_zip=path_from_env("DATA_TRAIN_ZIP", "train.zip"),
        test_zip=path_from_env("DATA_TEST_ZIP", "test.zip"),
        existing_checkpoint=path_from_env(
            "EXISTING_CHECKPOINT", "resnet18_Cifar_continued_100.pt"
        ),
        artifacts_dir=artifacts,
        seed=int(os.environ.get("SEED", "42")),
        num_classes=int(os.environ.get("NUM_CLASSES", "100")),
        image_size=int(os.environ.get("IMAGE_SIZE", "32")),
        target_train_size=int(os.environ.get("TARGET_TRAIN_SIZE", "25000")),
        shadow_pool_size=int(os.environ.get("SHADOW_POOL_SIZE", "25000")),
        shadow_train_size=int(os.environ.get("SHADOW_TRAIN_SIZE", "20000")),
        shadow_out_size=int(os.environ.get("SHADOW_OUT_SIZE", "5000")),
        forget_size=int(os.environ.get("FORGET_SIZE", "500")),
        mia_nonmember_size=int(os.environ.get("MIA_NONMEMBER_SIZE", "500")),
        batch_size=int(os.environ.get("BATCH_SIZE", "64")),
        num_workers=int(os.environ.get("NUM_WORKERS", "2")),
        device=os.environ.get("DEVICE", "auto"),
        unlearn_alpha=float(os.environ.get("UNLEARN_ALPHA", "0.6")),
        wgan_lambda=float(os.environ.get("WGAN_LAMBDA", "10")),
        wgan_n_critic=int(os.environ.get("WGAN_N_CRITIC", "5")),
        kaggle_mode=os.environ.get("KAGGLE_MODE", "0") == "1",
    )
