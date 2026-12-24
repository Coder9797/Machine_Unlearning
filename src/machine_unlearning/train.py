"""Training loop for the CIFAR-style ResNet-18 classifiers."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from machine_unlearning.checkpoint import load_checkpoint, save_checkpoint
from machine_unlearning.evaluate import evaluate_accuracy
from machine_unlearning.model import build_cifar_resnet18, hardware_name
from machine_unlearning.timing import make_timing_record, utc_now


class AugmentedCifarDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool = True):
        self.images = torch.from_numpy(np.asarray(images, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        self.train = train

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int):
        image = self.images[index]
        if self.train:
            image = torch.nn.functional.pad(image, (4, 4, 4, 4), mode="reflect")
            top = int(torch.randint(0, 9, (1,)).item())
            left = int(torch.randint(0, 9, (1,)).item())
            image = image[:, top : top + 32, left : left + 32]
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[2])
        return image, self.labels[index]


def train_classifier(
    *,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    val_images: np.ndarray,
    val_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    device: torch.device,
    checkpoint_path,
    job_name: str,
    epochs: int = 50,
    batch_size: int = 64,
    num_classes: int = 100,
    seed: int = 42,
    init_checkpoint=None,
    notes: str = "Phase 4 training",
) -> dict:
    torch.manual_seed(seed)
    model = build_cifar_resnet18(num_classes).to(device)
    if init_checkpoint is not None:
        load_checkpoint(model, init_checkpoint, map_location=device)
        print(f"{job_name} loaded weights from {init_checkpoint}", flush=True)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    train_loader = DataLoader(
        AugmentedCifarDataset(train_images, train_labels, train=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 if device.type == "cuda" else 0,
    )

    history = []
    per_epoch_seconds = []
    best_val_acc = -1.0
    start_timestamp = utc_now()
    t0 = time.perf_counter()

    if init_checkpoint is not None:
        initial_val = evaluate_accuracy(
            model, val_images, val_labels, device, batch_size=batch_size
        )
        best_val_acc = float(initial_val["accuracy_percent"])
        save_checkpoint(model, checkpoint_path)
        print(
            f"{job_name} resume baseline val_acc={best_val_acc:.2f}%",
            flush=True,
        )

    for epoch in range(1, epochs + 1):
        epoch_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0
        for images, labels in train_loader:
            images = images.to(device=device, dtype=torch.float32)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * labels.size(0)
            running_correct += int((logits.argmax(dim=1) == labels).sum().item())
            running_total += int(labels.size(0))

        train_acc = 100.0 * running_correct / running_total
        train_loss = running_loss / running_total
        val_eval = evaluate_accuracy(
            model, val_images, val_labels, device, batch_size=batch_size
        )
        val_acc = float(val_eval["accuracy_percent"])
        scheduler.step(val_acc)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        epoch_seconds = time.perf_counter() - epoch_t0
        per_epoch_seconds.append(epoch_seconds)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy_percent": train_acc,
                "val_accuracy_percent": val_acc,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "seconds": epoch_seconds,
            }
        )
        print(
            f"{job_name} epoch {epoch:02d}/{epochs} "
            f"loss={train_loss:.4f} train_acc={train_acc:.2f}% "
            f"val_acc={val_acc:.2f}% "
            f"lr={optimizer.param_groups[0]['lr']:.6g} time={epoch_seconds:.1f}s",
            flush=True,
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, checkpoint_path)

    total_seconds = time.perf_counter() - t0
    end_timestamp = utc_now()

    load_checkpoint(model, checkpoint_path, map_location=device)
    train_eval = evaluate_accuracy(
        model, train_images, train_labels, device, batch_size=batch_size
    )
    val_eval = evaluate_accuracy(
        model, val_images, val_labels, device, batch_size=batch_size
    )
    test_eval = evaluate_accuracy(
        model, test_images, test_labels, device, batch_size=batch_size
    )
    timing = make_timing_record(
        job_name=job_name,
        device=str(device),
        hardware_name=hardware_name(device),
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        total_seconds=total_seconds,
        number_of_epochs=epochs,
        number_of_training_samples=int(len(train_labels)),
        per_epoch_seconds=per_epoch_seconds,
        notes=notes,
    )
    return {
        "job_name": job_name,
        "checkpoint_path": str(checkpoint_path),
        "epochs": epochs,
        "best_val_accuracy_percent": best_val_acc,
        "final_train_accuracy_percent": train_eval["accuracy_percent"],
        "final_val_accuracy_percent": val_eval["accuracy_percent"],
        "test_accuracy_percent": test_eval["accuracy_percent"],
        "train_correct": train_eval["correct"],
        "val_correct": val_eval["correct"],
        "test_correct": test_eval["correct"],
        "n_train": train_eval["total"],
        "n_val": val_eval["total"],
        "n_test": test_eval["total"],
        "history": history,
        "timing": timing,
    }
