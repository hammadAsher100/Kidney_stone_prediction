"""Train and evaluate a reproducible four-class CT image classifier."""

import csv
import json
import logging
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from .annotation_data import read_rows
from .config import CLASSES, SPLITS
from .files import atomic_bytes, digest, staging_file, write_csv
from .phase1 import _snapshot

LOG = logging.getLogger(__name__)
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class KidneyImageDataset(Dataset[tuple[torch.Tensor, int, str]]):
    """Decode original image files and transform in memory, preserving the raw copy."""

    def __init__(self, data: Path, rows: list[dict[str, str]], transform: transforms.Compose) -> None:
        self.data = data
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.rows[index]
        path = self.data / row["relative_path"]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        return self.transform(image), CLASS_TO_INDEX[row["class"]], row["relative_path"]


class SmallCNN(nn.Module):
    """Provide a compact no-download baseline when pretrained weights are disabled."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(inputs), 1))


def _load_config(config_path: Path) -> tuple[dict[str, Any], Path, Path, Path]:
    options = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    paths = options["paths"]
    workspace = (config_path.resolve().parent / paths["workspace"]).resolve()
    data = (workspace / paths["project_data"]).resolve()
    outputs = (workspace / paths["outputs"]).resolve()
    cfg = options["classification"]
    if (
        cfg["architecture"] not in ("resnet18", "small_cnn")
        or type(cfg["pretrained"]) is not bool
        or (cfg["pretrained"] and cfg["architecture"] != "resnet18")
        or any(type(cfg[key]) is not int or cfg[key] < minimum for key, minimum in (
            ("image_size", 32), ("batch_size", 1), ("epochs", 1), ("patience", 1),
            ("scheduler_patience", 0), ("num_workers", 0),
        ))
        or not 0 < float(cfg["learning_rate"]) < float("inf")
        or not 0 <= float(cfg["weight_decay"]) < float("inf")
        or not 0 < float(cfg["scheduler_factor"]) < 1
    ):
        raise ValueError("Invalid classification architecture, preprocessing, or training settings.")
    return options, workspace, data, outputs


def _split_rows(data: Path, metadata: Path) -> tuple[dict[str, list[dict[str, str]]], str]:
    """Use the committed group-aware split and omit every excluded item."""
    manifest = {row["new_relative_path"]: row for row in read_rows(metadata / "copy_manifest.csv")}
    rows = {split: [] for split in SPLITS}
    seen = set()
    for row in read_rows(metadata / "splits.csv"):
        path = row["relative_path"]
        if path in seen:
            raise ValueError(f"{path}: duplicate entry in the frozen split table.")
        seen.add(path)
        if row["is_duplicate_excluded"] != "false" or row.get("exclusion_reason", "none") != "none":
            continue
        category, split = row["class"], row["split"]
        if category not in CLASS_TO_INDEX or split not in rows or manifest.get(path, {}).get("class") != category:
            raise ValueError(f"{path}: split and copy manifest labels disagree.")
        image_path = data / path
        if not image_path.is_file():
            raise ValueError(f"Missing project_data image: {path}.")
        if Path(path).parent.name != category:
            raise ValueError(f"{path}: class must match its parent directory.")
        rows[split].append(row)
    if not rows["train"] or not rows["val"] or not rows["test"]:
        raise ValueError("The shared train, validation, and test splits must all be non-empty.")
    return rows, digest(metadata / "splits.csv")


def _transforms(image_size: int, pretrained: bool) -> tuple[transforms.Compose, transforms.Compose, dict[str, object]]:
    """Keep validation deterministic and confine geometric augmentation to training."""
    mean = IMAGENET_MEAN if pretrained else (0.5, 0.5, 0.5)
    std = IMAGENET_STD if pretrained else (0.5, 0.5, 0.5)
    train = transforms.Compose([
        transforms.Resize(image_size + 32, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=7, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    evaluation = transforms.Compose([
        transforms.Resize(image_size + 32, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(image_size), transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    settings = {
        "image_size": image_size, "resize_size": image_size + 32, "channels": 3,
        "color_conversion": "PIL RGB; grayscale is replicated across three channels",
        "interpolation": "bilinear", "mean": list(mean), "std": list(std),
        "train_augmentation": ["random crop", "horizontal flip", "rotation +/- 7 degrees"],
        "validation_test_augmentation": [],
    }
    return train, evaluation, settings


def _seed_everything(seed: int) -> None:
    """Seed every random source that affects splitting, sampling, or transforms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _metrics(y_true: list[int], y_pred: list[int]) -> dict[str, object]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(len(CLASSES))),
                                    average="macro", zero_division=0)),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                  "f1": float(f1[i]), "image_count": int(support[i])}
            for i, name in enumerate(CLASSES)
        },
        "confusion_matrix": matrix.tolist(),
    }


def _evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module | None,
) -> tuple[float | None, float, list[int], list[int]]:
    model.eval()
    total_loss, total_count = 0.0, 0
    truth, predictions = [], []
    with torch.inference_mode():
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            if criterion is not None:
                total_loss += float(criterion(logits, labels).item()) * labels.size(0)
            predicted = logits.argmax(dim=1)
            truth.extend(labels.cpu().tolist())
            predictions.extend(predicted.cpu().tolist())
            total_count += labels.size(0)
    loss = total_loss / total_count if criterion is not None else None
    accuracy = accuracy_score(truth, predictions)
    return loss, float(accuracy), truth, predictions


def _save_checkpoint(path: Path, checkpoint: dict[str, object]) -> None:
    with staging_file(path) as temporary:
        torch.save(checkpoint, temporary)
        temporary.replace(path)


def _save_plots(history: list[dict[str, object]], metrics: dict[str, object], run_id: str, outputs: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = outputs / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train loss")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation loss")
    axes[0].set(title="Classification loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Train accuracy")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="Validation accuracy")
    axes[1].set(title="Classification accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(figures / f"{run_id}_loss_accuracy.png", dpi=160)
    plt.close(figure)

    matrix = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Image count")
    axis.set(title="Classification confusion matrix (test)", xlabel="Predicted class", ylabel="True class",
             xticks=range(len(CLASSES)), xticklabels=CLASSES, yticks=range(len(CLASSES)), yticklabels=CLASSES)
    plt.setp(axis.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color="white" if matrix[row, column] > matrix.max() / 2 else "black")
    figure.tight_layout()
    figure.savefig(figures / f"{run_id}_confusion_matrix.png", dpi=160)
    plt.close(figure)


def train_classification(config_path: Path) -> Path:
    """Train on the frozen train split, select by validation macro-F1, then test once."""
    config_path = config_path.resolve()
    options, workspace, data, outputs = _load_config(config_path)
    settings = options["classification"]
    metadata = data / "metadata"
    split_rows, split_sha = _split_rows(data, metadata)
    mask_manifest_sha = digest(metadata / "image_mask_manifest.csv")
    seed = int(options["seed"])
    _seed_everything(seed)
    device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    mixed_precision = device.type == "cuda"
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(12, torch.get_num_threads())))
    LOG.info("Classification device=%s; mixed_precision=%s", device, mixed_precision)
    for split in SPLITS:
        counts = Counter(row["class"] for row in split_rows[split])
        LOG.info("%s split counts: %s", split, dict(counts))

    train_transform, eval_transform, preprocessing = _transforms(
        settings["image_size"], settings["pretrained"],
    )
    train_set = KidneyImageDataset(data, split_rows["train"], train_transform)
    val_set = KidneyImageDataset(data, split_rows["val"], eval_transform)
    test_set = KidneyImageDataset(data, split_rows["test"], eval_transform)
    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = {
        "batch_size": settings["batch_size"], "num_workers": settings["num_workers"],
        "pin_memory": device.type == "cuda", "worker_init_fn": _worker_seed,
        "persistent_workers": settings["num_workers"] > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)

    train_counts = Counter(row["class"] for row in split_rows["train"])
    if set(train_counts) != set(CLASSES):
        raise ValueError("The train split must contain all four classes for weighted cross-entropy.")
    class_weights = torch.tensor(
        [len(train_set) / (len(CLASSES) * train_counts[name]) for name in CLASSES],
        dtype=torch.float32, device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    if settings["architecture"] == "resnet18":
        weights = ResNet18_Weights.DEFAULT if settings["pretrained"] else None
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        weights_url = weights.url if weights is not None else None
        if weights is not None:
            preprocessing["weight_transform_reference"] = {
                "resize": weights.transforms().resize_size,
                "crop": weights.transforms().crop_size,
                "url": weights.url,
            }
    else:
        model = SmallCNN(len(CLASSES))
        weights_url = None
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings["scheduler_factor"], patience=settings["scheduler_patience"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)

    run_id = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
    run_dir = outputs / "runs" / f"{run_id}_classification"
    model_dir = outputs / "models" / run_id
    run_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    provenance = _snapshot(run_dir, config_path, workspace)
    atomic_bytes(model_dir / "preprocessing.json", (json.dumps(preprocessing, indent=2) + "\n").encode("utf-8"))
    training_config = {
        "architecture": settings["architecture"], "pretrained": settings["pretrained"],
        "pretrained_weights_url": weights_url, "loss": "class-weighted cross entropy",
        "optimizer": "AdamW", "learning_rate_initial": settings["learning_rate"],
        "weight_decay": settings["weight_decay"],
        "scheduler": "ReduceLROnPlateau(mode=max, monitor=validation macro-F1)",
        "scheduler_patience": settings["scheduler_patience"], "scheduler_factor": settings["scheduler_factor"],
        "batch_size": settings["batch_size"], "image_size": settings["image_size"],
        "epochs_configured": settings["epochs"], "early_stopping_metric": "validation macro-F1",
        "early_stopping_patience": settings["patience"], "class_weights_train_only": class_weights.cpu().tolist(),
        "mixed_precision": mixed_precision, "device": str(device), "seed": seed,
        "split_sha256": split_sha, "image_mask_manifest_sha256": mask_manifest_sha,
        "annotation_rounds_used": [],
    }
    atomic_bytes(model_dir / "training_config.json",
                 (json.dumps(training_config, indent=2) + "\n").encode("utf-8"))
    history: list[dict[str, object]] = []
    best_score, best_epoch, wait = -1.0, 0, 0
    checkpoint = model_dir / "best_checkpoint.pt"
    started = time.perf_counter()

    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        epoch_loss, epoch_correct, epoch_count = 0.0, 0, 0
        epoch_started = time.perf_counter()
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=mixed_precision):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += float(loss.detach()) * labels.size(0)
            epoch_correct += int((logits.argmax(dim=1) == labels).sum())
            epoch_count += labels.size(0)
        train_loss = epoch_loss / epoch_count
        train_accuracy = epoch_correct / epoch_count
        val_loss, val_accuracy, val_truth, val_pred = _evaluate(model, val_loader, device, criterion)
        val_macro_f1 = f1_score(val_truth, val_pred, labels=list(range(len(CLASSES))),
                                average="macro", zero_division=0)
        scheduler.step(val_macro_f1)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "train_accuracy": train_accuracy, "val_accuracy": val_accuracy,
            "val_macro_f1": float(val_macro_f1), "learning_rate": learning_rate,
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        history.append(record)
        write_csv(run_dir / "history.csv", tuple(record), history)
        LOG.info("epoch=%d/%d train_loss=%.5f val_loss=%.5f train_accuracy=%.4f "
                 "val_accuracy=%.4f val_macro_f1=%.4f lr=%.7g seconds=%.1f",
                 epoch, settings["epochs"], train_loss, val_loss, train_accuracy,
                 val_accuracy, val_macro_f1, learning_rate, record["epoch_seconds"])
        if val_macro_f1 > best_score:
            best_score, best_epoch, wait = float(val_macro_f1), epoch, 0
            _save_checkpoint(checkpoint, {
                "architecture": settings["architecture"], "state_dict": model.state_dict(),
                "classes": list(CLASSES), "preprocessing": preprocessing,
                "pretrained": settings["pretrained"], "pretrained_weights_url": weights_url,
                "seed": seed, "best_epoch": epoch,
            })
        else:
            wait += 1
            if wait >= settings["patience"]:
                LOG.info("Early stopping after %d non-improving validation epochs.", wait)
                break

    best = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(best["state_dict"])
    model.eval()
    test_loss, test_accuracy, test_truth, test_predictions = _evaluate(model, test_loader, device, None)
    if digest(metadata / "image_mask_manifest.csv") != mask_manifest_sha:
        raise ValueError("image_mask_manifest.csv changed during classification; refusing to finalize this run.")
    test_metrics = _metrics(test_truth, test_predictions)
    test_metrics["class_order"] = list(CLASSES)
    test_metrics["accuracy"] = test_accuracy
    if test_loss is not None:
        test_metrics["test_loss"] = test_loss
    test_metrics["split_sha256"] = split_sha
    test_metrics["evaluated_images"] = len(test_set)
    atomic_bytes(run_dir / "test_metrics.json", (json.dumps(test_metrics, indent=2) + "\n").encode("utf-8"))
    atomic_bytes(model_dir / "test_metrics.json", (json.dumps(test_metrics, indent=2) + "\n").encode("utf-8"))
    write_csv(model_dir / "history.csv", tuple(history[0]), history)
    _save_plots(history, test_metrics, run_id, outputs)
    preprocessing["checkpoint"] = str(checkpoint.relative_to(workspace).as_posix())
    atomic_bytes(model_dir / "preprocessing.json", (json.dumps(preprocessing, indent=2) + "\n").encode("utf-8"))
    run_summary = {
        "status": "complete", "task": "classification", "run_id": run_id,
        "architecture": settings["architecture"], "pretrained": settings["pretrained"],
        "pretrained_weights_url": weights_url, "loss": "class-weighted cross entropy",
        "optimizer": "AdamW", "learning_rate_initial": settings["learning_rate"],
        "scheduler": "ReduceLROnPlateau(mode=max, monitor=validation macro-F1)",
        "batch_size": settings["batch_size"], "image_size": settings["image_size"],
        "epochs_configured": settings["epochs"], "epochs_trained": len(history),
        "early_stopping_metric": "validation macro-F1", "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score, "class_weights_train_only": class_weights.cpu().tolist(),
        "mixed_precision": mixed_precision, "device": str(device), "seed": seed,
        "split_sha256": split_sha, "elapsed_seconds": time.perf_counter() - started,
        "image_mask_manifest_sha256": mask_manifest_sha,
        "annotation_rounds_used": [],
        "provenance": provenance, "test_metrics_path": str((run_dir / "test_metrics.json").relative_to(workspace)),
        "checkpoint_path": str(checkpoint.relative_to(workspace)),
    }
    atomic_bytes(run_dir / "summary.json", (json.dumps(run_summary, indent=2) + "\n").encode("utf-8"))
    atomic_bytes(model_dir / "training_summary.json",
                 (json.dumps(run_summary, indent=2) + "\n").encode("utf-8"))
    LOG.info("Final test results (evaluated once): %s", test_metrics)
    LOG.info("Classification run complete: %s", run_dir)
    return run_dir
