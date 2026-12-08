"""Train and evaluate a reproducible four-class CT image classifier."""

import csv
import json
import logging
import random
import re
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
from torchvision.models import ResNet18_Weights, efficientnet_b0, resnet18

from .annotation_data import read_rows
from .config import CLASSES, SPLITS
from .files import atomic_bytes, digest, staging_file, write_csv
from .phase1 import _snapshot
from .preprocessing import Letterbox, evaluation_transform, letterbox_geometry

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
        or cfg.get("normalization", "imagenet" if cfg["pretrained"] else "symmetric") not in ("imagenet", "symmetric")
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


def _transforms(
    image_size: int, pretrained: bool, normalization: str | None = None,
    *, spatial_transform: str = "resize_crop", padding_value: int = 0,
) -> tuple[transforms.Compose, transforms.Compose, dict[str, object]]:
    """Keep validation deterministic and confine geometric augmentation to training."""
    selected_normalization = normalization or ("imagenet" if pretrained else "symmetric")
    if selected_normalization not in ("imagenet", "symmetric"):
        raise ValueError(f"Unsupported normalization scheme: {selected_normalization}.")
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if selected_normalization == "imagenet" else (
        (0.5, 0.5, 0.5), (0.5, 0.5, 0.5),
    )
    flip = transforms.RandomHorizontalFlip(p=0.5)
    if spatial_transform == "letterbox":
        spatial = [
            flip,
            transforms.RandomRotation(degrees=7, interpolation=transforms.InterpolationMode.BILINEAR,
                                      expand=True, fill=padding_value),
            Letterbox(image_size, padding_value),
        ]
    elif spatial_transform == "resize_crop":
        spatial = [
            transforms.Resize(image_size + 32, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomCrop(image_size),
            flip,
            transforms.RandomRotation(degrees=7, interpolation=transforms.InterpolationMode.BILINEAR),
        ]
    else:
        raise ValueError(f"Unsupported spatial transform: {spatial_transform}.")
    train = transforms.Compose([*spatial, transforms.ToTensor(), transforms.Normalize(mean, std)])
    settings = {
        "image_size": image_size, "resize_size": image_size + 32, "channels": 3,
        "color_conversion": "PIL RGB; grayscale is replicated across three channels",
        "interpolation": "bilinear", "mean": list(mean), "std": list(std),
        "normalization": selected_normalization,
        "train_augmentation": ["random crop", "horizontal flip", "rotation +/- 7 degrees"],
        "validation_test_augmentation": [],
    }
    settings["spatial_transform"] = spatial_transform
    if spatial_transform == "letterbox":
        del settings["resize_size"]
        settings["padding_value"] = padding_value
        settings["mask_padding_value"] = 0
        settings["mask_interpolation"] = "nearest"
        settings["train_augmentation"] = ["horizontal flip", "expanded rotation +/- 7 degrees before letterbox"]
    return train, evaluation_transform(settings), settings


def class_weight_values(counts: dict[str, int], class_order: tuple[str, ...] = CLASSES) -> list[float]:
    """Compute inverse-frequency weights from training counts only."""
    if set(counts) != set(class_order) or any(type(counts[name]) is not int or counts[name] < 1 for name in class_order):
        raise ValueError("Every class needs a positive integer training count.")
    total = sum(counts.values())
    return [total / (len(class_order) * counts[name]) for name in class_order]


def map_points_to_letterbox(points: list[tuple[float, float]], width: int, height: int,
                            target_size: int) -> list[tuple[float, float]]:
    """Map source pixel coordinates into a square letterbox canvas."""
    scale, resized_width, resized_height, left, top = letterbox_geometry(width, height, target_size)
    sx, sy = resized_width / width, resized_height / height
    return [(x * sx + left, y * sy + top) for x, y in points]


def map_points_from_letterbox(points: list[tuple[float, float]], width: int, height: int,
                              target_size: int) -> list[tuple[float, float]]:
    """Map square-letterbox coordinates back to the source image."""
    _, resized_width, resized_height, left, top = letterbox_geometry(width, height, target_size)
    sx, sy = resized_width / width, resized_height / height
    return [((x - left) / sx, (y - top) / sy) for x, y in points]


def claim_final_lock(outputs: Path, checkpoint_sha256: str, *, force: bool = False, synthetic: bool = False) -> Path:
    """Prevent accidental repeat test evaluation for the same immutable checkpoint."""
    lock_dir = outputs / "final_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    prefix = "SYNTHETIC_" if synthetic else ""
    lock_path = lock_dir / f"{prefix}{checkpoint_sha256}.json"
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    if re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None:
        raise ValueError("A final-evaluation lock requires a full lowercase SHA-256 checkpoint hash.")
    record = {"checkpoint_sha256": checkpoint_sha256, "events": [{"at": now, "forced": bool(force)}]}
    if synthetic:
        record["dataset"] = "SYNTHETIC"
    try:
        with lock_path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.write("\n")
        if force:
            LOG.warning("Final evaluation forced for checkpoint %s", checkpoint_sha256)
    except FileExistsError:
        if not force:
            raise ValueError(
                f"Final evaluation is locked for checkpoint {checkpoint_sha256}; pass --force to repeat it."
            )
        record = json.loads(lock_path.read_text(encoding="utf-8"))
        record.setdefault("events", []).append({"at": now, "forced": True})
        atomic_bytes(lock_path, (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        LOG.warning("Final evaluation forced for checkpoint %s", checkpoint_sha256)
    return lock_path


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

    if not metrics:
        return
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


def train_classification(config_path: Path, *, final: bool = True, force: bool = False) -> Path:
    """Train on the frozen train split, select by validation macro-F1, then test once."""
    if not final:
        raise ValueError("Classification training requires the explicit --final evaluation lock.")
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
        settings["image_size"], settings["pretrained"], settings.get("normalization"),
        spatial_transform=settings.get("spatial_transform", "resize_crop"),
        padding_value=settings.get("padding_value", 0),
    )
    train_set = KidneyImageDataset(data, split_rows["train"], train_transform)
    val_set = KidneyImageDataset(data, split_rows["val"], eval_transform)
    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = {
        "batch_size": settings["batch_size"], "num_workers": settings["num_workers"],
        "pin_memory": device.type == "cuda", "worker_init_fn": _worker_seed,
        "persistent_workers": settings["num_workers"] > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    train_counts = Counter(row["class"] for row in split_rows["train"])
    if set(train_counts) != set(CLASSES):
        raise ValueError("The train split must contain all four classes for weighted cross-entropy.")
    class_weights = torch.tensor(class_weight_values(dict(train_counts)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    if settings["architecture"] == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if settings["pretrained"] else None
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        weights_url = weights.url if weights is not None else None
        weights_sha256 = None
        weights_provenance = None
        if weights is not None:
            preprocessing["weight_transform_reference"] = {
                "resize": weights.transforms().resize_size,
                "crop": weights.transforms().crop_size,
                "url": weights.url,
            }
            weight_file = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
            weights_sha256 = digest(weight_file) if weight_file.is_file() else None
            weights_provenance = {
                "torchvision_weights_enum": f"torchvision.models.ResNet18_Weights.{weights.name}",
                "source_url": weights.url,
                "weights_file": weight_file.name,
                "weights_file_size_bytes": weight_file.stat().st_size if weight_file.is_file() else None,
                "weights_file_sha256": weights_sha256,
            }
    else:
        model = SmallCNN(len(CLASSES))
        weights_url = None
        weights_sha256 = None
        weights_provenance = None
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
        "pretrained_weights_enum": "torchvision.models.ResNet18_Weights.IMAGENET1K_V1" if weights_url else None,
        "pretrained_weights_url": weights_url, "pretrained_weights_sha256": weights_sha256,
        "loss": "class-weighted cross entropy",
        "optimizer": "AdamW", "learning_rate_initial": settings["learning_rate"],
        "weight_decay": settings["weight_decay"],
        "scheduler": "ReduceLROnPlateau(mode=max, monitor=validation macro-F1)",
        "scheduler_patience": settings["scheduler_patience"], "scheduler_factor": settings["scheduler_factor"],
        "batch_size": settings["batch_size"], "image_size": settings["image_size"],
        "epochs_configured": settings["epochs"], "early_stopping_metric": "validation macro-F1",
        "early_stopping_patience": settings["patience"],
        "train_class_counts_post_dedup": {name: train_counts[name] for name in CLASSES},
        "class_weights_formula": "n_train / (n_classes * class_count)",
        "class_weights_train_only": class_weights.cpu().tolist(),
        "class_weights_used_by_class": {
            name: float(class_weights[index].detach().cpu()) for index, name in enumerate(CLASSES)
        },
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "mixed_precision": mixed_precision, "device": str(device), "seed": seed,
        "split_sha256": split_sha, "image_mask_manifest_sha256": mask_manifest_sha,
        "annotation_rounds_used": [],
    }
    atomic_bytes(model_dir / "training_config.json",
                 (json.dumps(training_config, indent=2) + "\n").encode("utf-8"))
    if weights_provenance is not None:
        atomic_bytes(model_dir / "weights_provenance.json",
                     (json.dumps(weights_provenance, indent=2, sort_keys=True) + "\n").encode("utf-8"))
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
    checkpoint_sha256 = digest(checkpoint)
    minimum = settings.get("minimum_validation_macro_f1_for_test")
    selected = minimum is None or best_score >= float(minimum)
    lock_path = None
    test_metrics = {}
    training_config["checkpoint_sha256"] = checkpoint_sha256
    atomic_bytes(model_dir / "training_config.json",
                 (json.dumps(training_config, indent=2) + "\n").encode("utf-8"))
    LOG.info("Validation selection: best=%.8f minimum=%s selected=%s", best_score, minimum, selected)
    if selected:
        test_set = KidneyImageDataset(data, split_rows["test"], eval_transform)
        test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
        lock_path = claim_final_lock(outputs, checkpoint_sha256, force=force)
        LOG.info("Final evaluation lock=%s forced=%s", lock_path, force)
        predictions = _test_prediction_rows(model, test_loader, device, checkpoint_sha256)
        if digest(metadata / "image_mask_manifest.csv") != mask_manifest_sha or digest(checkpoint) != checkpoint_sha256:
            raise ValueError("The mask manifest or checkpoint changed during classification.")
        write_csv(model_dir / "test_predictions.csv", predictions[0].keys(), predictions)
        test_metrics = _metrics([CLASS_TO_INDEX[r["true_label"]] for r in predictions],
                                [CLASS_TO_INDEX[r["predicted_label"]] for r in predictions])
        test_metrics.update(class_order=list(CLASSES), checkpoint_sha256=checkpoint_sha256,
                            split_sha256=split_sha, evaluated_images=len(predictions))
        for directory in (run_dir, model_dir):
            atomic_bytes(directory / "test_metrics.json", (json.dumps(test_metrics, indent=2) + "\n").encode("utf-8"))
    write_csv(model_dir / "history.csv", tuple(history[0]), history)
    _save_plots(history, test_metrics, run_id, outputs)
    preprocessing["checkpoint"] = str(checkpoint.relative_to(workspace).as_posix())
    atomic_bytes(model_dir / "preprocessing.json", (json.dumps(preprocessing, indent=2) + "\n").encode("utf-8"))
    run_summary = {
        "status": "complete", "task": "classification", "run_id": run_id,
        "architecture": settings["architecture"], "pretrained": settings["pretrained"],
        "pretrained_weights_enum": "torchvision.models.ResNet18_Weights.IMAGENET1K_V1" if weights_url else None,
        "pretrained_weights_url": weights_url, "pretrained_weights_sha256": weights_sha256,
        "loss": "class-weighted cross entropy",
        "optimizer": "AdamW", "learning_rate_initial": settings["learning_rate"],
        "scheduler": "ReduceLROnPlateau(mode=max, monitor=validation macro-F1)",
        "batch_size": settings["batch_size"], "image_size": settings["image_size"],
        "epochs_configured": settings["epochs"], "epochs_trained": len(history),
        "early_stopping_metric": "validation macro-F1", "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score, "class_weights_train_only": class_weights.cpu().tolist(),
        "mixed_precision": mixed_precision, "device": str(device), "seed": seed,
        "split_sha256": split_sha, "elapsed_seconds": time.perf_counter() - started,
        "train_class_counts_post_dedup": {name: train_counts[name] for name in CLASSES},
        "class_weights_used_by_class": {
            name: float(class_weights[index].detach().cpu()) for index, name in enumerate(CLASSES)
        },
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
         "checkpoint_sha256": checkpoint_sha256,
        "final_evaluation_lock": str(lock_path.relative_to(workspace)) if lock_path else None,
        "minimum_validation_macro_f1_for_test": minimum, "selected_for_test": selected,
        "image_mask_manifest_sha256": mask_manifest_sha,
        "annotation_rounds_used": [],
        "provenance": provenance, "test_metrics_path": str((run_dir / "test_metrics.json").relative_to(workspace)) if selected else None,
        "checkpoint_path": str(checkpoint.relative_to(workspace)),
    }
    atomic_bytes(run_dir / "summary.json", (json.dumps(run_summary, indent=2) + "\n").encode("utf-8"))
    atomic_bytes(model_dir / "training_summary.json",
                 (json.dumps(run_summary, indent=2) + "\n").encode("utf-8"))
    if selected:
        LOG.info("Final test results (evaluated once): %s", test_metrics)
    LOG.info("Classification run complete: %s", run_dir)
    return run_dir


def _test_prediction_rows(model: nn.Module, loader: DataLoader, device: torch.device,
                          checkpoint_sha256: str) -> list[dict[str, object]]:
    """Record both predictions and scores in one pass through a locked test split."""
    predictions: list[dict[str, object]] = []
    with torch.inference_mode():
        for images, labels, paths in loader:
            probabilities = torch.softmax(model(images.to(device)), dim=1).cpu().numpy()
            for true_index, row_probabilities, image_path in zip(labels.tolist(), probabilities, paths):
                predicted_index = int(np.argmax(row_probabilities))
                predictions.append({
                    "relative_path": image_path, "true_label": CLASSES[true_index],
                    "predicted_label": CLASSES[predicted_index],
                    **{f"prob_{name}": float(row_probabilities[index])
                       for index, name in enumerate(CLASSES)},
                    "checkpoint_sha256": checkpoint_sha256,
                })
    return predictions


def save_checkpoint_predictions(config_path: Path, checkpoint_path: Path, *, force: bool) -> Path:
    """Save test probabilities from an existing checkpoint without calculating evaluation metrics."""
    config_path = config_path.resolve()
    checkpoint_path = checkpoint_path.resolve()
    options, workspace, data, outputs = _load_config(config_path)
    model_dir = checkpoint_path.parent
    metrics_path = model_dir / "test_metrics.json"
    prediction_path = model_dir / "test_predictions.csv"
    if metrics_path.is_file() and prediction_path.exists() and not force:
        raise ValueError("Test predictions already exist; pass --force to regenerate them.")
    if metrics_path.is_file() and not force:
        raise ValueError("This checkpoint already has final test metrics; prediction inference requires --force.")
    training_config_path = model_dir / "training_config.json"
    preprocessing_path = model_dir / "preprocessing.json"
    if not checkpoint_path.is_file() or not training_config_path.is_file() or not preprocessing_path.is_file():
        raise ValueError("Checkpoint, training_config.json, and preprocessing.json must share a model folder.")
    checkpoint_hash = digest(checkpoint_path)
    training_config = json.loads(training_config_path.read_text(encoding="utf-8"))
    preprocessing = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    existing_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None
    _, split_hash = _split_rows(data, data / "metadata")
    if existing_metrics and existing_metrics.get("split_sha256") != split_hash:
        raise ValueError("The current split does not match the saved checkpoint's test metrics.")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    embedded_preprocessing = payload.get("preprocessing")
    compare_preprocessing = {key: value for key, value in preprocessing.items() if key != "checkpoint"}
    if embedded_preprocessing != compare_preprocessing:
        raise ValueError("Saved preprocessing.json differs from the transform parameters in the checkpoint.")
    if payload.get("classes") != list(CLASSES):
        raise ValueError("Checkpoint class order is not the configured four-class order.")
    eval_transform = evaluation_transform(preprocessing)
    rows_by_split, _ = _split_rows(data, data / "metadata")
    test_rows = rows_by_split["test"]
    dataset = KidneyImageDataset(data, test_rows, eval_transform)
    loader = DataLoader(dataset, batch_size=int(training_config["batch_size"]), shuffle=False,
                        num_workers=0, pin_memory=False)
    device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    if payload["architecture"] == "resnet18":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    elif payload["architecture"] == "small_cnn":
        model = SmallCNN(len(CLASSES))
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {payload['architecture']}.")
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    if device.type == "cpu":
        torch.set_num_threads(min(12, torch.get_num_threads()))
    lock_path = claim_final_lock(outputs, checkpoint_hash, force=force)
    LOG.info("Prediction inference on final test data; forced=%s checkpoint_sha256=%s", force, checkpoint_hash)
    predictions = _test_prediction_rows(model, loader, device, checkpoint_hash)
    if digest(checkpoint_path) != checkpoint_hash:
        raise ValueError("Checkpoint changed during prediction inference; refusing to save predictions.")
    write_csv(prediction_path, predictions[0].keys(), predictions)
    inference_record = {
        "split": "test", "images": len(predictions), "checkpoint_sha256": checkpoint_hash,
        "forced": force, "final_lock": str(lock_path.relative_to(workspace)),
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "metrics_computed": False,
    }
    atomic_bytes(model_dir / "prediction_inference.json",
                 (json.dumps(inference_record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    LOG.info("Saved %d per-image predictions to %s; no metrics were recomputed.", len(predictions), prediction_path)
    return prediction_path
