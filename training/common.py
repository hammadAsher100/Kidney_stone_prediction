"""Shared dataset and metric utilities for the reproducible training scripts."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import resnet18
from torch import nn

CLASSES = ("Normal", "Cyst", "Tumor", "Stone")
CLASS_IDS = {"Cyst": 1, "Tumor": 2, "Stone": 3}


def read_manifest(path: Path, *, expected_split: str | None = None) -> list[dict[str, str]]:
    """Read a CSV with image,class,split and group_id columns."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if rows and "image" not in rows[0] and "image_path" in rows[0]:
        rows = [{**row, "image": row["image_path"]} for row in rows]
    required = {"image", "class", "split", "group_id"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"Manifest must contain {sorted(required)}: {path}")
    if any(row["class"] not in CLASSES for row in rows):
        raise ValueError("Manifest includes an unknown classifier label.")
    if expected_split and any(row["split"] != expected_split for row in rows):
        raise ValueError(f"Expected every row to belong to {expected_split!r}.")
    return rows


class ManifestImages(Dataset):
    def __init__(self, root: Path, rows: list[dict[str, str]], transform) -> None:
        self.root, self.rows, self.transform = root, rows, transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = (self.root / row["image"]).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError(f"Manifest image escapes data root: {row['image']}")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        return self.transform(image), CLASSES.index(row["class"])


def classifier_transform(preprocessing: dict, *, training: bool):
    size, resize = int(preprocessing["image_size"]), int(preprocessing["resize_size"])
    steps = [transforms.Resize(resize, interpolation=transforms.InterpolationMode.BILINEAR)]
    if training:
        steps.extend([
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(7, interpolation=transforms.InterpolationMode.BILINEAR),
        ])
    else:
        steps.append(transforms.CenterCrop(size))
    return transforms.Compose([
        *steps,
        transforms.ToTensor(),
        transforms.Normalize(preprocessing["mean"], preprocessing["std"]),
    ])


def classifier_model(pretrained: bool) -> nn.Module:
    from torchvision.models import ResNet18_Weights

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def classification_metrics(truth: list[int], predicted: list[int]) -> dict:
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for actual, guess in zip(truth, predicted, strict=True):
        matrix[actual, guess] += 1
    tp, support, guessed = np.diag(matrix), matrix.sum(axis=1), matrix.sum(axis=0)
    precision = tp / np.maximum(guessed, 1)
    recall = tp / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": float(tp.sum() / max(1, len(truth))),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(CLASSES)
        },
        "confusion_matrix_rows_true_columns_pred": matrix.tolist(),
    }


@torch.inference_mode()
def evaluate_classifier(model: nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    truth: list[int] = []
    predicted: list[int] = []
    for images, labels in loader:
        predicted.extend(model(images.to(device)).argmax(1).cpu().tolist())
        truth.extend(labels.tolist())
    return classification_metrics(truth, predicted)
