"""Reproducible, test-only and train/validation-only audits for Phase 3."""

import csv
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import efficientnet_b0

from .annotation_data import read_rows
from .classification import (
    CLASS_TO_INDEX, CLASSES, KidneyImageDataset,
    _load_config, _seed_everything, _split_rows, _transforms, _worker_seed, class_weight_values,
)
from .files import atomic_bytes, digest, write_csv

LOG = logging.getLogger(__name__)


def bootstrap_saved_predictions(prediction_path: Path, output_dir: Path, *, samples: int = 2000,
                                seed: int = 42) -> dict[str, Any]:
    """Bootstrap saved labels only; no checkpoint or image is read or re-evaluated."""
    if samples < 1:
        raise ValueError("Bootstrap sample count must be positive.")
    with prediction_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Saved prediction CSV is empty.")
    checkpoint_hashes = {row["checkpoint_sha256"] for row in rows}
    if len(checkpoint_hashes) != 1:
        raise ValueError("Prediction rows contain mixed checkpoint hashes.")
    y_true = np.asarray([CLASS_TO_INDEX[row["true_label"]] for row in rows], dtype=np.int64)
    y_pred = np.asarray([CLASS_TO_INDEX[row["predicted_label"]] for row in rows], dtype=np.int64)
    probability = np.asarray([[float(row[f"prob_{name}"]) for name in CLASSES] for row in rows])
    n = len(rows)
    rng = np.random.default_rng(seed)
    bootstrap: dict[str, list[float]] = {"accuracy": [], "macro_f1": []}
    recall_samples = {name: [] for name in CLASSES}
    class_indices = np.arange(len(CLASSES))
    for _ in range(samples):
        indices = rng.integers(0, n, size=n)
        truth, prediction = y_true[indices], y_pred[indices]
        bootstrap["accuracy"].append(float(accuracy_score(truth, prediction)))
        bootstrap["macro_f1"].append(float(f1_score(
            truth, prediction, labels=class_indices, average="macro", zero_division=0,
        )))
        recalls = recall_score(truth, prediction, labels=class_indices, average=None, zero_division=0)
        for index, name in enumerate(CLASSES):
            recall_samples[name].append(float(recalls[index]))

    def interval(values: list[float]) -> list[float]:
        return [float(value) for value in np.percentile(values, [2.5, 97.5])]

    report = {
        "method": "image-level percentile bootstrap with replacement",
        "resamples": samples, "seed": seed, "images_per_resample": n,
        "checkpoint_sha256": next(iter(checkpoint_hashes)),
        "point_estimates": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=class_indices,
                                        average="macro", zero_division=0)),
            "recall": {
                name: float(recall_score(y_true, y_pred, labels=class_indices,
                                         average=None, zero_division=0)[index])
                for index, name in enumerate(CLASSES)
            },
        },
        "confidence_interval_95": {
            "accuracy": interval(bootstrap["accuracy"]),
            "macro_f1": interval(bootstrap["macro_f1"]),
            "recall": {name: interval(values) for name, values in recall_samples.items()},
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_bytes(output_dir / "bootstrap_intervals.json",
                 (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    errors = []
    for row, probs in zip(rows, probability):
        if row["true_label"] == row["predicted_label"]:
            continue
        errors.append({
            "relative_path": row["relative_path"], "true_label": row["true_label"],
            "predicted_label": row["predicted_label"], "confidence": float(probs.max()),
            "predicted_class_probability": float(probs[CLASS_TO_INDEX[row["predicted_label"]]]),
        })
    errors.sort(key=lambda row: (-row["confidence"], row["relative_path"]))
    write_csv(output_dir / "top_10_confident_misclassifications.csv",
              ("relative_path", "true_label", "predicted_label", "confidence",
               "predicted_class_probability"), errors[:10])
    confusion = [[int(np.sum((y_true == true) & (y_pred == pred)))
                  for pred in class_indices] for true in class_indices]
    error_report = {
        "confusion_rows_true_columns_predicted": confusion,
        "stone_error_destinations": {
            CLASSES[index]: confusion[CLASS_TO_INDEX["Stone"]][index]
            for index in class_indices if CLASSES[index] != "Stone"
        },
        "misclassification_count": len(errors), "top_10": errors[:10],
    }
    atomic_bytes(output_dir / "error_audit.json",
                 (json.dumps(error_report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return report


def _raw_intensity_features(path: Path, width: int, height: int, border_fraction: float) -> list[float]:
    """Summarize image intensity without passing image pixels to the metadata classifier."""
    with Image.open(path) as source:
        gray = np.asarray(ImageOps.exif_transpose(source).convert("L"), dtype=np.float32)
    h, w = gray.shape
    if (w, h) != (width, height):
        raise ValueError(f"Manifest dimensions do not match decoded image {path}.")
    bh, bw = max(1, round(h * border_fraction)), max(1, round(w * border_fraction))
    strips = (gray[:bh, :], gray[-bh:, :], gray[:, :bw], gray[:, -bw:])
    return [
        float(width), float(height), width / height, float(gray.mean()), float(gray.std()),
        *(value for strip in strips for value in (float(strip.mean()), float(strip.std()))),
    ]


class _OccludedDataset(Dataset):
    """Apply validation-only blanking in memory before the saved deterministic transform."""

    def __init__(self, data: Path, rows: list[dict[str, str]], transform: transforms.Compose,
                 mode: str, fraction: float) -> None:
        self.data, self.rows, self.transform = data, rows, transform
        self.mode, self.fraction = mode, fraction

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        path = self.data / row["relative_path"]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        array = np.array(image, copy=True)
        height, width = array.shape[:2]
        if self.mode == "center":
            box_width, box_height = round(width * self.fraction), round(height * self.fraction)
            left, top = (width - box_width) // 2, (height - box_height) // 2
            array[top:top + box_height, left:left + box_width] = 0
        elif self.mode == "border":
            bx, by = max(1, round(width * self.fraction)), max(1, round(height * self.fraction))
            array[:by, :] = 0
            array[-by:, :] = 0
            array[:, :bx] = 0
            array[:, -bx:] = 0
        else:
            raise ValueError(f"Unknown occlusion mode {self.mode}.")
        return self.transform(Image.fromarray(array)), CLASS_TO_INDEX[row["class"]]


def _model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    from .classification import SmallCNN

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if payload["architecture"] == "resnet18":
        from torchvision.models import resnet18
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    elif payload["architecture"] == "small_cnn":
        model = SmallCNN(len(CLASSES))
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {payload['architecture']}.")
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload


def shortcut_audit(config_path: Path, model_dir: Path) -> dict[str, Any]:
    """Run only train/validation metadata, shortcut, and occlusion analyses."""
    options, workspace, data, outputs = _load_config(config_path.resolve())
    settings = options["classification"]
    audit_config = settings["shortcut_audit"]
    seed = int(options["seed"])
    border_fraction = float(audit_config["border_fraction"])
    central_fraction = float(audit_config["central_fraction"])
    if not 0 < border_fraction < 0.5 or not 0 < central_fraction <= 1:
        raise ValueError("Shortcut audit fractions must be in valid ranges.")
    split_rows, _ = _split_rows(data, data / "metadata")
    retained = split_rows["train"] + split_rows["val"]
    manifest = {row["new_relative_path"]: row for row in read_rows(data / "metadata" / "copy_manifest.csv")}
    audit_root = outputs / "figures" / "shortcut_audit"
    audit_root.mkdir(parents=True, exist_ok=True)
    dimensions, size_data, feature_rows, feature_labels, feature_splits = [], [], [], [], []
    size_values = np.asarray([int(manifest[row["relative_path"]]["size_bytes"]) for row in retained])
    q1, q2 = np.quantile(size_values, [1 / 3, 2 / 3])
    for row in retained:
        item = manifest[row["relative_path"]]
        width, height, size = int(item["width"]), int(item["height"]), int(item["size_bytes"])
        dim = f"{width}x{height}"
        bucket_index = int(np.searchsorted([q1, q2], size, side="right"))
        bucket = ("Q1", "Q2", "Q3")[bucket_index]
        dimensions.append({"class": row["class"], "split": row["split"], "dimensions": dim, "count": 1})
        size_data.append({"class": row["class"], "split": row["split"], "file_size_bucket": bucket, "count": 1})
        feature_rows.append(_raw_intensity_features(data / row["relative_path"], width, height, border_fraction))
        feature_labels.append(CLASS_TO_INDEX[row["class"]])
        feature_splits.append(row["split"])
    _write_crosstab(audit_root / "class_by_dimensions.csv", dimensions, "dimensions")
    _write_crosstab(audit_root / "class_by_file_size_bucket.csv", size_data, "file_size_bucket")
    feature_array = np.asarray(feature_rows, dtype=np.float64)
    labels = np.asarray(feature_labels, dtype=np.int64)
    train_index = np.asarray([split == "train" for split in feature_splits])
    val_index = np.asarray([split == "val" for split in feature_splits])
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    classifier.fit(feature_array[train_index], labels[train_index])
    metadata_pred = classifier.predict(feature_array[val_index])
    train_majority = Counter(labels[train_index]).most_common(1)[0][0]
    majority_pred = np.full(int(val_index.sum()), train_majority)

    preprocessing = json.loads((model_dir / "preprocessing.json").read_text(encoding="utf-8"))
    checkpoint_path = model_dir / "best_checkpoint.pt"
    checkpoint_hash = digest(checkpoint_path)
    model, payload = _model_from_checkpoint(checkpoint_path, torch.device("cpu"))
    if payload.get("preprocessing") != {k: v for k, v in preprocessing.items() if k != "checkpoint"}:
        raise ValueError("Checkpoint and saved preprocessing metadata do not match.")
    size = int(preprocessing["image_size"])
    resize = int(preprocessing["resize_size"])
    eval_transform = transforms.Compose([
        transforms.Resize(resize, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(size), transforms.ToTensor(),
        transforms.Normalize(preprocessing["mean"], preprocessing["std"]),
    ])
    val_rows = split_rows["val"]
    batch_size = int(json.loads((model_dir / "training_config.json").read_text())["batch_size"])
    device = torch.device("cpu")
    model.to(device).eval()
    occlusion_scores: dict[str, dict[str, float]] = {}
    for name, fraction in (("center", central_fraction), ("border", border_fraction)):
        dataset = _OccludedDataset(data, val_rows, eval_transform, name, fraction)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        truths, predictions = [], []
        with torch.inference_mode():
            for images, targets in loader:
                predicted = model(images).argmax(dim=1)
                truths.extend(targets.numpy().tolist())
                predictions.extend(predicted.numpy().tolist())
        occlusion_scores[name] = {
            "accuracy": float(accuracy_score(truths, predictions)),
            "macro_f1": float(f1_score(truths, predictions, labels=range(4), average="macro", zero_division=0)),
        }
    history = list(csv.DictReader((model_dir / "history.csv").open(newline="", encoding="utf-8-sig")))
    best_epoch = int(json.loads((model_dir / "training_summary.json").read_text())["best_epoch"])
    baseline_row = next(row for row in history if int(row["epoch"]) == best_epoch)
    central_high = occlusion_scores["center"]["accuracy"] >= float(audit_config["high_accuracy_threshold"])
    result = {
        "data_splits": ["train", "val"], "test_used": False,
        "train_images": int(train_index.sum()), "validation_images": int(val_index.sum()),
        "file_size_bucket_cutoffs_bytes": [float(q1), float(q2)],
        "train_majority_class": CLASSES[train_majority],
        "majority_baseline_val_accuracy": float(accuracy_score(labels[val_index], majority_pred)),
        "metadata_classifier_val_accuracy": float(accuracy_score(labels[val_index], metadata_pred)),
        "pretrained_checkpoint_sha256": checkpoint_hash,
        "original_validation_accuracy": float(baseline_row["val_accuracy"]),
        "original_validation_macro_f1": float(baseline_row["val_macro_f1"]),
        "central_occlusion_fraction_of_each_dimension": central_fraction,
        "border_strip_fraction_of_each_dimension": border_fraction,
        "central_occlusion": occlusion_scores["center"],
        "border_occlusion": occlusion_scores["border"],
        "central_occlusion_accuracy_high_threshold": float(audit_config["high_accuracy_threshold"]),
        "central_occlusion_accuracy_high": bool(central_high),
    }
    fields = (
        "majority_baseline_val_accuracy", "metadata_classifier_val_accuracy",
        "original_validation_accuracy", "original_validation_macro_f1",
        "center_occlusion_accuracy", "center_occlusion_macro_f1",
        "border_occlusion_accuracy", "border_occlusion_macro_f1", "central_occlusion_accuracy_high",
    )
    write_csv(audit_root / "shortcut_audit.csv", fields, [{
        "majority_baseline_val_accuracy": result["majority_baseline_val_accuracy"],
        "metadata_classifier_val_accuracy": result["metadata_classifier_val_accuracy"],
        "original_validation_accuracy": result["original_validation_accuracy"],
        "original_validation_macro_f1": result["original_validation_macro_f1"],
        "center_occlusion_accuracy": occlusion_scores["center"]["accuracy"],
        "center_occlusion_macro_f1": occlusion_scores["center"]["macro_f1"],
        "border_occlusion_accuracy": occlusion_scores["border"]["accuracy"],
        "border_occlusion_macro_f1": occlusion_scores["border"]["macro_f1"],
        "central_occlusion_accuracy_high": central_high,
    }])
    atomic_bytes(audit_root / "shortcut_audit.json",
                 (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    _plot_shortcut_audit(audit_root, result)
    table_row = {
        "majority_baseline_val_accuracy": result["majority_baseline_val_accuracy"],
        "metadata_classifier_val_accuracy": result["metadata_classifier_val_accuracy"],
        "original_validation_accuracy": result["original_validation_accuracy"],
        "original_validation_macro_f1": result["original_validation_macro_f1"],
        "center_occlusion_accuracy": occlusion_scores["center"]["accuracy"],
        "center_occlusion_macro_f1": occlusion_scores["center"]["macro_f1"],
        "border_occlusion_accuracy": occlusion_scores["border"]["accuracy"],
        "border_occlusion_macro_f1": occlusion_scores["border"]["macro_f1"],
        "central_occlusion_accuracy_high": central_high,
    }
    write_csv(audit_root.parent / "shortcut_audit.csv", fields, [table_row])
    atomic_bytes(audit_root.parent / "shortcut_audit.png", (audit_root / "shortcut_audit.png").read_bytes())
    return result


def _write_crosstab(path: Path, rows: list[dict[str, Any]], column: str) -> None:
    counts = Counter((row["class"], row["split"], row[column]) for row in rows)
    result = [{"class": key[0], "split": key[1], column: key[2], "count": count}
              for key, count in sorted(counts.items())]
    write_csv(path, ("class", "split", column, "count"), result)


def _plot_shortcut_audit(output_dir: Path, result: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Majority", "Metadata", "Original", "Center blank", "Border blank"]
    accuracy = [result["majority_baseline_val_accuracy"], result["metadata_classifier_val_accuracy"],
                result["original_validation_accuracy"], result["central_occlusion"]["accuracy"],
                result["border_occlusion"]["accuracy"]]
    macro_f1 = [np.nan, np.nan, result["original_validation_macro_f1"],
                result["central_occlusion"]["macro_f1"], result["border_occlusion"]["macro_f1"]]
    x = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.bar(x - 0.18, accuracy, width=0.36, label="Accuracy")
    axis.bar(x + 0.18, macro_f1, width=0.36, label="Macro-F1")
    axis.set(title="Shortcut audit (train/validation only)", xlabel="Audit", ylabel="Score",
             xticks=x, xticklabels=labels, ylim=(0, 1.05))
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "shortcut_audit.png", dpi=160)
    plt.close(fig)


def benchmark_efficientnet_epoch(config_path: Path, model_dir: Path) -> dict[str, Any]:
    """Time one full train plus validation epoch with random EfficientNet weights and no test access."""
    options, _, data, outputs = _load_config(config_path.resolve())
    settings = options["classification"]
    split_rows, _ = _split_rows(data, data / "metadata")
    _seed_everything(int(options["seed"]))
    torch.set_num_threads(max(1, min(12, torch.get_num_threads())))
    train_tf, val_tf, _ = _transforms(settings["image_size"], False, settings.get("normalization", "imagenet"))
    train_data = KidneyImageDataset(data, split_rows["train"], train_tf)
    val_data = KidneyImageDataset(data, split_rows["val"], val_tf)
    kwargs = {"batch_size": int(settings["batch_size"]), "num_workers": int(settings["num_workers"]),
              "worker_init_fn": _worker_seed}
    train_loader = DataLoader(train_data, shuffle=True, **kwargs)
    val_loader = DataLoader(val_data, shuffle=False, **kwargs)
    model = efficientnet_b0(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    device = torch.device("cpu")
    model.to(device)
    counts = Counter(row["class"] for row in split_rows["train"])
    weights = torch.tensor(class_weight_values(dict(counts)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]),
                                  weight_decay=float(settings["weight_decay"]))
    started = time.perf_counter()
    model.train()
    for images, labels, _ in train_loader:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
    model.eval()
    validation_seen = 0
    with torch.inference_mode():
        for images, labels, _ in val_loader:
            model(images)
            validation_seen += labels.size(0)
    seconds = time.perf_counter() - started
    result = {
        "architecture": "torchvision.models.efficientnet_b0",
        "weights": None, "image_size": int(settings["image_size"]),
        "train_images": len(train_data), "validation_images": len(val_data), "test_images_used": 0,
        "device": "cpu", "epoch_seconds_train_plus_validation": seconds,
        "validation_images_seen": validation_seen,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "note": "Speed measurement only; random initialization avoids downloading EfficientNet weights.",
    }
    report_path = outputs / "reports" / "efficientnet_b0_epoch_timing.json"
    atomic_bytes(report_path, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return result


class _TimingUNet(nn.Module):
    """A representative four-level 1-channel U-Net used only for CPU step timing."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        channels = (base_channels, base_channels * 2, base_channels * 4, base_channels * 8)
        self.down = nn.ModuleList()
        incoming = 1
        for outgoing in channels:
            self.down.append(self._block(incoming, outgoing))
            incoming = outgoing
        self.pool = nn.MaxPool2d(2)
        self.bridge = self._block(incoming, incoming * 2)
        self.up = nn.ModuleList()
        incoming = channels[-1] * 2
        for outgoing in reversed(channels):
            self.up.append(nn.ConvTranspose2d(incoming, outgoing, 2, stride=2))
            self.up.append(self._block(outgoing * 2, outgoing))
            incoming = outgoing
        self.head = nn.Conv2d(base_channels, 4, 1)

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for index in range(0, len(self.up), 2):
            x = self.up[index](x)
            skip = skips[-1 - index // 2]
            x = torch.cat((skip, x), dim=1)
            x = self.up[index + 1](x)
        return self.head(x)


def benchmark_unet_cpu(image_sizes: tuple[int, ...] = (192, 256, 384), images: int = 385,
                       validation_images: int = 84, measured_steps: int = 3,
                       seed: int = 42) -> dict[str, Any]:
    """Estimate U-Net epoch duration from random-weight CPU steps on synthetic tensors only."""
    if images < 1 or validation_images < 0 or measured_steps < 2:
        raise ValueError("Timing requires a positive cohort size and at least two measured steps.")
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(12, torch.get_num_threads())))
    results = []
    for image_size in image_sizes:
        model = _TimingUNet().cpu().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        inputs = torch.rand(1, 1, image_size, image_size)
        targets = torch.randint(0, 4, (1, image_size, image_size), dtype=torch.long)
        def step() -> None:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            ce = nn.functional.cross_entropy(logits, targets)
            probabilities = torch.softmax(logits, dim=1)
            one_hot = nn.functional.one_hot(targets, 4).permute(0, 3, 1, 2).float()
            intersection = (probabilities * one_hot).sum((0, 2, 3))
            denominator = probabilities.sum((0, 2, 3)) + one_hot.sum((0, 2, 3))
            loss = ce + 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
            loss.backward()
            optimizer.step()
        step()
        samples = []
        for _ in range(measured_steps):
            start = time.perf_counter()
            step()
            samples.append(time.perf_counter() - start)
        seconds_per_step = float(np.median(samples))
        model.eval()
        validation_samples = []
        with torch.inference_mode():
            for _ in range(measured_steps + 1):
                start = time.perf_counter()
                model(inputs)
                validation_samples.append(time.perf_counter() - start)
        val_seconds_per_step = float(np.median(validation_samples[1:]))
        results.append({
            "image_size": image_size, "batch_size": 1, "measured_steps": measured_steps,
            "step_seconds": samples, "median_seconds_per_image": seconds_per_step,
            "estimated_images": images,
            "estimated_epoch_seconds": seconds_per_step * images,
            "validation_images": validation_images,
            "validation_forward_seconds_per_image": val_seconds_per_step,
            "estimated_validation_seconds": val_seconds_per_step * validation_images,
            "estimated_train_plus_validation_epoch_seconds": (
                seconds_per_step * images + val_seconds_per_step * validation_images
            ),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        })
        del model, optimizer, inputs, targets
    report = {
        "device": "cpu", "synthetic_inputs": True, "test_split_used": False,
        "cohort_images_for_estimate": images, "unet_base_channels": 32,
        "validation_images_for_estimate": validation_images,
        "loss_timing": "cross entropy plus softmax Dice backward step",
        "epoch_estimate_excludes": ["image decode", "augmentation", "data loading", "validation"],
        "resolution_timings": results,
    }
    return report

