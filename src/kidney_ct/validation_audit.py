"""Audit saved classifiers without running inference on any test image."""

import argparse
from collections import Counter
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch.utils.data import DataLoader

from .annotation_data import read_rows
from .classification import KidneyImageDataset, _load_config
from .files import digest, write_csv
from .phase3_audit import _model_from_checkpoint, _OccludedDataset
from .preprocessing import evaluation_transform

LOG = logging.getLogger(__name__)
CONDITIONS = ("unblanked", "border_10", "border_20", "border_30", "center_only_50", "center_blank_50")


def blank_pixels(condition: str, side: int) -> torch.Tensor:
    """Choose blanked locations in model coordinates after resize and crop."""
    mask = torch.zeros((side, side), dtype=torch.bool)
    if condition.startswith("border"):
        strip = round(side * int(condition.split("_")[-1]) / 100)
        mask[:strip] = mask[-strip:] = mask[:, :strip] = mask[:, -strip:] = True
    else:
        start = (side - side // 2) // 2
        mask[start:start + side // 2, start:start + side // 2] = True
        if condition == "center_only_50":
            mask = ~mask
    return mask


def calibration(logits: np.ndarray, truth: np.ndarray) -> dict:
    """Fit one positive scalar using validation NLL and report 15-bin ECE."""
    def nll(temperature: float) -> float:
        z = logits / temperature
        return float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), truth]))

    def ece(temperature: float) -> float:
        p = softmax(logits / temperature, axis=1)
        confidence = p.max(axis=1)
        correct = p.argmax(axis=1) == truth
        bins = np.minimum((confidence * 15).astype(int), 14)
        return float(sum(abs((confidence[bins == b] - correct[bins == b]).sum()) for b in range(15)) / len(p))

    fit = minimize_scalar(lambda t: nll(np.exp(t)), bounds=(-5, 5), method="bounded")
    if not fit.success:
        raise RuntimeError("Validation temperature optimization failed.")
    temperature = float(np.exp(fit.x))
    return {"temperature": temperature, "nll_before": nll(1), "nll_after": nll(temperature),
            "ece_before": ece(1), "ece_after": ece(temperature), "ece_bins": 15, "split": "val"}


def validation_audit(config: Path, paths: list[Path]) -> None:
    _, _, data, outputs = _load_config(config)
    rows = [r for r in read_rows(data / "metadata/splits.csv")
            if r["split"] == "val" and r["exclusion_reason"] == "none" and r["is_duplicate_excluded"] == "false"]
    torch.set_num_threads(min(12, torch.get_num_threads()))
    figures = outputs / "figures"
    nested = figures / "shortcut_audit"
    nested.mkdir(parents=True, exist_ok=True)
    results = []
    details = {}
    for path in paths:
        model, payload = _model_from_checkpoint(path, torch.device("cpu"))
        parameters = payload["preprocessing"]
        side = parameters["image_size"]
        transform = evaluation_transform(parameters)
        dataset = KidneyImageDataset(data, rows, transform)
        old = _OccludedDataset(data, rows, transform, "border", .05) if side == 128 else None
        old_loader = iter(DataLoader(old, batch_size=32)) if old is not None else None
        changed = Counter()
        logits = {key: [] for key in CONDITIONS}
        truth = []
        black = (-torch.tensor(parameters["mean"]) / torch.tensor(parameters["std"])).view(1, 3, 1, 1)
        masks = {key: blank_pixels(key, side) for key in CONDITIONS[1:]}
        with torch.inference_mode():
            for batch_number, (images, target, _) in enumerate(DataLoader(dataset, batch_size=32)):
                truth.extend(target.tolist())
                if old_loader is not None:
                    original_border, old_target = next(old_loader)
                    if not torch.equal(old_target, target):
                        raise ValueError("Old and new validation loaders disagree about sample order.")
                    changed["old_source_border_05"] += int((original_border != images).flatten(1).any(1).sum())
                for key in CONDITIONS:
                    inputs = images
                    if key in masks:
                        inputs = torch.where(masks[key], black, images)
                        count = int((inputs != images).flatten(1).any(1).sum())
                        if count != len(images):
                            raise AssertionError(f"{side} {key}: a validation tensor was unchanged.")
                        changed[key] += count
                    logits[key].append(model(inputs).numpy())
                if batch_number % 14 == 0:
                    LOG.info("%d px validation batch %d complete", side, batch_number + 1)
        for key, batches in logits.items():
            predicted = np.concatenate(batches).argmax(1)
            results.append({"size": side, "checkpoint_sha256": digest(path), "condition": key,
                            "accuracy": accuracy_score(truth, predicted),
                            "macro_f1": f1_score(truth, predicted, labels=range(4), average="macro"),
                            "images": len(truth), "changed_tensors": changed[key],
                            "blanked_pixels_per_image": int(masks[key].sum()) if key in masks else 0})
        details[str(side)] = {"changed_tensors": dict(changed), "images": len(truth)}
        if path == paths[-1]:
            details[str(side)]["calibration"] = calibration(np.concatenate(logits["unblanked"]), np.array(truth))
    (nested / "tensor_occlusion_details.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    previous = nested / "shortcut_audit.json"
    if previous.exists():
        old_summary = json.loads(previous.read_text())
        for row in results:
            row["metadata_classifier_val_accuracy"] = old_summary["metadata_classifier_val_accuracy"]
            row["majority_baseline_val_accuracy"] = old_summary["majority_baseline_val_accuracy"]
    for directory in (figures, nested):
        write_csv(directory / "shortcut_audit.csv", results[0].keys(), results)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained", sharey=True)
    labels = ["Original", "Border 10%", "Border 20%", "Border 30%", "Center only 50%", "Center blank 50%"]
    for axis, metric in zip(axes, ("accuracy", "macro_f1")):
        for size in sorted({row["size"] for row in results}):
            axis.plot(labels, [row[metric] for row in results if row["size"] == size], marker="o", label=f"{size} px")
        axis.set(ylabel=metric.replace("_", " ").capitalize(), ylim=(0, 1.03), xlabel="Model input blanking")
        axis.tick_params(axis="x", rotation=37)
        axis.legend()
    figure.suptitle("Validation occlusion after preprocessing")
    for directory in (figures, nested):
        figure.savefig(directory / "shortcut_audit.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    validation_audit(args.config, args.checkpoint)
