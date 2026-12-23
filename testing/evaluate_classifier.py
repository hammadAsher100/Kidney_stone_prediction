"""Evaluate a frozen classifier checkpoint once on a supplied split manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
import numpy as np
from torch.utils.data import DataLoader

from training.common import (CLASSES, ManifestImages, classification_metrics, classifier_model,
                             classifier_transform, read_manifest)


@torch.inference_mode()
def evaluate_with_probabilities(model, loader, device: torch.device) -> dict:
    """Return hard-label metrics plus one-vs-rest ROC points and AUC scores."""
    model.eval()
    truth: list[int] = []
    probabilities: list[list[float]] = []
    for images, labels in loader:
        scores = model(images.to(device)).softmax(dim=1).cpu().numpy()
        probabilities.extend(scores.tolist())
        truth.extend(labels.tolist())
    values = np.asarray(probabilities, dtype=np.float64)
    metrics = classification_metrics(truth, values.argmax(axis=1).tolist())
    roc = {}
    y = np.asarray(truth, dtype=np.int64)
    for class_index, name in enumerate(CLASSES):
        positive = y == class_index
        n_positive, n_negative = int(positive.sum()), int((~positive).sum())
        if not n_positive or not n_negative:
            roc[name] = {"auc": None, "fpr": [], "tpr": []}
            continue
        order = np.argsort(-values[:, class_index], kind="stable")
        sorted_scores = values[order, class_index]
        sorted_positive = positive[order].astype(np.int64)
        true_positive = np.cumsum(sorted_positive)
        false_positive = np.cumsum(1 - sorted_positive)
        endpoints = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(sorted_scores) - 1]
        tpr = np.r_[0.0, true_positive[endpoints] / n_positive]
        fpr = np.r_[0.0, false_positive[endpoints] / n_negative]
        roc[name] = {"auc": float(np.trapezoid(tpr, fpr)), "fpr": fpr.tolist(), "tpr": tpr.tolist()}
    metrics["roc_auc_ovr_macro"] = float(np.mean([entry["auc"] for entry in roc.values()
                                                  if entry["auc"] is not None]))
    metrics["roc_by_class"] = roc
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="A train/validation split CSV with image/image_path,class,split,group_id.")
    parser.add_argument("--split", choices=("train", "val"), default="val",
                        help="Evaluate only this split; sealed test rows are always refused.")
    parser.add_argument("--checkpoint", type=Path, default=Path("model/classifier_model.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite metrics: {args.out}")
    all_rows = read_manifest(args.manifest)
    splits = {row["split"] for row in all_rows}
    if not splits <= {"train", "val"}:
        raise ValueError("This evaluator refuses test rows; the final test stays sealed.")
    rows = [row for row in all_rows if row["split"] == args.split]
    if not rows:
        raise ValueError(f"The manifest contains no {args.split} rows.")
    split = args.split
    config = yaml.safe_load(Path("app/config.yaml").read_text(encoding="utf-8"))
    preprocessing = config["app"]["preprocessing"]
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if payload.get("classes") != ["Normal", "Cyst", "Tumor", "Stone"]:
        raise ValueError("Checkpoint class order differs from the app contract.")
    if payload.get("preprocessing") != preprocessing:
        raise ValueError("Checkpoint preprocessing differs from the app contract.")
    model = classifier_model(pretrained=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    device = torch.device(args.device)
    model.to(device)
    if device.type == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    dataset = ManifestImages(args.data_root.resolve(), rows, classifier_transform(preprocessing, training=False))
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    metrics = evaluate_with_probabilities(model, loader, device)
    metrics.update({"split": split, "n_images": len(rows), "model_selection_used_test": False,
                    "evaluation_mode": "deterministic inference on unaugmented split images",
                    "checkpoint": str(args.checkpoint),
                    "interpretation": "classification agreement with the supplied folder labels"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    console = {key: value for key, value in metrics.items() if key != "roc_by_class"}
    print(json.dumps(console, indent=2))


if __name__ == "__main__":
    main()
