"""Evaluate active specialists on the internal holdout carved from old training data.

This command never reads the original frozen test partition. It only accepts
rows with source_split=train and split=test in model_splits_250_25_25.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from src.kidney_ct.specialists import load_specialists, specialist_mask


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def binary_scores(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    pred, truth = prediction.astype(bool), reference.astype(bool)
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    dice = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 1.0
    union = tp + fp + fn
    return {
        "dice": dice,
        "iou": tp / union if union else 1.0,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "sensitivity": tp / (tp + fn) if tp + fn else 1.0,
        "false_positive_pixels": fp,
        "reference_pixels": int(np.count_nonzero(truth)),
        "prediction_pixels": int(np.count_nonzero(pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Root containing images/, masks/, and model_splits_250_25_25.csv")
    parser.add_argument("--manifest", type=Path, default=Path("my_project_data/model_splits_250_25_25.csv"))
    parser.add_argument("--config", type=Path, default=Path("app/config.yaml"))
    parser.add_argument("--out", type=Path, required=True, help="New JSON path; existing paths are refused.")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {args.out}")

    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row.get("source_split") == "train" and row.get("split") == "test"]
    counts = {name: sum(row["class"] == name for row in rows) for name in ("Cyst", "Tumor", "Stone")}
    if counts != {"Cyst": 25, "Tumor": 25, "Stone": 25}:
        raise ValueError(f"Expected 25 internal holdout images per abnormal class; found {counts}")
    if any(row["source_split"] != "train" for row in rows):
        raise ValueError("Refusing to read a row from the frozen validation or test split.")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))["segmentation"]["specialists"]
    router = load_specialists(Path.cwd(), config)
    per_class: dict[str, list[dict]] = {name: [] for name in counts}
    for row in rows:
        image_path = (args.data_root / row["output_image_path"]).resolve()
        mask_path = (args.data_root / row["output_mask_path"]).resolve()
        root = args.data_root.resolve()
        if root not in image_path.parents or root not in mask_path.parents:
            raise ValueError("A manifest path escapes the requested data root.")
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing holdout image or mask for {image_path.name}")
        if row.get("output_mask_sha256") and sha256(mask_path) != row["output_mask_sha256"]:
            raise ValueError(f"Mask hash mismatch for {mask_path.name}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:
            reference = np.asarray(source.convert("L"))
        if reference.shape != (image.height, image.width):
            raise ValueError(f"Mask dimensions do not match {image_path.name}")
        class_id = {"Cyst": 1, "Tumor": 2, "Stone": 3}[row["class"]]
        prediction_image = specialist_mask(image, router, row["class"])
        prediction = np.asarray(prediction_image) == class_id
        # Prepared masks are binary 0/255 rasters; label identity comes from the manifest.
        truth = reference > 0
        score = binary_scores(prediction, truth)
        score.update({"image": image_path.name, "group_id": row["group_id"],
                      "mask_source": row["annotation_source"],
                      "reference_pixels_under_500": int(np.count_nonzero(truth)) <= 500})
        per_class[row["class"]].append(score)

    summary = {}
    for name, records in per_class.items():
        summary[name] = {
            "n_images": len(records),
            "mean_per_image_dice": float(np.mean([item["dice"] for item in records])),
            "mean_per_image_iou": float(np.mean([item["iou"] for item in records])),
            "mean_per_image_precision": float(np.mean([item["precision"] for item in records])),
            "mean_per_image_sensitivity": float(np.mean([item["sensitivity"] for item in records])),
            "small_reference_count_le_500_pixels": sum(item["reference_pixels_under_500"] for item in records),
            "small_reference_mean_dice": (float(np.mean([item["dice"] for item in records
                                                 if item["reference_pixels_under_500"]]))
                                          if any(item["reference_pixels_under_500"] for item in records) else None),
            "total_false_positive_pixels": sum(item["false_positive_pixels"] for item in records),
            "per_image": records,
        }
    report = {
        "evaluation_split": "internal_holdout_from_prior_frozen_training_split",
        "n_images": len(rows),
        "source_split_counts": counts,
        "frozen_test_partition_read": False,
        "normal_false_positive_measurement": "not available; this holdout contains abnormal classes only",
        "reference_interpretation": "agreement with automatic/source-derived masks; not medical ground truth",
        "metrics": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: {name: value for name, value in item.items() if name != "per_image"}
                      for key, item in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
