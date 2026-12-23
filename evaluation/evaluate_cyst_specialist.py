"""Compare Cyst YOLO checkpoints using the app's fixed decoder settings.

The script evaluates the same image set for a baseline and candidate. It is
intended for the LabelMe refresh bundle, where labels are supplied polygons
and are not medically verified. The optional internal holdout should be run
only after validation comparison and checkpoint selection are complete.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mask_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float | None]:
    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(target, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(f"Mask dimensions differ: {pred.shape} != {truth.shape}")
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    p, t = int(pred.sum()), int(truth.sum())
    dice = (2 * tp / (p + t)) if p + t else (1.0 if p == 0 else 0.0)
    iou = (tp / (tp + fp + fn)) if tp + fp + fn else (1.0 if p == 0 else 0.0)
    precision = tp / p if p else (1.0 if t == 0 else 0.0)
    sensitivity = tp / t if t else None
    return {"dice": dice, "iou": iou, "precision": precision,
            "sensitivity": sensitivity, "tp": tp, "fp": fp, "fn": fn,
            "prediction_pixels": p, "reference_pixels": t}


def predict_mask(model: Any, image_path: Path, conf: float, iou: float,
                 imgsz: int, device: str) -> np.ndarray:
    with Image.open(image_path) as source:
        width, height = source.size
    results = model.predict(source=str(image_path), imgsz=imgsz, conf=conf,
                            iou=iou, retina_masks=True, verbose=False,
                            device=device)
    mask = np.zeros((height, width), dtype=bool)
    if results and results[0].masks is not None:
        arrays = results[0].masks.data.detach().cpu().numpy() > 0.5
        for component in arrays:
            if component.shape != mask.shape:
                component = np.asarray(Image.fromarray(component.astype(np.uint8) * 255).resize(
                    (width, height), Image.Resampling.NEAREST)) > 0
            mask |= component
    return mask


def evaluate_checkpoint(checkpoint: Path, bundle: Path, split: str, *,
                        conf: float, iou: float, imgsz: int, device: str) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    rows = [row for row in manifest["rows"]
            if row["split"] == split and row.get("training_eligible", False)]
    if not rows:
        raise ValueError(f"No eligible {split} cases are in the bundle")
    model = YOLO(str(checkpoint), task="segment")
    output: list[dict[str, Any]] = []
    for row in rows:
        image_path = bundle / row["image"]
        mask_path = bundle / row["mask"]
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Incomplete evaluation pair: {row['image']}")
        prediction = predict_mask(model, image_path, conf, iou, imgsz, device)
        with Image.open(mask_path) as source:
            target = np.asarray(source.convert("L")) > 0
        scores = mask_metrics(prediction, target)
        output.append({"image": image_path.name, "group_id": row["group_id"],
                       "explicit_negative": bool(row.get("explicitly_reviewed_negative")),
                       **scores})
    return output


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positive = [row for row in rows if row["reference_pixels"] > 0]
    empty = [row for row in rows if row["reference_pixels"] == 0]
    names = ("dice", "iou", "precision", "sensitivity")
    summary = {name: float(np.mean([row[name] for row in rows if row[name] is not None]))
               for name in names}
    summary.update({
        "n_images": len(rows), "n_positive_reference": len(positive),
        "n_empty_reference": len(empty),
        "positive_only_mean_dice": float(np.mean([r["dice"] for r in positive])) if positive else None,
        "empty_reference_false_positive_images": sum(r["prediction_pixels"] > 0 for r in empty),
        "empty_reference_false_positive_pixels": sum(r["prediction_pixels"] for r in empty),
        "total_false_positive_pixels": sum(r["fp"] for r in rows),
    })
    return summary


def paired_group_bootstrap(baseline: list[dict[str, Any]], candidate: list[dict[str, Any]],
                           *, seed: int, iterations: int = 2000) -> dict[str, float]:
    old = {row["image"]: row for row in baseline}
    new = {row["image"]: row for row in candidate}
    if old.keys() != new.keys():
        raise ValueError("Paired models were not evaluated on the same images")
    groups: dict[str, list[str]] = {}
    for image, row in old.items():
        groups.setdefault(str(row["group_id"]), []).append(image)
    group_ids = sorted(groups)
    rng = np.random.default_rng(seed)
    deltas = []
    point = float(np.mean([new[name]["dice"] - old[name]["dice"] for name in old]))
    for _ in range(iterations):
        sampled = rng.choice(group_ids, size=len(group_ids), replace=True)
        images = [name for group in sampled for name in groups[str(group)]]
        deltas.append(float(np.mean([new[name]["dice"] - old[name]["dice"] for name in images])))
    low, high = np.quantile(deltas, (0.025, 0.975))
    return {"mean_dice_delta_candidate_minus_baseline": point,
            "group_bootstrap_95pct_low": float(low),
            "group_bootstrap_95pct_high": float(high),
            "groups": len(group_ids), "resamples": iterations}


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty per-image report")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="Full private cyst_labelme_refresh_v3 bundle")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=260214)
    parser.add_argument("--allow-internal-holdout", action="store_true",
                        help="Required to score the 25-image internal holdout after validation selection")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_internal_holdout:
        parser.error("The internal holdout is only for final reporting after validation selection")
    if args.out.exists():
        parser.error("Output exists; choose a new versioned directory")
    args.out.mkdir(parents=True)
    parameters = {"conf": 0.25, "iou": 0.7, "imgsz": 640}
    baseline = evaluate_checkpoint(args.baseline, args.bundle, args.split,
                                   **parameters, device=args.device)
    candidate = evaluate_checkpoint(args.candidate, args.bundle, args.split,
                                    **parameters, device=args.device)
    write_rows(args.out / "baseline_per_image.csv", baseline)
    write_rows(args.out / "candidate_per_image.csv", candidate)
    report = {
        "split": args.split, "decoder": parameters, "device": args.device,
        "reference_source": "provided LabelMe polygons; not medically verified",
        "baseline_sha256": sha256(args.baseline),
        "candidate_sha256": sha256(args.candidate),
        "baseline": summarize(baseline), "candidate": summarize(candidate),
        "paired_group_bootstrap": paired_group_bootstrap(baseline, candidate, seed=args.seed),
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
