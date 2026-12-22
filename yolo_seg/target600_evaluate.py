"""Compare a YOLO checkpoint and the deployed E0 on the frozen validation references."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from common import CLASSES, file_sha256, new_output, write_csv, write_json
from target600_data import csv_rows


def measure(pred: np.ndarray, truth: np.ndarray, label: int) -> dict:
    import cv2
    p, t = pred == label, truth == label
    tp, fp, fn = (int(np.count_nonzero(a)) for a in (p & t, p & ~t, ~p & t))
    _, components = cv2.connectedComponents((p & ~t).astype("uint8"))
    return {"tp": tp, "fp": fp, "fn": fn, "fp_components": int(components.max()),
            "dice": 2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else None,
            "iou": tp / (tp+fp+fn) if tp+fp+fn else None,
            "detected": bool(tp)}


def summarize(rows: list[dict]) -> dict:
    result = {}
    for label in CLASSES[1:]:
        subset = [r for r in rows if r["lesion"] == label]
        positive = [r for r in subset if r["image_class"] == label]
        tp, fp, fn = (sum(r[k] for r in subset) for k in ("tp", "fp", "fn"))
        normal = [r for r in subset if r["image_class"] == "Normal"]
        result[label] = {"positive_cases": len(positive),
                         "positive_mean_dice": float(np.mean([r["dice"] or 0 for r in positive])) if positive else None,
                         "positive_mean_iou": float(np.mean([r["iou"] or 0 for r in positive])) if positive else None,
                         "overlap_detection_sensitivity": sum(r["detected"] for r in positive)/len(positive) if positive else None,
                         "pooled_dice": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                         "pixel_precision": tp/(tp+fp) if tp+fp else None,
                         "false_positive_pixels": fp, "false_positive_components": sum(r["fp_components"] for r in subset),
                         "normal_false_positive_pixels": sum(r["fp"] for r in normal),
                         "normal_cases_with_false_positives": sum(r["fp"] > 0 for r in normal)}
    scores = [v["positive_mean_dice"] for v in result.values() if v["positive_mean_dice"] is not None]
    return {"macro_positive_dice": float(np.mean(scores)) if scores else None, "classes": result}


def evaluate(args: argparse.Namespace) -> None:
    from ultralytics import YOLO
    root = args.data.resolve()
    rows = [r for r in csv_rows(root / "manifest.csv") if r["split"] == "val"]
    if not rows:
        raise ValueError("No frozen validation records")
    model = YOLO(str(args.model), task="segment")
    if model.task != "segment" or any(str(model.names.get(i, "")).casefold() != c.casefold() for i,c in enumerate(CLASSES)):
        raise ValueError("Checkpoint class mapping differs from the project")
    e0 = None
    if args.compare_e0:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from app.ui.context import Context
        from src.kidney_ct.inference import load_classifier, load_segmenter
        ctx = Context.load(Path(__file__).resolve().parents[1] / "app/config.yaml")
        classifier = load_classifier(ctx.workspace, ctx.settings)
        segmenter = load_segmenter(ctx.workspace, ctx.segmentation, classifier_sha256=ctx.settings["checkpoint_sha256"])
        e0 = classifier, segmenter
    out = new_output(args.out, [root])
    records = defaultdict(list)
    for row in rows:
        path = root / row["image"]
        with Image.open(path) as im:
            image = im.convert("RGB")
        with Image.open(root / row["mask"]) as im:
            truth = np.asarray(im).copy()
        result = model.predict(image, imgsz=args.imgsz, device=args.device, conf=args.conf,
                               retina_masks=True, verbose=False)[0]
        pred = np.zeros(truth.shape, dtype="uint8")
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            labels = result.boxes.cls.cpu().numpy().astype(int)
            scores = result.boxes.conf.cpu().numpy()
            if masks.shape[1:] != truth.shape:
                raise ValueError("Prediction and reference geometry differ")
            for i in np.argsort(scores):
                if labels[i] in (1, 2, 3):
                    pred[masks[i] > .5] = labels[i]
        predictions = {"yolo": pred}
        if e0:
            from src.kidney_ct.inference import predict
            result_e0 = predict(image, *e0)
            predictions["e0"] = np.asarray(result_e0.mask) if result_e0.mask is not None else np.zeros_like(truth)
        for name, mask in predictions.items():
            for idx, cls in enumerate(CLASSES[1:], 1):
                records[name].append({"source": row["source"], "group_id": row["group_id"],
                                      "image_class": row["class"], "lesion": cls, **measure(mask, truth, idx)})
    for name, values in records.items():
        write_csv(out / f"{name}_per_image.csv", list(values[0]), values)
    write_json(out / "metrics.json", {"checkpoint_sha256": file_sha256(args.model), "confidence": args.conf,
               "imgsz": args.imgsz, "reference": "unverified frozen automatic masks", "split": "val",
               "sealed_test_used": False, "models": {k: summarize(v) for k,v in records.items()}})
    print(f"Evaluation written to {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path(__file__).parent / "target_600/expanded")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--conf", type=float, default=.25)
    p.add_argument("--compare-e0", action="store_true")
    args = p.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
