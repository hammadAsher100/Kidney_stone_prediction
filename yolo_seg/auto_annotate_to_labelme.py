"""Export segmentation proposals as LabelMe JSON with explicit review routing."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from common import (CLASSES, image_info, images_under, new_output, polygon_error,
                    require_unique_stems, write_csv, write_json)
from convert_labelme_to_yolo import read_manifest


def extract_shapes(result, width: int, height: int, min_area: float, epsilon: float,
                   confidence: float) -> tuple[list[dict], list[str]]:
    """Convert native-resolution instance masks into validated LabelMe polygons."""
    shapes, reasons = [], []
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return [], ["no detections; absence is unverified"]
    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    if len(masks) != len(classes) or masks.shape[1:] != (height, width):
        raise ValueError("Mask geometry differs from the original image; use retina_masks=True")
    for mask, cls, score in zip(masks, classes, scores):
        idx = int(cls)
        if idx not in (1, 2, 3):
            reasons.append(f"unexpected instance class {idx}")
            continue
        if not np.isfinite(score) or not 0 <= score <= 1:
            reasons.append("invalid confidence")
            continue
        if score < confidence:
            reasons.append(f"{CLASSES[idx]} confidence {score:.3f} below {confidence:.2f}")
        binary = (mask > 0.5).astype(np.uint8)
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            reasons.append("empty mask")
            continue
        for contour, relation in zip(contours, hierarchy[0]):
            if relation[3] != -1:
                reasons.append("mask contains a hole not representable by a simple polygon")
                continue
            area = cv2.contourArea(contour)
            if area <= 0 or area < min_area:
                reasons.append(f"{CLASSES[idx]} area {area:.1f} below {min_area:g} px2")
                continue
            perimeter = cv2.arcLength(contour, True)
            simplified = cv2.approxPolyDP(contour, epsilon * perimeter, True)
            points = [(float(p[0][0]), float(p[0][1])) for p in simplified]
            error = polygon_error(points, width, height)
            if error:
                reasons.append(f"invalid simplified polygon: {error}")
                continue
            new_area = cv2.contourArea(simplified)
            if abs(new_area-area) / area > 0.15:
                reasons.append("simplification changed area by more than 15%")
                continue
            shapes.append({"label": CLASSES[idx], "points": points, "group_id": None,
                           "shape_type": "polygon", "flags": {},
                           "description": f"model confidence={score:.4f}"})
    if not shapes:
        reasons.append("no usable polygons")
    return shapes, sorted(set(reasons))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trained kidney segmentation best.pt")
    parser.add_argument("--images", type=Path, required=True, help="Unlabeled image directory")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "auto_labels")
    parser.add_argument("--manifest", type=Path, help="Optional frozen split CSV; only train entries are processed")
    parser.add_argument("--conf", type=float, default=0.50, help="Review threshold, not the inference cutoff")
    parser.add_argument("--inference-conf", type=float, default=0.10)
    parser.add_argument("--min-area", type=float, default=20.0, help="Minimum contour area in original pixels squared")
    parser.add_argument("--epsilon", type=float, default=0.002, help="Simplification fraction of perimeter")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not 0 <= args.inference_conf <= args.conf <= 1 or args.min_area < 0 or not 0 <= args.epsilon <= 0.05:
        parser.error("Invalid confidence, area or simplification threshold")
    if not args.model.is_file():
        parser.error("Provide a trained kidney checkpoint, not a missing or generic COCO checkpoint")
    manifest = read_manifest(args.manifest, True) if args.manifest else None
    files = images_under(args.images)
    if manifest is not None:
        files = [p for p in files if (r := manifest.get(p.relative_to(args.images).as_posix()))
                 and r["split"] == "train" and r.get("is_duplicate_excluded", "false").casefold() != "true"
                 and r.get("exclusion_reason", "none").casefold() in ("", "none")]
    require_unique_stems(files, args.images)
    from ultralytics import YOLO
    model = YOLO(str(args.model), task="segment")
    names = model.names
    if model.task != "segment" or any(str(names.get(i, "")).casefold() != c.casefold()
                                      for i, c in enumerate(CLASSES)) or len(names) != 4:
        parser.error("Checkpoint names must match IDs 0 Normal, 1 Cyst, 2 Tumor, 3 Stone")
    inputs = [args.images, args.model] + ([args.manifest] if args.manifest else [])
    out = new_output(args.out, inputs)
    report = []
    for image in files:
        rel = image.relative_to(args.images)
        try:
            width, height, file_hash, _ = image_info(image)
            result = model.predict(source=str(image), imgsz=args.imgsz, device=args.device,
                                   conf=args.inference_conf, retina_masks=True, verbose=False)[0]
            shapes, reasons = extract_shapes(result, width, height, args.min_area, args.epsilon, args.conf)
            status = "needs_review" if reasons else "proposals"
            dest = out / status / rel.with_suffix(".json")
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                image_path = os.path.relpath(image.resolve(), dest.parent.resolve()).replace("\\", "/")
            except ValueError:  # Different Windows drives.
                image_path = str(image.resolve())
            write_json(dest, {"version": "5.0.1", "flags": {"auto_generated": True, "needs_review": bool(reasons)},
                              "shapes": shapes, "imagePath": image_path, "imageData": None,
                              "imageHeight": height, "imageWidth": width})
            report.append({"image": rel.as_posix(), "sha256": file_hash, "status": status,
                           "instances": len(shapes), "reasons": "; ".join(reasons),
                           "annotation": dest.relative_to(out).as_posix()})
        except (ValueError, OSError, RuntimeError) as exc:
            report.append({"image": rel.as_posix(), "status": "error", "reasons": str(exc)})
    write_csv(out / "review_queue.csv", ["image", "sha256", "status", "instances", "reasons", "annotation"], report)
    print(f"Proposals and review queue saved to {out}. All predictions remain unverified.")


if __name__ == "__main__":
    main()
