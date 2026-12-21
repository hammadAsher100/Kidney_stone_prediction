"""Generate and checkpoint training-only YOLO pseudo-label proposals."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from itertools import zip_longest
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from common import CLASSES, file_sha256, image_info, polygon_error, read_json, write_csv, write_json
from target600_data import FIELDS, csv_rows, load_reference, polygons_from_mask, write_item
from convert_labelme_to_yolo import read_manifest


def polygon_agreement(mask: np.ndarray, polygons: list, cls: int) -> float:
    """Check that exported polygons retain the predicted foreground."""
    height, width = mask.shape
    raster = Image.new("L", (width, height))
    draw = ImageDraw.Draw(raster)
    for _, points in polygons:
        draw.polygon(points, fill=cls)
    a, b = mask == cls, np.asarray(raster) == cls
    return float(2*np.count_nonzero(a & b) / max(1, np.count_nonzero(a)+np.count_nonzero(b)))


def diverse_order(rows: list[dict], seed: int) -> list[dict]:
    """Round-robin across frozen groups with deterministic ordering."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    def rank(value: str) -> str:
        return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()
    ordered = [sorted(groups[g], key=lambda r: rank(r["source"])) for g in sorted(groups, key=rank)]
    return [r for batch in zip_longest(*ordered) for r in batch if r is not None]


def prediction_mask(result, cls: int, width: int, height: int, confidence: float) -> tuple[np.ndarray | None, float]:
    if result.masks is None or result.boxes is None:
        return None, 0.0
    masks = result.masks.data.cpu().numpy()
    labels = result.boxes.cls.cpu().numpy().astype(int)
    scores = result.boxes.conf.cpu().numpy()
    if masks.shape[1:] != (height, width) or len(masks) != len(labels):
        raise ValueError("unexpected prediction geometry")
    if any(c != cls and s >= confidence for c,s in zip(labels, scores)):
        raise ValueError("conflicting predicted class")
    selected = [(m > .5) for m,c,s in zip(masks, labels, scores) if c == cls and s >= confidence]
    selected_scores = [float(s) for c,s in zip(labels, scores) if c == cls and s >= confidence]
    if not selected:
        return None, 0.0
    return np.logical_or.reduce(selected), min(selected_scores)


def propose(args: argparse.Namespace) -> None:
    from ultralytics import YOLO
    seed = args.seed_dir.resolve()
    out = args.out.resolve()
    if not args.model.is_file() or not (seed / "manifest.csv").is_file():
        raise ValueError("A trained seed checkpoint and seed manifest are required")
    data = args.project_data.resolve()
    if out == seed or out.is_relative_to(seed) or seed.is_relative_to(out) or out == data or out.is_relative_to(data) or data.is_relative_to(out):
        raise ValueError("Proposal output must be separate from the seed")
    split_path = data / "metadata/splits.csv"
    if file_sha256(split_path) != read_json(seed / "summary.json")["split_sha256"]:
        raise ValueError("Frozen split metadata changed")
    frozen = read_manifest(split_path, True)
    qc_path = data / "metadata/qc_flags.csv"
    log_path_metadata = data / "metadata/annotation_log.csv"
    qc = {r["image"]: r for r in csv_rows(qc_path) if r.get("split") == "train"
          and r.get("exclude_from_training") == "false" and not r.get("flags")} if qc_path.is_file() else {}
    annotation_log = {r["image"]: r for r in csv_rows(log_path_metadata)
                      if r.get("status") == "annotated"} if log_path_metadata.is_file() else {}
    config = {"model_sha256": file_sha256(args.model), "seed_manifest_sha256": file_sha256(seed / "manifest.csv"),
              "pool_sha256": file_sha256(seed / "pool.csv"), "target": args.target,
              "confidence": args.conf, "flip_iou": args.flip_iou, "imgsz": args.imgsz, "seed": args.random_seed,
              "existing_qc_sha256": file_sha256(qc_path) if qc_path.is_file() else None,
              "annotation_log_sha256": file_sha256(log_path_metadata) if log_path_metadata.is_file() else None,
              "minimum_area": {"Cyst": 20, "Tumor": 30, "Stone": 4}, "max_area_fraction": .20}
    if not 0 < args.conf <= 1 or not 0 < args.flip_iou <= 1 or args.target < 1:
        raise ValueError("Invalid confidence, IoU or target")
    out.mkdir(parents=True, exist_ok=True)
    config_file = out / "run_config.json"
    if config_file.exists():
        if read_json(config_file) != config:
            raise ValueError("Resume configuration differs; use a new output directory")
    elif any(out.iterdir()):
        raise ValueError("Output must be empty or contain a matching resumable run")
    else:
        write_json(config_file, config)
    model = YOLO(str(args.model), task="segment")
    if model.task != "segment" or any(str(model.names.get(i, "")).casefold() != c.casefold()
                                        for i,c in enumerate(CLASSES)):
        raise ValueError("Seed model does not have the required four class IDs")
    seed_rows = csv_rows(seed / "manifest.csv")
    counts = Counter(r["class"] for r in seed_rows if r["split"] == "train")
    seen_pixels = {r["pixel_sha256"] for r in seed_rows}
    accepted_path, log_path = out / "accepted.csv", out / "decisions.csv"
    accepted = csv_rows(accepted_path) if accepted_path.exists() else []
    for r in accepted:
        counts[r["class"]] += 1
        seen_pixels.add(r["pixel_sha256"])
    decisions = csv_rows(log_path) if log_path.exists() else []
    attempted = {r["source"] for r in decisions} | {r["source"] for r in accepted}
    pool = csv_rows(seed / "pool.csv")
    accepted_dir = out / "accepted"
    accepted_dir.mkdir(exist_ok=True)
    decision_fields = ["source", "class", "status", "reason", "confidence", "flip_iou"]
    for cls in CLASSES:
        candidates = diverse_order([r for r in pool if r["class"] == cls], args.random_seed)
        candidates.sort(key=lambda r: not (r["source"] in qc and r["source"] in annotation_log))
        for row in candidates:
            if counts[cls] >= args.target:
                break
            key = row["source"]
            if key in attempted:
                continue
            status, reason, conf, agreement = "rejected", "", None, None
            try:
                meta = frozen.get(key.removeprefix("images/"))
                if (not key.startswith("images/") or not meta or meta["split"] != "train"
                        or meta["group_id"] != row["group_id"] or meta["class"] != cls
                        or meta.get("is_duplicate_excluded", "false") == "true"
                        or meta.get("exclusion_reason", "none") not in ("none", "")):
                    raise ValueError("not an eligible frozen training entry")
                image = args.project_data / key
                width, height, file_hash, pixel_hash = image_info(image)
                if pixel_hash in seen_pixels:
                    raise ValueError("duplicate of seed, validation or accepted image")
                if cls == "Normal":
                    mask = np.zeros((height, width), dtype=np.uint8)
                    polygons, tier, source = [], "dataset_normal", "dataset class: empty background"
                elif key in qc and key in annotation_log:
                    stem = Path(key).stem
                    mask_path = data / "masks" / cls / (stem + ".png")
                    json_path = data / "annotations" / cls / (stem + ".json")
                    if file_sha256(mask_path) != qc[key]["mask_sha256"]:
                        raise ValueError("existing QC mask hash mismatch")
                    mask, polygons, _ = load_reference(image, mask_path, json_path, cls)
                    tier = "existing_qc_proxy"
                    source = "existing unverified annotation: " + annotation_log[key].get("method", "unknown")
                else:
                    idx = CLASSES.index(cls)
                    result = model.predict(str(image), imgsz=args.imgsz, device=args.device, conf=.25,
                                           retina_masks=True, verbose=False)[0]
                    original, conf = prediction_mask(result, idx, width, height, args.conf)
                    if original is None:
                        raise ValueError("no target instance above confidence threshold")
                    area = int(original.sum())
                    minimum = config["minimum_area"][cls]
                    if area < minimum or area / original.size > config["max_area_fraction"]:
                        raise ValueError("target area outside configured bounds")
                    with Image.open(image) as im:
                        flipped = ImageOps.mirror(im.convert("RGB"))
                    flipped_result = model.predict(flipped, imgsz=args.imgsz, device=args.device, conf=.25,
                                                   retina_masks=True, verbose=False)[0]
                    flipped_mask, _ = prediction_mask(flipped_result, idx, width, height, args.conf)
                    if flipped_mask is None:
                        raise ValueError("no matching flipped prediction")
                    flipped_mask = np.fliplr(flipped_mask)
                    union = np.count_nonzero(original | flipped_mask)
                    agreement = float(np.count_nonzero(original & flipped_mask) / max(1, union))
                    if agreement < args.flip_iou:
                        raise ValueError("flip consistency below threshold")
                    mask = original.astype(np.uint8) * idx
                    polygons = polygons_from_mask(mask, idx)
                    if not polygons or any(polygon_error(p, width, height) for _,p in polygons):
                        raise ValueError("invalid polygon from predicted mask")
                    if polygon_agreement(mask, polygons, idx) < .90:
                        raise ValueError("polygon export loses predicted foreground")
                    tier, source = "unverified_yolo", "YOLO seed model; flip-consistent pseudo-label"
                record = write_item(accepted_dir, image, key, cls, "train", row["group_id"], mask, polygons,
                                    source, tier, file_hash, pixel_hash, confidence=conf, flip_iou=agreement)
                accepted.append(record)
                pending = accepted_path.with_suffix(".tmp")
                write_csv(pending, FIELDS, accepted)
                pending.replace(accepted_path)
                counts[cls] += 1
                seen_pixels.add(pixel_hash)
                status, reason = "accepted_proxy", "technical checks passed; unverified"
            except (ValueError, OSError, RuntimeError) as exc:
                reason = str(exc)
            with log_path.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=decision_fields)
                if stream.tell() == 0:
                    writer.writeheader()
                writer.writerow({"source": key, "class": cls, "status": status, "reason": reason,
                                 "confidence": conf, "flip_iou": agreement})
                stream.flush()
            attempted.add(key)
            if len(attempted) % 100 == 0:
                print(f"Processed {len(attempted)}; accepted training counts {dict(counts)}", flush=True)
    write_json(out / "summary.json", {"target_per_class": args.target, "training_counts": dict(counts),
               "shortfalls": {c: max(0, args.target-counts[c]) for c in CLASSES},
               "attempted": len(attempted), "medical_verification": False})
    print(f"Proposal pass complete: {dict(counts)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed-dir", type=Path, default=Path(__file__).parent / "target_600/seed")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--project-data", type=Path, default=Path("project_data"))
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "target_600/proposals")
    p.add_argument("--target", type=int, default=600)
    p.add_argument("--conf", type=float, default=.55)
    p.add_argument("--flip-iou", type=float, default=.60)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--device", default="cpu")
    p.add_argument("--random-seed", type=int, default=42)
    args = p.parse_args()
    try:
        propose(args)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
