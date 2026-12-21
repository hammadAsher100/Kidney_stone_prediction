"""Build a frozen, provenance-preserving seed and candidate pool for the 600/class study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw
import yaml

from common import (CLASSES, file_sha256, image_info, labelme_polygons, new_output,
                    read_json, write_csv, write_json)
from convert_labelme_to_yolo import read_manifest

PALETTE = {1: (0, 160, 230), 2: (235, 100, 30), 3: (245, 215, 40)}
FIELDS = ["source", "image", "class", "split", "group_id", "annotation_source", "confidence_tier",
          "image_sha256", "pixel_sha256", "mask", "annotation", "overlay", "instances",
          "model_confidence", "flip_iou"]


def csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def resolve_archive(path: str, archive: Path) -> Path:
    """Map historical outputs/... paths into the preserved external archive."""
    rel = Path(path)
    if not rel.parts or rel.parts[0] != "outputs" or ".." in rel.parts:
        raise ValueError(f"Unexpected historical artifact path: {path}")
    return archive.joinpath(*rel.parts[1:])


def polygons_from_mask(mask: np.ndarray, cls: int) -> list:
    """Trace external contours; used only for model-generated masks."""
    import cv2
    contours, hierarchy = cv2.findContours((mask == cls).astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    polygons = []
    for contour, relation in zip(contours, hierarchy[0]):
        if relation[3] != -1:
            raise ValueError("A mask hole cannot be represented by a simple LabelMe polygon")
        points = cv2.approxPolyDP(contour, 0.5, True).reshape(-1, 2).tolist()
        if len(points) >= 3:
            polygons.append((cls, [(float(x), float(y)) for x,y in points]))
    return polygons


def render_overlay(image: Path, mask: np.ndarray, dest: Path) -> None:
    with Image.open(image) as src:
        rgb = np.asarray(src.convert("RGB")).copy()
    for cls, color in PALETTE.items():
        selected = mask == cls
        rgb[selected] = np.rint(rgb[selected] * .45 + np.array(color) * .55).astype("uint8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(dest)


def write_item(out: Path, source: Path, key: str, cls: str, split: str, group: str,
               mask: np.ndarray, polygons: list, provenance: str, tier: str, file_hash: str,
               pixel_hash: str, *, confidence: float | None = None, flip_iou: float | None = None,
               overlay: bool = False) -> dict:
    """Write a copy and derived artifacts into a new dataset directory."""
    name = f"{file_hash[:16]}_{Path(key).stem}"
    image_rel = Path(split, "images", name + source.suffix.lower())
    label_rel = Path(split, "labels", name + ".txt")
    mask_rel = Path("artifacts", split, "masks", name + ".png")
    json_rel = Path("artifacts", split, "annotations", name + ".json")
    overlay_rel = Path("artifacts", split, "overlays", name + ".png")
    for rel in (image_rel, label_rel, mask_rel, json_rel):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, out / image_rel)
    height, width = mask.shape
    lines, shapes = [], []
    for idx, points in polygons:
        coords = " ".join(f"{x/width:.10f} {y/height:.10f}" for x,y in points)
        lines.append(f"{idx} {coords}")
        shapes.append({"label": CLASSES[idx], "points": points, "shape_type": "polygon",
                       "group_id": None, "flags": {}, "description": provenance})
    (out / label_rel).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    Image.fromarray(mask.astype("uint8")).save(out / mask_rel)
    write_json(out / json_rel, {
        "version": "5.0.1", "flags": {"unverified_pseudo_label": tier != "dataset_normal"},
        "shapes": shapes, "imagePath": os.path.relpath(out / image_rel, (out / json_rel).parent).replace("\\", "/"),
        "imageData": None, "imageHeight": height, "imageWidth": width})
    if overlay:
        render_overlay(out / image_rel, mask, out / overlay_rel)
    return {"source": key, "image": image_rel.as_posix(), "class": cls, "split": split,
            "group_id": group, "annotation_source": provenance, "confidence_tier": tier,
            "image_sha256": file_hash, "pixel_sha256": pixel_hash, "mask": mask_rel.as_posix(),
            "annotation": json_rel.as_posix(), "overlay": overlay_rel.as_posix() if overlay else "",
            "instances": len(polygons), "model_confidence": confidence, "flip_iou": flip_iou}


def write_dataset(out: Path, records: list[dict], extra: dict) -> None:
    write_csv(out / "manifest.csv", FIELDS, records)
    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out.resolve()), "train": "train/images", "val": "val/images",
         "names": dict(enumerate(CLASSES))}, sort_keys=False), encoding="utf-8")
    counts = Counter((r["split"], r["class"]) for r in records)
    write_json(out / "summary.json", {
        **extra, "counts": {s: {c: counts[s,c] for c in CLASSES} for s in ("train", "val")},
        "medical_verification": False, "sealed_test_used": False})


def load_reference(image: Path, mask_path: Path, json_path: Path | None, cls: str) -> tuple[np.ndarray, list, float]:
    """Check the stored mask against its polygon representation."""
    with Image.open(mask_path) as im:
        mask = np.asarray(im).copy()
    with Image.open(image) as im:
        width, height = im.size
    if mask.shape != (height, width):
        raise ValueError("reference mask dimensions differ from image")
    idx = CLASSES.index(cls)
    if not set(np.unique(mask)).issubset({0, idx}):
        raise ValueError("reference mask contains unexpected class IDs")
    if idx == 0:
        if mask.any():
            raise ValueError("Normal reference is not empty")
        return mask, [], 1.0
    if not json_path or not json_path.is_file() or not mask.any():
        raise ValueError("missing abnormal reference")
    polygons, warnings = labelme_polygons(read_json(json_path), width, height)
    if warnings or not polygons or any(c != idx for c,_ in polygons):
        raise ValueError("invalid or mismatched reference polygons")
    raster = Image.new("L", (width, height))
    draw = ImageDraw.Draw(raster)
    for _, points in polygons:
        draw.polygon(points, fill=idx)
    other = np.asarray(raster) > 0
    original = mask > 0
    dice = 2 * np.count_nonzero(other & original) / (np.count_nonzero(other) + np.count_nonzero(original))
    if dice < .90:
        raise ValueError(f"polygon/mask raster Dice {dice:.3f} below 0.90")
    return mask, polygons, dice


def prepare(args: argparse.Namespace) -> None:
    data = args.project_data.resolve()
    archive = args.archive.resolve()
    split_path = data / "metadata/splits.csv"
    splits = read_manifest(split_path, True)
    prior_path = archive / "balanced_500/balanced_500_manifest.csv"
    prior = csv_rows(prior_path)
    out = new_output(args.out, [data, archive])
    records, excluded = [], []
    seen_pixels, seen_sources = set(), set()
    prior_keys = {r["image"] for r in prior}
    for row in prior:
        key, cls = row["image"], row["class"]
        meta = splits.get(key.removeprefix("images/"))
        try:
            if (not meta or meta["split"] != "train" or meta["group_id"] != row["group_id"]
                    or meta.get("is_duplicate_excluded", "false") == "true"):
                raise ValueError("not an eligible frozen training entry")
            if row["confidence_tier"] != "high":
                raise ValueError("prior moderate tier excluded from uniform-weight YOLO seed")
            image = data / key
            width, height, file_hash, pixel_hash = image_info(image)
            if file_hash != row["image_sha256"] or pixel_hash in seen_pixels:
                raise ValueError("image hash mismatch or duplicate")
            mask_path = resolve_archive(row["mask_path"], archive)
            json_path = resolve_archive(row["annotation_json"], archive) if row["annotation_json"] else None
            if file_sha256(mask_path) != row["mask_sha256"]:
                raise ValueError("mask hash mismatch")
            if json_path and file_sha256(json_path) != row["annotation_json_sha256"]:
                raise ValueError("polygon hash mismatch")
            mask, polygons, _ = load_reference(image, mask_path, json_path, cls)
            records.append(write_item(out, image, key, cls, "train", row["group_id"], mask, polygons,
                                      row["annotation_source"], "dataset_normal" if cls == "Normal" else "high_proxy",
                                      file_hash, pixel_hash, overlay=args.overlays))
            seen_pixels.add(pixel_hash)
            seen_sources.add(key)
        except (OSError, ValueError, KeyError) as exc:
            excluded.append({"source": key, "reason": str(exc)})
    # Reuse only the frozen validation mask inventory, never test masks or images.
    val_groups = set()
    for meta in csv_rows(data / "metadata/annotation_set.csv"):
        if meta["split"] != "val" or meta["cohort_round"] != "1":
            continue
        key, cls = meta["image"], meta["class"]
        stem = Path(key).stem
        image = data / key
        mask_path = data / "masks" / cls / (stem + ".png")
        json_path = data / "annotations" / cls / (stem + ".json") if cls != "Normal" else None
        if not mask_path.is_file():
            continue
        try:
            frozen = splits.get(key.removeprefix("images/"))
            if not frozen or frozen["split"] != "val":
                raise ValueError("validation partition mismatch")
            _, _, file_hash, pixel_hash = image_info(image)
            if pixel_hash in seen_pixels:
                raise ValueError("duplicate of training image")
            mask, polygons, _ = load_reference(image, mask_path, json_path, cls)
            records.append(write_item(out, image, key, cls, "val", frozen["group_id"], mask, polygons,
                                      "frozen validation reference", "unverified_reference" if cls != "Normal" else "dataset_normal",
                                      file_hash, pixel_hash, overlay=args.overlays))
            seen_pixels.add(pixel_hash)
            val_groups.add(frozen["group_id"])
        except (OSError, ValueError, KeyError) as exc:
            excluded.append({"source": key, "reason": f"validation: {exc}"})
    train_groups = {r["group_id"] for r in records if r["split"] == "train"}
    if train_groups & val_groups:
        raise ValueError("Seed and validation groups overlap")
    if not all(any(r["split"] == s and r["class"] == c for r in records)
               for s in ("train", "val") for c in CLASSES):
        raise ValueError("Seed and validation must each contain all four image classes")
    pool = []
    for key, row in splits.items():
        image_key = "images/" + key
        if (row["split"] != "train" or row.get("is_duplicate_excluded", "false") == "true"
                or row.get("exclusion_reason", "none") not in ("none", "")
                or image_key in prior_keys or image_key in seen_sources):
            continue
        pool.append({"source": image_key, "class": row["class"], "group_id": row["group_id"]})
    write_csv(out / "pool.csv", ["source", "class", "group_id"], pool)
    write_csv(out / "exclusions.csv", ["source", "reason"], excluded)
    write_dataset(out, records, {"stage": "seed", "prior_manifest_sha256": file_sha256(prior_path),
                  "split_sha256": file_sha256(split_path), "excluded": len(excluded),
                  "pool_count": len(pool), "uniform_loss": True})
    print(f"Prepared {len(records)} seed/validation images and {len(pool)} training candidates in {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-data", type=Path, default=Path("project_data"))
    p.add_argument("--archive", type=Path, required=True, help="Preserved outputs backup directory")
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "target_600/seed")
    p.add_argument("--overlays", action="store_true", help="Also render seed overlays")
    args = p.parse_args()
    try:
        prepare(args)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
