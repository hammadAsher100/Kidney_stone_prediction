"""Audit LabelMe or YOLO segmentation annotations and render QA previews."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import re
from pathlib import Path

from PIL import Image, ImageDraw
import yaml

from common import (CLASSES, class_from_path, image_info, images_under, label_index, labelme_polygons,
                    matching_label, new_output, read_json, require_unique_stems, write_csv, write_json, yolo_polygons)
from convert_labelme_to_yolo import read_manifest

COLORS = {1: (0, 170, 230), 2: (245, 120, 35), 3: (245, 215, 40)}


def preview(image: Path, polygons: list, title: str, destination: Path) -> None:
    """Render original and overlay side by side without modifying either source."""
    with Image.open(image) as source:
        original = source.convert("RGB")
    width, height = original.size
    original.thumbnail((512, 512))
    overlay = original.copy()
    scale_x = original.width / width
    scale_y = original.height / height
    layer = Image.new("RGBA", original.size)
    draw = ImageDraw.Draw(layer)
    for cls, points in polygons:
        coords = [(x*scale_x, y*scale_y) for x,y in points]
        color = COLORS[cls]
        draw.polygon(coords, fill=(*color, 100), outline=(*color, 255), width=2)
    overlay = Image.alpha_composite(overlay.convert("RGBA"), layer).convert("RGB")
    canvas = Image.new("RGB", (original.width*2+12, original.height+32), "#182C32")
    canvas.paste(original, (0, 32))
    canvas.paste(overlay, (original.width+12, 32))
    ImageDraw.Draw(canvas).text((8, 8), f"Original | Overlay | {title}", fill="white")
    canvas.save(destination)


def audit(args: argparse.Namespace) -> int:
    if bool(args.dataset) == bool(args.images or args.annotations):
        raise ValueError("Choose --dataset or both --images and --annotations")
    if not args.dataset and not (args.images and args.annotations):
        raise ValueError("--images and --annotations must be supplied together")
    if args.previews < 0:
        raise ValueError("--previews cannot be negative")
    inputs = [args.dataset] if args.dataset else [args.images, args.annotations]
    if args.manifest:
        inputs.append(args.manifest)
    out = new_output(args.out, inputs)
    manifest = read_manifest(args.manifest, True) if args.manifest else None
    tasks = []
    errors, warnings, rows = [], [], []
    if args.dataset:
        root = args.dataset.resolve()
        config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
        names = config.get("names")
        if isinstance(names, list):
            names = dict(enumerate(names))
        if names != dict(enumerate(CLASSES)):
            errors.append("data.yaml class IDs do not match the required mapping")
        expected_classes = {}
        if (root / "manifest.csv").is_file():
            with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
                expected_classes = {r["image"]: r["class"] for r in csv.DictReader(stream)}
        for split in ("train", "val"):
            image_root, label_root = root / split / "images", root / split / "labels"
            images = images_under(image_root)
            require_unique_stems(images, image_root)
            expected = {p.relative_to(image_root).with_suffix(".txt").as_posix() for p in images}
            if not label_root.is_dir():
                errors.append(f"Missing label directory: {label_root}")
            else:
                for p in label_root.rglob("*.txt"):
                    if p.relative_to(label_root).as_posix() not in expected:
                        errors.append(f"Orphan label: {p}")
            for image in images:
                label = label_root / image.relative_to(image_root).with_suffix(".txt")
                expected_name = expected_classes.get(image.relative_to(root).as_posix())
                primary = CLASSES.index(expected_name) if expected_name in CLASSES else class_from_path(image, image_root)
                tasks.append((image, label, split, primary))
    else:
        image_root, label_root = args.images.resolve(), args.annotations.resolve()
        index = label_index(label_root)
        for image in images_under(image_root):
            key = image.relative_to(image_root).as_posix()
            row = manifest.get(key) if manifest is not None else None
            if manifest is not None and (not row or row["split"] not in ("train", "val")
                                         or row.get("is_duplicate_excluded", "false").casefold() == "true"
                                         or row.get("exclusion_reason", "none").casefold() not in ("", "none")):
                continue
            primary = class_from_path(image, image_root)
            if row:
                name = row["class"].casefold()
                manifest_class = next((i for i, c in enumerate(CLASSES) if c.casefold() == name), None)
                if manifest_class is None or primary is not None and primary != manifest_class:
                    errors.append(f"Invalid or mismatched manifest class: {key}")
                    continue
                primary = manifest_class
            tasks.append((image, matching_label(image, index, image_root, label_root),
                          row["split"] if row else "unspecified", primary))
        used = {label for _, label, _, _ in tasks if label}
        if manifest is None:
            for paths in index.values():
                for label in paths:
                    if label not in used:
                        errors.append(f"Orphan or unmatched LabelMe JSON: {label}")
    hashes: dict[str, tuple[str, str]] = {}
    instances, image_counts = Counter(), Counter()
    preview_dir = out / "qa_previews"
    preview_dir.mkdir()
    preview_count = 0
    background_without_json = 0
    for image, label, split, primary in tasks:
        try:
            width, height, _, pixel_hash = image_info(image)
            if pixel_hash in hashes:
                old, old_split = hashes[pixel_hash]
                errors.append(f"Duplicate decoded image ({old_split}/{split}): {old} and {image}")
            else:
                hashes[pixel_hash] = (str(image), split)
            if (label is None or not label.is_file()) and not args.dataset and primary == 0:
                polygons = []
                background_without_json += 1
            elif label is None or not label.is_file():
                raise ValueError("missing label")
            elif args.dataset:
                normalized = yolo_polygons(label.read_text(encoding="utf-8-sig"))
                polygons = [(c, [(x*width, y*height) for x,y in points]) for c,points in normalized]
                if primary == 0 and polygons:
                    raise ValueError("Normal image contains lesion polygons")
                if primary not in (None, 0) and primary not in {c for c, _ in polygons}:
                    raise ValueError("no polygon matches the image's class")
            else:
                data = read_json(label)
                flags = data.get("flags") or {}
                if not isinstance(flags, dict):
                    raise ValueError("LabelMe flags must be an object")
                if flags.get("auto_generated") or flags.get("needs_review"):
                    warnings.append(f"{label}: automatic or review-pending annotation")
                if str(data.get("imagePath", "")).replace("\\", "/").split("/")[-1].casefold() != image.name.casefold():
                    raise ValueError("imagePath mismatch")
                polygons, notes = labelme_polygons(data, width, height)
                warnings.extend(f"{label}: {note}" for note in notes)
                if primary == 0 and data["shapes"]:
                    raise ValueError("Normal image contains shapes")
                if primary not in (None, 0) and not polygons:
                    raise ValueError("abnormal image has no lesion polygons")
                if primary not in (None, 0) and primary not in {c for c, _ in polygons}:
                    raise ValueError("no polygon matches the image's class")
            if polygons:
                for cls in {c for c,_ in polygons}:
                    image_counts[split, CLASSES[cls]] += 1
                for cls, _ in polygons:
                    instances[CLASSES[cls]] += 1
            else:
                image_counts[split, "Normal"] += 1
            rows.append({"image": str(image), "label": str(label), "split": split,
                         "instances": len(polygons), "status": "valid"})
            if preview_count < args.previews:
                title = ", ".join(sorted({CLASSES[c] for c,_ in polygons})) or "Normal"
                if not args.dataset and label:
                    descriptions = [str(s.get("description", "")) for s in data.get("shapes", [])]
                    conf = next((re.search(r"confidence=([0-9.]+)", d) for d in descriptions
                                 if re.search(r"confidence=([0-9.]+)", d)), None)
                    if conf:
                        title += f" conf {conf.group(1)}"
                preview(image, polygons, title, preview_dir / f"{preview_count:04d}.png")
                preview_count += 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{image}: {exc}")
            rows.append({"image": str(image), "label": str(label or ""), "split": split, "status": "invalid"})
    if not tasks:
        errors.append("No images found")
    totals = {c: sum(v for (s, name), v in image_counts.items() if name == c) for c in CLASSES}
    positive = [v for v in totals.values() if v]
    if len(positive) < 4 or (positive and max(positive) / min(positive) > args.imbalance_ratio):
        warnings.append(f"Class imbalance or missing class: {totals}")
    counts = {s: {c: image_counts[s,c] for c in CLASSES} for s in sorted({t[2] for t in tasks})}
    write_csv(out / "qa_records.csv", ["image", "label", "split", "instances", "status"], rows)
    write_json(out / "qa_summary.json", {"images_checked": len(tasks), "image_class_counts": counts,
               "instance_counts": dict(instances), "errors": errors, "warnings": warnings,
               "normal_background_without_json": background_without_json,
               "preview_count": preview_count, "medical_verification": False})
    print(f"{len(tasks)} images checked, {len(errors)} errors, {len(warnings)} warnings. Report: {out}")
    return 1 if errors else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Converted YOLO dataset root, containing data.yaml")
    parser.add_argument("--images", type=Path, help="LabelMe image root")
    parser.add_argument("--annotations", type=Path, help="LabelMe JSON root")
    parser.add_argument("--manifest", type=Path, help="Frozen split CSV for LabelMe input; excludes test")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "qa")
    parser.add_argument("--previews", type=int, default=8)
    parser.add_argument("--imbalance-ratio", type=float, default=10.0)
    args = parser.parse_args()
    if args.dataset and args.manifest:
        parser.error("--manifest is for LabelMe input only")
    if args.imbalance_ratio < 1:
        parser.error("--imbalance-ratio must be at least 1")
    try:
        raise SystemExit(audit(args))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
