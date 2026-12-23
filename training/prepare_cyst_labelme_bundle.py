"""Export the current Cyst LabelMe collection into a versioned YOLO bundle.

LabelMe files become binary masks, YOLO polygons and overlays. Empty files are
used as background only when the accompanying review CSV explicitly says no
cyst was marked. Empty, unreviewed files are preserved in a separate audit
folder and excluded from training and validation rather than treated as
negative labels. Source JSONs are read-only inputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(data_root: Path, split_csv: Path, annotation_dir: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing bundle: {out}")
    review_path = annotation_dir / "review.csv"
    reviews = {}
    if review_path.is_file():
        with review_path.open(encoding="utf-8-sig", newline="") as stream:
            reviews = {Path(row["image"]).stem: row for row in csv.DictReader(stream)}

    rows = []
    with split_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["class"] == "Cyst"]
    counts = {name: sum(row["split"] == name for row in rows) for name in ("train", "val", "test")}
    if counts != {"train": 250, "val": 25, "test": 25}:
        raise ValueError(f"Expected the frozen 250/25/25 Cyst split; got {counts}")

    out.mkdir(parents=True)
    manifest = []
    empty_by_split = {name: 0 for name in counts}
    eligible_by_split = {name: 0 for name in counts}
    excluded_unreviewed_by_split = {name: 0 for name in counts}
    for row in rows:
        split = row["split"]
        if split not in counts:
            raise ValueError(f"Unexpected split {split!r}")
        image_rel = Path(row["source_image_path"])
        image_path = data_root / image_rel
        stem = image_path.stem
        json_path = annotation_dir / f"{stem}.json"
        if not image_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(f"Missing source pair for {stem}")
        annotation = json.loads(json_path.read_text(encoding="utf-8-sig"))
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        width, height = image.size
        if (annotation.get("imageWidth"), annotation.get("imageHeight")) != (width, height):
            raise ValueError(f"Image/LabelMe dimensions differ for {stem}")
        polygons = []
        for shape in annotation.get("shapes", []):
            if shape.get("label", "").casefold() != "cyst" or shape.get("shape_type") != "polygon":
                raise ValueError(f"Unexpected shape type or label in {json_path.name}")
            points = shape.get("points", [])
            if len(points) < 3:
                raise ValueError(f"Degenerate polygon in {json_path.name}")
            coords = []
            for point in points:
                if len(point) != 2 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in point):
                    raise ValueError(f"Invalid polygon coordinate in {json_path.name}")
                x, y = float(point[0]), float(point[1])
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"Out-of-frame polygon point in {json_path.name}")
                coords.append((x, y))
            polygons.append(coords)

        mask = Image.new("L", image.size, 0)
        painter = ImageDraw.Draw(mask)
        for polygon in polygons:
            painter.polygon(polygon, fill=255)
        pixels = np.asarray(mask)
        area = int(np.count_nonzero(pixels))
        if polygons and area == 0:
            raise ValueError(f"Polygon rasterized to an empty mask for {stem}")
        if not polygons:
            empty_by_split[split] += 1

        review = reviews.get(stem)
        explicitly_negative = review is not None and review.get("cysts_marked", "").strip() == "0"
        training_eligible = bool(polygons) or explicitly_negative
        destination_split = split if training_eligible else "excluded_unreviewed"
        if training_eligible:
            eligible_by_split[split] += 1
        else:
            excluded_unreviewed_by_split[split] += 1
        for sub in ("images", "labels", "masks", "annotations", "overlays"):
            (out / destination_split / sub).mkdir(parents=True, exist_ok=True)
        dest_image = out / destination_split / "images" / image_path.name
        dest_label = out / destination_split / "labels" / f"{stem}.txt"
        dest_mask = out / destination_split / "masks" / f"{stem}.png"
        dest_json = out / destination_split / "annotations" / f"{stem}.json"
        dest_overlay = out / destination_split / "overlays" / f"{stem}.png"
        shutil.copy2(image_path, dest_image)
        dest_json.write_text(json.dumps(annotation, ensure_ascii=False), encoding="utf-8")
        yolo_lines = []
        for polygon in polygons:
            normalized = " ".join(f"{x / width:.8f} {y / height:.8f}" for x, y in polygon)
            yolo_lines.append("0 " + normalized)
        dest_label.write_text("\n".join(yolo_lines), encoding="utf-8")
        mask.save(dest_mask)
        base = np.asarray(image, dtype=np.float32)
        overlay = np.rint(base).astype(np.uint8)
        inside = pixels > 0
        overlay[inside] = np.rint(
            0.52 * base[inside] + 0.48 * np.array([0, 220, 100], dtype=np.float32)
        ).astype(np.uint8)
        Image.fromarray(overlay).save(dest_overlay)

        manifest.append({
            "class": "Cyst", "split": split, "group_id": row["group_id"], "image": str(dest_image.relative_to(out)),
            "annotation": str(dest_json.relative_to(out)), "mask": str(dest_mask.relative_to(out)),
            "yolo_label": str(dest_label.relative_to(out)), "overlay": str(dest_overlay.relative_to(out)),
            "mask_source": "provided_labelme_json_unverified", "review_note": review.get("review") if review else "no_review_csv_row",
            "cysts_marked_csv": review.get("cysts_marked") if review else None,
            "foreground_pixels": area, "polygons": len(polygons), "negative_slice": not polygons,
            "explicitly_reviewed_negative": explicitly_negative, "training_eligible": training_eligible,
            "destination_split": destination_split,
            "image_sha256": sha256(image_path), "annotation_sha256": sha256(json_path),
            "medical_verification": "not established",
        })

    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps({
        "version": "cyst_labelme_refresh_v3", "split_source": str(split_csv),
        "source_split_counts": counts, "eligible_split_counts": eligible_by_split,
        "excluded_unreviewed_empty_counts": excluded_unreviewed_by_split,
        "empty_mask_counts": empty_by_split,
        "annotation_interpretation": "Provided LabelMe polygons are used as supplied, without a medical verification claim. Empty JSONs are background examples only when review.csv explicitly records cysts_marked=0. Empty unreviewed JSONs are excluded from train/validation.",
        "rows": manifest,
    }, indent=2), encoding="utf-8")
    (out / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: val/images\n"
        "nc: 1\nnames:\n  0: cyst\n", encoding="utf-8")
    return {"source_split_counts": counts, "eligible_split_counts": eligible_by_split,
            "excluded_unreviewed_empty_counts": excluded_unreviewed_by_split,
            "empty_mask_counts": empty_by_split,
            "manifest_sha256": sha256(manifest_path), "out": str(out)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--annotation-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.data_root, args.split_csv, args.annotation_dir, args.out), indent=2))


if __name__ == "__main__":
    main()
