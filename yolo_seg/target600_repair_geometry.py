"""Restore pixel-coordinate precision in a derived Colab export using original artifacts."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from common import CLASSES, labelme_polygons, read_json, write_json
from target600_data import csv_rows, load_reference, polygons_from_mask


def repair(expanded: Path, seed: Path, data: Path) -> None:
    seed_rows = {r["source"]: r for r in csv_rows(seed / "manifest.csv")}
    rows = csv_rows(expanded / "manifest.csv")
    changed = 0
    for row in rows:
        cls = CLASSES.index(row["class"])
        if not cls:
            continue
        image = expanded / row["image"]
        with Image.open(expanded / row["mask"]) as im:
            mask = np.asarray(im).copy()
        height, width = mask.shape
        source = row["source"]
        if source in seed_rows:
            original = seed_rows[source]
            _, polygons, _ = load_reference(seed / original["image"], seed / original["mask"],
                                             seed / original["annotation"], row["class"])
            with Image.open(seed / original["mask"]) as im:
                if not np.array_equal(mask, np.asarray(im)):
                    raise ValueError(f"Seed mask differs: {source}")
        elif row["confidence_tier"] == "existing_qc_proxy":
            stem = Path(source).stem
            _, polygons, _ = load_reference(data / source, data / "masks" / row["class"] / (stem + ".png"),
                data / "annotations" / row["class"] / (stem + ".json"), row["class"])
        elif row["confidence_tier"] == "unverified_yolo":
            polygons = polygons_from_mask(mask, cls)
        else:
            raise ValueError(f"Unknown annotation source: {source}")
        annotation = expanded / row["annotation"]
        payload = read_json(annotation)
        shapes = [{"label": CLASSES[idx], "points": points, "shape_type": "polygon", "group_id": None,
                   "flags": {}, "description": row["annotation_source"]} for idx, points in polygons]
        if payload["shapes"] == shapes:
            continue
        payload["shapes"] = shapes
        _, warnings = labelme_polygons(payload, width, height)
        if warnings:
            raise ValueError(f"Invalid restored polygons: {source}")
        pending = annotation.with_suffix(".tmp")
        write_json(pending, payload)
        os.replace(pending, annotation)
        label = expanded / row["split"] / "labels" / (image.stem + ".txt")
        lines = [f"{idx} " + " ".join(f"{x/width:.10f} {y/height:.10f}" for x,y in points)
                 for idx,points in polygons]
        label.write_text("\n".join(lines) + "\n", encoding="utf-8")
        changed += 1
    write_json(expanded / "geometry_repair.json", {"derived_annotations_restored": changed,
               "reason": "Restore pixel coordinates after normalized-coordinate round trip",
               "masks_modified": False, "medical_verification": False})
    print(f"Restored pixel coordinates in {changed} derived annotations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--seed", type=Path, default=Path(__file__).parent / "target_600/seed")
    parser.add_argument("--project-data", type=Path, default=Path("project_data"))
    args = parser.parse_args()
    try:
        repair(args.expanded, args.seed, args.project_data)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
