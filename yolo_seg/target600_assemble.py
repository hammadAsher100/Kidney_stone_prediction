"""Assemble a separate YOLO cohort from frozen seed and accepted training proposals."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from common import CLASSES, file_sha256, labelme_polygons, new_output, read_json
from target600_data import csv_rows, write_dataset, write_item


def assemble(seed: Path, proposals: Path, destination: Path, target: int) -> None:
    seed, proposals = seed.resolve(), proposals.resolve()
    records = [(seed, row) for row in csv_rows(seed / "manifest.csv")]
    records.extend((proposals / "accepted", row) for row in csv_rows(proposals / "accepted.csv"))
    counts = Counter(row["class"] for _, row in records if row["split"] == "train")
    if any(counts[c] > target for c in CLASSES):
        raise ValueError("A training class exceeds the requested target")
    if any(row["split"] != "train" for _, row in records[len(csv_rows(seed / "manifest.csv")):]):
        raise ValueError("Proposals must be training-only")
    seen = set()
    groups = {split: set() for split in ("train", "val")}
    for _, row in records:
        if row["pixel_sha256"] in seen or row["split"] not in groups:
            raise ValueError("Duplicate pixels or invalid split in cohort")
        seen.add(row["pixel_sha256"])
        groups[row["split"]].add(row["group_id"])
    if groups["train"] & groups["val"]:
        raise ValueError("Training and validation groups overlap")
    out = new_output(destination, [seed, proposals])
    result = []
    for base, row in records:
        image = base / row["image"]
        if file_sha256(image) != row["image_sha256"]:
            raise ValueError(f"Image hash changed: {row['source']}")
        with Image.open(base / row["mask"]) as im:
            mask = np.asarray(im).copy()
        height, width = mask.shape
        # Preserve original pixel coordinates across exports, especially for tiny masks.
        polygons, warnings = labelme_polygons(read_json(base / row["annotation"]), width, height)
        if warnings:
            raise ValueError(f"Invalid source polygons: {row['source']}")
        def number(key: str) -> float | None:
            return float(row[key]) if row.get(key) else None
        result.append(write_item(out, image, row["source"], row["class"], row["split"], row["group_id"],
                                 mask, polygons, row["annotation_source"], row["confidence_tier"],
                                 row["image_sha256"], row["pixel_sha256"], confidence=number("model_confidence"),
                                 flip_iou=number("flip_iou"), overlay=True))
    write_dataset(out, result, {"stage": "expanded", "target_per_class": target, "uniform_loss": True,
                  "shortfalls": {c: max(0, target-counts[c]) for c in CLASSES},
                  "seed_manifest_sha256": file_sha256(seed / "manifest.csv"),
                  "proposal_manifest_sha256": file_sha256(proposals / "accepted.csv")})
    print(f"Assembled {len(result)} images. Training counts: {dict(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=Path(__file__).parent / "target_600/seed")
    parser.add_argument("--proposals", type=Path, default=Path(__file__).parent / "target_600/proposals")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "target_600/expanded")
    parser.add_argument("--target", type=int, default=600)
    args = parser.parse_args()
    try:
        assemble(args.seed, args.proposals, args.out, args.target)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
