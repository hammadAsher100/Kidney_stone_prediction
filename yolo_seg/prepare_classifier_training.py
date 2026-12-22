"""Prepare a hashed, train/validation-only classifier manifest from frozen splits."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = ("Normal", "Cyst", "Tumor", "Stone")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pixel_hash(path: Path) -> str:
    with Image.open(path) as source:
        rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    digest = hashlib.sha256(f"{rgb.shape[1]}x{rgb.shape[0]}:RGB:".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("project_data"))
    parser.add_argument("--out", type=Path, default=Path("outputs/classifier_3000_source_v1"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory")
    rows = []
    for split in ("train", "val"):
        path = args.data / f"compliance/split_{split}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["class"] not in CLASSES or row.get("split") != split:
                    raise ValueError(f"Invalid frozen split row {row}")
                image = args.data / row["image_path"]
                rows.append({"image": row["image_path"], "class": row["class"], "split": split,
                             "group_id": row["group_id"], "image_sha256": file_hash(image),
                             "pixel_sha256": pixel_hash(image)})
    if len({r["pixel_sha256"] for r in rows}) != len(rows):
        raise ValueError("Frozen classifier rows contain duplicate decoded images")
    groups = {s: {r["group_id"] for r in rows if r["split"] == s} for s in ("train", "val")}
    if groups["train"] & groups["val"]:
        raise ValueError("Frozen classifier groups cross train and validation")
    args.out.mkdir(parents=True)
    with (args.out / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print({s: {c: sum(r["split"] == s and r["class"] == c for r in rows) for c in CLASSES}
           for s in ("train", "val")})


if __name__ == "__main__":
    main()
