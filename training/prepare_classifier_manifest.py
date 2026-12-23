"""Build a hashed classifier train/validation manifest from frozen split CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = {"Normal", "Cyst", "Tumor", "Stone"}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded_pixel_sha(path: Path) -> str:
    with Image.open(path) as source:
        image = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    digest = hashlib.sha256(f"{image.shape[1]}x{image.shape[0]}:RGB:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True,
                        help="Directory where split CSV image_path values resolve.")
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--val-split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {args.out}")
    root = args.image_root.resolve()
    result: list[dict[str, str]] = []
    for split, path in (("train", args.train_split), ("val", args.val_split)):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row.get("class") not in CLASSES or row.get("split") != split:
                raise ValueError(f"Unexpected row class/split in {path}")
            relative = row.get("image_path") or row.get("image")
            image = (root / relative).resolve()
            if root not in image.parents or not image.is_file():
                raise FileNotFoundError(f"Invalid classifier image: {relative}")
            result.append({"image": relative.replace("\\", "/"), "class": row["class"],
                           "split": split, "group_id": row["group_id"],
                           "image_sha256": file_sha(image), "pixel_sha256": decoded_pixel_sha(image)})
    groups = {split: {row["group_id"] for row in result if row["split"] == split}
              for split in ("train", "val")}
    pixels = [row["pixel_sha256"] for row in result]
    if groups["train"] & groups["val"] or len(pixels) != len(set(pixels)):
        raise ValueError("Classifier split has group leakage or decoded-image duplicates.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f"Wrote {len(result)} unique training and validation rows to {args.out}")


if __name__ == "__main__":
    main()
