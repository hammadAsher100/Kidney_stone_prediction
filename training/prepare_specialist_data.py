"""Export train/validation specialist data without packaging any holdout images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import yaml

CLASS_IDS = {"Cyst": 1, "Tumor": 2, "Stone": 3}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def labelme_polygons(path: Path, width: int, height: int) -> list[str]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("imageWidth") != width or document.get("imageHeight") != height:
        raise ValueError(f"LabelMe dimensions do not match image: {path}")
    lines = []
    for shape in document.get("shapes", []):
        if shape.get("shape_type") != "polygon" or shape.get("label", "").casefold() != "cyst":
            continue
        points = shape.get("points", [])
        if len(points) < 3:
            continue
        values = []
        for x, y in points:
            x, y = float(x), float(y)
            if not np.isfinite([x, y]).all():
                raise ValueError(f"Non-finite polygon point in {path}")
            values.extend((min(1.0, max(0.0, x / width)), min(1.0, max(0.0, y / height))))
        if len(values) >= 6:
            lines.append("0 " + " ".join(f"{value:.6f}" for value in values))
    if not lines:
        raise ValueError(f"No valid Cyst polygons found: {path}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("my_project_data"))
    parser.add_argument("--manifest", type=Path, default=Path("my_project_data/model_splits_250_25_25.csv"))
    parser.add_argument("--class-name", choices=CLASS_IDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {args.out}")
    root = args.data_root.resolve()
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["class"] == args.class_name and row["source_split"] == "train"
                and row["split"] in {"train", "val"}]
    counts = {split: sum(row["split"] == split for row in rows) for split in ("train", "val")}
    if counts != {"train": 250, "val": 25}:
        raise ValueError(f"Expected 250 train and 25 validation sources; found {counts}")
    for split in ("train", "val"):
        (args.out / split / "images").mkdir(parents=True, exist_ok=True)
        (args.out / split / "masks").mkdir(parents=True, exist_ok=True)
        if args.class_name == "Cyst":
            (args.out / split / "labels").mkdir(parents=True, exist_ok=True)

    records = []
    for row in rows:
        split = row["split"]
        image_path = root / row["output_image_path"]
        mask_path = root / row["output_mask_path"]
        annotation_path = root / row["labelme_json_path"]
        image_target = args.out / split / "images" / image_path.name
        mask_target = args.out / split / "masks" / f"{image_path.stem}.png"
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing image/mask pair for {image_path.name}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        mask = np.asarray(Image.open(mask_path).convert("L"))
        allowed = {0, 255, CLASS_IDS[args.class_name]}
        if mask.shape != (image.height, image.width) or not set(np.unique(mask)) <= allowed:
            raise ValueError(f"Invalid mask geometry or labels: {mask_path}")
        if not np.any(mask > 0):
            raise ValueError(f"Empty positive mask: {mask_path}")
        shutil.copy2(image_path, image_target)
        indexed = np.where(mask > 0, CLASS_IDS[args.class_name], 0).astype(np.uint8)
        Image.fromarray(indexed, mode="L").save(mask_target)
        if args.class_name == "Cyst":
            if not annotation_path.is_file():
                raise FileNotFoundError(f"Missing LabelMe annotation: {annotation_path}")
            text = "\n".join(labelme_polygons(annotation_path, image.width, image.height)) + "\n"
            (args.out / split / "labels" / f"{image_path.stem}.txt").write_text(text, encoding="utf-8")
        records.append({
            "class": args.class_name, "split": split, "group_id": row["group_id"],
            "image": str(image_target.relative_to(args.out)), "mask": str(mask_target.relative_to(args.out)),
            "mask_source": row["annotation_source"], "confidence_tier": row["confidence_tier"],
            "medical_verification": row["medical_verification"],
            "image_sha256": sha256(image_path), "mask_sha256": sha256(mask_path),
        })
    if args.class_name == "Cyst":
        data_file = args.out / "data.yaml"
        data_file.write_text(yaml.safe_dump({"path": str(args.out.resolve()), "train": "train/images",
                                             "val": "val/images", "nc": 1, "names": ["cyst"]},
                                            sort_keys=False), encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps({
        "class": args.class_name, "train": 250, "validation": 25,
        "holdout_packaged": False, "records": records,
    }, indent=2), encoding="utf-8")
    print(f"Prepared {args.class_name}: 250 train, 25 validation; no holdout images copied.")


if __name__ == "__main__":
    main()
