"""Build a train/validation-only Colab bundle for the three specialist branches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image, ImageOps


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(root: Path, cohort: Path, output: Path) -> dict:
    root, cohort, output = root.resolve(), cohort.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(cohort) or cohort.is_relative_to(output):
        raise ValueError("Choose a new bundle path that does not overlap the source cohort")
    manifest = cohort / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {r["split"] for r in rows} != {"train", "val"} or any(r["split"] not in {"train", "val"} for r in rows):
        raise ValueError("Bundle source must contain frozen train and validation only")
    counts = {split: {name: sum(r["split"] == split and r["class"] == name for r in rows)
                      for name in ("Normal", "Cyst", "Tumor", "Stone")} for split in ("train", "val")}
    if counts["train"] != {"Normal": 600, "Cyst": 600, "Tumor": 600, "Stone": 600}:
        raise ValueError(f"Unexpected train cohort counts: {counts['train']}")
    hashes = [r["pixel_sha256"] for r in rows]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate decoded pixel hashes in training/validation bundle")
    train_groups = {r["group_id"] for r in rows if r["split"] == "train"}
    val_groups = {r["group_id"] for r in rows if r["split"] == "val"}
    if train_groups & val_groups:
        raise ValueError("Group overlap in frozen train/validation split")

    files: list[tuple[Path, str]] = [(manifest, "cohort/manifest.csv")]
    for row in rows:
        for key in ("image", "mask"):
            path = (cohort / row[key]).resolve()
            if not path.is_relative_to(cohort) or not path.is_file():
                raise ValueError(f"Missing or unsafe {key}: {row[key]}")
            if key == "image" and sha256(path) != row["image_sha256"]:
                raise ValueError(f"Source image hash mismatch: {row['source']}")
            if key == "mask":
                with Image.open(path) as image, Image.open(cohort / row["image"]) as source:
                    mask = ImageOps.exif_transpose(image).convert("L")
                    source = ImageOps.exif_transpose(source)
                    if mask.size != source.size:
                        raise ValueError(f"Image/mask geometry mismatch: {row['source']}")
                    if not set(np.unique(np.asarray(mask)).tolist()).issubset({0, 1, 2, 3}):
                        raise ValueError(f"Unexpected mask IDs: {row['source']}")
            files.append((path, "cohort/" + path.relative_to(cohort).as_posix()))

    runtime = root / "app/assets/runtime"
    e0 = runtime / "segmenter/best_checkpoint.pt"
    classifier = runtime / "classifier/best_checkpoint.pt"
    deployment = runtime / "deployment.json"
    deploy = json.loads(deployment.read_text(encoding="utf-8"))
    if deploy["checkpoint_sha256"] != sha256(e0) or deploy["classifier_sha256"] != sha256(classifier):
        raise ValueError("Runtime checkpoint/deployment hash mismatch")
    for path in (e0, classifier, deployment):
        files.append((path, "app/assets/runtime/" + path.relative_to(runtime).as_posix()))
    for path, name in ((root / "yolo_seg/specialist_train.py", "yolo_seg/specialist_train.py"),
                       (root / "src/kidney_ct/networks.py", "src/kidney_ct/networks.py"),
                       (root / "src/kidney_ct/__init__.py", "src/kidney_ct/__init__.py")):
        if not path.is_file():
            raise ValueError(f"Missing training dependency: {path}")
        files.append((path, name))
    metadata = {
        "files": len(files), "counts": counts, "unique_pixel_hashes": len(hashes),
        "group_overlap": False, "sealed_test_included": False,
        "manifest_sha256": sha256(manifest), "e0_sha256": sha256(e0),
        "classifier_sha256": sha256(classifier), "deployment_sha256": sha256(deployment),
        "training_scope": "three class-specific binary U-Nets; frozen classifier; train/val only",
        "annotation_status": "source-derived and automatic references; not independently medically verified",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", allowZip64=True) as archive:
        for path, name in files:
            mode = ZIP_STORED if path.suffix.lower() in {".jpg", ".jpeg"} else ZIP_DEFLATED
            archive.write(path, name, compress_type=mode)
        archive.writestr("bundle_manifest.json", json.dumps(metadata, indent=2), compress_type=ZIP_DEFLATED)
    metadata["bundle_sha256"] = sha256(output)
    metadata["bundle_bytes"] = output.stat().st_size
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path,
                        default=Path(__file__).parent / "target_600/stone_study/kssd2025_v1/cohort_verified")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = build(Path(__file__).resolve().parents[1], args.cohort, args.out)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
