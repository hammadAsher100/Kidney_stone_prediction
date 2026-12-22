"""Package the balanced primary-dataset training cohort for Colab.

Only rows from the saved 700-per-class training queue are included. The
bundle contains no validation or test image, mask, or prediction data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "project_data"
QUEUE = PROJECT / "compliance" / "student_annotation_queue.csv"
SPLITS = PROJECT / "compliance" / "split_train.csv"
MASK_MANIFEST = PROJECT / "metadata" / "image_mask_manifest.csv"
CLASSES = ("Normal", "Cyst", "Tumor", "Stone")
MODEL_FILES = {
    "models/e0_segmenter.pt": ROOT / "app/assets/runtime/segmenter/best_checkpoint.pt",
    "models/classifier.pt": ROOT / "app/assets/runtime/classifier/best_checkpoint.pt",
    "models/cyst_binary_candidate.pt": ROOT / "outputs/cyst_target_proxy/cyst_binary_candidate.pt",
    "models/stone_crop_unet.pt": ROOT / "outputs/stone_two_stage/results/stone_crop_unet_e0init.pt",
    "models/stone_detector.pt": ROOT / "outputs/stone_two_stage/results/yolo11n_stone_detector_best.pt",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def export(destination: Path) -> dict:
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    queue, train_rows = rows(QUEUE), rows(SPLITS)
    if len(queue) != 2800 or any(r["split"] != "train" for r in queue):
        raise ValueError("Expected 2,800 training-only annotation queue rows")
    by_source = {r["image_path"]: r for r in train_rows}
    manifest = {r["image_path"]: r for r in rows(MASK_MANIFEST)}
    archive_files: list[tuple[Path, str]] = []
    included_sources: set[str] = set()
    for row in queue:
        rel = row["image_path"]
        split_row = by_source.get(rel)
        if (split_row is None or split_row["split"] != "train"
                or split_row["class"] != row["class"]):
            raise ValueError(f"Queue row is not an eligible training source: {rel}")
        image = (PROJECT / rel).resolve()
        if not image.is_relative_to((PROJECT / "images").resolve()) or not image.is_file():
            raise ValueError(f"Image missing or outside images directory: {rel}")
        archive_files.append((image, "cohort/" + rel))
        included_sources.add(rel)
        mask_row = manifest.get(rel)
        if mask_row:
            mask_rel = mask_row["mask_path"]
            mask = (PROJECT / mask_rel).resolve()
            annotation = (PROJECT / "annotations" / row["class"] / (image.stem + ".json")).resolve()
            for path, suffix in ((mask, mask_rel), (annotation, "annotations/" + row["class"] + "/" + image.stem + ".json")):
                if path.is_file():
                    if not path.is_relative_to(PROJECT.resolve()):
                        raise ValueError(f"Artifact outside project_data: {path}")
                    archive_files.append((path, "cohort/" + suffix))
    absent_models = [str(p) for p in MODEL_FILES.values() if not p.is_file()]
    if absent_models:
        raise FileNotFoundError("Required local checkpoints missing: " + ", ".join(absent_models))
    for name, path in MODEL_FILES.items():
        archive_files.append((path, name))
    for rel in ("src/kidney_ct/networks.py", "src/kidney_ct/preprocessing.py", "src/kidney_ct/config.py"):
        path = ROOT / rel
        archive_files.append((path, "project/" + rel))
    split_hash = sha256(PROJECT / "metadata" / "splits.csv")
    metadata = {
        "format": "kidney_ct_colab_training_bundle_v1",
        "frozen_split_sha256": split_hash,
        "cohort_images": len(included_sources),
        "cohort_by_class": {cls: sum(r["class"] == cls for r in queue) for cls in CLASSES},
        "source_split": "train",
        "validation_and_test_payloads_included": False,
        "models": {name: sha256(path) for name, path in MODEL_FILES.items()},
        "warning": "Existing and generated masks are pseudo-label artifacts, not independent medical ground truth.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x", allowZip64=True) as bundle:
        bundle.write(QUEUE, "metadata/annotation_queue.csv", compress_type=ZIP_STORED)
        bundle.write(SPLITS, "metadata/split_train.csv", compress_type=ZIP_STORED)
        bundle.write(PROJECT / "metadata" / "splits.csv", "metadata/frozen_splits.csv", compress_type=ZIP_STORED)
        for path, name in archive_files:
            bundle.write(path, name, compress_type=ZIP_STORED)
        bundle.writestr("metadata/bundle.json", json.dumps(metadata, indent=2) + "\n")
    metadata["bundle_sha256"] = sha256(destination)
    metadata["bundle_bytes"] = destination.stat().st_size
    destination.with_suffix(destination.suffix + ".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.out), indent=2))


if __name__ == "__main__":
    main()
