"""Export reproducible compliance split lists and a student annotation queue.

The exporter uses the repository's frozen duplicate-aware split manifest. It
does not change assignments, inspect image or mask pixels, or claim that any
existing AI proposal is a student-reviewed reference. Test mask paths are
withheld by default so the test labels remain sealed during development.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "project_data"
SPLITS = PROJECT / "metadata" / "splits.csv"
MASKS = PROJECT / "metadata" / "image_mask_manifest.csv"
ANNOTATIONS = PROJECT / "metadata" / "annotation_log.csv"
CLASSES = ("Normal", "Cyst", "Tumor", "Stone")
QUEUE_COUNTS = {"Normal": 700, "Cyst": 700, "Tumor": 700, "Stone": 700}
CLASSIFICATION_SAMPLES_PER_CLASS = 3000


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export(output: Path, seed: int, expose_test_mask_paths: bool) -> dict[str, Any]:
    if not SPLITS.is_file() or not MASKS.is_file() or not ANNOTATIONS.is_file():
        raise FileNotFoundError("Expected frozen split, mask and annotation metadata under project_data/metadata")

    split_rows = read_csv(SPLITS)
    mask_rows = read_csv(MASKS)
    annotation_rows = read_csv(ANNOTATIONS)
    masks = {row["image_path"].replace("\\", "/"): row for row in mask_rows}
    annotation_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotation_rows:
        annotation_by_image[row.get("image", "").replace("\\", "/")].append(row)

    active: dict[str, list[dict[str, Any]]] = {name: [] for name in ("train", "val", "test")}
    totals: Counter[tuple[str, str]] = Counter()
    duplicate_exclusions = 0
    for source in split_rows:
        is_duplicate = source.get("is_duplicate_excluded", "").strip().lower() in {"true", "1", "yes"}
        if is_duplicate:
            duplicate_exclusions += 1
            continue
        split = source.get("split", "").strip().lower()
        cls = source.get("class", "").strip()
        image_rel = source.get("relative_path", "").replace("\\", "/")
        if split not in active or cls not in CLASSES:
            raise ValueError(f"Unexpected active split/class for {image_rel}: {split!r}/{cls!r}")
        image_file = PROJECT / image_rel
        if not image_file.is_file():
            raise FileNotFoundError(f"Frozen split image is missing: {image_file}")
        mask = masks.get(image_rel)
        mask_rel = (mask or {}).get("mask_path", "").replace("\\", "/")
        # Do not stat or read sealed test mask files during development. Their
        # paths remain hidden in the exported test split until finalization.
        if mask_rel and split != "test" and not (PROJECT / mask_rel).is_file():
            raise FileNotFoundError(f"Mask manifest points to missing file: {PROJECT / mask_rel}")

        logs = annotation_by_image.get(image_rel, [])
        status = ";".join(sorted({r.get("status", "").strip() for r in logs if r.get("status", "").strip()}))
        methods = ";".join(sorted({r.get("method", "").strip() for r in logs if r.get("method", "").strip()}))
        people_recorded = any(
            r.get(key, "").strip()
            for r in logs
            for key in ("annotator", "checker", "corrector")
        )
        row = {
            "image_path": image_rel,
            "mask_path": mask_rel if split != "test" or expose_test_mask_paths else "",
            "class": cls,
            "split": split,
            "group_id": source.get("group_id", ""),
            "has_existing_mask_artifact": bool(mask_rel),
            "existing_annotation_status": status,
            "existing_annotation_method": methods,
            "annotator_or_checker_identity_recorded": bool(people_recorded),
        }
        active[split].append(row)
        totals[(cls, split)] += 1

    # Select a reproducible, training-only queue. Prefer images without a
    # current mask artifact so new student polygons remain independent.
    rng = random.Random(seed)
    queue: list[dict[str, Any]] = []
    for cls in CLASSES:
        candidates = [r.copy() for r in active["train"] if r["class"] == cls]
        candidates.sort(key=lambda r: (r["has_existing_mask_artifact"], r["image_path"]))
        unmasked = [r for r in candidates if not r["has_existing_mask_artifact"]]
        masked = [r for r in candidates if r["has_existing_mask_artifact"]]
        rng.shuffle(unmasked)
        rng.shuffle(masked)
        chosen = (unmasked + masked)[: QUEUE_COUNTS[cls]]
        if len(chosen) != QUEUE_COUNTS[cls]:
            raise ValueError(f"Only {len(chosen)} training candidates available for {cls}")
        for item in chosen:
            queue.append({
                "image_path": item["image_path"],
                "class": cls,
                "split": "train",
                "student_annotator": "",
                "checker": "",
                "annotation_date": "",
                "lesion_present": "",
                "edge_ambiguity": "",
                "notes": "",
                "labelme_json_path": "",
                "mask_path": "",
                "status": "not_yet_annotated",
            })

    # Cover every source before replacement. A new exported seed rotates the
    # 502 Normal images omitted from this 3,000-row epoch manifest.
    classification_rows: list[dict[str, Any]] = []
    for cls in CLASSES:
        candidates = [r for r in active["train"] if r["class"] == cls]
        if not candidates:
            raise ValueError(f"No training examples available for {cls}")
        class_rng = random.Random(seed + CLASSES.index(cls))
        class_rng.shuffle(candidates)
        unique_cycle = candidates[:CLASSIFICATION_SAMPLES_PER_CLASS]
        replacement_count = CLASSIFICATION_SAMPLES_PER_CLASS - len(unique_cycle)
        replacement_sources = [candidates[class_rng.randrange(len(candidates))] for _ in range(replacement_count)]
        draws = [(source, False) for source in unique_cycle] + [(source, True) for source in replacement_sources]
        class_rng.shuffle(draws)
        for draw, (source, repeated) in enumerate(draws):
            classification_rows.append({
                "image_path": source["image_path"],
                "class": cls,
                "split": "train",
                "draw_index": draw,
                "source_unique_train_count": len(candidates),
                "sampling_with_replacement": repeated,
                "augmentation_required": True,
            })

    for split, rows in active.items():
        rows.sort(key=lambda r: (CLASSES.index(r["class"]), r["image_path"]))
        write_csv(output / f"split_{split}.csv", rows, [
            "image_path", "mask_path", "class", "split", "group_id",
            "has_existing_mask_artifact", "existing_annotation_status",
            "existing_annotation_method", "annotator_or_checker_identity_recorded",
        ])
    write_csv(output / "student_annotation_queue.csv", queue, [
        "image_path", "class", "split", "student_annotator", "checker",
        "annotation_date", "lesion_present", "edge_ambiguity", "notes",
        "labelme_json_path", "mask_path", "status",
    ])
    write_csv(output / "classification_train_balanced_3000.csv", classification_rows, [
        "image_path", "class", "split", "draw_index", "source_unique_train_count",
        "sampling_with_replacement", "augmentation_required",
    ])

    artifact_counts = Counter(row["class"] for row in mask_rows)
    status_counts = Counter(row.get("status", "") or "(blank)" for row in annotation_rows)
    method_counts = Counter(row.get("method", "") or "(blank)" for row in annotation_rows)
    summary = {
        "source_split_manifest": "project_data/metadata/splits.csv",
        "source_mask_manifest": "project_data/metadata/image_mask_manifest.csv",
        "split_policy": "existing frozen duplicate-aware split; no reassignment performed",
        "fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
        "active_unique_image_count": sum(len(rows) for rows in active.values()),
        "duplicate_excluded_count": duplicate_exclusions,
        "counts_by_class_and_split": {
            cls: {split: totals[(cls, split)] for split in ("train", "val", "test")}
            for cls in CLASSES
        },
        "stored_mask_artifact_count_by_class": {cls: artifact_counts[cls] for cls in CLASSES},
        "stored_mask_artifact_count_total": len(mask_rows),
        "annotation_log_status_counts": dict(status_counts),
        "annotation_log_method_counts": dict(method_counts),
        "annotation_log_identity_recorded_rows": sum(
            any(r.get(key, "").strip() for key in ("annotator", "checker", "corrector"))
            for r in annotation_rows
        ),
        "student_annotation_queue_counts": QUEUE_COUNTS,
        "classification_balanced_draws_per_class": CLASSIFICATION_SAMPLES_PER_CLASS,
        "classification_training_draws_are_unique_images": False,
        "student_annotation_queue_seed": seed,
        "test_mask_paths_withheld": not expose_test_mask_paths,
        "limitations": [
            "No patient or scan identifiers are available; split groups are duplicate/leakage groups, not verified patient groups.",
            "Existing generated masks are not promoted to student-created or medically verified references.",
            "Annotator and checker identities are blank in existing annotation logs; they must be recorded during real review.",
            "Test mask paths are withheld by default; do not use the test split for training or model selection.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "compliance")
    parser.add_argument("--seed", type=int, default=411)
    parser.add_argument(
        "--include-test-mask-paths", action="store_true",
        help="Include existing test mask file paths only after model selection is frozen; does not read mask contents.",
    )
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    summary = export(output, args.seed, args.include_test_mask_paths)
    print(json.dumps({
        "output": str(output),
        "active_unique_image_count": summary["active_unique_image_count"],
        "duplicate_excluded_count": summary["duplicate_excluded_count"],
        "counts_by_class_and_split": summary["counts_by_class_and_split"],
        "student_annotation_queue_counts": summary["student_annotation_queue_counts"],
        "classification_balanced_draws_per_class": summary["classification_balanced_draws_per_class"],
        "test_mask_paths_withheld": summary["test_mask_paths_withheld"],
    }, indent=2))


if __name__ == "__main__":
    main()
