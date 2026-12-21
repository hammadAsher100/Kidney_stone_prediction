"""Assemble a source-attributed 500-positive-images-per-class training cohort.

Inputs stay read-only. The output is a new local cohort under .local_archive and
contains LabelMe polygons, indexed masks, overlays, YOLO labels, and provenance.
It is a research dataset; automated checks do not certify medical correctness.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import file_sha256, image_info, write_csv, write_json  # noqa: E402
from kssd2025_import import mask_from_archive, verified_polygon  # noqa: E402
from target600_data import csv_rows, load_reference, polygons_from_mask, write_item  # noqa: E402
from target600_propose import diverse_order, polygon_agreement  # noqa: E402

TARGET = 500
SEED = 20261222


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verified_rcc_candidates(root: Path) -> dict[str, list[dict]]:
    """Keep only source-labelled slices whose contour export passes round-trip QA."""
    results: dict[str, list[dict]] = {"cyst_only": [], "both": [], "tumor_only": []}
    # Remove whole RCC patient groups if a slice has a strong perceptual match
    # across the frozen project train/validation boundary. This is conservative:
    # a similarity hit is not proof of identity, but should not cross partitions.
    leakage_path = root / "cross_source_similarity_candidates.csv"
    excluded_patients: set[str] = set()
    if leakage_path.is_file():
        for match in read_csv(leakage_path):
            if (match["external_split"] != match["project_split"]
                    and int(match["phash_hamming"]) <= 8
                    and float(match["normalized_correlation"]) >= 0.70):
                excluded_patients.add(match["external_patient"])
    rows = read_csv(root / "slice_manifest.csv")
    for row in rows:
        if row["split"] != "train":
            continue
        if row["patient_id"] in excluded_patients:
            continue
        image, mask_path = root / row["image"], root / row["mask"]
        if file_sha256(image) != row["image_sha256"] or file_sha256(mask_path) != row["mask_sha256"]:
            raise ValueError(f"RCC-AID slice hash mismatch: {row['image']}")
        with Image.open(mask_path) as handle:
            mask = np.asarray(handle).astype(np.uint8)
        if not set(np.unique(mask)).issubset({0, 1, 2}):
            raise ValueError(f"Unexpected RCC-AID mask IDs: {row['mask']}")
        has_cyst, has_tumor = bool(np.any(mask == 1)), bool(np.any(mask == 2))
        if not has_cyst and not has_tumor:
            continue
        polygons = []
        valid = True
        for class_id, present in ((1, has_cyst), (2, has_tumor)):
            if not present:
                continue
            try:
                current = polygons_from_mask(mask, class_id)
                if not current or polygon_agreement(mask, current, class_id) < 0.90:
                    valid = False
                    break
                polygons.extend(current)
            except Exception:
                valid = False
                break
        if not valid:
            continue
        item = {**row, "source": row["image"], "group_id": row["patient_id"],
                "mask_array": mask, "polygons": polygons,
                "has_cyst": has_cyst, "has_tumor": has_tumor}
        results["both" if has_cyst and has_tumor else ("cyst_only" if has_cyst else "tumor_only")].append(item)
    for values in results.values():
        values.sort(key=lambda row: row["source"])
    return results


def select_rcc_500(candidates: dict[str, list[dict]]) -> list[dict]:
    """Select up to 500 positive slices per class, sharing dual-positive slices."""
    cyst_only = diverse_order(candidates["cyst_only"], SEED)
    both = diverse_order(candidates["both"], SEED + 1)
    tumor_only = diverse_order(candidates["tumor_only"], SEED + 2)
    n_both = min(len(both), max(0, TARGET - min(TARGET, len(cyst_only))),
                 max(0, TARGET - min(TARGET, len(tumor_only))))
    n_cyst_only = min(len(cyst_only), TARGET - n_both)
    n_tumor_only = min(len(tumor_only), TARGET - n_both)
    selected = cyst_only[:n_cyst_only] + both[:n_both] + tumor_only[:n_tumor_only]
    ids = [row["image"] for row in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("RCC-AID selection contains a repeated slice")
    counts = Counter()
    for row in selected:
        counts["Cyst"] += int(row["has_cyst"])
        counts["Tumor"] += int(row["has_tumor"])
    if not counts["Cyst"] or not counts["Tumor"] or counts["Cyst"] > TARGET or counts["Tumor"] > TARGET:
        raise ValueError(f"Invalid RCC-AID selected positive counts: {dict(counts)}")
    return selected


def build(args: argparse.Namespace) -> dict:
    data = args.project_data.resolve()
    seed = args.seed_cohort.resolve()
    kssd_audit = args.kssd_audit.resolve()
    decisions_path = args.kssd_decisions.resolve()
    kssd_archive = args.kssd_archive.resolve()
    rcc_root = args.rcc_aid.resolve()
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Refusing to overwrite existing cohort: {out}")
    for path in (seed / "manifest.csv", kssd_audit, decisions_path, kssd_archive,
                 rcc_root / "slice_manifest.csv", data / "metadata/splits.csv"):
        if not path.is_file():
            raise FileNotFoundError(path)
    out.mkdir(parents=True, exist_ok=True)

    seed_rows = csv_rows(seed / "manifest.csv")
    normal_pool = [row for row in seed_rows if row["split"] == "train" and row["class"] == "Normal"
                   and row["confidence_tier"] == "dataset_normal"]
    normal = diverse_order([{"source": row["source"], "group_id": row["group_id"], "row": row}
                            for row in normal_pool], SEED)[:TARGET]
    if len(normal) != TARGET:
        raise ValueError(f"Only {len(normal)} eligible Normal training images")

    decision_rows = read_csv(decisions_path)
    accepted = [row for row in decision_rows if row["status"] in {"accepted_candidate", "accepted_replace"}]
    audit_by_source: dict[str, list[dict]] = defaultdict(list)
    for row in read_csv(kssd_audit):
        if row["match_status"] == "unique_training_match":
            audit_by_source[row["source"]].append(row)
    split_rows = {row["relative_path"]: row for row in read_csv(data / "metadata/splits.csv")}
    stone_pool = []
    with zipfile.ZipFile(kssd_archive) as archive:
        seen_sources = set()
        for decision in accepted:
            source = decision["source"]
            if source in seen_sources:
                continue
            seen_sources.add(source)
            meta = split_rows.get(source)
            matches = [row for row in audit_by_source.get(source, [])
                       if row["kssd_image"] == decision["kssd_image"]]
            if not meta or meta["split"] != "train" or meta["class"] != "Stone" or len(matches) != 1:
                raise ValueError(f"KSSD source no longer matches frozen Stone training data: {source}")
            match = matches[0]
            mask, raw_hash, area = mask_from_archive(archive, match)
            polygons, agreement = verified_polygon(mask)
            if raw_hash != decision["raw_mask_sha256"] or area != int(decision["thresholded_area"]):
                raise ValueError(f"KSSD raw mask provenance mismatch: {source}")
            stone_pool.append({"source": source, "group_id": meta["group_id"], "mask_array": mask,
                               "polygons": polygons, "raw_mask_sha256": raw_hash,
                               "polygon_raster_dice": agreement, "area": area})
    stone_pool = diverse_order(stone_pool, SEED + 3)
    if len(stone_pool) < TARGET:
        raise ValueError(f"Only {len(stone_pool)} validated KSSD Stone masks")
    stone = stone_pool[:TARGET]

    rcc = select_rcc_500(verified_rcc_candidates(rcc_root))

    records: list[dict] = []
    used_pixels: dict[str, str] = {}

    def add(source_path: Path, key: str, primary: str, group: str, mask: np.ndarray,
            polygons: list, provenance: str, tier: str, extra: dict) -> None:
        width, height, image_hash, pixel_hash = image_info(source_path)
        if mask.shape != (height, width):
            raise ValueError(f"Mask/image geometry mismatch: {key}")
        previous = used_pixels.get(pixel_hash)
        if previous is not None:
            raise ValueError(f"Decoded duplicate across cohort entries: {key} == {previous}")
        used_pixels[pixel_hash] = key
        split = extra.pop("split", "train")
        record = write_item(out, source_path, key, primary, split, group, mask, polygons,
                            provenance, tier, image_hash, pixel_hash, overlay=True)
        mask_path = out / record["mask"]
        json_path = out / record["annotation"]
        record.update({"source_group": group, "source_file_sha256": file_sha256(source_path),
                       "mask_sha256": file_sha256(mask_path),
                       "annotation_sha256": file_sha256(json_path), **extra})
        annotation = json.loads(json_path.read_text(encoding="utf-8"))
        annotation["flags"] = {"medical_reviewed": False, "source_reference": tier,
                               "provenance": provenance}
        write_json(json_path, annotation)
        record["annotation_sha256"] = file_sha256(json_path)
        records.append(record)

    for item in normal:
        row = item["row"]
        source_path = data / row["source"]
        with Image.open(source_path) as image:
            mask = np.zeros((image.height, image.width), dtype=np.uint8)
        add(source_path, row["source"], "Normal", row["group_id"], mask, [],
            "Frozen training class is Normal; empty lesion mask preserved from seed cohort.",
            "dataset_normal", {"positive_classes": "Normal", "annotated_classes": "Cyst;Tumor;Stone",
             "reference_source": "frozen_project_training_class"})

    for item in rcc:
        mask = item["mask_array"]
        primary = "Cyst" if item["has_cyst"] else "Tumor"
        source_path = rcc_root / item["image"]
        provenance = ("RCC-AID source voxel mask, converted from canonical RAS axial slice; "+
                      "fixed HU window [-200,300]; source protocol reports model-initialized masks "+
                      "corrected by trained annotators and uncertain cases reviewed by a radiologist; "+
                      "individual boundary not independently verified by this project.")
        positive = ";".join(name for name, present in (("Cyst", item["has_cyst"]), ("Tumor", item["has_tumor"])) if present)
        add(source_path, item["image"], primary, item["patient_id"], mask, item["polygons"], provenance,
            "rcc_aid_external_reference_unverified", {"positive_classes": positive,
             "annotated_classes": "Cyst;Tumor",
             "reference_source": "RCC-AID DOI 10.5281/zenodo.20719257",
             "source_mask_sha256": item["mask_sha256"], "source_split": item["split"],
             "source_series_instance_uid": item["series_instance_uid"],
             "intensity_window_hu": "[-200,300]"})

    # Reuse the strongest available project training references to fill any
    # class-specific gap left after conservative cross-partition RCC exclusion.
    # Their original confidence and provenance remain explicit in the manifest.
    rcc_positive = Counter()
    for item in rcc:
        rcc_positive["Cyst"] += int(item["has_cyst"])
        rcc_positive["Tumor"] += int(item["has_tumor"])
    for class_name in ("Cyst", "Tumor"):
        needed = TARGET - rcc_positive[class_name]
        if needed <= 0:
            continue
        pool = [row for row in seed_rows if row["split"] == "train" and row["class"] == class_name]
        class_offset = 1 if class_name == "Cyst" else 2
        supplement = diverse_order([{"source": row["source"], "group_id": row["group_id"], "row": row}
                                    for row in pool], SEED + class_offset)[:needed]
        if len(supplement) < needed:
            raise ValueError(f"Cannot fill the {class_name} target: need {needed}, found {len(supplement)}")
        for item in supplement:
            row = item["row"]
            image_path = data / row["source"]
            mask_path = seed / row["mask"]
            json_path = seed / row["annotation"]
            mask, polygons, _ = load_reference(image_path, mask_path, json_path, class_name)
            if not np.any(mask == class_offset):
                raise ValueError(f"Seed supplement is empty for {class_name}: {row['source']}")
            add(image_path, row["source"], class_name, row["group_id"], mask, polygons,
                row["annotation_source"], row["confidence_tier"],
                {"positive_classes": class_name, "annotated_classes": class_name,
                 "reference_source": "existing_project_training_annotation",
                 "source_mask_sha256": file_sha256(mask_path),
                 "source_annotation_sha256": file_sha256(json_path)})

    for item in stone:
        source_path = data / item["source"]
        provenance = ("KSSD2025 source mask thresholded at >127; exact decoded-pixel match to "+
                      "frozen training image; polygon raster round-trip checked; source paper reports "+
                      "manual refinement with radiology/urology collaboration; not independently "+
                      "verified by this project.")
        add(source_path, item["source"], "Stone", item["group_id"], item["mask_array"], item["polygons"],
            provenance, "kssd2025_external_reference_unverified",
            {"positive_classes": "Stone", "annotated_classes": "Stone",
             "reference_source": "KSSD2025; license metadata unknown",
             "source_mask_sha256": item["raw_mask_sha256"],
             "polygon_raster_dice": f"{item['polygon_raster_dice']:.6f}"})

    # Preserve the frozen 78-image project validation split in its own folder.
    # These references are not promoted to independent medical ground truth.
    validation_rows = [row for row in seed_rows if row["split"] == "val"]
    for row in validation_rows:
        image_path = data / row["source"]
        mask_path = seed / row["mask"]
        json_path = seed / row["annotation"]
        mask, polygons, _ = load_reference(image_path, mask_path,
                                           json_path if row["class"] != "Normal" else None,
                                           row["class"])
        add(image_path, row["source"], row["class"], row["group_id"], mask, polygons,
            "Frozen project validation reference copied from seed cohort; unchanged and unverified.",
            "frozen_validation_reference" if row["class"] != "Normal" else "dataset_normal",
            {"positive_classes": row["class"],
             "annotated_classes": "Cyst;Tumor;Stone" if row["class"] == "Normal" else row["class"],
             "reference_source": "frozen_project_validation",
             "split": "val", "source_mask_sha256": file_sha256(mask_path)})

    positive = Counter()
    for row in records:
        if row["split"] != "train":
            continue
        for name in row["positive_classes"].split(";"):
            if name:
                positive[name] += 1
    if positive != Counter({"Normal": TARGET, "Cyst": TARGET, "Tumor": TARGET, "Stone": TARGET}):
        raise ValueError(f"Positive image counts differ from 500/class: {dict(positive)}")
    fields = list(dict.fromkeys(key for row in records for key in row))
    write_csv(out / "manifest.csv", fields, records)
    (out / "data.yaml").write_text(
        "path: {}\ntrain: train/images\nval: val/images\nnames:\n  0: Normal\n  1: Cyst\n  2: Tumor\n  3: Stone\n".format(out.as_posix()),
        encoding="utf-8")
    write_json(out / "summary.json", {
        "stage": "balanced source-attributed training cohort v4",
        "target_positive_images_per_class": TARGET,
        "unique_training_images": sum(row["split"] == "train" for row in records),
        "training_image_counts_by_class": dict(positive),
        "frozen_validation_images": sum(row["split"] == "val" for row in records),
        "rcc_aid_unique_slices": sum(row["reference_source"].startswith("RCC-AID") for row in records),
        "rcc_aid_patient_groups": len({row["source_group"] for row in records if row["reference_source"].startswith("RCC-AID")}),
        "stone_kssd_references": sum(row["reference_source"].startswith("KSSD2025") for row in records),
        "normal_empty_masks": sum(row["split"] == "train" and row["class"] == "Normal"
                                  and row["instances"] == 0 for row in records),
        "exact_decoded_pixel_duplicates": 0,
        "rcc_cross_partition_similarity_rule": "Exclude entire RCC patient groups with project train/val cross-split candidates (pHash Hamming <= 8 and normalized correlation >= 0.70).",
        "partial_label_training_rule": "Each image contributes positive or negative targets only for classes listed in annotated_classes; unspecified classes are ignored.",
        "existing_project_annotation_supplements": {
            name: sum(row["split"] == "train" and row["reference_source"] == "existing_project_training_annotation"
                      and row["positive_classes"] == name for row in records)
            for name in ("Cyst", "Tumor")
        },
        "project_test_accessed": False,
        "medical_verification": False,
        "class_quality_note": "These are provenance-supported source masks, not certified perfect or clinically verified labels.",
        "source_mix": dict(Counter(row["confidence_tier"] for row in records)),
        "training_source_mix": dict(Counter(row["confidence_tier"] for row in records if row["split"] == "train")),
        "split_limit": "training-only export; preserve RCC-AID external_validation and frozen project validation separately",
        "kssd_license_limit": "Kaggle license metadata is unknown; keep data and derivatives local pending institutional terms review",
        "seed": SEED,
    })
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-data", type=Path, default=ROOT / "project_data")
    parser.add_argument("--seed-cohort", type=Path, default=ROOT / "yolo_seg/target_600/seed")
    parser.add_argument("--kssd-audit", type=Path, default=ROOT / "yolo_seg/target_600/stone_study/kssd_audit/kssd2025_exact_matches.csv")
    parser.add_argument("--kssd-decisions", type=Path, default=ROOT / "yolo_seg/target_600/stone_study/kssd2025_v1/cohort_verified/kssd_import_decisions.csv")
    parser.add_argument("--kssd-archive", type=Path, default=ROOT / ".local_archive/kssd2025_kidney_stone_segmentation.zip")
    parser.add_argument("--rcc-aid", type=Path, default=ROOT / ".local_archive/rcc_aid/cohort_v2")
    parser.add_argument("--out", type=Path, default=ROOT / ".local_archive/balanced_500_v1/curated_v4")
    args = parser.parse_args()
    print(json.dumps(build(args), indent=2))


if __name__ == "__main__":
    main()
