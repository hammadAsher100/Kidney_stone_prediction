"""Build a separate Stone cohort using exact-match KSSD2025 training references.

Only source images already assigned to the frozen training partition are read.
The existing cohort is copied intact; a new version receives imported masks and
additional exact-match training images. The external masks are thresholded at
128 because KSSD exports grayscale anti-aliased masks and documents binary
foreground extraction with a >127 threshold.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image

from common import file_sha256, image_info, polygon_error, write_csv, write_json
from convert_labelme_to_yolo import read_manifest
from target600_data import csv_rows, polygons_from_mask, write_dataset, write_item
from target600_propose import diverse_order, polygon_agreement


def mask_from_archive(archive: zipfile.ZipFile, row: dict) -> tuple[np.ndarray, str, int]:
    raw_bytes = archive.read(row["kssd_mask"])
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    with Image.open(io.BytesIO(raw_bytes)) as image:
        image.load()
        raw = np.asarray(image.convert("L"))
    binary = raw > 127
    return binary.astype(np.uint8) * 3, raw_hash, int(binary.sum())


def verified_polygon(mask: np.ndarray) -> tuple[list, float]:
    polygons = polygons_from_mask(mask, 3)
    if not polygons:
        raise ValueError("mask has no exportable polygon")
    height, width = mask.shape
    if any(polygon_error([(float(x), float(y)) for x, y in points], width, height)
           for _, points in polygons):
        raise ValueError("contour export contains a degenerate or self-intersecting polygon")
    agreement = polygon_agreement(mask, polygons, 3)
    if agreement < 0.90:
        raise ValueError(f"polygon raster Dice {agreement:.3f} < 0.90")
    return polygons, agreement


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--project-data", type=Path, default=Path("project_data"))
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stone-target", type=int, default=600)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    archive_path, data, base, out = (x.resolve() for x in
                                     (args.archive, args.project_data, args.base, args.out))
    if out.exists():
        p.error("Output must be a new path; existing datasets are never overwritten")
    if not base.is_dir() or not (base / "manifest.csv").is_file():
        p.error("Base cohort manifest not found")
    split_path = data / "metadata/splits.csv"
    frozen = read_manifest(split_path, True)
    base_rows = csv_rows(base / "manifest.csv")
    base_summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    audit_json = args.audit.with_name("kssd2025_audit.json")
    audit_report = json.loads(audit_json.read_text(encoding="utf-8"))
    if audit_report.get("split_sha256") != file_sha256(split_path):
        p.error("Frozen split hash differs from the KSSD matching audit")
    base_train = [r for r in base_rows if r["split"] == "train"]
    base_val = [r for r in base_rows if r["split"] == "val"]
    base_stones = [r for r in base_train if r["class"] == "Stone"]
    need = args.stone_target - len(base_stones)
    if need < 0:
        p.error(f"Base Stone training count {len(base_stones)} already exceeds target")

    matched = [r for r in csv_rows(args.audit) if r["match_status"] == "unique_training_match"]
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in matched:
        by_source[row["source"]].append(row)
    base_sources = {r["source"] for r in base_stones}
    candidates: list[dict] = []
    accepted: dict[str, tuple[dict, np.ndarray, str, list, float, int]] = {}
    decisions: list[dict] = []
    with zipfile.ZipFile(archive_path) as archive:
        for source, rows in sorted(by_source.items()):
            try:
                rel = source.removeprefix("images/")
                meta = frozen.get(rel)
                if (not meta or meta["split"] != "train" or meta["class"] != "Stone"
                        or meta.get("is_duplicate_excluded", "false").casefold() == "true"
                        or meta.get("exclusion_reason", "none") not in ("none", "")):
                    raise ValueError("source is not eligible frozen Stone training data")
                image = data / source
                width, height, image_hash, pixel_hash = image_info(image)
                if pixel_hash != rows[0]["pixel_sha256"]:
                    raise ValueError("source pixel hash no longer matches audit")
                normalized = []
                for row in rows:
                    mask, raw_hash, area = mask_from_archive(archive, row)
                    if mask.shape != (height, width):
                        raise ValueError("external mask dimensions differ from exact-match image")
                    normalized.append((row, mask, raw_hash, area))
                binary_hashes = {hashlib.sha256(item[1].tobytes()).hexdigest() for item in normalized}
                if len(binary_hashes) != 1:
                    raise ValueError("conflicting binary masks for one exact source image")
                row, mask, raw_hash, area = sorted(normalized, key=lambda item: item[0]["kssd_mask"])[0]
                if area <= 0:
                    raise ValueError("empty mask")
                polygons, agreement = verified_polygon(mask)
                result = (row, mask, raw_hash, polygons, agreement, area)
                accepted[source] = result
                if source not in base_sources:
                    candidates.append({"source": source, "group_id": meta["group_id"]})
                decisions.append({"source": source, "kssd_image": row["kssd_image"],
                                  "status": "accepted_replace" if source in base_sources else "accepted_candidate",
                                  "reason": "exact decoded-pixel match; binary mask threshold >127; polygon round-trip passed",
                                  "raw_mask_sha256": raw_hash, "thresholded_area": area,
                                  "polygon_raster_dice": f"{agreement:.6f}",
                                  "duplicate_kssd_pairs": len(rows), "selected": "false"})
            except (OSError, ValueError, KeyError) as exc:
                decisions.append({"source": source, "status": "excluded", "reason": str(exc)})

    existing_matches = [s for s in base_sources if s in accepted]
    ordered = diverse_order(candidates, args.seed)
    selected_new = [r["source"] for r in ordered[:need]]
    if len(selected_new) != need:
        raise SystemExit(f"Only {len(selected_new)} validated new sources available; target needs {need}")
    selected_set = set(selected_new)
    for decision in decisions:
        if decision.get("source") in selected_set:
            decision["selected"] = "true"

    # Create an isolated cohort version. Existing images, labels, val, and provenance
    # remain byte-for-byte copied unless their Stone training reference is replaced.
    shutil.copytree(base, out)
    out_rows = list(base_rows)
    updated_by_source = {r["source"]: i for i, r in enumerate(out_rows)}
    for source in existing_matches:
        row, mask, raw_hash, polygons, agreement, area = accepted[source]
        old = out_rows[updated_by_source[source]]
        image = data / source
        _, _, image_hash, pixel_hash = image_info(image)
        provenance = ("KSSD2025 external mask; grayscale mask threshold >127; exact decoded-pixel "
                      "match to frozen training image; source paper reports manual refinement "
                      "with radiology/urology specialist collaboration; not independently reviewed here")
        out_rows[updated_by_source[source]] = write_item(
            out, image, source, "Stone", "train", old["group_id"], mask, polygons, provenance,
            "external_kssd2025_unverified", image_hash, pixel_hash, overlay=True)
    for source in selected_new:
        row, mask, raw_hash, polygons, agreement, area = accepted[source]
        meta = frozen[source.removeprefix("images/")]
        image = data / source
        _, _, image_hash, pixel_hash = image_info(image)
        provenance = ("KSSD2025 external mask; grayscale mask threshold >127; exact decoded-pixel "
                      "match to frozen training image; source paper reports manual refinement "
                      "with radiology/urology specialist collaboration; not independently reviewed here")
        new = write_item(out, image, source, "Stone", "train", meta["group_id"], mask, polygons,
                         provenance, "external_kssd2025_unverified", image_hash, pixel_hash,
                         overlay=True)
        out_rows.append(new)

    # Every new or replaced training reference is reopened and validated after writing.
    from target600_data import load_reference
    for row in out_rows:
        if row["class"] == "Stone" and row["split"] == "train" and row["confidence_tier"] == "external_kssd2025_unverified":
            mask, polygons, dice = load_reference(out / row["image"], out / row["mask"],
                                                  out / row["annotation"], "Stone")
            if dice < 0.90 or not np.array_equal(mask, accepted[row["source"]][1]):
                raise SystemExit(f"Post-write mask/polygon validation failed: {row['source']}")
    write_dataset(out, out_rows, {
        "stage": "KSSD2025-derived Stone cohort v1",
        "base_manifest_sha256": file_sha256(base / "manifest.csv"),
        "split_sha256": file_sha256(split_path),
        "kssd_archive_sha256": file_sha256(archive_path),
        "kssd_mask_threshold": 127,
        "kssd_citation": "Bouzon et al., KSSD2025, IEEE Access 2025, DOI 10.1109/ACCESS.2025.3610027",
        "kssd_license_status": "Kaggle metadata reports Unknown; paper says original authors permitted use/modification/redistribution with attribution. Keep data and derivatives local pending institutional license review.",
        "kssd_annotation_description": "Paper describes computer-vision prefiltering followed by manual refinement with radiology/urology specialist collaboration. This project has not independently verified any mask.",
        "kssd_exact_matches": len(accepted), "kssd_replaced_existing_training_masks": len(existing_matches),
        "kssd_added_training_images": len(selected_new), "kssd_target_shortfall": args.stone_target - len(base_stones) - len(selected_new),
        "group_ids_are_patient_ids": False,
        "sealed_test_images_or_annotations_opened": False,
        "external_matches_in_validation_or_test_used": False,
    })
    write_csv(out / "kssd_import_decisions.csv", ["source", "kssd_image", "status", "reason",
              "raw_mask_sha256", "thresholded_area", "polygon_raster_dice", "duplicate_kssd_pairs", "selected"], decisions)
    (out / "KSSD2025_PROVENANCE.md").write_text(
        "# KSSD2025 derived Stone references\n\n"
        "This is a separate derived cohort. The base cohort and source annotations were not modified. "
        "Only exact decoded-pixel matches from the frozen training split were imported. KSSD masks "
        "were thresholded at >127 to remove grayscale antialias/background values, then converted "
        "to LabelMe polygons and checked by mask-to-polygon raster Dice (minimum 0.90). The raw "
        "archive mask hash is in `kssd_import_decisions.csv`. No sealed test image or annotation "
        "was inspected.\n\n"
        "KSSD2025’s paper reports a threshold/connected-component prefilter and manual refinement "
        "with radiology/urology specialist collaboration. This project has not independently "
        "verified those credentials or the individual masks. These are external references, not "
        "medical verification by this tool. The Kaggle license metadata is Unknown; the paper "
        "reports permission from the original dataset authors subject to attribution. Keep the "
        "archive and derived cohort local pending license review.\n",
        encoding="utf-8")
    print(json.dumps({"base_stone_train": len(base_stones), "exact_matches_valid": len(accepted),
                      "existing_replaced": len(existing_matches), "new_added": len(selected_new),
                      "stone_target": args.stone_target, "stone_shortfall": args.stone_target-len(base_stones)-len(selected_new),
                      "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
