"""Leakage-aware KSSD matching and two-stage YOLOv11 + U-Net Stone experiment.

The audit hashes original project images across every frozen split, but reads
KSSD masks only for unique exact matches in frozen train or validation. KSSD
matches to test or excluded images are recorded without opening their masks.
Training/evaluation commands are provided after a safe audit report exists.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath
import random
import zipfile

import numpy as np
from PIL import Image

from common import file_sha256, write_json
from convert_labelme_to_yolo import read_manifest


def decoded_rgb_hash(content: bytes) -> tuple[str, tuple[int, int]]:
    with Image.open(io.BytesIO(content)) as image:
        image.load()
        rgb = image.convert("RGB")
        width, height = rgb.size
        digest = hashlib.sha256(f"{width}x{height}:RGB:".encode())
        digest.update(rgb.tobytes())
        return digest.hexdigest(), (width, height)


def project_hashes(project_data: Path, manifest: dict) -> dict[str, list[dict]]:
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for relative, meta in manifest.items():
        path = project_data / "images" / relative
        if not path.is_file():
            raise FileNotFoundError(f"Frozen split image missing: {path}")
        with Image.open(path) as image:
            image.load()
            rgb = image.convert("RGB")
            width, height = rgb.size
            digest = hashlib.sha256(f"{width}x{height}:RGB:".encode())
            digest.update(rgb.tobytes())
        excluded = str(meta.get("is_duplicate_excluded", "false")).casefold() == "true"
        reason = meta.get("exclusion_reason", "none")
        eligible = not excluded and reason in ("none", "")
        by_hash[digest.hexdigest()].append({
                "source": f"images/{relative}",
            "class": meta["class"],
            "split": meta["split"],
            "group_id": meta["group_id"],
            "eligible": eligible,
        })
    return by_hash


def audit(archive_path: Path, project_data: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"Output exists; choose a new path: {out}")
    split_path = project_data / "metadata" / "splits.csv"
    manifest = read_manifest(split_path, True)
    hashes = project_hashes(project_data, manifest)
    records: list[dict] = []
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        image_names = sorted(
            name for name in names
            if PurePosixPath(name).parts[:2] == ("data", "image")
            and PurePosixPath(name).suffix.casefold() == ".tif"
        )
        for image_name in image_names:
            mask_name = f"data/label/{PurePosixPath(image_name).name}"
            if mask_name not in names:
                raise ValueError(f"Paired mask missing from archive: {image_name}")
            image_bytes = archive.read(image_name)
            pixel_hash, size = decoded_rgb_hash(image_bytes)
            matches = hashes.get(pixel_hash, [])
            row = {
                "kssd_image": image_name,
                "kssd_mask": mask_name,
                "pixel_sha256": pixel_hash,
                "width": size[0],
                "height": size[1],
                "match_count": len(matches),
                "project_matches_json": json.dumps(matches, separators=(",", ":")),
                "mask_read": False,
                "mask_sha256": "",
                "mask_pixels": "",
                "status": "unmatched",
            }
            if len(matches) > 1:
                row["status"] = "ambiguous_exact_match"
            elif len(matches) == 1:
                match = matches[0]
                row["source"] = match["source"]
                row["class"] = match["class"]
                row["split"] = match["split"]
                row["group_id"] = match["group_id"]
                if not match["eligible"]:
                    row["status"] = "excluded_project_duplicate"
                elif match["split"] == "test":
                    row["status"] = "sealed_test_match_mask_not_read"
                elif match["class"] != "Stone":
                    row["status"] = "non_stone_exact_match"
                elif match["split"] not in ("train", "val"):
                    row["status"] = "unsupported_split"
                else:
                    mask_bytes = archive.read(mask_name)
                    with Image.open(io.BytesIO(mask_bytes)) as image:
                        image.load()
                        mask = np.asarray(image.convert("L")).copy()
                    if mask.shape != (size[1], size[0]):
                        row["status"] = "mask_geometry_mismatch"
                    elif int((mask > 127).sum()) <= 0:
                        row["status"] = "empty_mask"
                    else:
                        row["status"] = f"eligible_{match['split']}"
                        row["mask_read"] = True
                        row["mask_sha256"] = hashlib.sha256(mask_bytes).hexdigest()
                        row["mask_pixels"] = int((mask > 127).sum())
            records.append(row)
    if len(records) != 838:
        raise ValueError(f"Expected 838 KSSD images, found {len(records)}")
    out.mkdir(parents=True)
    fields = sorted({key for row in records for key in row})
    with (out / "exact_match_audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    from collections import Counter
    counts = Counter(row["status"] for row in records)
    report = {
        "dataset": "KSSD2025 Kaggle dataset version 1",
        "archive_sha256": file_sha256(archive_path),
        "split_manifest_sha256": file_sha256(split_path),
        "kssd_pairs": len(records),
        "status_counts": dict(counts),
        "training_matches": sum(row["status"] == "eligible_train" for row in records),
        "validation_matches": sum(row["status"] == "eligible_val" for row in records),
        "test_image_matches": sum(row["status"] == "sealed_test_match_mask_not_read" for row in records),
        "sealed_test_masks_read": False,
        "non_exact_matches_used": False,
        "patient_level_grouping_available": False,
        "license_note": "Kaggle API metadata reports Unknown; do not redistribute pending license review.",
    }
    write_json(out / "audit.json", report)
    return report


def export_dataset(archive_path: Path, audit_csv: Path, project_data: Path, out: Path) -> dict:
    """Export exact-match train/validation images, masks, and YOLO box labels."""
    import cv2
    if out.exists():
        raise FileExistsError(f"Output exists; choose a new path: {out}")
    out.mkdir(parents=True)
    rows = list(csv.DictReader(audit_csv.open(encoding="utf-8-sig", newline="")))
    chosen = [r for r in rows if r["status"] in ("eligible_train", "eligible_val")]
    if not chosen:
        raise ValueError("No eligible exact-match train/validation images were found")
    grouped = defaultdict(list)
    for row in chosen:
        grouped[(row["split"], row["source"])].append(row)
    manifest = []
    # KSSD gives positive Stone references. Frozen Normal cases provide
    # train-only detector/segmenter hard negatives and validation false-positive
    # checks. No validation image enters training and no test image is copied.
    frozen = read_manifest(project_data / "metadata" / "splits.csv", True)
    with zipfile.ZipFile(archive_path) as archive:
        for (split, source), matches in sorted(grouped.items()):
            if len(matches) != 1:
                raise ValueError(f"Multiple KSSD pairs map to one project image: {source}")
            row = matches[0]
            relative = source.removeprefix("images/")
            source_path = project_data / "images" / relative
            with Image.open(source_path) as image:
                image.load()
                image_rgb = image.convert("RGB")
                width, height = image_rgb.size
                digest = hashlib.sha256(f"{width}x{height}:RGB:".encode())
                digest.update(image_rgb.tobytes())
            if digest.hexdigest() != row["pixel_sha256"]:
                raise ValueError(f"Source changed after frozen split audit: {source}")
            mask_bytes = archive.read(row["kssd_mask"])
            if hashlib.sha256(mask_bytes).hexdigest() != row["mask_sha256"]:
                raise ValueError(f"KSSD reference changed after audit: {row['kssd_image']}")
            with Image.open(io.BytesIO(mask_bytes)) as image:
                image.load()
                mask = (np.asarray(image.convert("L")) > 127).astype(np.uint8)
            if mask.shape != (height, width) or int(mask.sum()) != int(row["mask_pixels"]):
                raise ValueError(f"KSSD reference geometry or foreground count changed: {source}")
            stem = hashlib.sha256(source.encode()).hexdigest()[:16]
            base = out / split
            (base / "images").mkdir(parents=True, exist_ok=True)
            (base / "masks").mkdir(parents=True, exist_ok=True)
            (base / "labels").mkdir(parents=True, exist_ok=True)
            image_name = f"{stem}.png"
            image_rgb.save(base / "images" / image_name)
            Image.fromarray(mask * 255).save(base / "masks" / image_name)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            boxes = []
            for component in range(1, count):
                x, y, w, h, area = [int(v) for v in stats[component]]
                boxes.append((x, y, w, h, area))
            label_lines = []
            for x, y, w, h, _ in boxes:
                label_lines.append(
                    f"0 {(x+w/2)/width:.8f} {(y+h/2)/height:.8f} "
                    f"{w/width:.8f} {h/height:.8f}"
                )
            (base / "labels" / f"{Path(image_name).stem}.txt").write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
            manifest.append({
                "source": source, "class": "Stone", "group_id": row["group_id"], "split": split,
                "image": f"{split}/images/{image_name}", "mask": f"{split}/masks/{image_name}",
                "label": f"{split}/labels/{Path(image_name).stem}.txt",
                "pixel_sha256": row["pixel_sha256"], "mask_sha256": row["mask_sha256"],
                "mask_pixels": int(mask.sum()), "boxes": len(boxes),
                "reference": "KSSD2025 external thresholded mask; unverified in this project",
            })
    existing_sources = {row["source"] for row in manifest}
    normal_candidates = []
    for relative, meta in sorted(frozen.items()):
        excluded = str(meta.get("is_duplicate_excluded", "false")).casefold() == "true"
        if meta["class"] != "Normal" or meta["split"] not in ("train", "val") or excluded:
            continue
        source = f"images/{relative}"
        if source in existing_sources:
            continue
        normal_candidates.append((relative, meta))
    positive_train = sum(row["status"] == "eligible_train" for row in rows)
    train_normals = [item for item in normal_candidates if item[1]["split"] == "train"]
    train_normals.sort(key=lambda item: hashlib.sha256(
        f"{item[1]['group_id']}|images/{item[0]}|2026".encode()).hexdigest())
    val_normals = [item for item in normal_candidates if item[1]["split"] == "val"]
    val_normals.sort(key=lambda item: hashlib.sha256(
        f"{item[1]['group_id']}|images/{item[0]}|val2026".encode()).hexdigest())
    keep_train = {relative for relative, _ in train_normals[:positive_train]}
    keep_val = {relative for relative, _ in val_normals[:300]}
    normal_candidates = [item for item in normal_candidates
                         if (item[1]["split"] == "train" and item[0] in keep_train)
                         or (item[1]["split"] == "val" and item[0] in keep_val)]
    for relative, meta in normal_candidates:
        source = f"images/{relative}"
        path = project_data / source
        with Image.open(path) as image:
            image.load()
            rgb = image.convert("RGB")
            width, height = rgb.size
            digest = hashlib.sha256(f"{width}x{height}:RGB:".encode())
            digest.update(rgb.tobytes())
        stem = hashlib.sha256(source.encode()).hexdigest()[:16]
        base = out / meta["split"]
        for sub in ("images", "masks", "labels"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        image_name = f"{stem}.png"
        rgb.save(base / "images" / image_name)
        Image.fromarray(np.zeros((height, width), dtype=np.uint8)).save(base / "masks" / image_name)
        (base / "labels" / f"{stem}.txt").write_text("", encoding="utf-8")
        manifest.append({
            "source": source, "class": "Normal", "group_id": meta["group_id"], "split": meta["split"],
            "image": f"{meta['split']}/images/{image_name}",
            "mask": f"{meta['split']}/masks/{image_name}",
            "label": f"{meta['split']}/labels/{stem}.txt",
            "pixel_sha256": digest.hexdigest(), "mask_sha256": hashlib.sha256(bytes(width * height)).hexdigest(),
            "mask_pixels": 0, "boxes": 0,
            "reference": "frozen project Normal class; empty lesion mask",
        })
    for split in ("train", "val"):
        if not any(r["split"] == split for r in manifest):
            raise ValueError(f"No eligible {split} images; two-stage run cannot proceed")
    data_yaml = (f"path: {out.resolve().as_posix()}\n"
                 "train: train/images\nval: val/images\n"
                 "names:\n  0: stone\n")
    (out / "data.yaml").write_text(data_yaml, encoding="utf-8")
    fields = list(manifest[0])
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)
    report = {
        "train_images": sum(r["split"] == "train" for r in manifest),
        "validation_images": sum(r["split"] == "val" for r in manifest),
        "train_boxes": sum(r["boxes"] for r in manifest if r["split"] == "train"),
        "validation_boxes": sum(r["boxes"] for r in manifest if r["split"] == "val"),
        "sealed_test_used": False,
        "source_mask_provenance": "KSSD2025 external annotations; not independently reviewed here",
    }
    write_json(out / "export_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "export"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--project-data", type=Path, default=Path("project_data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-csv", type=Path)
    args = parser.parse_args()
    if args.command == "audit":
        result = audit(args.archive, args.project_data, args.out)
    else:
        if not args.audit_csv:
            parser.error("export requires --audit-csv from a completed audit")
        result = export_dataset(args.archive, args.audit_csv, args.project_data, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
