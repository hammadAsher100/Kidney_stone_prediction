"""Create a leakage-aware KSSD raster audit and score frozen Stone models.

Test images are decoded only for exact pixel-hash matching. This module never
opens test masks, copies test data, or performs test inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch

LOG = logging.getLogger("kssd_phase1")
EXPECTED_SPLIT_SHA256 = "3456f402e0330871063d6004ad0d8390bacd4495d47f11e3859606da8be6d63a"
CLASSES = ("Normal", "Cyst", "Tumor", "Stone")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded_pixel_hash(content: bytes) -> tuple[str, tuple[int, int]]:
    """Hash decoded RGB pixels plus dimensions so lossless re-encodes match."""
    with Image.open(io.BytesIO(content)) as source:
        source.load()
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        width, height = rgb.size
        digest = hashlib.sha256(f"{width}x{height}:RGB:".encode("ascii"))
        digest.update(rgb.tobytes())
    return digest.hexdigest(), (width, height)


def read_split(split_path: Path) -> list[dict[str, str]]:
    with split_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"relative_path", "class", "group_id", "split", "is_duplicate_excluded", "exclusion_reason"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Frozen split is missing required columns: {sorted(required)}")
    found = sha256(split_path)
    if found != EXPECTED_SPLIT_SHA256:
        raise ValueError(f"Frozen split hash mismatch: expected {EXPECTED_SPLIT_SHA256}, got {found}")
    if any(row["split"] not in {"", "train", "val", "test", "excluded"} for row in rows):
        raise ValueError("Frozen split contains an unsupported split value.")
    return rows


def eligible(row: dict[str, str]) -> bool:
    return (row["is_duplicate_excluded"].strip().casefold() != "true"
            and row["exclusion_reason"].strip().casefold() in {"", "none"})


def read_kssd_mask(archive: zipfile.ZipFile, mask_name: str, split: str) -> bytes:
    """Read paired reference bytes only for an eligible train/validation row."""
    if split not in {"train", "val"}:
        raise PermissionError(f"KSSD mask access is forbidden for split={split!r}")
    return archive.read(mask_name)


def binarize_kssd_mask(raw: np.ndarray) -> np.ndarray:
    """Apply the frozen raster rule; keep tiny foreground without polygon conversion."""
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError("KSSD raster mask must be a finite 2-D grayscale array.")
    return raw > 127


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_audit(archive_path: Path, project_data: Path, out: Path) -> dict:
    """Hash all split images, but read KSSD masks only for unique train/val matches."""
    if out.exists():
        raise FileExistsError(f"Output must be a new versioned directory: {out}")
    split_path = project_data / "metadata" / "splits.csv"
    split_rows = read_split(split_path)

    by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in split_rows:
        image_path = project_data / row["relative_path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Frozen split image missing: {image_path}")
        # Test images are opened only to compute the exact decoded-pixel hash.
        pixel_hash, _ = decoded_pixel_hash(image_path.read_bytes())
        by_hash[pixel_hash].append(row)

    records: list[dict] = []
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        image_names = sorted(
            name for name in names
            if PurePosixPath(name).parts[:2] == ("data", "image")
            and PurePosixPath(name).suffix.casefold() == ".tif"
        )
        if len(image_names) != 838:
            raise ValueError(f"Expected 838 KSSD images, found {len(image_names)}")
        for image_name in image_names:
            mask_name = f"data/label/{PurePosixPath(image_name).name}"
            if mask_name not in names:
                raise ValueError(f"KSSD image has no archive member for its paired mask: {image_name}")
            pixel_hash, (width, height) = decoded_pixel_hash(archive.read(image_name))
            matches = by_hash.get(pixel_hash, [])
            row = {
                "kssd_image": image_name,
                "kssd_mask": mask_name,
                "pixel_sha256": pixel_hash,
                "width": width,
                "height": height,
                "match_count": len(matches),
                "project_matches_json": json.dumps(matches, separators=(",", ":")),
                "mask_read": False,
                "raw_mask_sha256": "",
                "foreground_pixels_gt127": "",
                "status": "unmatched",
            }
            if len(matches) > 1:
                row["status"] = "ambiguous_exact_match"
            elif len(matches) == 1:
                match = matches[0]
                row.update(source=match["relative_path"], class_name=match["class"],
                           split=match["split"], group_id=match["group_id"])
                if not eligible(match):
                    row["status"] = "excluded_project_duplicate"
                elif match["split"] == "test":
                    # Deliberately do not archive.read(mask_name) for test matches.
                    row["status"] = "sealed_test_match_mask_not_read"
                elif match["class"] != "Stone":
                    row["status"] = "non_stone_exact_match"
                elif match["split"] not in {"train", "val"}:
                    row["status"] = "unsupported_split"
                else:
                    mask_bytes = read_kssd_mask(archive, mask_name, match["split"])
                    with Image.open(io.BytesIO(mask_bytes)) as source:
                        source.load()
                        raw = np.asarray(source.convert("L"), dtype=np.uint8).copy()
                    if raw.shape != (height, width):
                        row["status"] = "mask_geometry_mismatch"
                    else:
                        binary = binarize_kssd_mask(raw)
                        area = int(binary.sum())
                        row["mask_read"] = True
                        row["raw_mask_sha256"] = hashlib.sha256(mask_bytes).hexdigest()
                        row["foreground_pixels_gt127"] = area
                        row["status"] = f"eligible_{match['split']}" if area else "empty_mask"
                        if match["split"] == "val" and area:
                            row["validation_mask_relative"] = (
                                f"validation_references/{Path(image_name).stem}.png"
                            )
                            # Hold pixels until output dirs exist; write in a second archive pass.
            records.append(row)

    out.mkdir(parents=True)
    val_dir = out / "validation_references"
    val_dir.mkdir()
    val_manifest: list[dict] = []
    # Re-open only validation image/mask members selected by the audit. No test mask is read.
    with zipfile.ZipFile(archive_path) as archive:
        for row in records:
            if row["status"] != "eligible_val":
                continue
            raw_bytes = read_kssd_mask(archive, row["kssd_mask"], "val")
            with Image.open(io.BytesIO(raw_bytes)) as source:
                source.load()
                binary = binarize_kssd_mask(np.asarray(source.convert("L"), dtype=np.uint8)).astype(np.uint8)
            image_path = project_data / row["source"]
            pixel_hash, _ = decoded_pixel_hash(image_path.read_bytes())
            if pixel_hash != row["pixel_sha256"]:
                raise ValueError(f"Validation source changed after audit: {row['source']}")
            output_name = f"{pixel_hash[:20]}.png"
            Image.fromarray(binary * 255).save(val_dir / output_name)
            row["validation_mask_relative"] = f"validation_references/{output_name}"
            val_manifest.append({
                "source_image": row["source"], "class": row["class_name"], "split": row["split"],
                "group_id": row["group_id"], "image_pixel_sha256": row["pixel_sha256"],
                "raw_kssd_mask_sha256": row["raw_mask_sha256"],
                "mask_sha256": sha256(val_dir / output_name),
                "mask_path": f"validation_references/{output_name}",
                "mask_source": "kssd2025", "reference_status": "external_unverified_in_project",
                "threshold": ">127", "foreground_pixels": int(binary.sum()),
            })
    write_csv(out / "exact_match_audit.csv", records)
    if val_manifest:
        write_csv(out / "validation_manifest.csv", val_manifest)
    counts = Counter(row["status"] for row in records)
    per_split: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        eligible_rows = [r for r in records if r.get("status") == f"eligible_{split}"
                         or (split == "test" and r.get("status") == "sealed_test_match_mask_not_read")]
        project_sources = {r.get("source") for r in eligible_rows if r.get("source")}
        per_split[split] = {
            "kssd_rows": len(eligible_rows),
            "distinct_project_images": len(project_sources),
            "distinct_project_groups": len({r.get("group_id") for r in eligible_rows if r.get("group_id")}),
            "mask_reads": sum(r.get("mask_read") is True for r in eligible_rows),
        }
    report = {
        "schema": "kidney-ct-kssd-audit-v2",
        "dataset": "KSSD2025 v1",
        "archive_sha256": sha256(archive_path),
        "split_manifest_sha256": sha256(split_path),
        "split_rows": len(split_rows),
        "kssd_image_rows": len(records),
        "status_counts": dict(counts),
        "per_split": per_split,
        "validation_reference_rows": len(val_manifest),
        "validation_reference_mask_source": "kssd2025",
        "validation_references_medically_verified_in_project": False,
        "test_policy": {
            "test_images_decoded_for_pixel_hash_only": True,
            "test_kssd_masks_read": False,
            "project_test_masks_read": False,
            "test_inference_run": False,
            "test_matches_used_for_modeling": False,
        },
        "old_polygon_rejection_log": "not found in available local outputs; old polygon gate not applied",
        "old_audit_v1_sha256": "ed80b697d55bcbb70bdab978e77c5b0d3263a5abd139e7e8fa6313770747d57d",
        "patient_independence_established": False,
        "license_note": "Kaggle metadata reports Unknown; do not redistribute archive or derived masks pending review.",
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def score_binary(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    """Original-resolution Stone metrics; images absent in both are retained as zeros only if requested."""
    actual, predicted = truth.astype(bool), prediction.astype(bool)
    tp = int(np.count_nonzero(actual & predicted))
    fp = int(np.count_nonzero(~actual & predicted))
    fn = int(np.count_nonzero(actual & ~predicted))
    union = tp + fp + fn
    denominator = 2 * tp + fp + fn
    return {
        "dice": 2 * tp / denominator if denominator else 1.0,
        "iou": tp / union if union else 1.0,
        "precision": tp / (tp + fp) if tp + fp else (1.0 if not actual.any() else 0.0),
        "sensitivity": tp / (tp + fn) if tp + fn else (1.0 if not predicted.any() else 0.0),
        "tp_pixels": tp, "fp_pixels": fp, "fn_pixels": fn,
        "truth_pixels": int(actual.sum()), "prediction_pixels": int(predicted.sum()),
        "detected": int(tp > 0),
    }


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {key: None for key in ("dice", "iou", "precision", "sensitivity", "detection_sensitivity")} | {"images": 0}
    return {key: float(np.mean([row[key] for row in rows]))
            for key in ("dice", "iou", "precision", "sensitivity")} | {
                "detection_sensitivity": float(np.mean([row["detected"] for row in rows])),
                "images": len(rows),
            }


def paired_group_bootstrap_delta(base: list[dict], candidate: list[dict], *, repeats: int = 2000,
                                 seed: int = 42) -> dict:
    """Paired bootstrap the per-image Dice delta by frozen duplicate group."""
    base_by_source = {row["source"]: row for row in base}
    candidate_by_source = {row["source"]: row for row in candidate}
    if base_by_source.keys() != candidate_by_source.keys() or not base:
        raise ValueError("Group bootstrap requires identical nonempty paired image sets.")
    grouped: dict[str, list[float]] = defaultdict(list)
    for source, left in base_by_source.items():
        right = candidate_by_source[source]
        if left["group_id"] != right["group_id"]:
            raise ValueError(f"Frozen group differs between paired predictions: {source}")
        grouped[left["group_id"]].append(float(right["dice"]) - float(left["dice"]))
    groups = sorted(grouped)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(repeats, len(groups)))
    samples = np.empty(repeats, dtype=np.float64)
    for index, selected in enumerate(draws):
        values = [delta for group_index in selected for delta in grouped[groups[int(group_index)]]]
        samples[index] = np.mean(values)
    return {
        "mean_dice_delta_candidate_minus_base": float(np.mean([v for values in grouped.values() for v in values])),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "groups": len(groups), "images": len(base), "resamples": repeats,
        "seed": seed,
    }


def score_checkpoint(project_data: Path, base_checkpoint: Path, model_checkpoint: Path,
                     deployment: Path, audit_dir: Path, output: Path,
                     *, model_name: str) -> dict:
    """Score a four-class U-Net with E0 preprocessing and fixed app decoding."""
    from kidney_ct.inference import Segmenter, load_unet, predict_mask, segmenter_tensor
    from kidney_ct.preprocessing import Letterbox
    from kidney_ct.segmentation import restore_mask

    if output.exists():
        raise FileExistsError(f"Score output must be new: {output}")
    audit_rows = list(csv.DictReader((audit_dir / "exact_match_audit.csv").open(encoding="utf-8", newline="")))
    validation_rows = [row for row in audit_rows if row["status"] == "eligible_val"]
    kssd_manifest = {row["source_image"]: row for row in csv.DictReader(
        (audit_dir / "validation_manifest.csv").open(encoding="utf-8", newline=""))}
    # Existing project annotation inventory is an old-reference source; only its validation rows are read.
    source_manifest = project_data / "metadata" / "image_mask_manifest.csv"
    with source_manifest.open(encoding="utf-8-sig", newline="") as stream:
        old_rows = list(csv.DictReader(stream))
    old_by_image = {row["image_path"]: row for row in old_rows if row.get("class") == "Stone"}

    loaded = load_unet(base_checkpoint)
    deploy = json.loads(deployment.read_text(encoding="utf-8"))
    offsets = tuple(float(value) for value in deploy["offsets"])
    if deploy.get("selection_split") != "val" or deploy.get("checkpoint_sha256") != sha256(base_checkpoint):
        raise ValueError("E0 deployment does not bind the supplied checkpoint to validation-selected offsets.")
    binary_head = False
    if model_checkpoint != base_checkpoint:
        payload = torch.load(model_checkpoint, map_location="cpu", weights_only=True)
        candidate_state = payload.get("state_dict") if isinstance(payload, dict) else None
        if not isinstance(candidate_state, dict):
            raise ValueError(f"Unsupported saved Stone checkpoint format: {model_checkpoint}")
        if payload.get("class_id", 3) != 3 or payload.get("class", "Stone") != "Stone":
            raise ValueError("Candidate checkpoint is not a Stone-specific model.")
        head_weight = candidate_state.get("head.weight")
        if head_weight is not None and head_weight.shape[0] == 2:
            from torch import nn
            loaded.model.head = nn.Conv2d(loaded.model.head.in_channels, 2, 1)
            loaded.model.load_state_dict(candidate_state, strict=True)
            binary_head = True
        else:
            loaded.model.load_state_dict(candidate_state, strict=True)
    segmenter = Segmenter(loaded.model, loaded.preprocessing, loaded.name,
                          offsets, bool(deploy["class_conditioned"]))
    e0_segmenter = None
    if model_checkpoint != base_checkpoint:
        e0_loaded = load_unet(base_checkpoint)
        e0_segmenter = Segmenter(e0_loaded.model, e0_loaded.preprocessing, e0_loaded.name,
                                 offsets, bool(deploy["class_conditioned"]))

    def predict(source_path: Path) -> np.ndarray:
        with Image.open(source_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            if binary_head:
                params = segmenter.preprocessing
                logits = segmenter.model(segmenter_tensor(image, params).unsqueeze(0))[0]
                if logits.shape != (2, params["image_size"], params["image_size"]):
                    raise ValueError("Binary Stone model returned unexpected logits.")
                decoded = logits.argmax(0)
                pred = restore_mask(decoded, Letterbox(params["image_size"], params["padding_value"]), image.size)
                return np.asarray(pred) == 1
            pred = predict_mask(image, segmenter, category="Stone")
            return np.asarray(pred) == 3

    output.mkdir(parents=True)
    per_image: list[dict] = []
    e0_per_image: list[dict] = []
    paired_old: list[dict] = []
    reference_agreement: list[dict] = []
    kssd_only: list[dict] = []
    paired_sources: set[str] = set()
    for row in validation_rows:
        source = row["source"]
        image_path = project_data / source
        kssd_record = kssd_manifest[source]
        kssd_path = audit_dir / kssd_record["mask_path"]
        with Image.open(kssd_path) as mask_image:
            truth_kssd = binarize_kssd_mask(np.asarray(mask_image.convert("L"), dtype=np.uint8))
        if e0_segmenter is not None:
            with Image.open(image_path) as source_image:
                e0_prediction_mask = predict_mask(ImageOps.exif_transpose(source_image).convert("RGB"),
                                                  e0_segmenter, category="Stone")
            e0_per_image.append({"source": source, "group_id": row["group_id"],
                                 **score_binary(truth_kssd, np.asarray(e0_prediction_mask) == 3)})
        prediction = predict(image_path)
        metrics = score_binary(truth_kssd, prediction)
        group = row["group_id"]
        scored = {"source": source, "group_id": group, "reference": "kssd2025", **metrics}
        per_image.append(scored)
        old = old_by_image.get(source)
        if old:
            old_path = project_data / old["mask_path"]
            if old_path.is_file():
                old_array = np.asarray(Image.open(old_path).convert("L"))
                if old_array.shape != prediction.shape:
                    raise ValueError(f"Old mask geometry differs from image: {source}")
                old_truth = old_array == 3 if int(old_array.max(initial=0)) <= 3 else old_array > 0
                paired_old.append({"source": source, "group_id": group, **score_binary(old_truth, prediction)})
                reference_agreement.append({"source": source, "group_id": group,
                                            **score_binary(old_truth, truth_kssd)})
                paired_sources.add(source)
        else:
            kssd_only.append(scored)
    # Fixed historical Normal validation set, used only to quantify forced Stone-branch false positives.
    normal_rows = []
    with source_manifest.open(encoding="utf-8-sig", newline="") as stream:
        normal_inventory = list(csv.DictReader(stream))
    frozen_rows = {item["relative_path"]: item for item in read_split(project_data / "metadata" / "splits.csv")}
    from scipy import ndimage
    for row in normal_inventory:
        if row.get("class") != "Normal":
            continue
        split_row = frozen_rows.get(row["image_path"])
        if not split_row or split_row["split"] != "val" or not eligible(split_row):
            continue
        prediction = predict(project_data / row["image_path"])
        false_pixels = int(prediction.sum())
        components = int(ndimage.label(prediction)[1])
        normal_rows.append({"source": row["image_path"], "group_id": split_row["group_id"],
                            "false_positive_pixels": false_pixels, "false_positive_components": components})

    small = [row for row in per_image if row["truth_pixels"] <= 20]
    summary = {
        "model": model_name,
        "checkpoint_sha256": sha256(model_checkpoint),
        "reference_checkpoint_sha256": sha256(base_checkpoint),
        "decoder": ("binary argmax: Stone logit > background logit" if binary_head
                    else "class-conditioned E0 decoder"),
        "decoder_offsets": ([0.0, 0.0] if binary_head else list(offsets)),
        "reference_e0_offsets": list(offsets),
        "decoder_offsets_frozen": True,
        "selection_split": deploy["selection_split"],
        "kssd_validation_all": aggregate(per_image),
        "e0_kssd_validation_same_images": aggregate(e0_per_image) if e0_per_image else None,
        "paired_group_bootstrap_95pct_delta_vs_e0": (
            paired_group_bootstrap_delta(e0_per_image, per_image) if e0_per_image else None
        ),
        "kssd_validation_small_stone_gt_le_20px": aggregate(small),
        "same_images_old_reference": aggregate(paired_old),
        "same_images_kssd_reference": aggregate([row for row in per_image if row["source"] in paired_sources]),
        "old_vs_kssd_reference_overlap_on_paired_images": aggregate(reference_agreement),
        "kssd_only_no_old_mask": aggregate(kssd_only),
        "paired_old_images": len(paired_old), "kssd_only_images": len(kssd_only),
        "normal_forced_stone_branch": {
            "images": len(normal_rows), "false_positive_images": sum(r["false_positive_pixels"] > 0 for r in normal_rows),
            "false_positive_pixels": sum(r["false_positive_pixels"] for r in normal_rows),
            "false_positive_components": sum(r["false_positive_components"] for r in normal_rows),
            "note": "class-conditioned Stone branch forced on Normal validation images; app-level routing may suppress some outputs",
        },
        "reference_status": "agreement with external KSSD2025 raster references; unverified in this project",
        "test_images_or_masks_used": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "per_image_validation.csv", per_image)
    if e0_per_image:
        write_csv(output / "per_image_e0.csv", e0_per_image)
    if paired_old:
        write_csv(output / "per_image_old_reference.csv", paired_old)
        write_csv(output / "reference_disagreement.csv", reference_agreement)
    if normal_rows:
        write_csv(output / "normal_false_positives.csv", normal_rows)
    return summary


def score_saved_two_stage(project_data: Path, audit_dir: Path, e0_checkpoint: Path,
                         detector_checkpoint: Path, crop_checkpoint: Path, deployment: Path,
                         output: Path) -> dict:
    """Run the saved YOLO detector + crop U-Net inference recipe on validation only."""
    import cv2
    from ultralytics import YOLO
    from kidney_ct.inference import Segmenter, load_unet, predict_mask

    if output.exists():
        raise FileExistsError(f"Score output must be new: {output}")
    audit_rows = list(csv.DictReader((audit_dir / "exact_match_audit.csv").open(encoding="utf-8", newline="")))
    validation_rows = [row for row in audit_rows if row["status"] == "eligible_val"]
    kssd_by_source = {row["source_image"]: row for row in csv.DictReader(
        (audit_dir / "validation_manifest.csv").open(encoding="utf-8", newline=""))}
    with (project_data / "metadata" / "image_mask_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        old_inventory = list(csv.DictReader(stream))
    old_by_image = {row["image_path"]: row for row in old_inventory if row.get("class") == "Stone"}
    frozen = {row["relative_path"]: row for row in read_split(project_data / "metadata" / "splits.csv")}

    e0_loaded = load_unet(e0_checkpoint)
    deployment_record = json.loads(deployment.read_text(encoding="utf-8"))
    if (deployment_record.get("selection_split") != "val"
            or deployment_record.get("checkpoint_sha256") != sha256(e0_checkpoint)):
        raise ValueError("Two-stage comparison must use E0's frozen validation-selected decoder.")
    e0_segmenter = Segmenter(e0_loaded.model, e0_loaded.preprocessing, e0_loaded.name,
                             tuple(float(v) for v in deployment_record["offsets"]),
                             bool(deployment_record["class_conditioned"]))
    segmenter = load_unet(e0_checkpoint)
    crop_payload = torch.load(crop_checkpoint, map_location="cpu", weights_only=True)
    crop_state = crop_payload["state_dict"]
    crop_head = crop_state.get("head.weight")
    if crop_head is not None and crop_head.shape[0] == 2:
        from torch import nn
        segmenter.model.head = nn.Conv2d(segmenter.model.head.in_channels, 2, 1)
        segmenter.model.load_state_dict(crop_state, strict=True)
        binary_crop_head = True
    else:
        segmenter.model.load_state_dict(crop_state, strict=True)
        binary_crop_head = False
    detector = YOLO(str(detector_checkpoint))
    detector.to("cpu")
    device = torch.device("cpu")
    params = segmenter.preprocessing
    if params.get("image_size") != 512:
        raise ValueError("Saved two-stage crop recipe requires the E0 512px base preprocessing.")

    def crop_tensor(gray: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, int, int, int]:
        x1, y1, x2, y2 = box
        height, width = gray.shape
        extent = max(80, int(max(x2 - x1, y2 - y1) * 2.0))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        left, top = cx - extent // 2, cy - extent // 2
        square = np.zeros((extent, extent), dtype=np.uint8)
        sx1, sy1, sx2, sy2 = max(0, left), max(0, top), min(width, left + extent), min(height, top + extent)
        if sx2 > sx1 and sy2 > sy1:
            square[sy1 - top:sy2 - top, sx1 - left:sx2 - left] = gray[sy1:sy2, sx1:sx2]
        resized = cv2.resize(square, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return (resized - 0.5) / 0.5, left, top, extent

    @torch.inference_mode()
    def predict(path: Path) -> tuple[np.ndarray, int]:
        with Image.open(path) as source:
            gray = np.asarray(ImageOps.exif_transpose(source).convert("L"), dtype=np.uint8)
        result = detector.predict(Image.fromarray(gray), conf=0.25, iou=0.5,
                                  imgsz=640, device="cpu", verbose=False)[0]
        height, width = gray.shape
        combined = np.zeros((height, width), dtype=np.float32)
        boxes = [] if result.boxes is None else result.boxes.xyxy.detach().cpu().numpy()
        for coords in boxes:
            x1, y1, x2, y2 = [int(round(value)) for value in coords]
            box = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            tensor, left, top, extent = crop_tensor(gray, box)
            logits = segmenter.model(torch.from_numpy(tensor)[None, None].to(device))[0]
            if binary_crop_head:
                probability = logits.softmax(0)[1].cpu().numpy()
            else:
                probability = logits[[0, 3]].softmax(0)[1].cpu().numpy()
            full = cv2.resize(probability, (extent, extent), interpolation=cv2.INTER_LINEAR)
            sx1, sy1 = max(0, left), max(0, top)
            sx2, sy2 = min(width, left + extent), min(height, top + extent)
            if sx2 > sx1 and sy2 > sy1:
                region = full[sy1 - top:sy2 - top, sx1 - left:sx2 - left]
                combined[sy1:sy2, sx1:sx2] = np.maximum(combined[sy1:sy2, sx1:sx2], region)
        return combined >= 0.5, len(boxes)

    output.mkdir(parents=True)
    scores, e0_scores, paired_old, disagreements, normal_rows = [], [], [], [], []
    for row in validation_rows:
        source = row["source"]
        prediction, box_count = predict(project_data / source)
        with Image.open(project_data / source) as source_image:
            e0_prediction_image = predict_mask(ImageOps.exif_transpose(source_image).convert("RGB"),
                                               e0_segmenter, category="Stone")
        e0_prediction = np.asarray(e0_prediction_image) == 3
        item = kssd_by_source[source]
        with Image.open(audit_dir / item["mask_path"]) as mask_image:
            truth = binarize_kssd_mask(np.asarray(mask_image.convert("L"), dtype=np.uint8))
        metric = score_binary(truth, prediction)
        score = {"source": source, "group_id": row["group_id"], "yolo_boxes": box_count, **metric}
        scores.append(score)
        e0_scores.append({"source": source, "group_id": row["group_id"], **score_binary(truth, e0_prediction)})
        old = old_by_image.get(source)
        if old and (project_data / old["mask_path"]).is_file():
            with Image.open(project_data / old["mask_path"]) as old_image:
                old_pixels = np.asarray(old_image.convert("L"))
            old_truth = old_pixels == 3 if int(old_pixels.max(initial=0)) <= 3 else old_pixels > 0
            paired_old.append({"source": source, "group_id": row["group_id"], **score_binary(old_truth, prediction)})
            disagreements.append({"source": source, "group_id": row["group_id"], **score_binary(old_truth, truth)})
    from scipy import ndimage
    for row in old_inventory:
        image_path = row.get("image_path", "")
        split_row = frozen.get(image_path)
        if row.get("class") != "Normal" or not split_row or split_row["split"] != "val" or not eligible(split_row):
            continue
        prediction, _ = predict(project_data / image_path)
        normal_rows.append({"source": image_path, "group_id": split_row["group_id"],
                            "false_positive_pixels": int(prediction.sum()),
                            "false_positive_components": int(ndimage.label(prediction)[1])})
    report = {
        "model": "saved YOLO11n detector + E0-initialized crop U-Net",
        "detector_sha256": sha256(detector_checkpoint), "crop_unet_sha256": sha256(crop_checkpoint),
        "reference_e0_sha256": sha256(e0_checkpoint),
        "detector": {"confidence": 0.25, "nms_iou": 0.5, "image_size": 640},
        "crop": {"side": 256, "context_scale": 2.0, "minimum_extent": 80,
                 "foreground_probability_threshold": 0.5},
        "kssd_validation_all": aggregate(scores),
        "e0_kssd_validation_same_images": aggregate(e0_scores),
        "paired_group_bootstrap_95pct_delta_vs_e0": paired_group_bootstrap_delta(e0_scores, scores),
        "kssd_validation_small_stone_gt_le_20px": aggregate([r for r in scores if r["truth_pixels"] <= 20]),
        "same_images_old_reference": aggregate(paired_old),
        "same_images_kssd_reference": aggregate([r for r in scores if r["source"] in {x["source"] for x in paired_old}]),
        "old_vs_kssd_reference_overlap_on_paired_images": aggregate(disagreements),
        "paired_old_images": len(paired_old), "kssd_only_images": len(scores) - len(paired_old),
        "normal_forced_stone_branch": {
            "images": len(normal_rows),
            "false_positive_images": sum(r["false_positive_pixels"] > 0 for r in normal_rows),
            "false_positive_pixels": sum(r["false_positive_pixels"] for r in normal_rows),
            "false_positive_components": sum(r["false_positive_components"] for r in normal_rows),
        },
        "reference_status": "external KSSD2025 raster references; unverified in this project",
        "validation_only": True, "test_images_or_masks_used": False,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "per_image_validation.csv", scores)
    write_csv(output / "per_image_e0.csv", e0_scores)
    if paired_old:
        write_csv(output / "per_image_old_reference.csv", paired_old)
        write_csv(output / "reference_disagreement.csv", disagreements)
    if normal_rows:
        write_csv(output / "normal_false_positives.csv", normal_rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--project-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-e0", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--candidates-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--crop-checkpoint", type=Path)
    parser.add_argument("--deployment", type=Path)
    parser.add_argument("--score-out", type=Path)
    parser.add_argument("--candidate-checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--two-stage-detector", type=Path)
    parser.add_argument("--two-stage-crop", type=Path)
    args = parser.parse_args()
    if not args.score_only:
        report = run_audit(args.archive, args.project_data, args.out)
        print(json.dumps(report, indent=2))
    if args.score_e0 or args.candidates_only:
        if not (args.checkpoint and args.deployment and args.score_out):
            parser.error("scoring requires --checkpoint, --deployment, and --score-out")
        models = [] if args.candidates_only else [("E0", args.checkpoint, args.score_out)]
        if args.crop_checkpoint:
            args.candidate_checkpoint.append(args.crop_checkpoint)
        if args.candidates_only:
            if args.score_out.exists():
                parser.error("Candidates-only output must be a new directory")
            args.score_out.mkdir(parents=True)
        for candidate in args.candidate_checkpoint:
            slug = f"{candidate.parent.name}_{candidate.stem}"
            models.append((f"{slug}, evaluated full-frame with its fixed decoder", candidate,
                           args.score_out.with_name(args.score_out.name + "_" + slug)))
        compatibility = []
        for name, model_path, output_path in models:
            try:
                result = score_checkpoint(args.project_data, args.checkpoint, model_path,
                                          args.deployment, args.out, output_path, model_name=name)
                compatibility.append({"model": name, "status": "scored", "score_summary": str(output_path / "summary.json")})
                print(json.dumps(result, indent=2))
            except (KeyError, RuntimeError, ValueError, TypeError, FileExistsError) as error:
                compatibility.append({"model": name, "status": "not_scored", "reason": f"{type(error).__name__}: {error}"})
        (args.score_out / "candidate_compatibility.json").write_text(
            json.dumps(compatibility, indent=2) + "\n", encoding="utf-8")
    if args.two_stage_detector or args.two_stage_crop:
        if not (args.checkpoint and args.deployment and args.two_stage_detector
                and args.two_stage_crop and args.score_out):
            parser.error("two-stage scoring requires --checkpoint, --deployment, --two-stage-detector, --two-stage-crop, and --score-out")
        two_stage_out = args.score_out.with_name(args.score_out.name + "_two_stage")
        print(json.dumps(score_saved_two_stage(args.project_data, args.out, args.checkpoint,
                                               args.two_stage_detector, args.two_stage_crop,
                                               args.deployment, two_stage_out), indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
