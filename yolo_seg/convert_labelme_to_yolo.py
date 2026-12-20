"""Convert LabelMe polygons into an isolated, stratified Ultralytics dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import yaml
from sklearn.model_selection import StratifiedGroupKFold

from common import (CLASSES, class_from_path, file_sha256, image_info, images_under, label_index, labelme_polygons,
                    matching_label, new_output, read_json, write_csv, write_json)

LOG = logging.getLogger(__name__)


def relative_key(value: str) -> str:
    key = value.replace("\\", "/").lstrip("./")
    return key.removeprefix("images/")


def read_manifest(path: Path, frozen: bool) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"relative_path", "group_id"} | ({"split", "class"} if frozen else set())
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"{path} requires columns {sorted(required)}")
        result = {}
        for row in reader:
            key = relative_key(row["relative_path"])
            excluded = frozen and (row.get("is_duplicate_excluded", "false").casefold() == "true"
                                   or row.get("split", "") not in ("train", "val", "test"))
            if key in result or (not row["group_id"].strip() and not excluded):
                raise ValueError(f"Duplicate path or empty active group in {path}: {key}")
            result[key] = row
        if frozen:
            group_splits: dict[str, set[str]] = defaultdict(set)
            for row in result.values():
                if (row["group_id"] and row.get("is_duplicate_excluded", "false").casefold() != "true"
                        and row.get("exclusion_reason", "none").casefold() in ("", "none")):
                    group_splits[row["group_id"]].add(row["split"])
            if any(len(s) > 1 for s in group_splits.values()):
                raise ValueError("Frozen manifest contains a group spanning partitions.")
        return result


def stratify(records: list[dict], fraction: float, seed: int) -> None:
    """Choose the group-stratified fold closest to the requested validation share."""
    if not 0 < fraction <= 0.5:
        raise ValueError("--val-fraction must be in (0, 0.5].")
    folds = round(1 / fraction)
    groups = [r["group_id"] for r in records]
    labels = [r["class_id"] for r in records]
    if len(set(groups)) < folds:
        raise ValueError(f"Need at least {folds} groups for this validation fraction.")
    for label in set(labels):
        if len({g for g, c in zip(groups, labels) if c == label}) < 2:
            raise ValueError(f"Class {CLASSES[label]} needs at least two independent groups.")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    total = Counter(labels)
    options = list(splitter.split(records, labels, groups))
    def score(pair: tuple) -> float:
        counts = Counter(labels[i] for i in pair[1])
        missing = sum(counts[c] == 0 or counts[c] == total[c] for c in total)
        return 100 * missing + sum(abs(counts[c]/total[c] - fraction) for c in total)
    train, val = min(options, key=score)
    for i in train:
        records[i]["split"] = "train"
    for i in val:
        records[i]["split"] = "val"
    if any(not any(r["split"] == s and r["class_id"] == c for r in records)
           for c in total for s in ("train", "val")):
        raise ValueError("Cannot represent every present class in both splits with these groups.")


def convert(args: argparse.Namespace) -> None:
    image_root, label_root = args.images.resolve(), args.annotations.resolve()
    frozen = read_manifest(args.manifest, True) if args.manifest else None
    groups = read_manifest(args.groups, False) if args.groups else {}
    if frozen and args.groups:
        raise ValueError("Use either --manifest or --groups.")
    index = label_index(label_root)
    records, exclusions = [], []
    for image in images_under(image_root):
        key = image.relative_to(image_root).as_posix()
        row = frozen.get(key) if frozen is not None else None
        if frozen is not None:
            if not row or row["split"] not in ("train", "val") or row.get(
                "is_duplicate_excluded", "false").casefold() == "true" or row.get(
                "exclusion_reason", "none").casefold() not in ("", "none"):
                continue  # Do not open sealed test images or annotations.
        cls = class_from_path(image, image_root)
        if row:
            name = row["class"].casefold()
            if name not in {c.casefold() for c in CLASSES}:
                raise ValueError(f"Unknown manifest class for {key}")
            manifest_cls = next(i for i,c in enumerate(CLASSES) if c.casefold() == name)
            if cls is not None and cls != manifest_cls:
                raise ValueError(f"Folder/manifest class mismatch: {key}")
            cls = manifest_cls
        if cls is None:
            LOG.warning("No class folder or manifest label: %s", key)
            continue
        try:
            annotation = matching_label(image, index, image_root, label_root)
            if cls != 0 and annotation is None:
                exclusions.append({"source": key, "reason": "no LabelMe annotation"})
                continue
            width, height, file_hash, pixel_hash = image_info(image)
            polygons = []
            if annotation:
                data = read_json(annotation)
                flags = data.get("flags") or {}
                if not isinstance(flags, dict):
                    raise ValueError("LabelMe flags must be an object")
                if flags.get("needs_review"):
                    raise ValueError("annotation is marked needs_review")
                if flags.get("auto_generated") and not args.allow_pseudo_labels:
                    raise ValueError("automatic proposal requires --allow-pseudo-labels")
                if str(data.get("imagePath", "")).replace("\\", "/").split("/")[-1].casefold() != image.name.casefold():
                    raise ValueError("LabelMe imagePath does not match image")
                if cls == 0 and data.get("shapes"):
                    raise ValueError("Normal image has shapes; review before treating as negative")
                polygons, warnings = labelme_polygons(data, width, height, clamp=True)
                for warning in warnings:
                    LOG.warning("%s: %s", key, warning)
            if cls != 0 and not polygons:
                raise ValueError("abnormal image has no valid lesion polygons")
            if cls != 0 and cls not in {c for c, _ in polygons}:
                raise ValueError("no polygon matches the image's class")
            group = row["group_id"] if row else groups.get(key, {}).get("group_id")
            if args.groups and not group:
                raise ValueError("missing group in --groups")
            records.append(dict(image=image, key=key, annotation=annotation, class_id=cls,
                                width=width, height=height, file_sha256=file_hash,
                                pixel_sha256=pixel_hash, group_id=group or pixel_hash,
                                split=row["split"] if row else "", polygons=polygons))
        except (OSError, ValueError, KeyError) as exc:
            LOG.warning("Excluded %s: %s", key, exc)
            exclusions.append({"source": key, "reason": str(exc)})
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_hash[r["pixel_sha256"]].append(r)
    kept = []
    for same in by_hash.values():
        if len({r["class_id"] for r in same}) > 1 or len({r["split"] for r in same}) > 1:
            LOG.warning("Excluded conflicting duplicate images: %s", [r["key"] for r in same])
            exclusions.extend({"source": r["key"], "reason": "conflicting duplicate"} for r in same)
            continue
        kept.append(same[0])
        for duplicate in same[1:]:
            LOG.warning("Excluded duplicate image: %s", duplicate["key"])
            exclusions.append({"source": duplicate["key"], "reason": "decoded-pixel duplicate"})
    records = sorted(kept, key=lambda r: r["key"])
    if not records:
        raise ValueError("No eligible annotated images.")
    if frozen is None:
        if not args.groups:
            LOG.warning("No patient groups supplied. Exact duplicates are grouped; patient leakage is unknown.")
        stratify(records, args.val_fraction, args.seed)
    if {r["split"] for r in records} != {"train", "val"}:
        raise ValueError("Both train and validation must contain images.")
    inputs = [image_root, label_root] + [p for p in (args.manifest, args.groups) if p]
    out = new_output(args.out, inputs)
    manifest = []
    for r in records:
        # A stable prefix prevents stem collisions in nested source directories.
        prefix = hashlib.sha256(r["key"].encode()).hexdigest()[:12]
        name = f"{prefix}_{r['image'].name}"
        split = r["split"]
        img_dest = out / split / "images" / name
        txt_dest = out / split / "labels" / (Path(name).stem + ".txt")
        img_dest.parent.mkdir(parents=True, exist_ok=True)
        txt_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["image"], img_dest)
        lines = []
        for cls, points in r["polygons"]:
            coords = " ".join(f"{x/r['width']:.10f} {y/r['height']:.10f}" for x,y in points)
            lines.append(f"{cls} {coords}")
        txt_dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        manifest.append({"source": r["key"], "annotation": str(r["annotation"] or ""),
                         "annotation_sha256": file_sha256(r["annotation"]) if r["annotation"] else "",
                         "image": img_dest.relative_to(out).as_posix(), "split": split,
                         "class": CLASSES[r["class_id"]], "group_id": r["group_id"],
                         "file_sha256": r["file_sha256"], "pixel_sha256": r["pixel_sha256"],
                         "instances": len(lines)})
    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out), "train": "train/images", "val": "val/images",
         "names": dict(enumerate(CLASSES))}, sort_keys=False), encoding="utf-8")
    write_csv(out / "manifest.csv", list(manifest[0]), manifest)
    write_csv(out / "exclusions.csv", ["source", "reason"], exclusions)
    counts = Counter((r["split"], r["class"]) for r in manifest)
    write_json(out / "conversion_summary.json", {
        "seed": args.seed, "frozen_manifest": str(args.manifest) if args.manifest else None,
        "frozen_manifest_sha256": file_sha256(args.manifest) if args.manifest else None,
        "excluded_after_selection": len(exclusions),
        "requested_val_fraction": args.val_fraction if frozen is None else None,
        "counts": {s: {c: counts[s,c] for c in CLASSES} for s in ("train", "val")},
        "normal": "empty instance labels", "patient_groups_supplied": bool(args.manifest or args.groups)})
    LOG.info("Wrote %s images to %s", len(manifest), out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "dataset")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="Frozen CSV with relative_path, class, group_id, split")
    source.add_argument("--groups", type=Path, help="Group CSV with relative_path and group_id")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-pseudo-labels", action="store_true",
                        help="Explicitly include auto-generated proposals not flagged needs_review")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        convert(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
