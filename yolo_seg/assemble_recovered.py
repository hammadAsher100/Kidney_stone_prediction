"""Build a separate training release with source precedence and per-queue decisions."""
from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from common import CLASSES, file_sha256, image_info, polygon_error, write_json
from generate_cpu_pseudo_cohort import save_item, write_csv
from kssd2025_import import mask_from_archive
from recover_train_masks import CACHE, DATA, E0, OUT, STONE, Letterbox, kssd_matches, prior_rows, rows, training
from target600_data import resolve_archive

TARGET = 700


def polygons(mask, cid):
    """Check every component, including tiny ones, against its own rasterization."""
    if cid == 0:
        return [], 1.
    h, w = mask.shape
    binary = (mask == cid).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    shapes, fidelity = [], 1.
    for index in range(1, n):
        x, y, bw, bh, _ = map(int, stats[index])
        component = labels[y:y+bh, x:x+bw] == index
        contours, _ = cv2.findContours(component.astype("uint8"), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for epsilon in (.5, 0., .8):
            points = cv2.approxPolyDP(contours[0], epsilon, True).reshape(-1, 2)
            local = [(int(a), int(b)) for a, b in points]
            full = [(a+x, b+y) for a, b in local]
            if polygon_error(full, w, h):
                continue
            raster = Image.new("L", (bw, bh))
            ImageDraw.Draw(raster).polygon(local, fill=1)
            drawn = np.asarray(raster) != 0
            dice = float(2*(drawn & component).sum()/(drawn.sum()+component.sum()))
            if dice >= .90:
                fidelity = min(fidelity, dice)
                shapes.append(dict(label=CLASSES[cid], points=full, shape_type="polygon",
                                   flags={}, group_id=None, description="Unverified training reference"))
                break
        else:
            raise ValueError("polygon topology or per-component raster mismatch")
    return shapes, fidelity


def old_grid(mask, size):
    """Invert only lossless legacy stretches. A failed round trip requires fresh inference."""
    native = Image.fromarray(mask)
    grid = native.resize((512, 512), Image.Resampling.NEAREST)
    if not np.array_equal(mask, np.asarray(grid.resize(size, Image.Resampling.NEAREST))):
        raise ValueError("legacy resize is not reversible")
    return np.asarray(Letterbox(512, 0).inverse_mask(grid, size))


def indexed(path, expected=None):
    if expected and file_sha256(path) != expected:
        raise ValueError("mask hash mismatch")
    with Image.open(path) as im:
        return np.asarray(im).copy()


def sources(path, row, size, pixels, inputs):
    """Yield candidate loaders in descending order of source priority."""
    name = row["class"]
    if name == "Normal":
        yield "dataset_class_zero_mask", "high", {}, lambda: np.zeros(size[::-1], np.uint8)
        return
    if path in inputs.kssd:
        ref = inputs.kssd[path]

        def external():
            if (pixels, row["group_id"], name) != (ref["pixel_sha256"], ref["group_id"], "Stone"):
                raise ValueError("KSSD source mismatch")
            mask, sha, count = mask_from_archive(inputs.archive, ref)
            if sha != ref["mask_sha256"] or count != int(ref["mask_pixels"]):
                raise ValueError("KSSD mask mismatch")
            return mask
        yield "KSSD2025_v1_exact", "moderate", dict(parent=ref["kssd_mask"],
              parent_sha=ref["mask_sha256"]), external
    if path in inputs.existing and path not in inputs.blocked:
        item = inputs.existing[path]
        mask_path = DATA / item["mask_path"]
        sha = inputs.qc.get(path, {}).get("mask_sha256") or file_sha256(mask_path)
        yield "existing_" + inputs.methods.get(path, "automatic"), "moderate", dict(
            parent=item["mask_path"], parent_sha=sha), lambda: indexed(mask_path, sha)
    if path in inputs.backup and path not in inputs.blocked:
        item = inputs.backup[path]
        if item["image_sha256"] == row["sha256"] and item["group_id"] == row["group_id"]:
            yield "archived_" + item["annotation_method"], "moderate", dict(
                parent=item["mask_path"], parent_sha=item["mask_sha256"]), lambda: indexed(
                    resolve_archive(item["mask_path"], inputs.history), item["mask_sha256"])
    prev = inputs.old.get(path, {})
    if prev.get("status") == "accepted_pseudo_label" and name in ("Cyst", "Tumor"):
        folder = OUT / ("auto_cpu_cyst_e0_probe" if name == "Cyst" else "auto_cpu_pseudo_v1")
        score, overlap = float(prev["model_score"]), float(prev["flip_consistency_iou"])
        def legacy():
            if pixels != prev["decoded_pixel_sha256"] or score < .65 or overlap < .5:
                raise ValueError("original gate or source mismatch")
            raw = indexed(folder / prev["mask_path"])
            if raw.shape != size[::-1]:
                raise ValueError("legacy geometry mismatch")
            return old_grid(raw, size) if repair else raw
        repair = size[0] != size[1] and not prev.get("geometry")
        yield "E0_prior", prev["confidence_tier"], dict(
            score=score, iou=overlap, repaired=repair, parent=prev["mask_path"],
            parent_sha=file_sha256(folder / prev["mask_path"])), legacy
    cache = CACHE / name / (Path(path).stem + ".json")
    if cache.exists():
        info = json.loads(cache.read_text())
        if info["reason"] == "proposal":
            def recovered():
                if (info["image"] != path or info["pixels"] != pixels or
                    info["checkpoint"] != inputs.checkpoint or info["score"] < .65 or info["iou"] < .5):
                    raise ValueError("proposal evidence mismatch")
                return indexed(cache.with_suffix(".png"), info["mask_sha256"])
            yield "E0_" + info["method"], "moderate", dict(
                score=info["score"], iou=info["iou"], parent=cache.name,
                parent_sha=info["mask_sha256"]), recovered


def prepare(inputs):
    inputs.checkpoint = file_sha256(E0)
    inputs.old = prior_rows()
    inputs.kssd = kssd_matches()
    inputs.existing = {r["image_path"]: r for r in rows(DATA / "metadata/image_mask_manifest.csv")}
    inputs.qc = {r["image"]: r for r in rows(DATA / "metadata/qc_flags.csv")}
    inputs.blocked = {p for p, r in inputs.qc.items() if r["exclude_from_training"].lower() == "true"}
    inputs.methods = {r["image"]: r["method"] for r in rows(DATA / "metadata/annotation_log.csv")}
    inputs.backup = {}
    if inputs.history:
        backup_files = [
            inputs.history / "balanced_500/balanced_500_manifest.csv",
            inputs.history / "balanced_700/balanced_700_manifest.csv",
        ]
        for path in backup_files:
            for r in rows(path):
                if (r.get("eligibility_status") == "eligible_train_proxy" and r.get("split") == "train"
                        and r.get("confidence_tier", "moderate") in ("high", "moderate")
                        and r["image"] not in inputs.backup):
                    inputs.backup[r["image"]] = r


def process(inputs, path, row):
    width, height, sha, pixels = image_info(DATA / path)
    if sha != row["sha256"]:
        raise ValueError(f"Image hash changed: {path}")
    cid = CLASSES.index(row["class"])
    failures = []
    for method, tier, meta, load in sources(path, row, (width, height), pixels, inputs):
        try:
            mask = load()
            if mask.shape != (height, width) or not set(np.unique(mask)).issubset({0, cid}):
                raise ValueError("dimensions or class mismatch")
            if cid and not 0 < np.count_nonzero(mask) <= mask.size * .20:
                raise ValueError("empty or excessive area")
            shapes, fidelity = polygons(mask, cid)
        except ValueError as exc:
            failures.append(f"{method}: {exc}")
            continue
        item = save_item(inputs.out, DATA / path, row, mask, method, tier, meta.get("score"),
                         meta.get("iou"), "Unverified training reference", shapes=shapes)
        item.update(parent=meta.get("parent"), parent_sha256=meta.get("parent_sha"),
                    geometry_repaired=meta.get("repaired", False), polygon_min_dice=fidelity,
                    foreground=int(np.count_nonzero(mask)), mask_sha256=file_sha256(inputs.out / item["mask_path"]),
                    checkpoint_sha256=inputs.checkpoint if method.startswith("E0") else "")
        return item, failures
    return None, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, help="Read-only archived outputs directory")
    parser.add_argument("--out", type=Path, default=OUT / "recovered_700_v1")
    parser.add_argument("--class", dest="category", choices=CLASSES)
    inputs = parser.parse_args()
    prepare(inputs)
    train = training()
    cv2.setNumThreads(1)
    dest = inputs.out.resolve()
    if not dest.is_relative_to(OUT) or dest == OUT:
        parser.error("Choose a new directory under outputs")
    dest.mkdir(parents=True, exist_ok=False)
    classes = (inputs.category,) if inputs.category else CLASSES
    manifest, log, selected = [], [], []
    hashes, pixels = set(), set()
    summary = {}
    with zipfile.ZipFile(STONE / "kssd2025_v1.zip") as inputs_archive:
        inputs.archive = inputs_archive
        for name in classes:
            queue = {p for p, row in inputs.old.items() if row["class"] == name}
            if len(queue) != TARGET:
                raise ValueError("Unexpected queue size")
            paths = {p for p, row in train.items() if row["class"] == name and (
                p in queue or (name != "Normal" and (p in inputs.existing or p in inputs.backup or
                p in inputs.kssd or (CACHE / name / (Path(p).stem + ".json")).exists())))}
            eligible = []
            for path in sorted(paths | queue):
                prev = inputs.old.get(path, {}).get("status", "outside_queue")
                reason = "review or split exclusion"
                item = None
                if path in train:
                    item, errors = process(inputs, path, train[path])
                    cached = CACHE / name / (Path(path).stem + ".json")
                    reason = json.loads(cached.read_text())["reason"] if cached.exists() else "no eligible mask"
                    if errors:
                        reason = " | ".join(errors)
                if item:
                    if item["source_image_sha256"] in hashes or item["decoded_pixel_sha256"] in pixels:
                        raise ValueError("Exact duplicate in training release")
                    hashes.add(item["source_image_sha256"])
                    pixels.add(item["decoded_pixel_sha256"])
                    item["previous_status"] = prev
                    eligible.append(item)
                    reason = item["annotation_source"]
                log.append(dict(image_path=path, category=name, previous=prev, eligible=bool(item), detail=reason))
            eligible.sort(key=lambda r: (r["annotation_source"] != "KSSD2025_v1_exact",
                          r["previous_status"] == "outside_queue", r["confidence_tier"] != "high",
                          r["decoded_pixel_sha256"]))
            picked = eligible[:TARGET]
            selected.extend(picked)
            manifest.extend(eligible)
            summary[name] = dict(eligible=len(eligible), selected=len(picked), shortfall=TARGET-len(picked),
                original_queue_accepted=sum(r["image_path"] in queue for r in eligible),
                rejected_recovered=sum(r["previous_status"] == "rejected_pseudo_label" for r in eligible),
                replacements_selected=sum(r["image_path"] not in queue for r in picked),
                geometry_repairs=sum(r["geometry_repaired"] for r in eligible),
                selected_sources=dict(Counter(r["annotation_source"] for r in picked)))
            print(name, summary[name], flush=True)
            write_csv(dest / "manifest.csv", selected)
            write_csv(dest / "eligible.csv", manifest)
            write_csv(dest / "decisions.csv", log)
            write_json(dest / "summary.json", summary)


if __name__ == "__main__":
    main()
