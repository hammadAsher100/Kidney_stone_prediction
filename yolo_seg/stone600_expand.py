"""Expand a frozen cohort with explicitly unverified, consistency-filtered E0 proposals."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from common import CLASSES, file_sha256, image_info, polygon_error, read_json, write_csv, write_json
from convert_labelme_to_yolo import read_manifest
from target600_data import csv_rows, polygons_from_mask, write_dataset, write_item
from target600_propose import diverse_order, polygon_agreement


def prepare_image(image: Image.Image, side: int) -> tuple[torch.Tensor, tuple]:
    image = image.convert("L")
    w, h = image.size
    scale = side / max(w, h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    left, top = (side-nw)//2, (side-nh)//2
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    tensor = torch.from_numpy(np.asarray(canvas).copy()).float().unsqueeze(0) / 127.5 - 1
    return tensor, (left, top, nw, nh, w, h)


def restore_probability(prob: torch.Tensor, geometry: tuple) -> np.ndarray:
    left, top, nw, nh, w, h = geometry
    cropped = prob[top:top+nh, left:left+nw][None, None]
    return F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()


def load_teacher(checkpoint: Path, device: str):
    try:
        from networks import UNet
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from src.kidney_ct.networks import UNet
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["architecture"] != "unet" or payload["classes"] != list(CLASSES):
        raise ValueError("Unexpected E0 checkpoint")
    if payload["preprocessing"]["spatial_transform"] != "letterbox":
        raise ValueError("Expected letterbox preprocessing")
    net = UNet(payload["base_channels"], payload["encoder"])
    net.load_state_dict(payload["state_dict"])
    return net.to(device).eval(), payload["preprocessing"]["image_size"]


@torch.inference_mode()
def propose_masks(net, images: list[Image.Image], ids: list[int], side: int, offsets: list[float], device: str):
    tensors, geometries = zip(*(prepare_image(im, side) for im in images))
    logits = net(torch.stack(tensors).to(device)).float()
    result = []
    for i, (cls, geo) in enumerate(zip(ids, geometries)):
        probability = (logits[i, cls] + offsets[cls] - logits[i, 0] - offsets[0]).sigmoid()
        result.append(restore_probability(probability, geo))
    return result


def expand(args):
    base, data, out = args.base.resolve(), args.data.resolve(), args.out.resolve()
    for source in (base, data):
        if out == source or out.is_relative_to(source) or source.is_relative_to(out):
            raise ValueError("Output overlaps an input")
    if out.exists():
        raise ValueError("Output must be a new directory")
    split = data / "metadata/splits.csv"
    pool_summary = read_json(args.pool.parent / "summary.json")
    if file_sha256(split) != pool_summary["split_sha256"]:
        raise ValueError("Frozen split changed")
    frozen = read_manifest(split, True)
    deployment = read_json(args.deployment)
    if file_sha256(args.checkpoint) != deployment["checkpoint_sha256"]:
        raise ValueError("Teacher hash mismatch")
    rows = csv_rows(base / "manifest.csv")
    seen_sources = {r["source"] for r in rows}
    seen_pixels = {r["pixel_sha256"] for r in rows}
    seen_files = {r["image_sha256"] for r in rows}
    counts = Counter(r["class"] for r in rows if r["split"] == "train")
    net, side = load_teacher(args.checkpoint, args.device)
    shutil.copytree(base, out)
    accepted, decisions = [], []
    limits = {"Cyst": (20, .12), "Tumor": (30, .15), "Stone": (4, .02)}
    pool = csv_rows(args.pool)
    for cls in ("Cyst", "Tumor", "Stone"):
        candidates = diverse_order([r for r in pool if r["class"] == cls and r["source"] not in seen_sources], 42)
        for start in range(0, len(candidates), args.batch):
            if counts[cls] >= args.target:
                break
            batch, images, hashes, batch_pixels, batch_files = [], [], [], set(), set()
            for row in candidates[start:start+args.batch]:
                key = row["source"]
                meta = frozen.get(key.removeprefix("images/"))
                if (not key.startswith("images/") or not meta or meta["split"] != "train" or meta["class"] != cls
                        or meta["group_id"] != row["group_id"] or meta.get("is_duplicate_excluded") != "false"
                        or meta.get("exclusion_reason", "none") not in ("none", "")):
                    decisions.append({"source": key, "class": cls, "reason": "ineligible split"})
                    continue
                path = (data / key).resolve()
                if not path.is_relative_to(data / "images"):
                    raise ValueError("Unsafe source path")
                w, h, file_hash, pixel_hash = image_info(path)
                if (pixel_hash in seen_pixels or pixel_hash in batch_pixels
                        or file_hash in seen_files or file_hash in batch_files):
                    decisions.append({"source": key, "class": cls, "reason": "duplicate"})
                    continue
                batch_pixels.add(pixel_hash)
                batch_files.add(file_hash)
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
                batch.append(row)
                hashes.append((file_hash, pixel_hash))
            if not batch:
                continue
            idx = CLASSES.index(cls)
            original = propose_masks(net, images, [idx]*len(images), side, deployment["offsets"], args.device)
            flipped = propose_masks(net, [ImageOps.mirror(im) for im in images], [idx]*len(images), side, deployment["offsets"], args.device)
            for row, im, prob, flip, (file_hash, pixel_hash) in zip(batch, images, original, flipped, hashes):
                if counts[cls] >= args.target:
                    break
                key = row["source"]
                mask, other = prob >= .5, np.fliplr(flip >= .5)
                area = int(mask.sum())
                agreement = float((mask & other).sum() / max(1, (mask | other).sum()))
                confidence = float(prob[mask].mean()) if area else 0.
                minimum, maximum = limits[cls]
                reason = ""
                if area < minimum or area / mask.size > maximum:
                    reason = "area"
                elif confidence < args.confidence or agreement < args.flip_iou:
                    reason = "confidence or flip consistency"
                else:
                    indexed = mask.astype("uint8") * idx
                    try:
                        polygons = polygons_from_mask(indexed, idx)
                        if not polygons or any(polygon_error(p, im.width, im.height) for _,p in polygons):
                            reason = "invalid polygon"
                        elif polygon_agreement(indexed, polygons, idx) < .90:
                            reason = "polygon fidelity"
                    except ValueError:
                        reason = "polygon topology"
                if not reason:
                    record = write_item(out, data / key, key, cls, "train", row["group_id"], indexed, polygons,
                        "E0 teacher; flip-consistent unverified proposal", "teacher_proxy", file_hash, pixel_hash,
                        confidence=confidence, flip_iou=agreement, overlay=True)
                    accepted.append(record)
                    counts[cls] += 1
                    seen_pixels.add(pixel_hash)
                    seen_files.add(file_hash)
                    seen_sources.add(key)
                    reason = "accepted_proxy"
                decisions.append({"source": key, "class": cls, "reason": reason,
                                  "confidence": confidence, "flip_iou": agreement})
            if len(decisions) % 100 < args.batch:
                print(cls, len(decisions), dict(counts), flush=True)
    write_dataset(out, rows + accepted, {"stage": "teacher_expansion", "target_per_class": args.target,
        "teacher_sha256": file_sha256(args.checkpoint), "confidence": args.confidence, "flip_iou": args.flip_iou,
        "shortfalls": {c: max(0, args.target-counts[c]) for c in CLASSES}, "medical_verification": False})
    write_csv(out / "teacher_decisions.csv", ["source", "class", "reason", "confidence", "flip_iou"], decisions)
    print("Expanded training counts", dict(counts), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "out", "pool", "checkpoint", "deployment"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--target", type=int, default=600)
    p.add_argument("--confidence", type=float, default=.8)
    p.add_argument("--flip-iou", type=float, default=.6)
    args = p.parse_args()
    expand(args)


if __name__ == "__main__":
    main()
