"""Recover frozen training masks without changing previous releases or thresholds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from common import CLASSES, file_sha256, image_info, write_json
import sys
from target600_data import csv_rows as rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kidney_ct.inference import load_unet, segmenter_tensor
from src.kidney_ct.preprocessing import Letterbox

DATA = ROOT / "project_data"
OUT = ROOT / "outputs"
CACHE = OUT / "recovery_crop_v1"
E0 = ROOT / "app/assets/runtime/segmenter/best_checkpoint.pt"
STONE = OUT / "stone_two_stage"


def training():
    """Require matching frozen rows and keep the entire blinded packet isolated."""
    packet = json.loads((OUT / "cyst_review_v3/packet_key.json").read_text())
    blocked = {r["group"] for r in packet}
    split = rows(DATA / "metadata/splits.csv")
    blocked.update(r["group_id"] for r in split if r["split"] in ("val", "test"))
    allowed = {r["relative_path"]: r for r in split if r["split"] == "train"
               and r["is_duplicate_excluded"].lower() == "false"
               and r["group_id"] and r["group_id"] not in blocked}
    copies = {r["new_relative_path"]: r for r in rows(DATA / "metadata/copy_manifest.csv")}
    train = {}
    for r in rows(DATA / "compliance/split_train.csv"):
        path = r["image_path"]
        if path not in allowed:
            continue
        if any(r[k] != allowed[path][k] for k in ("split", "class", "group_id")):
            raise ValueError(f"Inconsistent split for {path}")
        train[path] = {**r, "sha256": copies[path]["sha256"]}
    return train


def prior_rows():
    old = rows(OUT / "auto_cpu_pseudo_v1/manifest.csv")
    cyst = rows(OUT / "auto_cpu_cyst_e0_probe/manifest.csv")
    return {r["image_path"]: r for r in old if r["class"] != "Cyst"} | {
        r["image_path"]: r for r in cyst}


def kssd_matches():
    audit = STONE / "audit_v1"
    if json.loads((audit / "audit.json").read_text())["split_manifest_sha256"] != file_sha256(DATA / "metadata/splits.csv"):
        raise ValueError("Stale KSSD match index")
    return {r["source"]: r for r in rows(audit / "exact_match_audit.csv")
            if r["status"] == "eligible_train" and r["split"] == "train" and r["match_count"] == "1"}


def body_box(image):
    """Remove outside air around the largest tissue component, retaining context."""
    w, h = image.size
    n, _, stats, _ = cv2.connectedComponentsWithStats((np.asarray(image) > 12).astype("uint8"))
    if n < 2:
        return 0, 0, w, h
    x, y, bw, bh, _ = map(int, stats[1:][np.argmax(stats[1:, 4])])
    pad = round(max(w, h) * .03)
    return max(0, x-pad), max(0, y-pad), min(w, x+bw+pad), min(h, y+bh+pad)


@torch.inference_mode()
def propose(model, image, cid, crop):
    """Match foreground across flips in the unpadded frame and restore native pixels."""
    rect = body_box(image) if crop else (0, 0, *image.size)
    view = image.crop(rect)
    prep = model.preprocessing
    box = Letterbox(prep["image_size"], prep["padding_value"])
    x = segmenter_tensor(view, prep)
    def forward(tensor):
        logits = model.model(tensor[None].contiguous(memory_format=torch.channels_last))[0]
        return (logits[cid] - logits[0]).sigmoid().numpy()
    a = forward(x)
    valid = np.asarray(box.mask(Image.new("L", view.size, 1))) > 0
    if not ((a > .5) & valid).any():
        return dict(rect=rect, foreground=0, reason="empty view"), None
    b = forward(x.flip(2))[:, ::-1]
    p, q = (a > .5) & valid, (b > .5) & valid
    score = float(min(a[p].mean(), b[q].mean())) if p.any() and q.any() else 0.
    iou = float((p & q).sum() / max(1, (p | q).sum()))
    result = dict(rect=rect, score=score, iou=iou, foreground=int(p.sum()), flipped=int(q.sum()))
    if score < .65 or iou < .5:
        reason = "empty view" if not p.any() or not q.any() else "weak score" if score < .65 else "unstable"
        return dict(result, reason=reason), None
    local = box.inverse_mask(Image.fromarray(((a+b) > 1).astype("uint8") * cid), view.size)
    full = Image.new("L", image.size)
    full.paste(local, rect[:2])
    fraction = float(np.count_nonzero(full) / np.asarray(full).size)
    if not 0 < fraction <= .20:
        return dict(result, reason="area"), None
    return dict(result, reason="proposal"), full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class", dest="category", choices=CLASSES[1:], required=True)
    parser.add_argument("--extra", action="store_true", help="Process unused training sources")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    train, old, kssd = training(), prior_rows(), kssd_matches()
    name = args.category
    paths = []
    for path, r in train.items():
        if r["class"] != name or path in kssd:
            continue
        if args.extra:
            if path in old or r["has_existing_mask_artifact"] == "True":
                continue
        elif path not in old or old[path]["status"] != "rejected_pseudo_label":
            continue
        paths.append(path)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model = load_unet(E0)
    model.model.eval().to(memory_format=torch.channels_last)
    checkpoint = file_sha256(E0)
    dest = CACHE / name
    dest.mkdir(exist_ok=True, parents=True)
    pending = [p for p in paths if not (dest / (Path(p).stem + ".json")).exists()]
    print(name, "eligible", len(paths), "pending", len(pending), flush=True)
    accepted = 0
    for i, path in enumerate(pending[:args.limit], 1):
        image_path = DATA / path
        _, _, sha, pixels = image_info(image_path)
        if sha != train[path]["sha256"]:
            raise ValueError(f"Source changed: {path}")
        with Image.open(image_path) as im:
            result, mask = propose(model, im.convert("L"), CLASSES.index(name), not args.extra)
        base = dest / Path(path).stem
        if mask is not None:
            mask.save(base.with_suffix(".png"))
            result["mask_sha256"] = file_sha256(base.with_suffix(".png"))
            accepted += 1
        result.update(image=path, sha256=sha, pixels=pixels, checkpoint=checkpoint,
                      method="full_flip" if args.extra else "body_crop_flip")
        write_json(base.with_suffix(".tmp"), result)
        base.with_suffix(".tmp").replace(base.with_suffix(".json"))
        if i % 50 == 0 or i == len(pending[:args.limit]):
            print(name, i, "proposals", accepted, flush=True)


if __name__ == "__main__":
    main()
