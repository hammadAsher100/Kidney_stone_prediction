"""Bounded CPU self-training on accepted training-only pseudo-labels.

This is an experiment, not an annotation verification step. Validation uses
only the frozen validation mask artifacts and never enters the optimizer.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CLASSES = {"Cyst": 1, "Tumor": 2, "Stone": 3}
MANIFESTS = (ROOT / "outputs/auto_cpu_pseudo_v1/manifest.csv",
             ROOT / "outputs/auto_cpu_cyst_e0_probe/manifest.csv")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sample(row: dict, class_id: int, side: int, augment: bool, rng: random.Random):
    image_path = ROOT / "project_data" / row["image_path"]
    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image).convert("L")
    mask_path = Path(row["mask_abs"])
    with Image.open(mask_path) as mask_image:
        mask = np.asarray(ImageOps.exif_transpose(mask_image).convert("L")).copy()
    if mask.shape != (image.height, image.width):
        raise ValueError(f"image/mask geometry mismatch: {row['image_path']}")
    scale = side / max(image.size)
    width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    left, top = (side - width) // 2, (side - height) // 2
    x, y = Image.new("L", (side, side), 0), Image.new("L", (side, side), 0)
    x.paste(image.resize((width, height), Image.Resampling.BILINEAR), (left, top))
    y.paste(Image.fromarray((mask == class_id).astype(np.uint8) * 255).resize(
        (width, height), Image.Resampling.NEAREST), (left, top))
    if augment:
        if rng.random() < .5:
            x, y = ImageOps.mirror(x), ImageOps.mirror(y)
        angle = rng.uniform(-7, 7)
        x = x.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
        y = y.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
        if rng.random() < .5:
            x = ImageEnhance.Contrast(ImageEnhance.Brightness(x).enhance(
                rng.uniform(.92, 1.08))).enhance(rng.uniform(.92, 1.08))
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32).copy())[None] / 127.5 - 1
    yt = torch.from_numpy((np.asarray(y).copy() > 127).astype(np.int64))
    return xt, yt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--seed", type=int, default=725)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/cpu_pseudo_specialists_v1")
    args = parser.parse_args()
    if args.updates < 1 or args.batch < 2 or args.side % 32:
        parser.error("updates must be positive, batch >= 2 and side divisible by 32")
    if args.out.exists():
        parser.error("output exists; choose a new output directory")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True)

    pseudo: dict[str, dict] = {}
    for manifest in MANIFESTS:
        if not manifest.exists():
            continue
        for row in read_csv(manifest):
            if row.get("status") != "accepted_pseudo_label" or row.get("split") != "train":
                continue
            if row.get("class") not in CLASSES or row["image_path"] in pseudo:
                continue
            mask_path = manifest.parent / row["mask_path"]
            if not mask_path.is_file():
                continue
            row["mask_abs"] = str(mask_path.resolve())
            row["weight"] = 1.0 if row.get("confidence_tier") == "high" else .5
            pseudo[row["image_path"]] = row

    normal = [r for r in read_csv(ROOT / "outputs/auto_cpu_pseudo_v1/manifest.csv")
              if r.get("class") == "Normal" and r.get("status") == "accepted_pseudo_label"]
    for row in normal:
        row["mask_abs"] = str((ROOT / "outputs/auto_cpu_pseudo_v1" / row["mask_path"]).resolve())
        row["weight"] = 1.0
    payload = torch.load(ROOT / "app/assets/runtime/segmenter/best_checkpoint.pt",
                         map_location="cpu", weights_only=True)
    from src.kidney_ct.networks import UNet
    from cpu_specialist_finetune import load_pair, read_rows as read_project_rows
    outputs = {"device": "cpu", "updates_per_branch": args.updates,
               "batch_size": args.batch, "side": args.side,
               "reference": "accepted training-only unverified pseudo-labels",
               "branches": {}}

    for name, cid in CLASSES.items():
        positives = [r for r in pseudo.values() if r["class"] == name]
        if not positives:
            raise RuntimeError(f"No accepted {name} pseudo-labels")
        weights = [float(r["weight"]) for r in positives]
        val_manifest = ROOT / "project_data/metadata/image_mask_manifest.csv"
        validation = {r["image_path"]: r["mask_path"] for r in read_csv(val_manifest)}
        val_rows = [r for r in read_csv(ROOT / "project_data/compliance/split_val.csv")
                    if r["class"] in (name, "Normal") and
                    (r["class"] == "Normal" or r["image_path"] in validation)]
        model = UNet(payload["base_channels"], payload["encoder"])
        state = payload["state_dict"]
        model.head = nn.Conv2d(model.head.in_channels, 2, 1)
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("head.")},
                              strict=False)
        with torch.no_grad():
            model.head.weight[0].copy_(state["head.weight"][0])
            model.head.bias[0].copy_(state["head.bias"][0])
            model.head.weight[1].copy_(state["head.weight"][cid])
            model.head.bias[1].copy_(state["head.bias"][cid])
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
        rng = random.Random(args.seed + cid)
        started = time.time()
        losses = []
        for step in range(args.updates):
            picked = rng.choices(positives, weights=weights, k=args.batch // 2)
            picked += rng.choices(normal, k=args.batch - len(picked))
            rng.shuffle(picked)
            pairs = [sample(r, cid, args.side, True, rng) for r in picked]
            x = torch.stack([v[0] for v in pairs])
            y = torch.stack([v[1] for v in pairs])
            logits = model(x)
            ce = F.cross_entropy(logits, y, weight=logits.new_tensor([1., 2.]))
            prob = logits.softmax(1)[:, 1]
            gt = (y == 1).float()
            dice_loss = 1 - (2 * (prob * gt).sum((1, 2)) + 1) / (
                prob.sum((1, 2)) + gt.sum((1, 2)) + 1)
            loss = ce + dice_loss.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        torch.save({"state_dict": model.cpu().state_dict(), "class": name,
                    "class_id": cid, "base_channels": payload["base_channels"],
                    "encoder": payload["encoder"], "updates": args.updates,
                    "side": args.side, "reference": outputs["reference"]},
                   args.out / f"{name.lower()}_candidate.pt")
        report = {"pseudo_positive_images": len(positives),
                  "high_confidence_proxy": sum(r.get("confidence_tier") == "high" for r in positives),
                  "moderate_confidence_proxy": sum(r.get("confidence_tier") == "moderate" for r in positives),
                  "normal_negative_images": len(normal), "validation_images": len(val_rows),
                  "updates": args.updates, "mean_train_loss": float(np.mean(losses)),
                  "seconds": time.time() - started}
        model.eval()
        paired = []
        normal_rows = [r for r in val_rows if r["class"] == "Normal"]
        normal_rows = sorted(normal_rows, key=lambda r: r["image_path"])[:15]
        intersections = pred_pixels = truth_pixels = normal_fp = 0
        with torch.inference_mode():
            for val_row in val_rows:
                mask_path = validation.get(val_row["image_path"], "")
                item = {**val_row, "mask_path": mask_path}
                x, y = load_pair(item, ROOT / "project_data", cid, args.side,
                                 False, random.Random(0))
                pred = model(x[None])[0].argmax(0).numpy().astype(bool)
                truth = y.numpy().astype(bool)
                if val_row["class"] == name and truth.any():
                    inter = int((pred & truth).sum())
                    pn, tn = int(pred.sum()), int(truth.sum())
                    paired.append({"dice": 2 * inter / max(1, pn + tn),
                                   "iou": inter / max(1, int((pred | truth).sum()))})
                    intersections += inter
                    pred_pixels += pn
                    truth_pixels += tn
                elif val_row["class"] == "Normal" and val_row in normal_rows:
                    normal_fp += int(pred.sum())
        report.update({
            "validation_positive_images": len(paired),
            "mean_image_dice": float(np.mean([r["dice"] for r in paired])) if paired else 0.,
            "mean_image_iou": float(np.mean([r["iou"] for r in paired])) if paired else 0.,
            "pixel_precision": intersections / max(1, pred_pixels),
            "pixel_sensitivity": intersections / max(1, truth_pixels),
            "normal_images_sampled": len(normal_rows),
            "normal_false_positive_pixels": normal_fp,
            "validation_reference": "existing automatic masks; unverified",
        })
        outputs["branches"][name] = report
        (args.out / "training.json").write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
        print(name, json.dumps(report), flush=True)
    print(json.dumps(outputs, indent=2), flush=True)


if __name__ == "__main__":
    main()
