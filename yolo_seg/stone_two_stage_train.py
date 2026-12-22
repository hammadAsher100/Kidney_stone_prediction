"""Train/evaluate YOLO11n localization + E0-initialized U-Net Stone crops.

Run on a CUDA GPU. Validation is used only for the single prespecified
comparison; no thresholds or architectures are selected on final test data.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from ultralytics import YOLO


def block(in_ch: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, width, 3, padding=1, bias=False), nn.GroupNorm(1, width), nn.ReLU(inplace=True),
        nn.Conv2d(width, width, 3, padding=1, bias=False), nn.GroupNorm(1, width), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Same ResNet18 encoder and decoder shape as project E0."""
    def __init__(self):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        widths = [64, 64, 128, 256, 512]
        self.decoder = nn.ModuleList(block(i + o, o) for i, o in zip(widths[:0:-1], widths[-2::-1]))
        self.head = nn.Conv2d(64, 4, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        e = self.encoder
        first = e.relu(e.bn1(e.conv1(image.expand(-1, 3, -1, -1))))
        features = [first]
        x = e.layer1(e.maxpool(first)); features.append(x)
        x = e.layer2(x); features.append(x)
        x = e.layer3(x); features.append(x)
        x = e.layer4(x); features.append(x)
        for layer, skip in zip(self.decoder, reversed(features[:-1])):
            x = layer(torch.cat((F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), 1))
        return F.interpolate(self.head(x), size=image.shape[-2:], mode="bilinear", align_corners=False)


def load_rows(root: Path, split: str) -> list[dict]:
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == split]


def rebuild_detector_boxes(root: Path) -> dict[str, int]:
    """Derive a detector box for every mask component, including tiny stones."""
    counts = {"train": 0, "val": 0}
    for split in ("train", "val"):
        for row in load_rows(root, split):
            with Image.open(root / row["mask"]) as image:
                mask = (np.asarray(image.convert("L")) > 127).astype(np.uint8)
            height, width = mask.shape
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            lines = []
            for component in range(1, n):
                x, y, w, h, _ = [int(v) for v in stats[component]]
                lines.append(f"0 {(x+w/2)/width:.8f} {(y+h/2)/height:.8f} "
                             f"{w/width:.8f} {h/height:.8f}")
            label_path = root / row["label"]
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[split] += len(lines)
    return counts


def read_pair(root: Path, row: dict) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(root / row["image"]) as image, Image.open(root / row["mask"]) as mask:
        x = np.asarray(image.convert("L")).copy()
        y = (np.asarray(mask.convert("L")) > 127).astype(np.uint8)
    if x.shape != y.shape:
        raise ValueError(f"Image/mask shape mismatch: {row['source']}")
    return x, y


def letterbox(image: np.ndarray, side: int = 512) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = image.shape
    scale = side / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (side - nw) // 2, (side - nh) // 2
    canvas = np.zeros((side, side), np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, (left, top, nw, nh)


def crop_box(image: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int],
             scale: float = 1.8, side: int = 256) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    extent = max(80, int(max(bw, bh) * scale))
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    left, top = cx - extent // 2, cy - extent // 2
    right, bottom = left + extent, top + extent
    # Constant zero fill keeps the crop square at image edges.
    x_crop = np.zeros((extent, extent), np.uint8)
    y_crop = np.zeros((extent, extent), np.uint8)
    sx1, sy1, sx2, sy2 = max(0, left), max(0, top), min(w, right), min(h, bottom)
    if sx2 <= sx1 or sy2 <= sy1:
        return np.zeros((side, side), np.float32), np.zeros((side, side), np.float32)
    dx1, dy1 = sx1 - left, sy1 - top
    x_crop[dy1:dy1 + sy2 - sy1, dx1:dx1 + sx2 - sx1] = image[sy1:sy2, sx1:sx2]
    y_crop[dy1:dy1 + sy2 - sy1, dx1:dx1 + sx2 - sx1] = mask[sy1:sy2, sx1:sx2]
    x_out = cv2.resize(x_crop, (side, side), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    y_out = cv2.resize(y_crop, (side, side), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    return (x_out - .5) / .5, y_out


def training_samples(root: Path, rows: list[dict], rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    row = rng.choice(rows)
    image, mask = read_pair(root, row)
    if mask.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        components = list(range(1, n))
        if components:
            component = rng.choice(components)
            x, y, w, h, _ = [int(v) for v in stats[component]]
            dx = rng.randint(-max(1, w // 3), max(1, w // 3))
            dy = rng.randint(-max(1, h // 3), max(1, h // 3))
            crop = crop_box(image, mask, (x + dx, y + dy, x + w + dx, y + h + dy))
        else:
            crop = crop_box(image, mask, (0, 0, image.shape[1], image.shape[0]))
    else:
        hh, ww = image.shape
        extent = min(hh, ww, 160)
        x = rng.randint(0, max(0, ww - extent)); y = rng.randint(0, max(0, hh - extent))
        crop = crop_box(image, mask, (x, y, x + extent, y + extent), scale=1.0)
    x, y = crop
    if rng.random() < .5:
        x, y = np.fliplr(x).copy(), np.fliplr(y).copy()
    # Small intensity changes only; preserve grayscale CT structure.
    if rng.random() < .5:
        x = np.clip(x * rng.uniform(.92, 1.08) + rng.uniform(-.04, .04), -1, 1)
    return x.astype(np.float32), y.astype(np.float32)


def train_unet(root: Path, e0_checkpoint: Path, out: Path, updates: int, batch: int, device: str) -> Path:
    payload = torch.load(e0_checkpoint, map_location="cpu", weights_only=True)
    if payload.get("architecture") != "unet" or payload.get("encoder") != "resnet18":
        raise ValueError("Checkpoint is not the expected E0 ResNet18 U-Net")
    model = UNet()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    train_rows = load_rows(root, "train")
    positive = [r for r in train_rows if int(r["mask_pixels"]) > 0]
    normal = [r for r in train_rows if int(r["mask_pixels"]) == 0]
    if not positive or not normal:
        raise ValueError("Need exact-match positive Stone train images and frozen Normal negatives")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates)
    rng = random.Random(2026); torch.manual_seed(2026)
    model.train()
    for step in range(updates):
        samples = [training_samples(root, positive if rng.random() < .8 else normal, rng) for _ in range(batch)]
        x = torch.from_numpy(np.stack([s[0] for s in samples]))[:, None].to(device)
        target = torch.from_numpy(np.stack([s[1] for s in samples])).long().to(device)
        logits = model(x)[:, [0, 3]]
        ce = F.cross_entropy(logits, target, weight=logits.new_tensor([1., 4.]))
        prob = logits.softmax(1)[:, 1]
        truth = target.float()
        dice = 1 - (2 * (prob * truth).sum((1, 2)) + 1) / (prob.sum((1, 2)) + truth.sum((1, 2)) + 1)
        loss = ce + dice.mean()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); scheduler.step()
        if (step + 1) % 100 == 0:
            print(f"unet update={step+1}/{updates} loss={float(loss.detach()):.4f}", flush=True)
    saved = out / "stone_crop_unet_e0init.pt"
    torch.save({"state_dict": model.cpu().state_dict(), "architecture": "E0 ResNet18 U-Net",
                "initial_checkpoint_sha256": __import__("hashlib").sha256(e0_checkpoint.read_bytes()).hexdigest(),
                "updates": updates, "seed": 2026}, saved)
    return saved


@torch.inference_mode()
def predict_e0(model: UNet, image: np.ndarray, device: str) -> np.ndarray:
    boxed, (left, top, nw, nh) = letterbox(image, 512)
    x = torch.from_numpy(((boxed.astype(np.float32) / 255 - .5) / .5))[None, None].to(device)
    logits = model(x)[0]
    # Match the deployed E0 class-conditioned Stone decoder: logit(Stone)+2 > logit(background).
    pred = (logits[3] + 2.0 > logits[0]).cpu().numpy().astype(np.uint8)
    pred = pred[top:top + nh, left:left + nw]
    return cv2.resize(pred, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST) > 0


@torch.inference_mode()
def predict_two_stage(detector: YOLO, model: UNet, image: np.ndarray, device: str) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    pil = Image.fromarray(image)
    yolo_device = int(str(device).removeprefix("cuda:")) if str(device).startswith("cuda:") else device
    result = detector.predict(pil, conf=.25, iou=.5, imgsz=640, device=yolo_device, verbose=False)[0]
    h, w = image.shape
    pred = np.zeros((h, w), np.float32)
    boxes: list[tuple[int, int, int, int]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return pred >= .5, boxes
    for coords in result.boxes.xyxy.detach().cpu().numpy():
        x1, y1, x2, y2 = [int(round(v)) for v in coords]
        x1, x2 = max(0, x1), min(w, x2); y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append((x1, y1, x2, y2))
        crop, _ = crop_box(image, np.zeros_like(image), (x1, y1, x2, y2), scale=2.0, side=256)
        tensor = torch.from_numpy(crop)[None, None].to(device)
        local = model(tensor)[:, [0, 3]].softmax(1)[0, 1].cpu().numpy()
        # Map probability crop back to its exact padded square before union.
        extent = max(80, int(max(x2 - x1, y2 - y1) * 2.0))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        left, top = cx - extent // 2, cy - extent // 2
        full = cv2.resize(local, (extent, extent), interpolation=cv2.INTER_LINEAR)
        sx1, sy1, sx2, sy2 = max(0, left), max(0, top), min(w, left + extent), min(h, top + extent)
        if sx2 > sx1 and sy2 > sy1:
            region = cv2.resize(full[sy1 - top:sy2 - top, sx1 - left:sx2 - left],
                                (sx2 - sx1, sy2 - sy1), interpolation=cv2.INTER_LINEAR)
            pred[sy1:sy2, sx1:sx2] = np.maximum(pred[sy1:sy2, sx1:sx2], region)
    return pred >= .5, boxes


def localized_component_counts(truth: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> tuple[int, int]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(truth.astype(np.uint8), connectivity=8)
    components = [stats[i] for i in range(1, count)]
    recalled = 0
    for x, y, w, h, _ in components:
        gt = (int(x), int(y), int(x + w), int(y + h))
        area_gt = max(1, w * h)
        for px1, py1, px2, py2 in boxes:
            iw = max(0, min(gt[2], px2) - max(gt[0], px1))
            ih = max(0, min(gt[3], py2) - max(gt[1], py1))
            inter = iw * ih
            union = area_gt + max(1, (px2 - px1) * (py2 - py1)) - inter
            if inter and inter / union >= .1:
                recalled += 1
                break
    return recalled, len(components)


def evaluate(root: Path, e0: UNet, detector: YOLO, crop_model: UNet, device: str, out: Path) -> dict:
    rows = load_rows(root, "val")
    records = []
    for i, row in enumerate(rows, 1):
        image, truth = read_pair(root, row); truth = truth.astype(bool)
        baseline = predict_e0(e0, image, device)
        candidate, boxes = predict_two_stage(detector, crop_model, image, device)
        recalled_components, truth_components = localized_component_counts(truth, boxes)
        for name, pred in (("e0", baseline), ("yolo11_unet_crop", candidate)):
            tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
            n, _ = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
            fpn, _ = cv2.connectedComponents((pred & ~truth).astype(np.uint8), connectivity=8)
            records.append({"model": name, "source": row["source"], "group_id": row["group_id"],
                            "class": "Stone" if truth.any() else "Normal", "truth_pixels": int(truth.sum()),
                            "tp": tp, "fp": fp, "fn": fn, "dice": 2 * tp / max(1, 2 * tp + fp + fn),
                            "iou": tp / max(1, tp + fp + fn), "pixel_precision": tp / max(1, tp + fp),
                            "detected": int(tp > 0), "predicted_components": n - 1,
                            "false_positive_components": fpn - 1, "yolo_boxes": len(boxes) if name != "e0" else "",
                            "localized_components": recalled_components if name != "e0" else "",
                            "truth_components": truth_components if name != "e0" else ""})
        if i % 20 == 0: print(f"evaluated {i}/{len(rows)}", flush=True)
    with (out / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    summaries = {}
    for name in ("e0", "yolo11_unet_crop"):
        subset = [r for r in records if r["model"] == name]
        pos = [r for r in subset if r["truth_pixels"] > 0]
        normals = [r for r in subset if r["truth_pixels"] == 0]
        tp, fp, fn = (sum(r[k] for r in subset) for k in ("tp", "fp", "fn"))
        summaries[name] = {"positive_cases": len(pos),
                           "mean_positive_dice": float(np.mean([r["dice"] for r in pos])) if pos else None,
                           "mean_positive_iou": float(np.mean([r["iou"] for r in pos])) if pos else None,
                           "stone_sensitivity": sum(r["detected"] for r in pos) / max(1, len(pos)),
                           "pixel_precision": tp / max(1, tp + fp), "false_positive_pixels": fp,
                           "false_positive_components": sum(r["false_positive_components"] for r in subset),
                           "localized_components": sum(int(r["localized_components"] or 0) for r in subset),
                           "truth_components": sum(int(r["truth_components"] or 0) for r in subset),
                           "component_localization_recall_iou_0_1":
                               sum(int(r["localized_components"] or 0) for r in subset) /
                               max(1, sum(int(r["truth_components"] or 0) for r in subset)),
                           "normal_false_positive_pixels": sum(r["fp"] for r in normals),
                           "normal_images_with_false_positive": sum(r["fp"] > 0 for r in normals)}
    report = {"models": summaries, "validation_only": True, "sealed_test_used": False,
              "groups_are_patient_ids": False, "reference_status": "KSSD external references; unverified here",
              "e0_decoder": "deployed class-conditioned rule: Stone logit + 2.0 > background logit",
              "detector_confidence": .25, "probability_threshold": .5, "group_bootstrap": group_bootstrap(records)}
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def group_bootstrap(records: list[dict], repeats: int = 2000) -> dict:
    by_group: dict[str, list[tuple[float, float]]] = {}
    lookup = {(r["source"], r["model"]): r for r in records}
    for row in records:
        if row["model"] != "e0" or row["truth_pixels"] <= 0:
            continue
        candidate = lookup[(row["source"], "yolo11_unet_crop")]
        by_group.setdefault(row["group_id"], []).append((row["dice"], candidate["dice"]))
    groups = list(by_group)
    if len(groups) < 2:
        return {"groups": len(groups), "delta_mean_dice_95pct": None}
    rng = np.random.default_rng(2026); deltas = []
    for _ in range(repeats):
        draw = rng.integers(0, len(groups), len(groups))
        pairs = [pair for idx in draw for pair in by_group[groups[idx]]]
        deltas.append(float(np.mean([b - a for a, b in pairs])))
    return {"groups": len(groups), "resamples": repeats,
            "delta_mean_dice_95pct": np.quantile(deltas, [.025, .975]).tolist(),
            "group_ids_are_patient_ids": False}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True); p.add_argument("--e0", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--device", default="0")
    p.add_argument("--detector-epochs", type=int, default=60); p.add_argument("--updates", type=int, default=800)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--detector-weights", type=Path,
                   help="Use an existing detector checkpoint; combine with --resume-detector to continue training")
    p.add_argument("--resume-detector", action="store_true")
    p.add_argument("--crop-checkpoint", type=Path,
                   help="Load a completed crop U-Net checkpoint and skip its training")
    args = p.parse_args()
    if args.out.exists(): p.error("Output must be a new directory")
    if not torch.cuda.is_available(): p.error("CUDA GPU required; refusing CPU-only long run")
    torch_device = torch.device(f"cuda:{args.device}" if str(args.device).isdigit() else args.device)
    args.out.mkdir(parents=True)
    detector_box_counts = rebuild_detector_boxes(args.data)
    (args.data / "data.yaml").write_text(
        f"path: {args.data.resolve().as_posix()}\ntrain: train/images\nval: val/images\nnames:\n  0: stone\n",
        encoding="utf-8")
    if args.resume_detector and args.detector_weights is None:
        p.error("--resume-detector requires --detector-weights from a prior run")
    if args.detector_weights is not None:
        detector = YOLO(str(args.detector_weights))
        if args.resume_detector:
            detector.train(resume=True, device=args.device)
        detector_path = args.detector_weights
    else:
        detector = YOLO("yolo11n.pt")
        detector.train(data=str(args.data / "data.yaml"), epochs=args.detector_epochs, imgsz=640,
                       batch=16, device=args.device, workers=2, patience=15, seed=2026,
                       project=str(args.out), name="yolo11n_detector", exist_ok=False,
                       hsv_h=0.0, hsv_s=0.0, hsv_v=0.05, degrees=5, translate=0.04,
                       scale=0.15, fliplr=0.5, flipud=0.0, mosaic=0.0, mixup=0.0,
                       copy_paste=0.0, close_mosaic=0)
        detector_path = args.out / "yolo11n_detector" / "weights" / "best.pt"
    detector = YOLO(str(detector_path))
    crop_model = UNet()
    if args.crop_checkpoint is not None:
        crop_model.load_state_dict(torch.load(args.crop_checkpoint, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    else:
        crop_model.load_state_dict(torch.load(args.e0, map_location="cpu", weights_only=True)["state_dict"], strict=True)
        crop_path = train_unet(args.data, args.e0, args.out, args.updates, args.batch, torch_device)
        crop_model.load_state_dict(torch.load(crop_path, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    crop_model.to(torch_device).eval()
    e0 = UNet(); e0.load_state_dict(torch.load(args.e0, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    e0.to(torch_device).eval()
    report = evaluate(args.data, e0, detector, crop_model, torch_device, args.out)
    report["yolo_ground_truth_component_boxes"] = detector_box_counts
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__": main()
