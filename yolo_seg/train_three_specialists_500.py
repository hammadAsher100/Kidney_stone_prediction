"""Fine-tune three E0-initialized binary U-Net specialists on the balanced 500 cohort."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.models import resnet18


CLASSES = ("Normal", "Cyst", "Tumor", "Stone")
CLASS_IDS = {name: i for i, name in enumerate(CLASSES)}
CLASS_WEIGHTS = {
    "dataset_normal": 1.0,
    "kssd2025_external_reference_unverified": 0.75,
    "rcc_aid_external_reference_unverified": 0.75,
    "frozen_validation_reference": 0.5,
    "high_proxy": 0.65,
    "existing_qc_proxy": 0.50,
    "unverified_reference": 0.50,
    "teacher_proxy": 0.35,
    "unverified_yolo": 0.25,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rows_from_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def letterbox(image: Image.Image, side: int, *, mask: bool = False) -> Image.Image:
    w, h = image.size
    if w < 1 or h < 1:
        raise ValueError("Empty image")
    scale = side / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (side - nw) // 2, (side - nh) // 2
    sampling = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(image.resize((nw, nh), sampling), (left, top))
    return canvas


class Cohort:
    def __init__(self, root: Path, side: int, seed: int) -> None:
        self.root, self.side, self.seed = root, side, seed
        self.rows = rows_from_csv(root / "manifest.csv")
        if not self.rows or any(r["split"] not in {"train", "val"} for r in self.rows):
            raise ValueError("Cohort must contain only frozen train and validation rows")
        groups = {split: {r["group_id"] for r in self.rows if r["split"] == split}
                  for split in ("train", "val")}
        if groups["train"] & groups["val"]:
            raise ValueError("Training and validation groups overlap")
        hashes = [r["pixel_sha256"] for r in self.rows]
        if len(hashes) != len(set(hashes)):
            raise ValueError("Duplicate decoded image hashes in cohort")
        self.train = [r for r in self.rows if r["split"] == "train"]
        self.val = [r for r in self.rows if r["split"] == "val"]
        if len(self.train) < 1789 or len(self.val) != 78:
            raise ValueError(f"Expected at least 1,789 train and exactly 78 frozen validation rows, received {len(self.train)}/{len(self.val)}")
        self.root = root.resolve()
        for row in self.rows:
            if row["class"] not in CLASS_IDS or row.get("confidence_tier") not in CLASS_WEIGHTS:
                raise ValueError(f"Unknown class or confidence tier for {row['source']}")
            for field in ("image", "mask"):
                path = (self.root / row[field]).resolve()
                if not path.is_relative_to(self.root) or not path.is_file():
                    raise ValueError(f"Missing or unsafe {field} path for {row['source']}")
        self.positive_rows = {name: [] for name in CLASSES[1:]}
        self.negative_rows = {name: [] for name in CLASSES[1:]}
        for row in self.train:
            annotated = set(filter(None, row.get("annotated_classes", "").split(";")))
            if not annotated:
                raise ValueError(f"Missing partial-label coverage metadata for {row['source']}")
            with Image.open(self.root / row["mask"]) as source:
                labels = np.asarray(source.convert("L"))
            if not set(np.unique(labels).tolist()).issubset({0, 1, 2, 3}):
                raise ValueError(f"Invalid mask IDs in {row['source']}")
            for name in CLASSES[1:]:
                # A missing source class is an unknown target, not an empty-mask
                # negative. Train only where the source explicitly covers it.
                if name not in annotated:
                    continue
                pool = self.positive_rows if np.any(labels == CLASS_IDS[name]) else self.negative_rows
                pool[name].append(row)
        counts = {name: len(self.positive_rows[name]) for name in CLASSES[1:]}
        if counts != {"Cyst": 500, "Tumor": 500, "Stone": 500}:
            raise ValueError(f"Unexpected mask-positive training counts: {counts}")

    def load(self, row: dict[str, str], class_id: int, *, augment: bool) -> tuple[torch.Tensor, torch.Tensor, float]:
        with Image.open(self.root / row["image"]) as src:
            image = ImageOps.exif_transpose(src).convert("L")
        with Image.open(self.root / row["mask"]) as src:
            mask = ImageOps.exif_transpose(src).convert("L")
        if image.size != mask.size:
            raise ValueError(f"Image/mask dimensions differ: {row['source']}")
        labels = np.asarray(mask)
        if not set(np.unique(labels).tolist()).issubset({0, 1, 2, 3}):
            raise ValueError(f"Mask contains invalid class IDs: {row['source']}")
        target = Image.fromarray((labels == class_id).astype(np.uint8) * 255)
        image, target = letterbox(image, self.side), letterbox(target, self.side, mask=True)
        if augment:
            rng = random
            if rng.random() < 0.5:
                image, target = ImageOps.mirror(image), ImageOps.mirror(target)
            angle = rng.uniform(-7.0, 7.0)
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
            target = target.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
            if rng.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.9, 1.1))
                image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.1))
        x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy())[None] / 255.0
        x = (x - 0.5) / 0.5
        y = torch.from_numpy((np.asarray(target).copy() > 127).astype(np.int64))
        return x, y, CLASS_WEIGHTS[row["confidence_tier"]]


def make_branch(e0_payload: dict, class_id: int, device: torch.device) -> nn.Module:
    from kidney_ct.networks import UNet

    model = UNet(int(e0_payload["base_channels"]), e0_payload["encoder"])
    state = e0_payload["state_dict"]
    model.head = nn.Conv2d(model.head.in_channels, 2, kernel_size=1)
    compatible = {k: v for k, v in state.items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    if unexpected or set(missing) != {"head.weight", "head.bias"}:
        raise ValueError(f"E0 architecture mismatch: missing={missing}, unexpected={unexpected}")
    with torch.no_grad():
        model.head.weight[0].copy_(state["head.weight"][0])
        model.head.bias[0].copy_(state["head.bias"][0])
        model.head.weight[1].copy_(state["head.weight"][class_id])
        model.head.bias[1].copy_(state["head.bias"][class_id])
    return model.to(device)


def draw_batch(cohort: Cohort, class_id: int, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    name = CLASSES[class_id]
    positive = cohort.positive_rows[name]
    negative = cohort.negative_rows[name]
    if len(positive) != 500 or not negative:
        raise ValueError(f"Class branch does not have the expected train-only mask pool: {name}")
    npos = batch_size // 2
    picked = random.choices(positive, k=npos) + random.choices(negative, k=batch_size - npos)
    random.shuffle(picked)
    samples = [cohort.load(row, class_id, augment=True) for row in picked]
    return (torch.stack([s[0] for s in samples]), torch.stack([s[1] for s in samples]),
            torch.tensor([s[2] for s in samples], dtype=torch.float32))


def loss_fn(logits: torch.Tensor, truth: torch.Tensor, sample_weights: torch.Tensor,
            foreground_weight: float, *, boundary_weight: float = 1.0) -> torch.Tensor:
    """Weighted Dice/CE with optional lower trust on a narrow pseudo-mask edge band.

    boundary_weight=1 reproduces the original objective. Values below one reduce
    edge-pixel contribution while keeping the interior and all pixels in the Dice
    denominator represented. This models boundary uncertainty; it cannot repair a
    missing lesion or a lesion placed in the wrong location.
    """
    if not 0.0 < boundary_weight <= 1.0:
        raise ValueError("boundary_weight must be in (0, 1]")
    logits = logits.float()
    weights = logits.new_tensor([1.0, foreground_weight])
    pixel_loss = F.cross_entropy(logits, truth, weight=weights, reduction="none")
    if boundary_weight < 1.0:
        foreground = (truth == 1).float().unsqueeze(1)
        dilated = F.max_pool2d(foreground, kernel_size=3, stride=1, padding=1)
        eroded = 1.0 - F.max_pool2d(1.0 - foreground, kernel_size=3, stride=1, padding=1)
        boundary = (dilated - eroded).clamp_(0.0, 1.0)[:, 0]
        pixel_weights = 1.0 - (1.0 - boundary_weight) * boundary
        ce = (pixel_loss * pixel_weights).sum((1, 2)) / pixel_weights.sum((1, 2)).clamp_min(1.0)
    else:
        pixel_weights = torch.ones_like(pixel_loss)
        ce = pixel_loss.mean((1, 2))
    prob = logits.softmax(1)[:, 1]
    actual = truth == 1
    tp = (prob * actual * pixel_weights).sum((1, 2))
    dice = 1.0 - (2 * tp + 1.0) / ((prob * pixel_weights).sum((1, 2)) +
                                    (actual * pixel_weights).sum((1, 2)) + 1.0)
    per_sample = ce + dice
    return (per_sample * sample_weights).sum() / sample_weights.sum().clamp_min(1e-6)


def save_atomic(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temp)
    temp.replace(path)


def train_branch(cohort: Cohort, target: str, e0_payload: dict, out: Path,
                 updates: int, batch_size: int, side: int, seed: int, device: torch.device,
                 boundary_weight: float) -> Path:
    class_id = CLASS_IDS[target]
    branch_dir = out / target.lower()
    branch_dir.mkdir(parents=True, exist_ok=True)
    final = branch_dir / "final.pt"
    if final.is_file():
        return final
    model = make_branch(e0_payload, class_id, device)
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([
        {"params": body_params, "lr": 1e-5},
        {"params": head_params, "lr": 3e-5},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    state_file = branch_dir / "resume.pt"
    start = 0
    if state_file.is_file():
        state = torch.load(state_file, map_location=device, weights_only=False)
        if (state["target"] != target or state["total_updates"] != updates or
                state.get("boundary_weight", 1.0) != boundary_weight):
            raise ValueError("Existing resume state belongs to a different experiment")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start = int(state["step"])
        history = state["history"]
    model.train()
    foreground_weight = 3.0 if target == "Stone" else 2.0
    for step in range(start, updates):
        x, y, sample_weights = draw_batch(cohort, class_id, batch_size)
        x, y, sample_weights = x.to(device, non_blocking=True), y.to(device, non_blocking=True), sample_weights.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
            loss = loss_fn(logits, y, sample_weights, foreground_weight,
                           boundary_weight=boundary_weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if (step + 1) % 100 == 0 or step + 1 == updates:
            history.append({"step": step + 1, "loss": float(loss.detach().cpu()),
                            "lr_body": optimizer.param_groups[0]["lr"],
                            "lr_head": optimizer.param_groups[1]["lr"]})
            save_atomic(state_file, {"target": target, "total_updates": updates, "step": step + 1,
                                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                                     "boundary_weight": boundary_weight,
                                     "history": history, "seed": seed})
            print(f"{target}: update {step+1}/{updates}, loss={history[-1]['loss']:.5f}", flush=True)
    payload = {"architecture": "project_unet_binary", "source_checkpoint": "deployed_E0",
               "target_class": target, "target_class_id": class_id,
               "base_channels": int(e0_payload["base_channels"]), "encoder": e0_payload["encoder"],
               "image_size": side, "updates": updates, "batch_size": batch_size,
               "optimizer": "AdamW", "body_lr": 1e-5, "head_lr": 3e-5,
               "weight_decay": 1e-4, "scheduler": "CosineAnnealingLR",
               "loss": "confidence-weighted cross-entropy plus foreground Dice with boundary-band weighting",
               "boundary_weight": boundary_weight,
               "confidence_tiers": CLASS_WEIGHTS, "state_dict": model.cpu().state_dict(), "history": history,
               "seed": seed, "medical_verification": False}
    save_atomic(final, payload)
    state_file.unlink(missing_ok=True)
    with (branch_dir / "history.json").open("w", encoding="utf-8") as stream:
        json.dump(history, stream, indent=2)
    return final


def classifier_and_baseline(runtime_root: Path, device: torch.device):
    from kidney_ct.networks import UNet
    app = runtime_root / "app/assets/runtime"
    classifier_payload = torch.load(app / "classifier/best_checkpoint.pt", map_location="cpu", weights_only=True)
    clf = resnet18(weights=None)
    clf.fc = nn.Linear(clf.fc.in_features, 4)
    clf.load_state_dict(classifier_payload["state_dict"])
    clf.eval().to(device)
    cp = classifier_payload["preprocessing"]
    classifier_transform = transforms.Compose([
        transforms.Resize(cp["resize_size"], interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(cp["image_size"]), transforms.ToTensor(),
        transforms.Normalize(cp["mean"], cp["std"]),
    ])
    e0_payload = torch.load(app / "segmenter/best_checkpoint.pt", map_location="cpu", weights_only=True)
    baseline = UNet(int(e0_payload["base_channels"]), e0_payload["encoder"])
    baseline.load_state_dict(e0_payload["state_dict"])
    baseline.eval().to(device)
    deployment = json.loads((app / "deployment.json").read_text(encoding="utf-8"))
    if deployment["checkpoint_sha256"] != sha256(app / "segmenter/best_checkpoint.pt"):
        raise ValueError("E0/deployment checkpoint hash mismatch")
    if deployment["classifier_sha256"] != sha256(app / "classifier/best_checkpoint.pt"):
        raise ValueError("Frozen classifier hash mismatch")
    return clf, classifier_transform, baseline, e0_payload, deployment["offsets"]


def restore(binary: np.ndarray, size: tuple[int, int], side: int) -> np.ndarray:
    w, h = size
    scale = side / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (side - nw) // 2, (side - nh) // 2
    crop = Image.fromarray(binary.astype(np.uint8) * 255).crop((left, top, left + nw, top + nh))
    return (np.asarray(crop.resize((w, h), Image.Resampling.NEAREST)) > 127)


@torch.inference_mode()
def predict_for_row(cohort: Cohort, row: dict[str, str], model: nn.Module, clf: nn.Module,
                    classifier_transform, target: str, offsets: list[float], side: int,
                    device: torch.device, baseline: bool) -> tuple[np.ndarray, int]:
    with Image.open(cohort.root / row["image"]) as src:
        image = ImageOps.exif_transpose(src).convert("L")
    with Image.open(cohort.root / row["mask"]) as src:
        truth = np.asarray(ImageOps.exif_transpose(src).convert("L")).copy()
    rgb = image.convert("RGB")
    pred_class = int(clf(classifier_transform(rgb).unsqueeze(0).to(device)).argmax(1).item())
    class_id = CLASS_IDS[target]
    if pred_class != class_id:
        return np.zeros(truth.shape, dtype=bool), pred_class
    x = torch.from_numpy(np.asarray(letterbox(image, side), dtype=np.float32).copy())[None, None].to(device)
    x = (x / 255.0 - 0.5) / 0.5
    logits = model(x)[0]
    if baseline:
        chosen = (logits[class_id] + float(offsets[class_id])) > (logits[0] + float(offsets[0]))
    else:
        chosen = (logits[1] + float(offsets[class_id])) > (logits[0] + float(offsets[0]))
    restored = restore(chosen.cpu().numpy(), image.size, side)
    return restored, pred_class


def score(pred: np.ndarray, truth: np.ndarray) -> dict:
    actual = truth.astype(bool)
    tp = int(np.count_nonzero(pred & actual))
    fp = int(np.count_nonzero(pred & ~actual))
    fn = int(np.count_nonzero(~pred & actual))
    return {"tp": tp, "fp": fp, "fn": fn,
            "dice": 2 * tp / max(1, 2 * tp + fp + fn),
            "iou": tp / max(1, tp + fp + fn),
            "detected": bool(tp), "truth_pixels": int(actual.sum()),
            "predicted_pixels": int(pred.sum())}


def evaluate_branch(cohort: Cohort, target: str, model: nn.Module, clf: nn.Module,
                    classifier_transform, baseline: nn.Module, offsets: list[float],
                    side: int, device: torch.device, out: Path) -> dict:
    class_id = CLASS_IDS[target]
    rows = []
    for row in cohort.val:
        annotated = set(filter(None, row.get("annotated_classes", "").split(";")))
        if target not in annotated:
            continue
        branch_pred, pred_class = predict_for_row(cohort, row, model, clf, classifier_transform,
                                                  target, offsets, side, device, False)
        baseline_pred, _ = predict_for_row(cohort, row, baseline, clf, classifier_transform,
                                           target, offsets, side, device, True)
        with Image.open(cohort.root / row["mask"]) as src:
            truth = np.asarray(ImageOps.exif_transpose(src).convert("L")) == class_id
        b, e = score(branch_pred, truth), score(baseline_pred, truth)
        rows.append({"source": row["source"], "group_id": row["group_id"],
                     "image_class": row["class"], "predicted_class": CLASSES[pred_class],
                     **{f"specialist_{k}": v for k, v in b.items()},
                     **{f"e0_{k}": v for k, v in e.items()}})
    fields = list(rows[0])
    with (out / f"{target.lower()}_per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    positives = [r for r in rows if r["image_class"] == target]
    normal = [r for r in rows if r["image_class"] == "Normal"]
    result = {}
    for label, subset in (("specialist", rows), ("e0", rows)):
        key = f"{label}_"
        tp, fp, fn = (sum(int(r[key + x]) for r in subset) for x in ("tp", "fp", "fn"))
        pos = [r for r in positives]
        result[label] = {
            "positive_cases": len(pos),
            "positive_mean_dice": float(np.mean([r[key + "dice"] for r in pos])) if pos else None,
            "positive_mean_iou": float(np.mean([r[key + "iou"] for r in pos])) if pos else None,
            "detection_sensitivity": sum(bool(r[key + "detected"]) for r in pos) / max(1, len(pos)),
            "pooled_dice": 2 * tp / max(1, 2 * tp + fp + fn),
            "pixel_precision": tp / max(1, tp + fp),
            "false_positive_pixels": fp,
            "normal_false_positive_pixels": sum(int(r[key + "fp"]) for r in normal),
            "normal_cases_with_fp": sum(int(r[key + "fp"]) > 0 for r in normal),
        }
    result["delta_positive_mean_dice"] = result["specialist"]["positive_mean_dice"] - result["e0"]["positive_mean_dice"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--boundary-weight", type=float, default=0.5,
                        help="Relative loss weight for a 3x3 pseudo-mask boundary band (1 disables weighting)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        print(f"Resuming or reusing existing output directory: {args.out}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.updates < 1 or args.batch_size < 2 or args.batch_size % 2 or args.image_size != 512 or
            not 0 < args.boundary_weight <= 1):
        parser.error("Use positive updates, even batch size, E0 512-pixel input, and boundary weight in (0,1]")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This experiment requires the requested Colab CUDA GPU")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    sys.path.insert(0, str(args.runtime_root / "src"))
    cohort = Cohort(args.data.resolve(), args.image_size, args.seed)
    clf, clf_transform, baseline, e0_payload, offsets = classifier_and_baseline(args.runtime_root, device)
    report = {"data_manifest_sha256": sha256(args.data / "manifest.csv"),
              "e0_sha256": sha256(args.runtime_root / "app/assets/runtime/segmenter/best_checkpoint.pt"),
              "classifier_sha256": sha256(args.runtime_root / "app/assets/runtime/classifier/best_checkpoint.pt"),
              "split": "frozen train/val only", "sealed_test_used": False,
              "classifier_frozen": True, "input_size": args.image_size, "updates_each": args.updates,
              "batch_size": args.batch_size, "optimizer": "AdamW, weight_decay=1e-4",
              "scheduler": "CosineAnnealingLR", "lr_body": 1e-5, "lr_head": 3e-5,
              "loss": "confidence-weighted CE + weighted Dice; 3x3 boundary band weight " + str(args.boundary_weight),
              "cohort": {"training_images": len(cohort.train), "frozen_validation_images": len(cohort.val),
                         "mask_positive_images": {name: len(cohort.positive_rows[name]) for name in CLASSES[1:]},
                         "groups_are_patient_ids": False},
              "reference_limit": "automatic/source-derived masks; not independent medical ground truth",
              "branches": {}}
    for target in ("Cyst", "Tumor", "Stone"):
        start = time.time()
        checkpoint = train_branch(cohort, target, e0_payload, args.out, args.updates,
                                  args.batch_size, args.image_size, args.seed, device,
                                  args.boundary_weight)
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        model = make_branch(e0_payload, CLASS_IDS[target], device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        result = evaluate_branch(cohort, target, model, clf, clf_transform, baseline,
                                 offsets, args.image_size, device, args.out)
        result["checkpoint_sha256"] = sha256(checkpoint)
        result["seconds_including_evaluation"] = round(time.time() - start, 2)
        report["branches"][target] = result
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({target: result}, indent=2), flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
