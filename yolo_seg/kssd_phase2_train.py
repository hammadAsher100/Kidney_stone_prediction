"""Train or sanity-check an E0-initialized binary Stone U-Net on KSSD train data.

Inputs and outputs are local-only. The frozen split is checked before any
training image or mask is consumed; this tool never reads test references.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from kssd_phase1 import EXPECTED_SPLIT_SHA256, read_split, sha256
from kidney_ct.inference import load_unet
from kidney_ct.preprocessing import Letterbox
from kidney_ct.segmentation import restore_mask

LOG = logging.getLogger("kssd_phase2_train")


def rows_from_manifest(manifest: Path, project_data: Path, split: str = "train") -> tuple[list[dict], str]:
    """Require KSSD Stone positives and frozen project Normal negatives from train only."""
    frozen_rows = read_split(project_data / "metadata" / "splits.csv")
    frozen = {row["relative_path"]: row for row in frozen_rows}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == split]
    selected: list[dict] = []
    for row in rows:
        source = row["source"]
        project = frozen.get(source)
        if project is None or project["split"] != "train" or not (
            project["is_duplicate_excluded"].casefold() != "true"
            and project["exclusion_reason"].casefold() in {"", "none"}
        ):
            raise ValueError(f"Non-training or excluded source present in training manifest: {source}")
        if row["class"] == "Stone":
            if "KSSD2025" not in row["reference"] or int(row["mask_pixels"]) <= 0:
                raise ValueError(f"Stone training source is not a positive KSSD raster: {source}")
        elif row["class"] == "Normal":
            if int(row["mask_pixels"]) != 0:
                raise ValueError(f"Normal negative has a nonempty mask: {source}")
        else:
            continue
        selected.append({**row, "group_id": project["group_id"]})
    if not selected or not any(row["class"] == "Stone" for row in selected) or not any(
        row["class"] == "Normal" for row in selected
    ):
        raise ValueError("Training needs KSSD Stone positives and Normal negatives.")
    return selected, sha256(manifest)


def make_binary_model(e0_path: Path, device: torch.device) -> nn.Module:
    """Copy E0's background and Stone channels into a fixed two-class head."""
    from kidney_ct.inference import load_unet

    segmenter = load_unet(e0_path)
    model = segmenter.model
    initial = model.head
    binary = nn.Conv2d(initial.in_channels, 2, 1)
    with torch.no_grad():
        binary.weight[0].copy_(initial.weight[0])
        binary.bias[0].copy_(initial.bias[0])
        binary.weight[1].copy_(initial.weight[3])
        binary.bias[1].copy_(initial.bias[3])
    model.head = binary
    return model.to(device)


def read_pair(root: Path, row: dict) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(root / row["image"]) as image:
        image = ImageOps.exif_transpose(image).convert("L")
        pixels = np.asarray(image, dtype=np.uint8).copy()
    with Image.open(root / row["mask"]) as source:
        raw = np.asarray(source.convert("L"), dtype=np.uint8).copy()
    if raw.shape != pixels.shape:
        raise ValueError(f"Image/mask geometry mismatch: {row['source']}")
    mask = raw > 127
    if row["class"] == "Stone" and not mask.any():
        raise ValueError(f"KSSD Stone mask lost foreground at the >127 rule: {row['source']}")
    if row["class"] == "Normal" and mask.any():
        raise ValueError(f"Normal source unexpectedly contains foreground: {row['source']}")
    return pixels, mask


def select_ten(positives: list[dict], seed: int) -> list[dict]:
    """Choose 10 positive masks from distinct frozen duplicate groups reproducibly."""
    ordered = sorted(positives, key=lambda row: hashlib.sha256(
        f"{seed}:{row['group_id']}:{row['source']}".encode()).hexdigest())
    chosen, groups = [], set()
    for row in ordered:
        if row["group_id"] in groups:
            continue
        chosen.append(row)
        groups.add(row["group_id"])
        if len(chosen) == 10:
            return chosen
    raise ValueError(f"Need 10 distinct training duplicate groups, found {len(chosen)}")


def crop_centered(image: np.ndarray, mask: np.ndarray, side: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic-size crop around one foreground component or a Normal hard negative."""
    height, width = image.shape
    if mask.any():
        from scipy import ndimage
        labels, count = ndimage.label(mask)
        component_id = rng.randint(1, count)
        ys, xs = np.nonzero(labels == component_id)
        box_w, box_h = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        extent = min(max(80, 2 * max(box_w, box_h)), max(height, width))
        center_x, center_y = int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2)
    else:
        extent = min(160, height, width)
        center_x, center_y = rng.randrange(width), rng.randrange(height)
    left, top = center_x - extent // 2, center_y - extent // 2
    square = np.zeros((extent, extent), np.uint8)
    target = np.zeros((extent, extent), np.uint8)
    sx1, sy1, sx2, sy2 = max(0, left), max(0, top), min(width, left + extent), min(height, top + extent)
    if sx2 > sx1 and sy2 > sy1:
        dx, dy = sx1 - left, sy1 - top
        square[dy:dy + sy2 - sy1, dx:dx + sx2 - sx1] = image[sy1:sy2, sx1:sx2]
        target[dy:dy + sy2 - sy1, dx:dx + sx2 - sx1] = mask[sy1:sy2, sx1:sx2]
    square_image = Image.fromarray(square).resize((side, side), Image.Resampling.BILINEAR)
    target_image = Image.fromarray(target).resize((side, side), Image.Resampling.NEAREST)
    return np.asarray(square_image), np.asarray(target_image) > 0


def make_tensor_pair(root: Path, row: dict, mode: str, side: int, rng: random.Random,
                     training: bool) -> tuple[torch.Tensor, torch.Tensor]:
    image, mask = read_pair(root, row)
    if mode == "crop":
        image, mask = crop_centered(image, mask, side, rng)
    else:
        box = Letterbox(side, 0)
        image = np.asarray(box(Image.fromarray(image)), dtype=np.uint8)
        mask = np.asarray(box.mask(Image.fromarray(mask.astype(np.uint8) * 255))) > 0
    if training:
        if rng.random() < 0.5:
            image, mask = np.fliplr(image).copy(), np.fliplr(mask).copy()
        if rng.random() < 0.5:
            aug = Image.fromarray(image)
            aug = ImageEnhance.Brightness(aug).enhance(rng.uniform(0.92, 1.08))
            aug = ImageEnhance.Contrast(aug).enhance(rng.uniform(0.92, 1.08))
            image = np.asarray(aug, dtype=np.uint8)
    x = torch.from_numpy(image.astype(np.float32) / 127.5 - 1.0)[None]
    y = torch.from_numpy(mask.astype(np.int64))
    return x, y


def forward_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = model(x)
    if logits.shape[1] != 2 or logits.shape[-2:] != y.shape[-2:]:
        raise ValueError(f"Binary head or mask geometry mismatch: logits={tuple(logits.shape)}, y={tuple(y.shape)}")
    ce = F.cross_entropy(logits, y, weight=logits.new_tensor([1.0, 4.0]))
    probability, truth = logits.softmax(1)[:, 1], (y == 1).float()
    dice_loss = 1 - (2 * (probability * truth).sum((1, 2)) + 1) / (
        probability.sum((1, 2)) + truth.sum((1, 2)) + 1)
    return ce + dice_loss.mean()


@torch.inference_mode()
def train_dice(model: nn.Module, root: Path, rows: list[dict], side: int, device: torch.device,
               seed: int) -> dict:
    """Score the 10-image overfit subset at original resolution with argmax decoding."""
    model.eval()
    records = []
    box = Letterbox(side, 0)
    for index, row in enumerate(rows):
        image, truth = read_pair(root, row)
        boxed = box(Image.fromarray(image))
        tensor = torch.from_numpy(np.asarray(boxed, dtype=np.float32) / 127.5 - 1.0)[None, None].to(device)
        prediction = model(tensor)[0].argmax(0)
        restored = restore_mask(prediction, box, (image.shape[1], image.shape[0]))
        predicted = np.asarray(restored) == 1
        tp = int(np.count_nonzero(predicted & truth))
        denominator = int(predicted.sum()) + int(truth.sum())
        records.append({"source": row["source"], "group_id": row["group_id"],
                        "dice": 2 * tp / denominator if denominator else 1.0,
                        "truth_pixels": int(truth.sum()), "prediction_pixels": int(predicted.sum())})
    return {"images": len(records), "mean_train_dice": float(np.mean([row["dice"] for row in records])),
            "per_image": records, "decoder": "binary argmax; no tuned threshold"}


def run(args: argparse.Namespace) -> dict:
    if args.out.exists():
        raise FileExistsError(f"Output must be a new versioned directory: {args.out}")
    if args.device != "cpu" and (not torch.cuda.is_available() or not args.device.startswith("cuda")):
        raise RuntimeError(f"Requested training device is unavailable: {args.device}")
    frozen = read_split(args.project_data / "metadata" / "splits.csv")
    manifest_rows, manifest_hash = rows_from_manifest(args.manifest, args.project_data)
    positives = [row for row in manifest_rows if row["class"] == "Stone"]
    negatives = [row for row in manifest_rows if row["class"] == "Normal"]
    if args.mode == "overfit":
        selected = select_ten(positives, args.seed)
        side = args.side
    else:
        if not args.overfit_report or not args.overfit_report.is_file():
            raise ValueError("Full training requires the passing 10-image overfit report.")
        overfit = json.loads(args.overfit_report.read_text(encoding="utf-8"))
        check = overfit.get("overfit_check", {})
        if (not overfit.get("overfit_gate_passed") or check.get("mean_train_dice", 0) < 0.90
                or check.get("images") != 10):
            raise ValueError("Overfit gate failed; fix the pipeline before full training.")
        selected = []
        side = args.side
    if args.mode == "overfit" and args.updates < 1:
        raise ValueError("Overfit updates must be positive.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = make_binary_model(args.e0, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.updates))
    draw_rng = random.Random(args.seed + 1)
    transform_rng = random.Random(args.seed + 2)
    fixed = selected if args.mode == "overfit" else None
    run_config = {
        "mode": args.mode, "device": str(device), "seed": args.seed, "updates": args.updates,
        "batch_size": args.batch_size, "side": side, "learning_rate": args.learning_rate,
        "optimizer": "AdamW", "loss": "weighted CE([1,4]) + soft Dice", "encoder_init": "E0 ResNet18 U-Net; copied background/Stone logits",
        "mask_source_positive": "kssd2025", "normal_negative_source": "frozen Normal empty masks",
        "mask_threshold": ">127", "frozen_split_sha256": EXPECTED_SPLIT_SHA256,
        "manifest_sha256": manifest_hash, "e0_sha256": sha256(args.e0),
        "train_positive_sources": len(positives), "train_normal_sources": len(negatives),
        "ten_image_sources": [row["source"] for row in selected],
        "validation_or_test_used_for_training": False, "test_images_or_masks_read": False,
    }
    args.out.mkdir(parents=True)
    (args.out / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    model.train()
    losses = []
    for step in range(args.updates):
        if fixed is not None:
            chosen = [draw_rng.choice(fixed) for _ in range(args.batch_size)]
        else:
            chosen = [draw_rng.choice(positives) for _ in range(args.batch_size // 2)] + [
                draw_rng.choice(negatives) for _ in range(args.batch_size - args.batch_size // 2)]
            draw_rng.shuffle(chosen)
        pairs = [make_tensor_pair(args.dataset_root, row, args.mode if args.mode == "crop" else "full-frame",
                                  side, transform_rng, training=fixed is None) for row in chosen]
        x = torch.stack([pair[0] for pair in pairs]).to(device)
        y = torch.stack([pair[1] for pair in pairs]).to(device)
        loss = forward_loss(model, x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach()))
        if (step + 1) % max(1, min(25, args.updates // 4)) == 0 or step + 1 == args.updates:
            LOG.info("%s update %d/%d loss %.5f", args.mode, step + 1, args.updates, losses[-1])
    report = {**run_config, "elapsed_seconds": round(time.perf_counter() - started, 2),
              "mean_loss": float(np.mean(losses)), "last_loss": losses[-1]}
    if fixed is not None:
        report["overfit_check"] = train_dice(model, args.dataset_root, fixed, side, device, args.seed)
        report["overfit_gate_passed"] = report["overfit_check"]["mean_train_dice"] >= 0.90
        report["training_data_source"] = "10 distinct KSSD training groups only"
    else:
        report["training_data_source"] = "KSSD-matched Stone training images plus frozen Normal negatives"
    checkpoint = args.out / "stone_binary_checkpoint.pt"
    torch.save({"architecture": "E0 ResNet18 U-Net binary Stone head", "class": "Stone", "class_id": 3,
                "state_dict": model.cpu().state_dict(), "e0_sha256": sha256(args.e0),
                "input_side": side, "decoder": "binary argmax", "seed": args.seed,
                "updates": args.updates, "mask_source": "kssd2025", "partial": False}, checkpoint)
    report["checkpoint_sha256"] = sha256(checkpoint)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("overfit", "full-frame", "crop"), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-data", type=Path, required=True)
    parser.add_argument("--e0", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overfit-report", type=Path)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--side", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2712)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size < 2 or args.batch_size % 2:
        parser.error("batch-size must be even and >=2")
    report = run(args)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
