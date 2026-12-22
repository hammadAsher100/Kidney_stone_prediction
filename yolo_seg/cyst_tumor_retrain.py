"""Freeze and train the Cyst/Tumor recovered-cohort experiment.

All generated manifests, checkpoints and metrics belong in ignored outputs.
The original frozen validation/test partitions are never loaded by this tool.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from kidney_ct.inference import load_unet
from kidney_ct.preprocessing import Letterbox
from kidney_ct.segmentation import restore_mask

LOG = logging.getLogger("cyst_tumor_retrain")
EXPECTED_SPLIT_SHA256 = "3456f402e0330871063d6004ad0d8390bacd4495d47f11e3859606da8be6d63a"
EXPECTED_COHORT_SHA256 = "5987db12b3f54109a1bbb024c24ba623d8a1f2b5a292463e5eac60893840c926"
EXPECTED_E0_SHA256 = "34f4fb35079776ec03c23a4be42d8b5a98594a01e352ecd2a26745ed153146a0"
CLASS_CHANNEL = {"Cyst": 1, "Tumor": 2}
SPLIT_TARGETS = {"Cyst": {"train": 490, "val": 25, "experiment_test": 25},
                 "Tumor": {"train": 650, "val": 25, "experiment_test": 25}}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_cohort(path: Path, project_root: Path) -> list[dict[str, str]]:
    if manifest_digest(path) != EXPECTED_COHORT_SHA256:
        raise ValueError("Recovered-cohort manifest hash differs from the recorded checkpoint.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        raw = list(csv.DictReader(stream))
    rows: list[dict[str, str]] = []
    for row in raw:
        if row.get("class") not in CLASS_CHANNEL or row.get("status") != "accepted_pseudo_label":
            continue
        if row.get("split") != "train":
            raise ValueError(f"Cohort row is not from the frozen training split: {row.get('image_path')}")
        if not row.get("group_id") or not row.get("source_image_sha256") or not row.get("mask_sha256"):
            raise ValueError(f"Missing provenance/hash/group: {row.get('image_path')}")
        image_path = (project_root / row["image_path"]).resolve()
        mask_path = (path.parent / row["mask_path"]).resolve()
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing cohort pair: {image_path} / {mask_path}")
        rows.append({**row, "image_abs": str(image_path), "mask_abs": str(mask_path),
                     "mask_source": row.get("annotation_source", "unknown")})
    for cls, count in (("Cyst", 540), ("Tumor", 700)):
        actual = sum(row["class"] == cls for row in rows)
        if actual != count:
            raise ValueError(f"{cls} cohort count changed: expected {count}, found {actual}")
    return rows


def exact_group_subset(groups: dict[str, list[dict[str, str]]], target: int,
                       seed: int, cls: str, split: str) -> set[str]:
    """Choose exactly target rows, maximizing the number of independent groups."""
    ordered = sorted(groups, key=lambda group: hashlib.sha256(
        f"{seed}:{cls}:{split}:{group}".encode("utf-8")).hexdigest())
    reachable: dict[int, tuple[int, ...]] = {0: ()}
    for index, group in enumerate(ordered):
        size = len(groups[group])
        previous = list(reachable.items())
        for subtotal, chosen in previous:
            total = subtotal + size
            candidate = (*chosen, index)
            if total <= target and (total not in reachable or len(candidate) > len(reachable[total])):
                reachable[total] = candidate
    if target not in reachable:
        raise ValueError(f"Cannot allocate exactly {target} {cls} rows to {split} by complete groups.")
    return {ordered[index] for index in reachable[target]}


def freeze_split(cohort_manifest: Path, project_root: Path, out: Path, seed: int) -> dict:
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite experiment folder: {out}")
    rows = read_cohort(cohort_manifest, project_root)
    assigned: list[dict[str, str]] = []
    summary: dict[str, Any] = {
        "protocol": "Cyst/Tumor recovered-cohort experiment; new holdouts from frozen training rows only",
        "seed": seed, "cohort_manifest_sha256": manifest_digest(cohort_manifest),
        "frozen_split_sha256": EXPECTED_SPLIT_SHA256, "test_partition_accessed": False,
        "classes": {},
    }
    group_by_class: dict[str, dict[str, list[dict[str, str]]]] = {}
    for cls in CLASS_CHANNEL:
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            if row["class"] == cls:
                groups[row["group_id"]].append(row)
        val_groups = exact_group_subset(groups, 25, seed, cls, "val")
        remaining = {g: members for g, members in groups.items() if g not in val_groups}
        test_groups = exact_group_subset(remaining, 25, seed, cls, "experiment_test")
        assignment = {g: "train" for g in groups}
        assignment.update({g: "val" for g in val_groups})
        assignment.update({g: "experiment_test" for g in test_groups})
        group_by_class[cls] = groups
        class_counts = Counter(assignment[row["group_id"]] for members in groups.values() for row in members)
        expected = SPLIT_TARGETS[cls]
        if dict(class_counts) != expected:
            raise ValueError(f"Unexpected {cls} split counts: {dict(class_counts)} != {expected}")
        summary["classes"][cls] = {
            "rows": dict(class_counts), "groups": {name: sum(assignment[g] == name for g in groups)
                                                       for name in ("train", "val", "experiment_test")},
            "mask_sources": dict(Counter(row["mask_source"] for row in rows if row["class"] == cls)),
        }
        for group, members in groups.items():
            for row in members:
                assigned.append({**row, "experiment_split": assignment[group]})
    for cls in CLASS_CHANNEL:
        ids = {row["group_id"] for row in assigned if row["class"] == cls and row["experiment_split"] == "val"}
        ids |= {row["group_id"] for row in assigned if row["class"] == cls and row["experiment_split"] == "experiment_test"}
        if len(ids) != summary["classes"][cls]["groups"]["val"] + summary["classes"][cls]["groups"]["experiment_test"]:
            raise ValueError(f"Duplicate group crossed the {cls} holdout partitions.")
    out.mkdir(parents=True)
    fields = ["class", "experiment_split", "group_id", "image_path", "mask_path", "image_abs", "mask_abs",
              "source_image_sha256", "decoded_pixel_sha256", "mask_sha256", "annotation_source", "mask_source",
              "confidence_tier", "model_score", "flip_consistency_iou", "foreground", "checkpoint_sha256"]
    with (out / "experiment_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(assigned, key=lambda row: (row["class"], row["experiment_split"], row["image_path"])))
    summary["experiment_manifest_sha256"] = sha256(out / "experiment_manifest.csv")
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_manifest(path: Path, cls: str) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["class"] == cls]
    counts = Counter(row["experiment_split"] for row in rows)
    if dict(counts) != SPLIT_TARGETS[cls]:
        raise ValueError(f"Unexpected frozen experiment split for {cls}: {dict(counts)}")
    group_sets = {name: {row["group_id"] for row in rows if row["experiment_split"] == name}
                  for name in ("train", "val", "experiment_test")}
    if (group_sets["train"] & group_sets["val"] or group_sets["train"] & group_sets["experiment_test"]
            or group_sets["val"] & group_sets["experiment_test"]):
        raise ValueError(f"Group leakage in {cls} split.")
    return rows


def verify_pairs(rows: list[dict[str, str]]) -> None:
    """Hash only the partition currently being consumed; test is deferred to the final pass."""
    for row in rows:
        image, mask = Path(row["image_abs"]), Path(row["mask_abs"])
        if sha256(image) != row["source_image_sha256"] or sha256(mask) != row["mask_sha256"]:
            raise ValueError(f"Source or mask hash mismatch: {row['class']} {row['image_path']}")


def read_pair(row: dict[str, str], *, side: int, training: bool, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    image_path, mask_path = Path(row["image_abs"]), Path(row["mask_abs"])
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("L")
    with Image.open(mask_path) as source:
        raw_mask = np.asarray(source.convert("L"), dtype=np.uint8).copy()
    image_np = np.asarray(image, dtype=np.uint8).copy()
    if raw_mask.shape != image_np.shape:
        raise ValueError(f"Image/mask geometry mismatch: {row['image_path']}")
    mask = decode_mask(raw_mask, row)
    if not mask.any():
        raise ValueError(f"Accepted positive lesion mask is empty: {row['mask_path']}")
    rng = random.Random(seed)
    if training:
        if rng.random() < 0.5:
            image, mask = ImageOps.mirror(image), np.fliplr(mask).copy()
        angle = rng.uniform(-7.0, 7.0)
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).rotate(
            angle, resample=Image.Resampling.NEAREST, fillcolor=0)) > 0
        photo = ImageEnhance.Brightness(image).enhance(rng.uniform(0.92, 1.08))
        image = ImageEnhance.Contrast(photo).enhance(rng.uniform(0.92, 1.08))
    box = Letterbox(side, 0)
    x = np.asarray(box(image), dtype=np.uint8)
    y = np.asarray(box.mask(Image.fromarray(mask.astype(np.uint8) * 255)), dtype=np.uint8) > 0
    return torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0)[None], torch.from_numpy(y.astype(np.int64))


def decode_mask(raw_mask: np.ndarray, row: dict[str, str]) -> np.ndarray:
    """Decode only documented binary encodings; reject gray-valued ambiguity."""
    values = set(np.unique(raw_mask).tolist())
    class_id = CLASS_CHANNEL[row["class"]]
    if values <= {0, class_id}:
        mask = raw_mask == class_id
    elif values <= {0, 1}:
        mask = raw_mask > 0
    elif values <= {0, 255}:
        mask = raw_mask > 127
    else:
        raise ValueError(f"Expected a binary mask, found values {sorted(values)[:12]}: {row['mask_path']}")
    if not mask.any():
        raise ValueError(f"Accepted positive lesion mask is empty: {row['mask_path']}")
    return mask


def make_binary_model(e0: Path, channel: int, device: torch.device) -> nn.Module:
    segmenter = load_unet(e0)
    model = segmenter.model
    old_head = model.head
    new_head = nn.Conv2d(old_head.in_channels, 2, 1)
    with torch.no_grad():
        new_head.weight[0].copy_(old_head.weight[0])
        new_head.bias[0].copy_(old_head.bias[0])
        new_head.weight[1].copy_(old_head.weight[channel])
        new_head.bias[1].copy_(old_head.bias[channel])
    model.head = new_head
    return model.to(device)


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.shape[1] != 2 or logits.shape[-2:] != target.shape[-2:]:
        raise ValueError(f"Binary output/mask mismatch: {tuple(logits.shape)} / {tuple(target.shape)}")
    ce = F.cross_entropy(logits, target, weight=logits.new_tensor([1.0, 4.0]))
    prob = logits.softmax(1)[:, 1]
    actual = (target == 1).float()
    dice = (2 * (prob * actual).sum((1, 2)) + 1) / (prob.sum((1, 2)) + actual.sum((1, 2)) + 1)
    return ce + (1 - dice).mean()


@torch.inference_mode()
def evaluate(model: nn.Module, rows: list[dict[str, str]], side: int, seed: int) -> tuple[dict, list[dict]]:
    model.eval()
    box = Letterbox(side, 0)
    records = []
    for index, row in enumerate(rows):
        image_path = Path(row["image_abs"])
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("L")
        with Image.open(row["mask_abs"]) as source:
            truth = decode_mask(np.asarray(source.convert("L"), dtype=np.uint8).copy(), row)
        if truth.shape != (image.height, image.width):
            raise ValueError(f"Image/mask geometry mismatch during evaluation: {row['image_path']}")
        x = torch.from_numpy(np.asarray(box(image), dtype=np.float32) / 127.5 - 1.0)[None, None]
        pred = model(x)[0].argmax(0)
        pred = np.asarray(restore_mask(pred, box, image.size)) == 1
        actual = truth.astype(bool)
        tp = int(np.count_nonzero(pred & actual))
        fp = int(np.count_nonzero(pred & ~actual))
        fn = int(np.count_nonzero(~pred & actual))
        den = 2 * tp + fp + fn
        union = tp + fp + fn
        records.append({"image_path": row["image_path"], "group_id": row["group_id"],
                        "mask_source": row["mask_source"], "dice": 2 * tp / den if den else 1.0,
                        "iou": tp / union if union else 1.0, "precision": tp / (tp + fp) if tp + fp else 0.0,
                        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
                        "tp": tp, "fp": fp, "fn": fn, "truth_pixels": int(actual.sum()),
                        "predicted_pixels": int(pred.sum())})
    summary = {key: float(np.mean([row[key] for row in records]))
               for key in ("dice", "iou", "precision", "sensitivity")}
    summary["images"] = len(records)
    summary["annotation_reference"] = "recovered automatic/legacy masks; not medical ground truth"
    return summary, records


def train_class(args: argparse.Namespace, cls: str) -> dict:
    out = args.out / cls
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite model run: {out}")
    if sha256(args.e0) != EXPECTED_E0_SHA256:
        raise ValueError("E0 hash differs from the preserved deployment checkpoint.")
    rows = load_manifest(args.manifest, cls)
    train = [row for row in rows if row["experiment_split"] == "train"]
    val = [row for row in rows if row["experiment_split"] == "val"]
    test = [row for row in rows if row["experiment_split"] == "experiment_test"]
    verify_pairs(train)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")
    model = make_binary_model(args.e0, CLASS_CHANNEL[cls], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    steps_per_epoch = args.presentations // args.batch_size
    if args.presentations % args.batch_size:
        raise ValueError("Presentations must be divisible by batch size.")
    run = {"class": cls, "architecture": "E0 ResNet18 U-Net with class-specific binary head",
           "channel_init": CLASS_CHANNEL[cls], "e0_sha256": sha256(args.e0),
           "experiment_manifest_sha256": sha256(args.manifest), "seed": args.seed,
           "device": str(device), "side": args.side, "batch_size": args.batch_size,
           "epochs": args.epochs, "presentations_per_epoch": args.presentations,
           "steps_per_epoch": steps_per_epoch, "unique_train_rows": len(train),
           "optimizer": "AdamW", "learning_rate": args.learning_rate,
           "loss": "weighted CE [1,4] + soft Dice", "decoder": "binary argmax, fixed",
           "augmentation": "online horizontal flip, paired rotation +/-7deg, image brightness/contrast +/-8%",
           "mask_sources": dict(Counter(row["mask_source"] for row in train)),
           "test_read_before_checkpoint_selection": False}
    out.mkdir(parents=True)
    (out / "run_config.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    best_dice = -1.0
    best_epoch = 0
    history = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        order_rng = random.Random(args.seed + 1009 * (epoch + 1))
        schedule = list(range(len(train)))
        extra = args.presentations - len(train)
        schedule.extend(order_rng.randrange(len(train)) for _ in range(extra))
        order_rng.shuffle(schedule)
        model.train()
        losses = []
        for step in range(steps_per_epoch):
            indices = schedule[step * args.batch_size:(step + 1) * args.batch_size]
            pairs = [read_pair(train[index], side=args.side, training=True,
                               seed=args.seed * 1000003 + epoch * args.presentations + step * args.batch_size + slot)
                     for slot, index in enumerate(indices)]
            x = torch.stack([pair[0] for pair in pairs])
            y = torch.stack([pair[1] for pair in pairs])
            loss = loss_fn(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        # The validation subset is touched only after a complete training epoch.
        verify_pairs(val)
        val_summary, val_records = evaluate(model, val, args.side, args.seed + epoch)
        epoch_row = {"epoch": epoch + 1, "mean_loss": float(np.mean(losses)), "validation": val_summary,
                     "seconds": time.perf_counter() - started}
        history.append(epoch_row)
        (out / "epoch_metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if val_summary["dice"] > best_dice:
            best_dice, best_epoch = val_summary["dice"], epoch + 1
            torch.save({"architecture": run["architecture"], "class": cls,
                        "state_dict": model.state_dict(), "preprocessing": {
                            "spatial_transform": "letterbox", "image_size": args.side, "channels": 1,
                            "padding_value": 0, "interpolation": "bilinear", "mean": [0.5], "std": [0.5],
                            "mask_interpolation": "nearest"}, "run_config": run, "best_epoch": best_epoch,
                        "best_validation": val_summary}, out / "best_checkpoint.pt")
            with (out / "best_validation_per_image.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(val_records[0]))
                writer.writeheader(); writer.writerows(val_records)
        LOG.info("%s epoch %d/%d loss %.4f val Dice %.4f", cls, epoch + 1, args.epochs,
                 epoch_row["mean_loss"], val_summary["dice"])
    # Freeze best validation-selected weights before first experiment-test read.
    payload = torch.load(out / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"])
    verify_pairs(test)
    test_summary, test_records = evaluate(model, test, args.side, args.seed + 991)
    with (out / "experiment_test_per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(test_records[0]))
        writer.writeheader(); writer.writerows(test_records)
    result = {"class": cls, "best_epoch": best_epoch, "best_validation": payload["best_validation"],
              "experiment_test": test_summary, "test_used_once_after_selection": True,
              "elapsed_seconds": time.perf_counter() - started,
              "checkpoint_sha256": sha256(out / "best_checkpoint.pt"),
              "interpretation": "agreement with automatic/legacy recovered masks, not medical accuracy"}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    split_parser = sub.add_parser("split")
    split_parser.add_argument("--cohort-manifest", type=Path, required=True)
    split_parser.add_argument("--project-root", type=Path, required=True)
    split_parser.add_argument("--out", type=Path, required=True)
    split_parser.add_argument("--seed", type=int, default=271828)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--manifest", type=Path, required=True)
    train_parser.add_argument("--e0", type=Path, required=True)
    train_parser.add_argument("--out", type=Path, required=True)
    train_parser.add_argument("--class", dest="cls", choices=tuple(CLASS_CHANNEL), required=True)
    train_parser.add_argument("--seed", type=int, default=271828)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--presentations", type=int, default=2000)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--side", type=int, default=512)
    train_parser.add_argument("--learning-rate", type=float, default=1e-4)
    train_parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "split":
        print(json.dumps(freeze_split(args.cohort_manifest, args.project_root, args.out, args.seed), indent=2))
    else:
        if args.epochs < 1 or args.presentations < 1 or args.batch_size < 1 or args.side % 32:
            parser.error("epochs, presentations, batch size must be positive; side must be divisible by 32")
        print(json.dumps(train_class(args, args.cls), indent=2))


if __name__ == "__main__":
    main()
