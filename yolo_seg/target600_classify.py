"""Train or validate a ResNet-18 classifier using the frozen 600-target cohort."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

CLASSES = ("Normal", "Cyst", "Tumor", "Stone")
DRAW_PER_CLASS = 3000


class BalancedEpochSampler(Sampler[int]):
    """Draw exactly 3,000 sources per class with fresh online transforms."""

    def __init__(self, rows: list[dict], seed: int = 42):
        self.rows, self.seed, self.epoch = rows, seed, 0
        self.indices = {name: [i for i, row in enumerate(rows) if row["class"] == name]
                        for name in CLASSES}
        if any(not values for values in self.indices.values()):
            raise ValueError("All four classes must have train images")

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        draws = []
        for name in CLASSES:
            pool = self.indices[name]
            if len(pool) >= DRAW_PER_CLASS:
                selected = rng.sample(pool, DRAW_PER_CLASS)
            else:
                selected = pool.copy()
                selected += rng.choices(pool, k=DRAW_PER_CLASS-len(pool))
            draws.extend(selected)
        rng.shuffle(draws)
        return iter(draws)

    def __len__(self):
        return DRAW_PER_CLASS * len(CLASSES)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics(truth: list[int], pred: list[int]) -> dict:
    matrix = np.zeros((4, 4), dtype=np.int64)
    for actual, guessed in zip(truth, pred):
        matrix[actual, guessed] += 1
    support, predicted = matrix.sum(1), matrix.sum(0)
    tp = np.diag(matrix)
    precision = tp / np.maximum(1, predicted)
    recall = tp / np.maximum(1, support)
    f1 = 2 * precision * recall / np.maximum(1e-12, precision + recall)
    return {"accuracy": float(tp.sum() / max(1, len(truth))), "macro_f1": float(np.mean(f1)),
            "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                            "f1": float(f1[i]), "count": int(support[i])} for i,c in enumerate(CLASSES)},
            "confusion_matrix": matrix.tolist()}


class Images(Dataset):
    def __init__(self, root: Path, rows: list[dict], transform):
        self.root, self.rows, self.transform = root, rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image"]) as image:
            tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return tensor, CLASSES.index(row["class"])


def transforms_for(params: dict, training: bool):
    if params.get("spatial_transform", "resize_crop") != "resize_crop" or params["interpolation"] != "bilinear":
        raise ValueError("Expected the deployed resize/crop preprocessing contract")
    side = params["image_size"]
    steps = [transforms.Resize(params["resize_size"], interpolation=transforms.InterpolationMode.BILINEAR)]
    if training:
        steps += [transforms.RandomCrop(side), transforms.RandomHorizontalFlip(),
                  transforms.RandomRotation(7, interpolation=transforms.InterpolationMode.BILINEAR)]
    else:
        steps += [transforms.CenterCrop(side)]
    return transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(params["mean"], params["std"])])


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    truth, pred = [], []
    for image, label in loader:
        pred.extend(model(image.to(device)).argmax(1).cpu().tolist())
        truth.extend(label.tolist())
    return metrics(truth, pred)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Expanded dataset directory")
    p.add_argument("--manifest", type=Path, help="Train/validation manifest. Defaults to data/manifest.csv")
    p.add_argument("--preprocessing", type=Path, required=True, help="Deployed classifier preprocessing JSON")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--evaluate-checkpoint", type=Path)
    p.add_argument("--compare-e0", action="store_true")
    args = p.parse_args()
    if args.out.exists() or args.epochs < 1 or args.batch < 1 or (args.compare_e0 and not args.evaluate_checkpoint):
        p.error("Use a new output directory and positive epochs/batch. E0 comparison requires a candidate checkpoint.")
    params = json.loads(args.preprocessing.read_text(encoding="utf-8"))
    manifest_path = args.manifest or args.data / "manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "val")}
    if not all(splits.values()) or ({r["group_id"] for r in splits["train"]} & {r["group_id"] for r in splits["val"]}):
        p.error("Missing splits or overlapping groups")
    if len({r["pixel_sha256"] for r in rows}) != len(rows):
        p.error("Duplicate decoded images")
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    sampler = BalancedEpochSampler(splits["train"]) if not args.evaluate_checkpoint else None
    loaders = {s: DataLoader(Images(args.data, items, transforms_for(params, s == "train" and not args.evaluate_checkpoint)),
                             batch_size=args.batch, sampler=sampler if s == "train" else None,
                             shuffle=s == "train" and not args.evaluate_checkpoint and sampler is None,
                             num_workers=0) for s, items in splits.items()}
    args.out.mkdir(parents=True)
    if args.evaluate_checkpoint:
        saved = torch.load(args.evaluate_checkpoint, map_location="cpu", weights_only=True)
        if saved["classes"] != list(CLASSES) or saved["preprocessing"] != params:
            raise ValueError("Checkpoint preprocessing or class order differs")
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 4)
        model.load_state_dict(saved["state_dict"])
    else:
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, 4)
    model.to(device)
    if not args.evaluate_checkpoint:
        counts = Counter(r["class"] for r in splits["train"])
        if set(counts) != set(CLASSES):
            raise ValueError("All classes are required")
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        history, best = [], -1.
        for epoch in range(1, args.epochs + 1):
            sampler.set_epoch(epoch - 1)
            model.train()
            loss_sum = 0.
            for image, label in loaders["train"]:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(image.to(device)), label.to(device))
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach())
            result = evaluate(model, loaders["val"], device)
            history.append({"epoch": epoch, "train_loss": loss_sum / len(loaders["train"]),
                            "draws_per_class": DRAW_PER_CLASS, "train_draws": len(sampler), **result})
            if result["macro_f1"] > best:
                best = result["macro_f1"]
                torch.save({"architecture": "resnet18", "classes": list(CLASSES), "preprocessing": params,
                            "state_dict": {k: v.detach().cpu() for k,v in model.state_dict().items()}}, args.out / "best.pt")
            scheduler.step()
            print(f"Epoch {epoch}: validation macro F1 {result['macro_f1']:.4f}", flush=True)
        (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        saved = torch.load(args.out / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"])
    report = {"candidate": evaluate(model, loaders["val"], device), "split": "val", "sealed_test_used": False,
              "manifest_sha256": digest(manifest_path), "architecture": "resnet18",
              "checkpoint_sha256": digest(args.evaluate_checkpoint or args.out / "best.pt")}
    if args.compare_e0:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from app.ui.context import Context
        from src.kidney_ct.inference import load_classifier
        ctx = Context.load(Path(__file__).resolve().parents[1] / "app/config.yaml")
        baseline = load_classifier(ctx.workspace, ctx.settings)
        if baseline.preprocessing != params:
            raise ValueError("Baseline preprocessing differs")
        report["e0"] = evaluate(baseline.model.to(device), loaders["val"], device)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
