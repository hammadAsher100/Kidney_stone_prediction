"""Train the four-class ResNet18 classifier with the recorded balanced CPU recipe."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler
import yaml

from training.common import CLASSES, ManifestImages, classifier_model, classifier_transform, evaluate_classifier, read_manifest


class BalancedEpochSampler(Sampler[int]):
    """Draw the configured number of fresh online views for each class."""

    def __init__(self, rows: list[dict[str, str]], draws_per_class: int, seed: int) -> None:
        self.draws_per_class, self.seed, self.epoch = draws_per_class, seed, 0
        self.by_class = {
            name: [index for index, row in enumerate(rows) if row["class"] == name]
            for name in CLASSES
        }
        if any(not values for values in self.by_class.values()):
            raise ValueError("Every class needs at least one training image.")

    def __len__(self) -> int:
        return self.draws_per_class * len(CLASSES)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices: list[int] = []
        for pool in self.by_class.values():
            if len(pool) >= self.draws_per_class:
                indices.extend(rng.sample(pool, self.draws_per_class))
            else:
                indices.extend(pool)
                indices.extend(rng.choices(pool, k=self.draws_per_class - len(pool)))
        rng.shuffle(indices)
        return iter(indices)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Root containing the original images/Normal, images/Cyst, etc.")
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Combined train/val CSV from the preserved classifier split.")
    parser.add_argument("--out", type=Path, required=True, help="New output directory; existing paths are refused.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--draws-per-class", type=int, default=3000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists() or min(args.epochs, args.batch, args.draws_per_class) < 1:
        parser.error("Use a new output directory and positive training values.")

    root = args.data_root.resolve()
    rows = read_manifest(args.manifest)
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    if not train_rows or not val_rows:
        raise ValueError("Classifier manifest must include train and val rows.")
    train_groups = {row["group_id"] for row in train_rows}
    val_groups = {row["group_id"] for row in val_rows}
    if train_groups & val_groups:
        raise ValueError("A duplicate group crosses the classifier train/validation split.")
    pixel_hashes = [row["pixel_sha256"] for row in rows if row.get("pixel_sha256")]
    if len(pixel_hashes) != len(set(pixel_hashes)):
        raise ValueError("Classifier manifest contains decoded-pixel duplicates.")

    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "app/config.yaml").read_text(encoding="utf-8"))
    preprocessing = config["app"]["preprocessing"]
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_data = ManifestImages(root, train_rows, classifier_transform(preprocessing, training=True))
    val_data = ManifestImages(root, val_rows, classifier_transform(preprocessing, training=False))
    sampler = BalancedEpochSampler(train_rows, args.draws_per_class, args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch, shuffle=False, num_workers=0)
    model = classifier_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    args.out.mkdir(parents=True)
    history: list[dict] = []
    best_f1 = -1.0

    for epoch in range(args.epochs):
        sampler.epoch = epoch
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        validation = evaluate_classifier(model, val_loader, device)
        record = {"epoch": epoch + 1, "train_loss": total_loss / max(1, len(train_loader)),
                  "draws_per_class": args.draws_per_class, **validation}
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            torch.save({
                "architecture": "resnet18", "classes": list(CLASSES),
                "preprocessing": preprocessing,
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            }, args.out / "classifier_model.pt")
        scheduler.step()

    (args.out / "training_history.json").write_text(json.dumps({
        "seed": args.seed, "device": str(device), "epochs": args.epochs,
        "optimizer": "AdamW", "learning_rate": 3e-4, "weight_decay": 1e-4,
        "batch_size": args.batch, "draws_per_class_per_epoch": args.draws_per_class,
        "train_source_counts": dict(Counter(row["class"] for row in train_rows)),
        "history": history,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
