"""Deterministic 2,000-view source schedule with online paired CT augmentation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset, Sampler

CLASSES = ("Normal", "Cyst", "Tumor", "Stone")
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}
TARGET_VIEWS = 2000


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class OnlineEpochSampler(Sampler[int]):
    """Use every positive source, then sample source repeats up to 2,000 views."""

    def __init__(self, count: int, *, target: int = TARGET_VIEWS, seed: int = 20261222):
        if count < 1 or target < count:
            raise ValueError("The target must cover every available unique source")
        self.count, self.target, self.seed, self.epoch = count, target, seed, 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        draws = list(range(self.count))
        rng.shuffle(draws)
        draws.extend(rng.choices(range(self.count), k=self.target - self.count))
        rng.shuffle(draws)
        return iter(draws)

    def __len__(self) -> int:
        return self.target

    def counts(self) -> dict:
        rng = random.Random(self.seed + self.epoch)
        draws = list(range(self.count))
        rng.shuffle(draws)
        draws.extend(rng.choices(range(self.count), k=self.target - self.count))
        frequency = np.bincount(draws, minlength=self.count)
        return {"unique_sources": self.count, "views_per_epoch": self.target,
                "augmented_repeat_views": self.target - self.count,
                "sources_repeated": int((frequency > 1).sum()),
                "maximum_views_from_one_source": int(frequency.max())}


class BalancedEpochSampler(Sampler[int]):
    """Emit exactly 2,000 positive and 2,000 Normal indices per specialist."""

    def __init__(self, positive_count: int, negative_count: int, *, target: int = TARGET_VIEWS,
                 seed: int = 20261222):
        if min(positive_count, negative_count) < 1 or target < max(positive_count, negative_count):
            raise ValueError("Target must cover each source pool")
        self.positive_count, self.negative_count = positive_count, negative_count
        self.target, self.seed, self.epoch = target, seed, 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        positive = list(range(self.positive_count))
        negative = list(range(self.positive_count, self.positive_count + self.negative_count))
        rng.shuffle(positive)
        rng.shuffle(negative)
        positive += rng.choices(range(self.positive_count), k=self.target-len(positive))
        negative += rng.choices(range(self.positive_count, self.positive_count+self.negative_count),
                                k=self.target-len(negative))
        draws = list(zip(positive, negative))
        rng.shuffle(draws)
        return iter([index for pair in draws for index in pair])

    def __len__(self):
        return self.target * 2


class PairedCTDataset(Dataset):
    """Read original files and generate fresh, label-aligned views on access."""

    def __init__(self, root: Path, rows: list[dict[str, str]], side: int = 512,
                 *, training: bool = True, seed: int = 20261222):
        self.root, self.rows, self.side = root.resolve(), rows, side
        self.training, self.seed, self.epoch = training, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch
        row = self.rows[index]
        with Image.open(self.root / row["image_path"]) as source:
            image = ImageOps.exif_transpose(source).convert("L")
        mask_root = self.root.parent / "outputs/recovered_700_v2"
        with Image.open(mask_root / row["mask_path"]) as source:
            mask = ImageOps.exif_transpose(source).convert("L")
        if image.size != mask.size:
            raise ValueError(f"Image and mask dimensions differ for {row['image_path']}")
        cid = CLASS_ID[row["class"]]
        scale = self.side / max(image.size)
        width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
        left, top = (self.side - width) // 2, (self.side - height) // 2
        x, y = Image.new("L", (self.side, self.side)), Image.new("L", (self.side, self.side))
        x.paste(image.resize((width, height), Image.Resampling.BILINEAR), (left, top))
        y.paste(mask.resize((width, height), Image.Resampling.NEAREST), (left, top))
        if self.training:
            rng = random.Random(self.seed + self.epoch * 1_000_003 + index)
            if rng.random() < .5:
                x, y = ImageOps.mirror(x), ImageOps.mirror(y)
            small_stone = cid == 3 and int(np.asarray(y).astype(bool).sum()) <= 64
            if not small_stone:
                angle = rng.uniform(-7, 7)
                x = x.rotate(angle, Image.Resampling.BILINEAR, fillcolor=0)
                y = y.rotate(angle, Image.Resampling.NEAREST, fillcolor=0)
            if rng.random() < .5:
                x = ImageEnhance.Brightness(x).enhance(rng.uniform(.92, 1.08))
                x = ImageEnhance.Contrast(x).enhance(rng.uniform(.92, 1.08))
        image_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32).copy())[None] / 255.
        mask_tensor = torch.from_numpy((np.asarray(y).copy() > 127).astype(np.int64))
        image_tensor = (image_tensor - .5) / .5
        return image_tensor, mask_tensor, row


def load_cohort(path: Path, project_root: Path) -> tuple[dict, dict]:
    rows = read_rows(path / "manifest.csv")
    train, val = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "val"]
    frozen = {r["image_path"]: r for r in read_rows(project_root / "project_data/compliance/split_train.csv")}
    reviews = {r["group"] for r in json.loads(
        (project_root / "outputs/cyst_review_v3/packet_key.json").read_text())}
    if any(r["group_id"] in reviews for r in train):
        raise ValueError("Blinded review groups are excluded from training")
    if any(r["image_path"] not in frozen or r["class"] != frozen[r["image_path"]]["class"]
           or r["group_id"] != frozen[r["image_path"]]["group_id"] for r in train):
        raise ValueError("Cohort source differs from frozen training split")
    val_groups = {r["group_id"] for r in val}
    if val_groups & {r["group_id"] for r in train}:
        raise ValueError("Training and validation groups overlap")
    if any(r["class"] not in CLASSES or not r["mask_path"] for r in train):
        raise ValueError("Every training row needs a known class and mask")
    counts = {c: sum(r["class"] == c for r in train) for c in CLASSES}
    if counts != {"Normal": 700, "Cyst": 540, "Tumor": 700, "Stone": 700}:
        raise ValueError(f"Unexpected cohort source counts {counts}")
    return ({c: [r for r in train if r["class"] == c] for c in CLASSES},
            {c: [r for r in val if r["class"] in ("Normal", c)] for c in CLASSES[1:]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=Path("outputs/recovered_700_v2"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("outputs/online_2000_schedule.json"))
    args = parser.parse_args()
    train, val = load_cohort(args.cohort, args.project_root)
    result = {"source_manifest_sha256": hashlib.sha256((args.cohort / "manifest.csv").read_bytes()).hexdigest(),
              "target_positive_views_per_specialist_epoch": TARGET_VIEWS,
              "negative_views_per_specialist_epoch": TARGET_VIEWS,
              "online_augmentation": True, "storage_of_augmented_copies": False,
              "specialists": {}}
    for name in CLASSES[1:]:
        balanced = BalancedEpochSampler(len(train[name]), len(train["Normal"]))
        result["specialists"][name] = {"base_model": {"Cyst": "YOLO11s-seg",
            "Tumor": "ResNet34 U-Net++", "Stone": "ResNet18 U-Net with localization head"}[name],
            "positive_unique_sources": len(train[name]), "positive_views": TARGET_VIEWS,
            "positive_repeat_views": TARGET_VIEWS-len(train[name]),
            "normal_unique_sources": len(train["Normal"]), "normal_views": TARGET_VIEWS,
            "normal_repeat_views": TARGET_VIEWS-len(train["Normal"]),
            "batch_schedule_views": len(balanced),
            "validation_rows": len(val[name])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
