"""Train one Cyst, Tumor or Stone specialist on CPU or an available accelerator."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F

from src.kidney_ct.specialists import ProjectResNet18UNet


class BinaryMaskDataset(Dataset):
    """Return four independent augmented views per source image and epoch."""

    def __init__(self, root: Path, split: str, side: int, training: bool) -> None:
        self.root, self.side, self.training = root / split, side, training
        self.images = sorted((self.root / "images").glob("*"))
        if not self.images:
            raise FileNotFoundError(f"No {split} images found under {root}")
        self.masks = {path.stem: self.root / "masks" / f"{path.stem}.png" for path in self.images}
        if any(not mask.is_file() for mask in self.masks.values()):
            raise FileNotFoundError("A binary image/mask pair is missing.")

    def __len__(self) -> int:
        return len(self.images) * 4 if self.training else len(self.images)

    def __getitem__(self, index: int):
        path = self.images[index % len(self.images)]
        with Image.open(path) as source:
            image = source.convert("RGB")
        with Image.open(self.masks[path.stem]) as source:
            mask = source.convert("L")
        image = image.resize((self.side, self.side), Image.Resampling.BILINEAR)
        mask = mask.resize((self.side, self.side), Image.Resampling.NEAREST)
        if self.training:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.4:
                angle = random.uniform(-10, 10)
                image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
                mask = mask.rotate(angle, resample=Image.Resampling.NEAREST)
            if random.random() < 0.6:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
            if random.random() < 0.6:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.20))
            if random.random() < 0.1:
                image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 0.6)))
        x = np.asarray(image, dtype=np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        y = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(y[None].copy())


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    dims = (1, 2, 3)
    return 1 - ((2 * (probability * target).sum(dims) + 1)
                / (probability.sum(dims) + target.sum(dims) + 1)).mean()


@torch.inference_mode()
def binary_metrics(logits: torch.Tensor, target: torch.Tensor) -> tuple[list[float], ...]:
    prediction, truth = torch.sigmoid(logits) >= 0.5, target >= 0.5
    tp = (prediction & truth).sum((1, 2, 3)).float()
    fp = (prediction & ~truth).sum((1, 2, 3)).float()
    fn = (~prediction & truth).sum((1, 2, 3)).float()
    return tuple(values.cpu().tolist() for values in (
        (2 * tp + 1) / (2 * tp + fp + fn + 1),
        (tp + 1) / (tp + fp + 1),
        (tp + 1) / (tp + fn + 1),
        (tp + 1) / (tp + fp + fn + 1),
    ))


def train_binary(class_name: str, data: Path, out: Path, device: torch.device,
                 epochs: int, batch: int, seed: int) -> None:
    import segmentation_models_pytorch as smp

    side = 512
    model = (smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights="imagenet",
                              in_channels=3, classes=1, activation=None)
             if class_name == "Tumor" else ProjectResNet18UNet(pretrained=True))
    model.to(device)
    train_loader = DataLoader(BinaryMaskDataset(data, "train", side, True), batch_size=batch,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(BinaryMaskDataset(data, "val", side, False), batch_size=batch,
                            shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, stale, history = -1.0, 0, []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = 0.5 * nn.functional.binary_cross_entropy_with_logits(logits, masks) + 0.5 * dice_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
        model.eval()
        scores: list[list[float]] = [[], [], [], []]
        with torch.inference_mode():
            for images, masks in val_loader:
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(images.to(device))
                batch_metrics = binary_metrics(logits.float().cpu(), masks)
                for bucket, values in zip(scores, batch_metrics, strict=True):
                    bucket.extend(values)
        record = {"epoch": epoch, "train_loss": loss_sum / max(1, len(train_loader)),
                  "val_dice": float(np.mean(scores[0])), "val_precision": float(np.mean(scores[1])),
                  "val_sensitivity": float(np.mean(scores[2])), "val_iou": float(np.mean(scores[3]))}
        history.append(record)
        print(json.dumps(record), flush=True)
        if record["val_dice"] > best:
            best, stale = record["val_dice"], 0
            architecture = "UnetPlusPlus-resnet34" if class_name == "Tumor" else "ProjectResNet18UNet-ImageNet"
            torch.save({"state_dict": model.state_dict(), "class_name": class_name,
                        "threshold": 0.5, "size": side, "seed": seed, "epoch": epoch,
                        "metrics": record, "architecture": architecture}, out / f"{class_name.lower()}_model.pt")
        else:
            stale += 1
            if stale >= 8:
                break
    (out / "training_history.json").write_text(json.dumps({
        "class": class_name, "device": str(device), "seed": seed, "epochs_completed": epoch,
        "best_val_dice": best, "elapsed_seconds": time.time() - start, "history": history,
        "validation_reference_interpretation": "agreement with automatic/source-derived masks",
    }, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-name", choices=("Cyst", "Tumor", "Stone"), required=True)
    parser.add_argument("--data", type=Path, required=True, help="Prepared output from prepare_specialist_data.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--epochs", type=int, help="defaults to 100 for Cyst, 40 for Tumor/Stone")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=260214)
    args = parser.parse_args()
    args.epochs = args.epochs or (100 if args.class_name == "Cyst" else 40)
    if args.out.exists() or min(args.epochs, args.batch, args.imgsz) < 1:
        parser.error("Use a new output directory and positive training values.")
    if not (args.data / "train/images").is_dir() or not (args.data / "val/images").is_dir():
        raise FileNotFoundError("Prepared train and validation image directories are required.")
    args.out.mkdir(parents=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))

    if args.class_name == "Cyst":
        from ultralytics import YOLO

        yaml_path = args.data / "data.yaml"
        if not yaml_path.is_file():
            raise FileNotFoundError("Cyst data.yaml is missing; prepare Cyst data first.")
        model = YOLO("yolo11s-seg.pt")
        result = model.train(
            data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, workers=0 if device.type == "cpu" else 2, seed=args.seed,
            patience=20, project=str(args.out / "runs"), name="cyst_yolo11s_seg", exist_ok=False,
            pretrained=True, optimizer="AdamW", lr0=0.001, weight_decay=0.0005,
            amp=device.type == "cuda", cache=False, close_mosaic=10,
            fliplr=0.5, flipud=0.0, degrees=8, translate=0.03, scale=0.15,
            shear=0.0, perspective=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.08,
            copy_paste=0.0, mosaic=0.25, mixup=0.0, plots=True, save=True,
        )
        best = Path(result.save_dir) / "weights/best.pt"
        if not best.is_file():
            raise FileNotFoundError(f"YOLO did not create its best checkpoint: {best}")
        shutil.copy2(best, args.out / "cyst_model.pt")
        (args.out / "training_history.json").write_text(json.dumps({
            "class": "Cyst", "architecture": "YOLO11s-seg", "initialization": "COCO yolo11s-seg.pt",
            "device": str(device), "epochs_configured": args.epochs,
            "validation_reference_interpretation": "agreement with automatic/source-derived masks",
        }, indent=2), encoding="utf-8")
    else:
        train_binary(args.class_name, args.data, args.out, device, args.epochs, args.batch, args.seed)


if __name__ == "__main__":
    main()
