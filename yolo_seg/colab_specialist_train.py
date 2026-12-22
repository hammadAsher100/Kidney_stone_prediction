"""Standalone Colab T4 trainer for one packaged Cyst or Tumor cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def block(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, width, 3, padding=1, bias=False), nn.GroupNorm(1, width), nn.ReLU(inplace=True),
        nn.Conv2d(width, width, 3, padding=1, bias=False), nn.GroupNorm(1, width), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Project E0 ResNet18 U-Net encoder/decoder with its original tensor naming."""
    def __init__(self, base: int, encoder: str = "resnet18", outputs: int = 4):
        super().__init__()
        self.encoder_name = encoder
        if encoder != "resnet18":
            raise ValueError(f"Unsupported encoder: {encoder}")
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        widths = [64, 64, 128, 256, 512]
        self.decoder = nn.ModuleList(block(i + o, o) for i, o in zip(widths[:0:-1], widths[-2::-1]))
        self.head = nn.Conv2d(widths[0], outputs, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        e = self.encoder
        first = e.relu(e.bn1(e.conv1(image.expand(-1, 3, -1, -1))))
        second = e.layer1(e.maxpool(first))
        third = e.layer2(second)
        fourth = e.layer3(third)
        features = [first, second, third, fourth, e.layer4(fourth)]
        x = features[-1]
        for layer, skip in zip(self.decoder, reversed(features[:-1])):
            x = layer(torch.cat((F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), 1))
        return F.interpolate(self.head(x), size=image.shape[-2:], mode="bilinear", align_corners=False)


def letterbox(image: np.ndarray, side: int, *, mask: bool) -> np.ndarray:
    h, w = image.shape
    scale = side / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resampling = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
    resized = Image.fromarray(image).resize((nw, nh), resampling)
    canvas = Image.new("L", (side, side), 0)
    left, top = (side - nw) // 2, (side - nh) // 2
    canvas.paste(resized, (left, top))
    return np.asarray(canvas)


def unletterbox(binary: np.ndarray, original_size: tuple[int, int], side: int) -> np.ndarray:
    width, height = original_size
    scale = side / max(width, height)
    nw, nh = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (side - nw) // 2, (side - nh) // 2
    image = Image.fromarray(binary.astype(np.uint8) * 255).crop((left, top, left + nw, top + nh))
    return np.asarray(image.resize((width, height), Image.Resampling.NEAREST)) > 0


def load_mask(row: dict, base: Path) -> np.ndarray:
    with Image.open(base / row["mask_file"]) as source:
        raw = np.asarray(source.convert("L"), dtype=np.uint8).copy()
    values = set(np.unique(raw).tolist())
    class_id = {"Cyst": 1, "Tumor": 2}[row["class"]]
    if values <= {0, class_id}:
        mask = raw == class_id
    elif values <= {0, 1}:
        mask = raw > 0
    elif values <= {0, 255}:
        mask = raw > 127
    else:
        raise ValueError(f"Non-binary mask values {sorted(values)[:10]} in {row['mask_file']}")
    if not mask.any():
        raise ValueError(f"Empty positive mask in {row['mask_file']}")
    return mask


def load_pair(row: dict, base: Path, side: int, *, augment: bool, seed: int):
    image_path = base / row["image_file"]
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("L")
    mask = load_mask(row, base)
    if mask.shape != (image.height, image.width):
        raise ValueError(f"Image/mask geometry mismatch in {row['image_file']}")
    if augment:
        rng = random.Random(seed)
        if rng.random() < .5:
            image, mask = ImageOps.mirror(image), np.fliplr(mask).copy()
        angle = rng.uniform(-7, 7)
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).rotate(
            angle, resample=Image.Resampling.NEAREST, fillcolor=0)) > 0
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(.92, 1.08))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(.92, 1.08))
    x = letterbox(np.asarray(image, dtype=np.uint8), side, mask=False).astype(np.float32) / 127.5 - 1
    y = letterbox(mask.astype(np.uint8) * 255, side, mask=True) > 0
    return torch.from_numpy(x)[None], torch.from_numpy(y.astype(np.int64))


def verify_rows(rows: list[dict], base: Path) -> None:
    for row in rows:
        image, mask = base / row["image_file"], base / row["mask_file"]
        if digest(image) != row["image_sha256"] or digest(mask) != row["mask_sha256"]:
            raise ValueError(f"Hash mismatch in packaged source {row['image_file']}")


@torch.inference_mode()
def evaluate(model, rows: list[dict], base: Path, side: int, device: torch.device):
    model.eval()
    records = []
    for row in rows:
        image_path = base / row["image_file"]
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("L")
        truth = load_mask(row, base)
        boxed = letterbox(np.asarray(image, dtype=np.uint8), side, mask=False).astype(np.float32) / 127.5 - 1
        logits = model(torch.from_numpy(boxed)[None, None].to(device))
        predicted = unletterbox(logits[0].argmax(0).cpu().numpy() == 1, image.size, side)
        tp = int(np.count_nonzero(predicted & truth))
        fp = int(np.count_nonzero(predicted & ~truth))
        fn = int(np.count_nonzero(~predicted & truth))
        den = 2 * tp + fp + fn
        union = tp + fp + fn
        records.append({"image": row["image_file"], "group_id": row["group_id"],
                        "mask_source": row["mask_source"], "dice": 2 * tp / den if den else 1.0,
                        "iou": tp / union if union else 1.0,
                        "precision": tp / (tp + fp) if tp + fp else 0.0,
                        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
                        "tp": tp, "fp": fp, "fn": fn,
                        "truth_pixels": int(truth.sum()), "predicted_pixels": int(predicted.sum())})
    summary = {k: float(np.mean([r[k] for r in records])) for k in ("dice", "iou", "precision", "sensitivity")}
    summary["images"] = len(records)
    return summary, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--e0", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--class", dest="cls", choices=("Cyst", "Tumor"), required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--presentations", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--side", type=int, default=512)
    parser.add_argument("--seed", type=int, default=271828)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires the authenticated Colab CUDA runtime.")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    manifest_path = args.dataset / "manifest.csv"
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8", newline="")))
    rows = [r for r in rows if r["class"] == args.cls]
    train = [r for r in rows if r["experiment_split"] == "train"]
    val = [r for r in rows if r["experiment_split"] == "val"]
    test = [r for r in rows if r["experiment_split"] == "experiment_test"]
    expected = {"Cyst": (490, 25, 25), "Tumor": (650, 25, 25)}[args.cls]
    if (len(train), len(val), len(test)) != expected:
        raise ValueError(f"Expected split {expected}, got {(len(train), len(val), len(test))}")
    group_sets = [{r["group_id"] for r in split} for split in (train, val, test)]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Group leakage across split")
    if args.presentations < len(train) or args.presentations % args.batch_size:
        raise ValueError("Need >= unique train rows and divisible presentations/batch")
    # Verify input bytes before training. No old frozen validation/test paths are included.
    verify_rows(train, args.dataset)
    e0_payload = torch.load(args.e0, map_location="cpu", weights_only=True)
    model = UNet(e0_payload["base_channels"], e0_payload["encoder"], outputs=4)
    model.load_state_dict(e0_payload["state_dict"])
    channel = {"Cyst": 1, "Tumor": 2}[args.cls]
    old_head = model.head
    binary_head = nn.Conv2d(old_head.in_channels, 2, 1)
    with torch.no_grad():
        binary_head.weight[0].copy_(old_head.weight[0]); binary_head.bias[0].copy_(old_head.bias[0])
        binary_head.weight[1].copy_(old_head.weight[channel]); binary_head.bias[1].copy_(old_head.bias[channel])
    model.head = binary_head
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    steps = args.presentations // args.batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * steps)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    args.output.mkdir(parents=True)
    run_config = {"class": args.cls, "architecture": "project ResNet18 U-Net, binary head",
                  "e0_sha256": digest(args.e0), "seed": args.seed, "gpu": torch.cuda.get_device_name(0),
                  "epochs": args.epochs, "presentations_per_epoch": args.presentations,
                  "unique_train_rows": len(train), "steps_per_epoch": steps, "batch_size": args.batch_size,
                  "side": args.side, "optimizer": "AdamW", "learning_rate": 1e-4,
                  "loss": "weighted CE [1,4] + soft Dice", "decoder": "fixed binary argmax",
                  "augmentation": "online paired horizontal flip, rotation +/-7 deg, brightness/contrast +/-8%",
                  "mask_sources": dict(Counter(r["mask_source"] for r in train)),
                  "test_read_before_selection": False, "test_reference": "automatic/legacy pseudo-label"}
    (args.output / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    best = -1.0; history=[]; t0=time.perf_counter()
    for epoch in range(args.epochs):
        schedule_rng = random.Random(args.seed + 1009 * (epoch + 1))
        schedule = list(range(len(train)))
        schedule.extend(schedule_rng.randrange(len(train)) for _ in range(args.presentations - len(train)))
        schedule_rng.shuffle(schedule)
        model.train(); loss_log=[]
        for step in range(steps):
            ix = schedule[step*args.batch_size:(step+1)*args.batch_size]
            pairs = [load_pair(train[i], args.dataset, args.side, augment=True,
                               seed=args.seed*1000003 + epoch*args.presentations + step*args.batch_size + j)
                     for j,i in enumerate(ix)]
            x=torch.stack([p[0] for p in pairs]).to(device, non_blocking=True)
            y=torch.stack([p[1] for p in pairs]).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits=model(x)
                ce=F.cross_entropy(logits, y, weight=logits.new_tensor([1.,4.]))
                prob=logits.softmax(1)[:,1]; actual=(y==1).float()
                dice=(2*(prob*actual).sum((1,2))+1)/(prob.sum((1,2))+actual.sum((1,2))+1)
                loss=ce+(1-dice).mean()
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            loss_log.append(float(loss.detach()))
        verify_rows(val, args.dataset)
        val_summary,val_rows=evaluate(model,val,args.dataset,args.side,device)
        history.append({"epoch":epoch+1,"loss":float(np.mean(loss_log)),"validation":val_summary,
                        "seconds":time.perf_counter()-t0})
        (args.output/"epoch_metrics.json").write_text(json.dumps(history,indent=2)+"\n")
        print(json.dumps(history[-1]),flush=True)
        if val_summary["dice"]>best:
            best=val_summary["dice"]
            torch.save({"class":args.cls,"state_dict":model.state_dict(),"run_config":run_config,
                        "best_epoch":epoch+1,"validation":val_summary},args.output/"best_checkpoint.pt")
            with (args.output/"best_validation_per_image.csv").open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(val_rows[0]));w.writeheader();w.writerows(val_rows)
    model.load_state_dict(torch.load(args.output/"best_checkpoint.pt",map_location=device,weights_only=True)["state_dict"])
    verify_rows(test, args.dataset)
    test_summary,test_rows=evaluate(model,test,args.dataset,args.side,device)
    with (args.output/"experiment_test_per_image.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(test_rows[0]));w.writeheader();w.writerows(test_rows)
    result={"class":args.cls,"best_validation_dice":best,"best_epoch":max(history,key=lambda h:h["validation"]["dice"])["epoch"],
            "validation":max(history,key=lambda h:h["validation"]["dice"])["validation"],"experiment_test":test_summary,
            "test_used_once_after_selection":True,"elapsed_seconds":time.perf_counter()-t0,
            "checkpoint_sha256":digest(args.output/"best_checkpoint.pt"),
            "metric_meaning":"agreement with automatic/legacy masks; not medical accuracy"}
    (args.output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    main()
