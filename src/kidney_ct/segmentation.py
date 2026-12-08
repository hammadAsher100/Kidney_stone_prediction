"""Train an approval-gated U-Net and preserve original mask coordinates."""

import logging
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import tv_tensors
from torchvision.models import resnet18
from torchvision.transforms import InterpolationMode, v2

from .annotation_data import AnnotationItem
from .annotation_geometry import read_mask
from .classification import _seed_everything
from .files import digest, staging_file, write_csv
from .phase1 import _json
from .preprocessing import Letterbox, evaluation_transform
from .segmentation_scoring import ValidationStoneMetrics
from .config import CLASSES

LOG = logging.getLogger(__name__)
Pair = tuple[AnnotationItem, Path]


def image_tensor(image: Image.Image, params: dict) -> torch.Tensor:
    """Use the same grayscale conversion and normalization for training and inference."""
    return evaluation_transform(params)(image.convert("L"))


def preprocessing(options: dict) -> dict:
    return {
        "spatial_transform": "letterbox", "image_size": options["image_size"],
        "channels": 1, "padding_value": options["padding_value"], "interpolation": "bilinear",
        "mean": [0.5], "std": [0.5], "mask_interpolation": "nearest",
    }


def joint_augmentation() -> v2.Compose:
    """Dispatch one spatial transform to both inputs and photometrics to the image only."""
    return v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomAffine(7, translate=(0.05, 0.05), scale=(0.95, 1.05),
                        interpolation=InterpolationMode.BILINEAR, fill=0),
        v2.ColorJitter(brightness=0.1, contrast=0.1),
    ])


def crop_pair(image: torch.Tensor, mask: torch.Tensor, side: int, probability: float,
              rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
    """Clamp a lesion-centred crop at image edges without losing the chosen pixel."""
    height, width = mask.shape
    pixels = mask.nonzero() if rng.random() < probability else None
    if pixels is not None and len(pixels):
        y, x = pixels[rng.randrange(len(pixels))].tolist()
        top, left = min(max(y - side // 2, 0), height - side), min(max(x - side // 2, 0), width - side)
    else:
        top, left = rng.randint(0, height - side), rng.randint(0, width - side)
    window = (..., slice(top, top + side), slice(left, left + side))
    return image[window], mask[window]


class SegmentationDataset(Dataset):
    """Receive only pairs selected by the gate or by the isolated fixture generator."""

    def __init__(self, root: Path, pairs: list[Pair], options: dict, *, train: bool = False) -> None:
        self.root, self.pairs, self.options, self.train = root, pairs, options, train
        self.params = preprocessing(options)
        self.box = Letterbox(options["image_size"], options["padding_value"])
        self.augment = joint_augmentation() if train else None

    def labels(self, index: int) -> np.ndarray:
        item, path = self.pairs[index]
        return read_mask(path, item)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        item, _ = self.pairs[index]
        labels = self.labels(index)
        with Image.open(self.root / item.image) as source:
            image = source.convert("L")
        if image.size != (item.width, item.height):
            raise ValueError(f"{item.image}: CT dimensions differ from mask provenance.")
        if self.augment is None:
            return image_tensor(image, self.params), torch.from_numpy(labels).long(), index
        x = tv_tensors.Image(torch.from_numpy(np.array(self.box(image)))[None])
        y = tv_tensors.Mask(torch.from_numpy(np.array(self.box.mask(Image.fromarray(labels)))))
        # Crop first so a lesion-centred crop always includes its selected pixel.
        x, y = crop_pair(x, y, self.options["train_crop_size"], self.options["lesion_crop_prob"], random)
        x, y = self.augment(tv_tensors.Image(x), tv_tensors.Mask(y))
        return (x.as_subclass(torch.Tensor).float() / 255 - 0.5) / 0.5, y.as_subclass(torch.Tensor).long(), index


class CappedBatches(Sampler[list[int]]):
    """Use every abnormal sample once per epoch and rotate eligible Normal samples."""
    def __init__(self, pairs: list[Pair], batch_size: int, fraction: float, seed: int) -> None:
        self.abnormal = [i for i, (item, _) in enumerate(pairs) if item.category != "Normal"]
        self.normal = [i for i, (item, _) in enumerate(pairs) if item.category == "Normal"]
        self.batch_size, self.fraction, self.seed, self.epoch = batch_size, fraction, seed, 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        abnormal, normal = self.abnormal.copy(), self.normal.copy()
        rng.shuffle(abnormal)
        random.Random(self.seed).shuffle(normal)
        slots = math.floor(self.batch_size * self.fraction)
        target = self.batch_size - slots
        cursor = ((self.epoch - 1) * slots * len(self)) % len(normal) if normal else 0
        taken = 0
        for start in range(0, len(abnormal), target):
            batch = abnormal[start:start + target]
            count = min(slots, int(len(batch) * self.fraction / (1 - self.fraction)), len(normal) - taken)
            for _ in range(count):
                batch.append(normal[cursor])
                cursor = (cursor + 1) % len(normal)
                taken += 1
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return math.ceil(len(self.abnormal) / (self.batch_size - math.floor(self.batch_size * self.fraction)))


def _block(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, width, 3, padding=1, bias=False), nn.GroupNorm(1, width), nn.ReLU(inplace=True),
        nn.Conv2d(width, width, 3, padding=1, bias=False), nn.GroupNorm(1, width), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Use a compact scratch encoder or a locally supplied ResNet-18 encoder."""

    def __init__(self, base: int, encoder: str = "scratch") -> None:
        super().__init__()
        self.encoder_name = encoder
        if encoder == "resnet18":
            self.encoder = resnet18(weights=None)
            self.encoder.fc = nn.Identity()
            widths = [64, 64, 128, 256, 512]
        elif encoder == "scratch":
            widths = [base * 2**level for level in range(5)]
            self.encoder = nn.ModuleList(_block(i, o) for i, o in zip([1, *widths], widths))
        else:
            raise ValueError(f"Unknown U-Net encoder {encoder}.")
        self.decoder = nn.ModuleList(_block(i + o, o) for i, o in zip(widths[:0:-1], widths[-2::-1]))
        self.head = nn.Conv2d(widths[0], 4, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.encoder_name == "resnet18":
            e = self.encoder
            first = e.relu(e.bn1(e.conv1(image.expand(-1, 3, -1, -1))))
            second = e.layer1(e.maxpool(first))
            third = e.layer2(second)
            fourth = e.layer3(third)
            features = [first, second, third, fourth, e.layer4(fourth)]
        else:
            features = []
            x = image
            for layer in self.encoder:
                x = layer(x)
                features.append(x)
                if len(features) < len(self.encoder):
                    x = F.max_pool2d(x, 2)
        x = features[-1]
        for layer, skip in zip(self.decoder, reversed(features[:-1])):
            x = layer(torch.cat((F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), 1))
        return F.interpolate(self.head(x), size=image.shape[-2:], mode="bilinear", align_corners=False)


def mask_loss(logits: torch.Tensor, truth: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Omit absent GT classes from soft Dice. Cross-entropy penalizes their false positives."""
    logits = logits.float()
    ce = F.cross_entropy(logits, truth, weight=weights)
    probs = logits.softmax(1)
    scores = []
    for label in range(1, 4):
        actual = truth == label
        probability = probs[:, label]
        area = actual.sum()
        score = 1 - 2 * (probability * actual).sum() / (probability.sum() + area).clamp_min(1e-7)
        scores.append((score, area > 0))
    losses, present = (torch.stack(parts) for parts in zip(*scores))
    return ce + (losses * present).sum() / present.sum().clamp_min(1)


def pixel_scores(truth: np.ndarray, prediction: np.ndarray, label: int) -> tuple[float, float] | None:
    """Skip joint absence and score one-sided presence zero."""
    actual, predicted = truth == label, prediction == label
    union = int(np.count_nonzero(actual | predicted))
    if not union:
        return None
    intersection = int(np.count_nonzero(actual & predicted))
    return 2 * intersection / (union + intersection), intersection / union


def macro_dice(scores: list[list[float]]) -> float:
    present = [float(np.mean(values)) for values in scores if values]
    return float(np.mean(present)) if present else 0.0


def restore_mask(labels: torch.Tensor, box: Letterbox, size: tuple[int, int]) -> Image.Image:
    return box.inverse_mask(Image.fromarray(labels.cpu().numpy().astype(np.uint8)), size)


def run_epoch(model: nn.Module, loader: DataLoader, weights: torch.Tensor, device: torch.device,
              optimizer=None, scheduler=None, scaler=None, gradient_clip: float = 1.0, *,
              stone_minimum_px2: int = 20) -> dict:
    train = optimizer is not None
    model.train(train)
    loss_sum = images = empty = abnormal_empty = abnormal = 0
    scores = [[], [], []]
    stone = None if train else ValidationStoneMetrics(stone_minimum_px2)
    with torch.set_grad_enabled(train):
        for x, truth, indices in loader:
            x = x.to(device)
            if train:
                truth_model = truth.to(device)
                optimizer.zero_grad(set_to_none=True)
            else:
                truth_image = Image.fromarray(truth[0].numpy().astype(np.uint8))
                truth_model = torch.from_numpy(np.array(loader.dataset.box.mask(truth_image)))[None].long().to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = mask_loss(logits, truth_model, weights)
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
            loss_sum += loss.item() * len(x)
            images += len(x)
            predicted = logits.detach().argmax(1).cpu()
            for target, pred, index in zip(truth.numpy(), predicted, indices.tolist()):
                if train:
                    no_lesion = not target.any()
                    is_abnormal = loader.dataset.pairs[index][0].category != "Normal"
                    empty += no_lesion
                    abnormal_empty += no_lesion and is_abnormal
                    abnormal += is_abnormal
                    pred = pred.numpy()
                else:
                    pred = np.asarray(restore_mask(pred, loader.dataset.box, target.shape[::-1]))
                    stone.update(target, pred, normal=loader.dataset.pairs[index][0].category == "Normal")
                for label, values in enumerate(scores, 1):
                    result = pixel_scores(target, pred, label)
                    if result is not None:
                        values.append(result[0])
    return {"loss": loss_sum / images, "mean_dice": macro_dice(scores),
            "empty_crop_fraction": empty / images if train else None,
            "abnormal_empty_crop_fraction": abnormal_empty / abnormal if abnormal else None,
            **{f"{'train' if train else 'val'}_mean_dice_{category.lower()}": float(np.mean(values)) if values else None
               for category, values in zip(CLASSES[1:], scores)},
            **(stone.report() if stone is not None else {})}


def validation_decision(no_improvement_epochs: int, detection_rate: float | None) -> dict[str, bool | int]:
    plateaued = no_improvement_epochs >= 5
    return {
        "val_epochs_without_improvement": no_improvement_epochs,
        "val_plateaued": plateaued,
        "val_stone_followup_trigger": no_improvement_epochs == 5 and detection_rate is not None and detection_rate < .5,
    }


def _save_checkpoint(path: Path, payload: dict) -> None:
    with staging_file(path) as stage:
        with stage.open("wb") as stream:
            torch.save(payload, stream)
        stage.replace(path)


def _rng_state(device: torch.device) -> dict:
    name, keys, position, has_gaussian, gaussian = np.random.get_state()
    state = {"python": random.getstate(), "numpy": (name, keys.tolist(), position, has_gaussian, gaussian),
             "torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    name, keys, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["accelerator"])
    elif device.type == "mps":
        torch.mps.set_rng_state(state["accelerator"])


def class_weight_statistics(counts: np.ndarray, minimum: float, maximum: float) -> dict:
    """Record the distribution and exact square-root frequency weighting used by training."""
    positive = counts[counts > 0]
    if not len(positive):
        raise ValueError("Cannot compute class weights from empty training masks.")
    raw = np.sqrt(float(positive.mean()) / counts.clip(min=1))
    clipped = raw.clip(minimum, maximum)
    # An absent class has no measured frequency. Keep its established maximum-weight fallback.
    clipped[counts == 0] = maximum
    return {
        "train_pixel_counts": dict(zip(CLASSES, counts.tolist())),
        "train_pixel_fractions": dict(zip(CLASSES, (counts / counts.sum()).tolist())),
        "class_weights_raw": dict(zip(CLASSES, [float(v) if count else None for v, count in zip(raw, counts)])),
        "class_weights_clipped": dict(zip(CLASSES, clipped.tolist())),
        "class_weight_clip_bounds": {"minimum": minimum, "maximum": maximum},
    }


def train_model(train: SegmentationDataset, val: SegmentationDataset, options: dict, normal_fraction: float,
                seed: int, device: torch.device, directory: Path, provenance: dict,
                local_encoder: Path | None, marker: str, *, resume: Path | None = None) -> Path:
    """Select the best checkpoint using only full-frame validation Dice."""
    _seed_everything(seed)
    batches = CappedBatches(train.pairs, options["batch_size"], normal_fraction, seed)
    if not len(batches) or not len(val):
        raise ValueError("Segmentation requires abnormal training samples and a validation set.")
    loader = DataLoader(train, batch_sampler=batches)
    validation = DataLoader(val, batch_size=1)
    counts = np.zeros(4, dtype=np.int64)
    # Count pixels on the uncropped training canvases for all images eligible for sampling.
    for index in range(len(train)):
        if normal_fraction == 0 and train.pairs[index][0].category == "Normal":
            continue
        labels = np.asarray(train.box.mask(Image.fromarray(train.labels(index))))
        counts += np.bincount(labels.ravel(), minlength=4)
    weighting = class_weight_statistics(counts, options["class_weight_min"], options["class_weight_max"])
    weights = torch.tensor(list(weighting["class_weights_clipped"].values()),
                           dtype=torch.float32, device=device)
    mode = marker.rstrip("_") or "real"
    encoder_hash = digest(local_encoder) if local_encoder else None
    signature = {"dataset": mode, "device": str(device), "seed": seed, "options": options,
                 "provenance": provenance, "local_encoder_sha256": encoder_hash,
                 "torch_version": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
                 "training_images": [item.image for item, _ in train.pairs],
                 "validation_images": [item.image for item, _ in val.pairs]}
    run_report = {
        **provenance, "dataset": mode, "device": str(device), "seed": seed,
        "options": options, **weighting,
        "class_weights": dict(zip(CLASSES, weights.tolist())), "preprocessing": train.params,
        "augmentation": "Horizontal flip, affine +/-7 degrees, translate 5%, scale 0.95–1.05, brightness/contrast 10%",
        "optimizer": "AdamW", "scheduler": "linear warmup then cosine", "validation_batch_size": 1,
        "local_encoder_sha256": encoder_hash, "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
    }
    if mode != "SYNTHETIC" and not provenance.get("phase4_decision_rules_commit"):
        raise ValueError("A committed Phase 4 decision rules revision is required for this training run.")
    encoder = "resnet18" if local_encoder else "scratch"
    model = UNet(options["base_channels"], encoder).to(device)
    if local_encoder and resume is None:
        state = torch.load(local_encoder, weights_only=True, map_location="cpu")
        state.pop("fc.weight", None)
        state.pop("fc.bias", None)
        model.encoder.load_state_dict(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"])
    total = options["epochs"] * len(loader)
    warmup = min(options["warmup_epochs"] * len(loader), total - 1)

    def multiplier(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, stale, history, best_payload, start = -1.0, 0, [], None, 1
    checkpoint = directory / f"{marker}best_checkpoint.pt"
    last_path = directory / f"{marker}last.ckpt"
    history_path = directory / f"{marker}history.csv"
    if resume is not None:
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        if saved.get("kind") != "segmentation_resume" or saved["signature"] != signature:
            raise ValueError("Resume requires the original dataset, config, run mode, device, and software settings.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        batches.epoch = saved["sampler_epoch"]
        best, stale, history = saved["best_score"], saved["stale"], saved["history"]
        best_payload, start = saved["best_checkpoint"], saved["epoch"] + 1
        _save_checkpoint(checkpoint, best_payload)
        write_csv(history_path, history[0], history)
        _restore_rng(saved["rng"], device)
        LOG.info("%sresuming segmentation after epoch %d", marker, start - 1)
    _json(directory / f"{marker}run.json", run_report)
    for epoch in range(start, options["epochs"] + 1):
        if stale >= options["patience"]:
            break
        started = perf_counter()
        training = run_epoch(model, loader, weights, device, optimizer, scheduler, scaler, options["gradient_clip"])
        validating = run_epoch(model, validation, weights, device)
        improved = validating["mean_dice"] > best
        triggers = {key: value for key, value in validating.items() if key.startswith("val_")}
        decision = validation_decision(0 if improved else stale + 1, triggers["val_stone_detection_rate"])
        row = {"dataset": mode, "epoch": epoch, "train_loss": training["loss"], "val_loss": validating["loss"],
               "train_mean_dice": training["mean_dice"], "val_mean_dice": validating["mean_dice"],
               "empty_crop_fraction": training["empty_crop_fraction"],
               "abnormal_empty_crop_fraction": training["abnormal_empty_crop_fraction"],
               **{key: value for key, value in training.items() if key.startswith("train_mean_dice_")},
               **triggers, **decision}
        history.append(row)
        LOG.info("%ssegmentation %s seconds=%.3f", marker, row, perf_counter() - started)
        if improved:
            best, stale = validating["mean_dice"], 0
            best_payload = {
                "architecture": "unet", "encoder": encoder, "base_channels": options["base_channels"],
                "state_dict": {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()},
                "preprocessing": train.params, "classes": list(CLASSES), "dataset": mode,
                "synthetic": mode == "SYNTHETIC", "partial": mode == "PARTIAL", "epoch": epoch,
                "val_mean_dice": best, "training_options": options, "provenance": provenance,
                "validation_stone_metrics": triggers,
            }
        else:
            stale += 1
        _save_checkpoint(last_path, {
            "kind": "segmentation_resume", "dataset": mode, "partial": mode == "PARTIAL",
            "signature": signature, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
            "rng": _rng_state(device), "sampler_epoch": batches.epoch, "best_score": best,
            "stale": stale, "history": history, "best_checkpoint": best_payload,
        })
        write_csv(history_path, row, history)
        if improved:
            _save_checkpoint(checkpoint, best_payload)
        _write_validation_report(directory, marker, run_report, history, best_payload["epoch"])
    if history:
        _write_validation_report(directory, marker, run_report, history, best_payload["epoch"])
    return checkpoint


def _write_validation_report(directory: Path, marker: str, run_report: dict,
                             history: list[dict], best_epoch: int) -> None:
    """Print and persist both the selection checkpoint and the first plateau evidence."""
    def validation_fields(row: dict | None) -> dict | None:
        return {key: value for key, value in row.items() if key == "epoch" or key.startswith("val_")} if row else None

    # Record plateau entry, so a later low Stone rate cannot rewrite the decision made at entry.
    plateau = next((row for row in history if row["val_epochs_without_improvement"] == 5), None)
    summary = {"latest": validation_fields(history[-1]),
               "best": validation_fields(next(row for row in history if row["epoch"] == best_epoch)),
               "first_plateau": validation_fields(plateau)}
    _json(directory / f"{marker}run.json", {**run_report, "validation": summary})

