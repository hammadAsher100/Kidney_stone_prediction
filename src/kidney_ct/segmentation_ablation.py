"""Separate encoder width from loss weighting on one reproducible synthetic batch."""

import logging
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from .annotation_geometry import write_png
from .classification import _seed_everything
from .config import CLASSES
from .files import write_csv
from .phase1 import _json
from .segmentation import (UNet, class_weight_statistics, crop_pair, image_tensor, macro_dice, mask_loss,
                           pixel_scores, preprocessing)

LOG = logging.getLogger(__name__)
LEARNING_RATE = .006


def _batch(directory: Path, seed: int, crop: int, *, full_frame: bool = False
           ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Generate full-size masks, then take the same centre crop for every condition."""
    rng = np.random.default_rng(seed)
    x_grid, y_grid = np.meshgrid(np.arange(512), np.arange(512))
    images, labels = [], []
    counts = np.zeros(4, dtype=np.int64)
    params = preprocessing({"image_size": 512, "padding_value": 0})
    start = (512 - crop) // 2
    window = slice(None) if full_frame else slice(start, start + crop)
    for i in range(8):
        mask = np.zeros((512, 512), dtype=np.uint8)
        cx, cy = 221 + 9 * i, 242 + 10 * (i % 4)
        if i < 2:
            mask[((x_grid - cx) / (23 + 7 * i))**2 + ((y_grid - cy) / (19 + 4 * i))**2 <= 1] = 1
        elif i < 4:
            mask[(((x_grid - cx) / (30 + 4 * (i - 2)))**2 + ((y_grid - cy) / 32)**2 <= 1)
                 | ((x_grid - cx - 27)**2 + (y_grid - cy + 16)**2 <= 16**2)] = 2
        else:
            width = i - 1
            y, x = np.ogrid[:width, :width]
            disk = (x - (width - 1) / 2)**2 + (y - (width - 1) / 2)**2 <= (width / 2)**2
            mask[cy:cy + width, cx:cx + width][disk] = 3
        body = ((x_grid - 256) / 206)**2 + ((y_grid - 256) / 190)**2 <= 1
        pixels = (np.where(body, 115, 110) + rng.integers(-2, 3, mask.shape)).astype(np.uint8)
        for label, intensity in ((1, 18), (2, 190), (3, 255)):
            pixels[mask == label] = intensity
        write_png(directory / f"SYNTHETIC_image_{i:02d}.png", pixels)
        write_png(directory / f"SYNTHETIC_mask_{i:02d}.png", mask)
        counts += np.bincount(mask.ravel(), minlength=4)
        images.append(image_tensor(Image.fromarray(pixels), params)[:, window, window])
        labels.append(mask[window, window].copy())
    targets = np.stack(labels)
    if not np.array_equal(counts[1:], np.bincount(targets.ravel(), minlength=4)[1:]):
        raise ValueError("Synthetic crop truncated a lesion.")
    return torch.stack(images).contiguous(memory_format=torch.channels_last), torch.from_numpy(targets).long(), counts


def _scores(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float, int]:
    scores = [[], [], []]
    stone_blobs = []
    for target, guess in zip(actual, predicted):
        for label, values in enumerate(scores, 1):
            result = pixel_scores(target, guess, label)
            if result is not None:
                values.append(result[0])
                if label == 3 and np.any(target == 3):
                    stone_blobs.append(result[0])
    return macro_dice(scores), float(np.mean(stone_blobs)), sum(score > 0 for score in stone_blobs)


def run_ablation(directory: Path, seed: int, steps: int, options: dict,
                 selected: tuple[str, ...], *, random_crops: bool = False) -> None:
    """Run controlled arms with common inputs, loss, optimizer, and stopping rule."""
    if not 1 <= steps <= 300:
        raise ValueError("Ablation requires 1 to 300 steps.")
    from matplotlib.figure import Figure

    crop = options["train_crop_size"]
    if not 128 <= crop <= 512:
        raise ValueError("The ablation needs a common crop between 128 and 512 pixels.")
    images, labels, counts = _batch(directory, seed, crop)
    if random_crops:
        full_images, full_labels, _ = _batch(directory, seed, crop, full_frame=True)
    width = options["base_channels"]
    low, high = options["class_weight_min"], options["class_weight_max"]
    production = class_weight_statistics(counts, low, high)
    raw = np.asarray(list(production["class_weights_raw"].values()))
    clipped = np.asarray(list(production["class_weights_clipped"].values()))
    inverse = 1.0 / counts
    inverse /= inverse.mean()
    variants = {
        "a": (width, clipped, "production"),
        "b": (width, inverse, "inverse_frequency"),
        "c": (2 * width, clipped, "production"),
        "d": (2 * width, inverse, "inverse_frequency"),
        "e": (width, raw.clip(low, max(128, high)), "wider_clip_experiment"),
    }
    for key in selected:
        base, values, weighting = variants[key]
        _seed_everything(seed)
        rng = random.Random(seed)
        model = UNet(base).to(memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=options["weight_decay"])
        weights = torch.tensor(values, dtype=torch.float32)
        history = []
        started = perf_counter()
        target_array = labels.numpy()
        for completed in range(steps + 1):
            optimizer.zero_grad(set_to_none=True)
            train_images, train_labels = images, labels
            if random_crops:
                crops = [crop_pair(image, mask, crop, options["lesion_crop_prob"], rng)
                         for image, mask in zip(full_images, full_labels)]
                x, y = zip(*crops)
                train_images = torch.stack(x).contiguous(memory_format=torch.channels_last)
                train_labels = torch.stack(y)
            if completed < steps:
                logits = model(train_images)
                loss = mask_loss(logits, train_labels, weights)
            else:
                with torch.no_grad():
                    logits = model(train_images)
                    loss = mask_loss(logits, train_labels, weights)
            # GroupNorm has the same forward in training and evaluation. Score these weights before updating.
            prediction = logits.detach().argmax(1).numpy()
            sampled_dice = None
            if random_crops:
                sampled_dice, _, _ = _scores(train_labels.numpy(), prediction)
                # A fixed view of every training lesion keeps the threshold comparable between runs.
                with torch.no_grad():
                    prediction = model(images).argmax(1).numpy()
            dice, stone, detected = _scores(target_array, prediction)
            history.append({"step": completed, "loss": float(loss.detach()), "mean_dice": dice,
                            "stone_blob_dice": stone, "stones_detected": detected,
                            "sampled_crop_mean_dice": sampled_dice})
            if completed % 10 == 0 or dice >= .9:
                LOG.info("SYNTHETIC ablation %s width=%d step=%d Dice=%.5f Stone=%.5f seconds=%.1f",
                         key, base, completed, dice, stone, perf_counter() - started)
            if dice >= .9 or completed == steps:
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), options["gradient_clip"])
            optimizer.step()
        prefix = f"SYNTHETIC_arm_{key}_"
        write_csv(directory / f"{prefix}history.csv", history[0], history)
        figure = Figure(figsize=(10, 3), layout="constrained")
        for ax, metric in zip(figure.subplots(1, 3), ("loss", "mean_dice", "stone_blob_dice")):
            ax.plot([row["step"] for row in history], [row[metric] for row in history])
            ax.set(xlabel="Optimizer step", ylabel=metric.replace("_", " ").title())
        figure.suptitle(f"SYNTHETIC ablation arm {key}")
        figure.savefig(directory / f"{prefix}curves.png", dpi=140)
        _json(directory / f"{prefix}metrics.json", {
            "dataset": "SYNTHETIC", "arm": key, "seed": seed, "images": len(images),
            "full_frame_size": 512, "fixed_crop_size": crop, "augmentation": False,
            "crop_mode": "random_production_sampler" if random_crops else "fixed_centre",
            "lesion_crop_prob": options["lesion_crop_prob"] if random_crops else None,
            "dice_view": "fixed_centre_training_views",
            "base_channels": base, "weighting": weighting, "weights_used": dict(zip(CLASSES, values.tolist())),
            "learning_rate": LEARNING_RATE, **production, **history[-1],
            "step_reached_0_9": completed if dice >= .9 else None, "seconds": perf_counter() - started,
        })
