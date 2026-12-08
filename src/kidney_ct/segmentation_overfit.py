"""Run one fixed batch of synthetic masks through the segmentation training path."""

import logging
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .annotation_geometry import COLORS, write_png
from .classification import _seed_everything
from .files import write_csv
from .inference import Segmenter, mask_views, predict_mask, segmenter_tensor
from .phase1 import _json
from .preprocessing import Letterbox
from .segmentation import UNet, macro_dice, mask_loss, pixel_scores, preprocessing

LOG = logging.getLogger(__name__)


def _phantoms(directory: Path, seed: int) -> list[tuple[Image.Image, np.ndarray]]:
    rng = np.random.default_rng(seed)
    cases = []
    y, x = np.ogrid[:192, :256]
    for index in range(8):
        labels = np.zeros((192, 256), dtype=np.uint8)
        width = 3 + index % 4
        if index < 2:
            labels[((x - 112 - index * 16) / 18)**2 + ((y - 86) / 13)**2 <= 1] = 1
        elif index < 4:
            labels[(((x - 125) / 16)**2 + ((y - 106) / 19)**2 <= 1)
                   | ((x - 137)**2 + (y - 96)**2 <= 100)] = 2
        else:
            # Rasterize an exact-width disk so both odd and even widths are covered.
            cy, cx = 87 + 5 * (index - 4), 109 + 9 * (index - 4)
            yy, xx = np.ogrid[:width, :width]
            disk = (yy - (width - 1) / 2)**2 + (xx - (width - 1) / 2)**2 <= (width / 2)**2
            labels[cy:cy + width, cx:cx + width][disk] = 3
        body = ((x - 128) / 108)**2 + ((y - 96) / 78)**2 <= 1
        pixels = np.where(body, 115, 110) + rng.integers(-2, 3, labels.shape)
        for label, intensity in ((1, 18), (2, 190), (3, 255)):
            pixels[labels == label] = intensity
        pixels = pixels.astype(np.uint8)
        write_png(directory / f"SYNTHETIC_image_{index:02d}.png", pixels)
        write_png(directory / f"SYNTHETIC_truth_{index:02d}.png", labels)
        cases.append((Image.fromarray(pixels), labels))
    return cases


def validate_phantoms(cases: list[tuple[Image.Image, np.ndarray]]) -> None:
    """Verify coordinate inversion and class colours independently of learned weights."""
    for side in (256, 384, 512):
        box = Letterbox(side, 0)
        for image, labels in cases:
            assert box(image).size == (side, side)
            restored = np.asarray(box.inverse_mask(box.mask(Image.fromarray(labels)), image.size))
            assert np.array_equal(labels, restored), f"SYNTHETIC mask alignment failed at {side}"
            for label in (1, 2, 3):
                score = pixel_scores(labels, restored, label)
                assert score is None or score[1] == 1.0
    # Inject known logits through actual inference and check the exact displayed RGB keys.
    demo = Image.new("L", (64, 32))
    params = preprocessing({"image_size": 64, "padding_value": 0})
    logits = torch.zeros(1, 4, 64, 64)
    for label in (1, 2, 3):
        logits[0, label, 20:25, label * 10:label * 10 + 5] = 10
    known = predict_mask(demo, Segmenter(lambda _: logits, params, "SYNTHETIC known logits"))
    colored, _ = mask_views(demo, known, COLORS)
    for label, category in enumerate(COLORS, 1):
        assert known.getpixel((label * 10 + 2, 6)) == label
        assert colored.getpixel((label * 10 + 2, 6)) == COLORS[category]


def overfit(directory: Path, seed: int, steps: int, *, legacy_width_check: bool = False) -> dict:
    """Assert fixed-batch learnability and measure transfer of the same weights across sizes."""
    from matplotlib.figure import Figure

    if not 1 <= steps <= 300:
        raise ValueError("Overfit requires 1 to 300 steps.")
    _seed_everything(seed)
    cases = _phantoms(directory, seed)
    LOG.info("SYNTHETIC fixed training batch: Normal=0 Cyst=2 Tumor=2 Stone=4; val=0 test=0")
    validate_phantoms(cases)
    params = preprocessing({"image_size": 256, "padding_value": 110})
    box = Letterbox(256, 110)
    images = torch.stack([segmenter_tensor(image, params) for image, _ in cases])
    labels = torch.from_numpy(np.stack([np.array(box.mask(Image.fromarray(mask))) for _, mask in cases])).long()
    width = 16 if legacy_width_check else 8
    model = UNet(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006)
    # Equalize each class's CE contribution in this deliberately extreme batch.
    # The standard trainer keeps its own configured clipped frequency weights.
    counts = torch.bincount(labels.flatten(), minlength=4)
    if legacy_width_check:
        # Change width only relative to the first, failed overfit attempt.
        weights = torch.tensor([.2, 5., 5., 10.])
    else:
        weights = counts.float().reciprocal()
        weights /= weights.mean()
    history = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = mask_loss(model(images), labels, weights)
        loss.backward()
        optimizer.step()
        with torch.inference_mode():
            current = model(images)
            loss_value = mask_loss(current, labels, weights).item()
            scores = [[], [], []]
            for truth, pred in zip(labels.numpy(), current.argmax(1).numpy()):
                for label, values in enumerate(scores, 1):
                    score = pixel_scores(truth, pred, label)
                    if score is not None:
                        values.append(score[0])
            mean_dice = macro_dice(scores)
        history.append({"step": step, "loss": loss_value, "mean_dice": mean_dice})
        if step % 10 == 0:
            LOG.info("SYNTHETIC overfit step=%d loss=%.5f Dice=%.5f", step, loss_value, mean_dice)
        if mean_dice >= .9:
            break
    write_csv(directory / "SYNTHETIC_overfit_history.csv", history[0], history)
    figure = Figure(figsize=(9, 4), layout="constrained")
    for ax, metric in zip(figure.subplots(1, 2), ("loss", "mean_dice")):
        ax.plot([row["step"] for row in history], [row[metric] for row in history])
        ax.set(xlabel="Optimizer step", ylabel=metric.replace("_", " ").title())
    figure.suptitle("SYNTHETIC one-batch overfit")
    figure.savefig(directory / "SYNTHETIC_overfit_curves.png", dpi=150)
    if not legacy_width_check:
        assert mean_dice >= .9, f"SYNTHETIC one-batch Dice {mean_dice:.5f} fell below 0.9"
    detections = []
    for side in (256, 384, 512):
        segmenter = Segmenter(model.eval(), {**params, "image_size": side}, "SYNTHETIC U-Net")
        for image, truth in cases[4:]:
            prediction = np.asarray(predict_mask(image, segmenter))
            score = pixel_scores(truth, prediction, 3)
            detections.append({"resolution": side, "width_px": int(np.ptp(np.nonzero(truth == 3)[1])) + 1,
                               "detected": bool(np.any((truth == 3) & (prediction == 3))),
                               "dice": score[0], "iou": score[1]})
    report = {"dataset": "SYNTHETIC", "images": len(cases), **history[-1],
              "train_pixel_counts": counts.tolist(), "class_weights": weights.tolist(), "base_channels": width,
              "step_reached_0_9": step if mean_dice >= .9 else None, "legacy_width_check": legacy_width_check,
              "alignment_iou": 1.0, "class_index_and_color": "passed", "stones": detections}
    _json(directory / "SYNTHETIC_overfit_metrics.json", report)
    LOG.info("SYNTHETIC overfit %s", report)
    return report
