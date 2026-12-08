"""Metrics shared by future segmentation evaluation and report generation."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from .annotation_data import PIXEL_LABELS


@dataclass
class SegmentationScoreboard:
    """Aggregate original-resolution overlap from decoded masks or their confusion counts."""

    minimum_area_px2: int
    scores: dict[str, list[tuple[float, float]]] = field(default_factory=lambda: {
        category: [] for category, label in PIXEL_LABELS.items() if label
    })
    subset: list[tuple[float, float]] = field(default_factory=list)
    false_images: int = 0
    false_pixels: int = 0

    def update(self, truth: np.ndarray, prediction: np.ndarray, *, normal: bool) -> None:
        matrix = np.bincount((truth.astype(np.int64) * 4 + prediction).ravel(), minlength=16).reshape(4, 4)
        self.update_matrix(matrix, normal=normal)

    def update_matrix(self, matrix: np.ndarray, *, normal: bool) -> None:
        actual = matrix.sum(axis=1, dtype=np.int64)
        predicted = matrix.sum(axis=0, dtype=np.int64)
        if normal:
            false = int(predicted[1:].sum())
            self.false_pixels += false
            self.false_images += int(false > 0)
        for category in self.scores:
            label = PIXEL_LABELS[category]
            a, p, overlap = int(actual[label]), int(predicted[label]), int(matrix[label, label])
            if a + p:
                values = (2 * overlap / (a + p), overlap / (a + p - overlap))
                self.scores[category].append(values)
                if category == 'Stone' and a >= self.minimum_area_px2:
                    self.subset.append(values)

    def report(self) -> dict:
        def aggregate(rows):
            return {'images_scored': len(rows), 'dice': mean(x[0] for x in rows) if rows else None,
                    'iou': mean(x[1] for x in rows) if rows else None}
        per_class = {category: aggregate(rows) for category, rows in self.scores.items()}
        average = {key: mean(v[key] for v in per_class.values() if v[key] is not None)
                   if any(v[key] is not None for v in per_class.values()) else None for key in ('dice', 'iou')}
        return {'per_class': per_class, 'average': average,
                'stone_scoring': {'all_stones': per_class['Stone'],
                                  'minimum_original_gt_area_px2': self.minimum_area_px2,
                                  'stones_at_or_above_minimum_area': aggregate(self.subset)},
                'false_abnormal_images': self.false_images, 'false_abnormal_pixels': self.false_pixels}


@dataclass
class ValidationStoneMetrics:
    """Accumulate original-resolution Stone trigger metrics without retaining masks."""

    minimum_area_px2: int
    gt_images: int = 0
    detected_images: int = 0
    normal_false_pixels: int = 0
    all_dice: list[float] = field(default_factory=list)
    subset_dice: list[float] = field(default_factory=list)

    def update(self, truth: np.ndarray, prediction: np.ndarray, *, normal: bool) -> None:
        label = PIXEL_LABELS["Stone"]
        actual, predicted = truth == label, prediction == label
        actual_area, predicted_area = int(actual.sum()), int(predicted.sum())
        if normal:
            self.normal_false_pixels += predicted_area
        if actual_area:
            self.gt_images += 1
            self.detected_images += predicted_area > 0
        if actual_area or predicted_area:
            dice = 2 * int(np.count_nonzero(actual & predicted)) / (actual_area + predicted_area)
            self.all_dice.append(dice)
            if actual_area >= self.minimum_area_px2:
                self.subset_dice.append(dice)

    def report(self) -> dict[str, int | float | None]:
        return {
            "val_stone_detection_rate": self.detected_images / self.gt_images if self.gt_images else None,
            "val_stone_gt_images": self.gt_images,
            "val_stone_detected_images": self.detected_images,
            "val_stone_dice_all": mean(self.all_dice) if self.all_dice else None,
            "val_stone_dice_all_images": len(self.all_dice),
            "val_stone_dice_subset": mean(self.subset_dice) if self.subset_dice else None,
            "val_stone_dice_subset_images": len(self.subset_dice),
            "val_stone_subset_minimum_gt_area_px2": self.minimum_area_px2,
            "val_false_stone_pixels_on_normal": self.normal_false_pixels,
        }


def stone_metrics(
    masks: Iterable[tuple[np.ndarray, np.ndarray]], minimum_area_px2: int,
) -> dict[str, dict[str, float | int | None]]:
    """Score all Stone cases and the prespecified GT-area subset.

    A Stone absent from both masks is omitted; if it appears in only one mask,
    its Dice and IoU are zero. Subset membership uses ground-truth area only.
    """
    if type(minimum_area_px2) is not int or minimum_area_px2 < 0:
        raise ValueError("stone_min_area_px2_for_subset must be a nonnegative integer.")
    all_scores: list[tuple[float, float]] = []
    subset_scores: list[tuple[float, float]] = []
    label = PIXEL_LABELS["Stone"]
    for truth, prediction in masks:
        if truth.shape != prediction.shape:
            raise ValueError("Stone metric masks must have matching dimensions.")
        actual, predicted = truth == label, prediction == label
        actual_area, predicted_area = int(actual.sum()), int(predicted.sum())
        if actual_area == 0 and predicted_area == 0:
            continue
        intersection = int(np.count_nonzero(actual & predicted))
        union = int(np.count_nonzero(actual | predicted))
        dice = 2 * intersection / (actual_area + predicted_area)
        iou = intersection / union
        value = (dice, iou)
        all_scores.append(value)
        if actual_area >= minimum_area_px2:
            subset_scores.append(value)

    def summarize(values: list[tuple[float, float]]) -> dict[str, float | int | None]:
        return {
            "images_scored": len(values),
            "dice": sum(value[0] for value in values) / len(values) if values else None,
            "iou": sum(value[1] for value in values) / len(values) if values else None,
        }

    return {"all_stones": summarize(all_scores), "stones_at_or_above_minimum_area": summarize(subset_scores)}


def stone_metrics_from_config(
    masks: Iterable[tuple[np.ndarray, np.ndarray]], config: Path,
) -> dict[str, dict[str, float | int | None]]:
    """Use the declared threshold so evaluation cannot select it after scoring."""
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    threshold = document["stone_scoring"]["stone_min_area_px2_for_subset"]
    return stone_metrics(masks, threshold)
