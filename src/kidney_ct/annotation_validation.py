"""Enforce review gates and report edits and blinded-reference agreement."""

import logging
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from .annotation_data import (
    ABNORMAL, PIXEL_LABELS, REFERENCE_COLUMNS, REVIEW_COLUMNS, AnnotationItem, AnnotationSettings,
    load_cohorts, load_ledger, verify_test_freeze,
)
from .annotation_geometry import dice, read_mask
from .annotation_review import actor_key, approved_mask, eligible_mask
from .config import CLASSES, SPLITS
from .files import digest, staging_file

LOG = logging.getLogger(__name__)


def _reference_path(
    settings: AnnotationSettings, item: AnnotationItem, row: dict[str, str],
    review: dict[str, str],
) -> Path:
    """Require a current reference from someone outside the correction and review roles."""
    who = actor_key(row["annotator"])
    if not who or row["blinded"] != "true" or who in {
        actor_key(review["corrector"]), actor_key(review["checker"]),
    }:
        raise ValueError("Blinded reference attestation and an independent annotator are required.")
    mask = item.artifact(settings.data, "reference_masks", ".png")
    json_path = item.artifact(settings.data, "reference_annotations", ".json")
    if digest(json_path) != row["annotation_sha256"] or digest(mask) != row["mask_sha256"]:
        raise ValueError("The from-scratch reference changed after it was recorded.")
    read_mask(mask, item)
    return mask


def annotation_gate(
    settings: AnnotationSettings, mode: str, *, verify_masks: bool = True,
    partial_minimums: dict[str, int] | None = None,
) -> list[tuple[AnnotationItem, Path]]:
    """Return the only image/mask pairs permitted at training or final evaluation."""
    if mode not in ("train", "test"):
        raise ValueError("Annotation gate mode must be train or test.")
    if partial_minimums is not None and (
        mode != "train" or set(partial_minimums) != {"train", "val"}
        or any(type(minimum) is not int or minimum < 1 for minimum in partial_minimums.values())
    ):
        raise ValueError("Partial eligibility is available only for training and requires positive train and val minimums.")
    if mode == "test":
        # Validate cohort identity first so an incomplete run still reports its per-class blockers.
        verify_test_freeze(settings, verify_masks=False)
    cohort, reference = load_cohorts(settings)
    ledger = load_ledger(settings.metadata / "annotation_log.csv", cohort, REVIEW_COLUMNS)
    required = ("train", "val") if mode == "train" else ("test",)
    rounds = set(settings.train_rounds) if mode == "train" else {1, 2}
    ready: dict[str, list[tuple[AnnotationItem, Path]]] = defaultdict(list)
    blockers = []
    test_masks_waiting = 0
    references_waiting = 0
    counts = {(split, category): [0, 0] for split in SPLITS for category in CLASSES}
    for item in cohort:
        if item.cohort_round not in rounds:
            continue
        counter = counts[item.split, item.category]
        counter[1] += 1
        if item.split not in required:
            # Report held-out approval statuses from the ledger without opening held-out images or masks.
            counter[0] += ledger[item.image]["status"] == "approved"
            continue
        if (partial_minimums is not None and item.category in ABNORMAL
                and ledger[item.image]["status"] != "approved"):
            continue
        if (partial_minimums is not None and item.category == "Normal"
                and not item.artifact(settings.data, "masks", ".png").is_file()):
            continue
        try:
            mask = eligible_mask(settings, item, ledger[item.image])
            if mask is None:
                continue
            counter[0] += 1
            ready[item.split].append((item, mask))
        except (OSError, ValueError) as error:
            if item.split in required and item.cohort_round in rounds:
                blockers.append(f"{item.image}: {error}")
                if mode == "test" and item.split == "test":
                    test_masks_waiting += 1
    for split in SPLITS:
        LOG.info("%s %s (rounds %s): %s", split, "verified eligible mask counts" if split in required
                 else "ledger approved counts (no masks opened)", sorted(rounds),
                 ", ".join(f"{name} {counts[split, name][0]}/{counts[split, name][1]}" for name in CLASSES))
    if partial_minimums is not None:
        for split in required:
            minimum = partial_minimums[split]
            for category in ABNORMAL:
                count = counts[split, category][0]
                if count < minimum:
                    blockers.append(f"{split} {category}: {count}/{minimum} approved masks for PARTIAL.")
    if mode == "test":
        reference_rows = load_ledger(settings.metadata / "reference_log.csv", reference, REFERENCE_COLUMNS)
        reference_counts = dict.fromkeys(ABNORMAL, 0)
        for item in reference:
            try:
                _reference_path(settings, item, reference_rows[item.image], ledger[item.image])
                reference_counts[item.category] += 1
            except (OSError, ValueError) as error:
                blockers.append(f"{item.image} (blinded reference): {error}")
                references_waiting += 1
        LOG.info("Blinded reference counts: %s", ", ".join(
            f"{name} {count}/{settings.blinded_reference_per_class}" for name, count in reference_counts.items()
        ))
        LOG.info(
            "blinded_reference_per_class=%d; test masks waiting=%d; blinded references waiting=%d; total waiting=%d",
            settings.blinded_reference_per_class, test_masks_waiting, references_waiting,
            test_masks_waiting + references_waiting,
        )
    if blockers:
        for failure in blockers[:8]:
            LOG.warning("%s", failure)
        raise ValueError(f"{mode} annotation gate blocked by {len(blockers)} missing or invalid masks.")
    if mode == "test" and verify_masks:
        verify_test_freeze(settings)
    return [pair for split in required for pair in ready[split] if pair[0].cohort_round in rounds]


def _comparison_image(path: Path, category: str) -> np.ndarray:
    if not path.stem.startswith(f"{category.lower()}_"):
        raise ValueError(f"{path.name}: mask filename prefix must match {category}.")
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "L":
            raise ValueError(f"{path}: expected a single-channel uint8 PNG.")
        mask = np.array(image, dtype=np.uint8)
    if not set(np.unique(mask).tolist()) <= {0, PIXEL_LABELS[category]}:
        raise ValueError(f"{path}: mask has an unexpected pixel class.")
    return mask


def agreement(
    first: Path, second: Path, selection: Iterable[AnnotationItem] | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Measure mean per-image Dice and omit classes absent from both masks."""
    if not first.is_dir() or not second.is_dir():
        raise ValueError("Provide two existing mask directories.")
    if selection is None:
        a = {path.relative_to(first) for path in first.glob("*/*.png")}
        b = {path.relative_to(second) for path in second.glob("*/*.png")}
        if a != b:
            raise ValueError("Mask directories contain different image names; provide an explicit reference subset.")
        paths = sorted(a)
    else:
        paths = [Path(item.category) / Path(item.image).with_suffix(".png").name for item in selection]
    values: dict[str, list[float]] = defaultdict(list)
    for path in paths:
        category = path.parent.name
        if category not in CLASSES:
            raise ValueError(f"Unknown mask class folder {category}.")
        score = dice(_comparison_image(first / path, category), _comparison_image(second / path, category),
                     PIXEL_LABELS[category])
        if category in ABNORMAL and score is not None:
            values[category].append(score)
    return {name: {"images_scored": len(scores), "mean_dice": mean(scores)} for name, scores in values.items()}


def annotation_metrics(settings: AnnotationSettings) -> dict[str, object]:
    """Publish metrics only for current approvals and a complete blinded reference set."""
    cohort, reference = load_cohorts(settings)
    ledger = load_ledger(settings.metadata / "annotation_log.csv", cohort, REVIEW_COLUMNS)
    ref_ledger = load_ledger(settings.metadata / "reference_log.csv", reference, REFERENCE_COLUMNS)
    classes = {}
    for category in ABNORMAL:
        metrics = dict.fromkeys(("accepted_unchanged", "edited_lightly", "edited_heavily", "redrawn"), 0)
        scores = []
        for item in cohort:
            if item.category != category or ledger[item.image]["status"] != "approved":
                continue
            row = ledger[item.image]
            approved_mask(settings, item, row)
            score = float(row["edit_dice"])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"{item.image}: invalid recorded edit Dice.")
            scores.append(score)
            if row["review_outcome"] == "redraw":
                metrics["redrawn"] += 1
            elif row["review_outcome"] == "accept":
                metrics["accepted_unchanged"] += 1
            else:
                metrics["edited_lightly" if score >= 0.90 else "edited_heavily"] += 1
        classes[category] = {
            "approved_proposals": len(scores), "mean_edit_dice": mean(scores) if scores else None,
            **{f"share_{key}": count / len(scores) if scores else None for key, count in metrics.items()},
        }
    ready = dict.fromkeys(ABNORMAL, 0)
    for item in reference:
        try:
            approved_mask(settings, item, ledger[item.image])
            _reference_path(settings, item, ref_ledger[item.image], ledger[item.image])
            ready[item.category] += 1
        except (OSError, ValueError):
            continue
    complete = bool(reference) and all(count == settings.blinded_reference_per_class for count in ready.values())
    return {
        "per_class": classes,
        "human_reference_check": {
            "enabled": bool(reference), "complete": complete, "ready_counts": ready,
            "required_per_class": settings.blinded_reference_per_class,
            "agreement": agreement(settings.data / "reference_masks", settings.data / "masks", reference)
            if complete else None,
        },
    }


def export_annotation(settings: AnnotationSettings) -> Path:
    """Package the recorded prompt evidence and review ledger for submission."""
    annotation_gate(settings, "train")
    annotation_gate(settings, "test")
    items, _ = load_cohorts(settings)
    ledger = load_ledger(settings.metadata / "annotation_log.csv", items, REVIEW_COLUMNS)
    output = settings.outputs / "submission" / "annotation_artifacts.zip"
    with staging_file(output) as temporary:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for name in ("annotation_log.csv", "annotation_set.csv", "reference_set.csv", "reference_log.csv"):
                archive.write(settings.metadata / name, name)
            for item in items:
                if item.category in ABNORMAL:
                    prompt = item.artifact(settings.data, "prompts", ".json")
                    if digest(prompt) != ledger[item.image]["prompt_sha256"]:
                        raise ValueError(f"{item.image}: the recorded prompt changed.")
                    archive.write(prompt, prompt.relative_to(settings.data).as_posix())
        temporary.replace(output)
    return output
