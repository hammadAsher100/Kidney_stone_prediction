"""Score frozen masks and publish traceable prediction and figure artifacts."""

from pathlib import Path
import logging

import numpy as np
from PIL import Image
import torch

from .annotation_data import ABNORMAL, AI_MASK_BANNER, PIXEL_LABELS
from .annotation_geometry import COLORS, write_png
from .config import CLASSES
from .files import write_csv
from .inference import Classifier, Segmenter, decode_logits, mask_logits, mask_views, predict, predict_mask
from .phase1 import _json
from .segmentation import SegmentationDataset, pixel_scores, restore_mask
from .segmentation_scoring import SegmentationScoreboard, stone_metrics

LOG = logging.getLogger(__name__)


def _aggregate(pairs: list[tuple[float, float]]) -> dict:
    return {"images_scored": len(pairs), "dice": float(np.mean([p[0] for p in pairs])) if pairs else None,
            "iou": float(np.mean([p[1] for p in pairs])) if pairs else None}


def _confidence(value: str) -> str:
    if not value:
        return "unavailable"
    number = float(value)
    if not 0 <= number <= 1:
        raise ValueError(f"Invalid proposal confidence {value!r}.")
    return "low" if number < .5 else "medium" if number < .8 else "high"


def _figure(examples: list[dict], path: Path, synthetic: bool, ai_masks: bool = False) -> None:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 2.25 * len(examples)), layout="constrained")
    axes = figure.subplots(len(examples), 4, squeeze=False)
    figure.suptitle(("SYNTHETIC | " if synthetic else "") + "Segmentation test examples · model predictions")
    for example, panels in zip(examples, axes):
        for panel in panels:
            panel.axis("off")
        row = example["row"]
        panels[0].imshow(example["image"], cmap="gray")
        title = f'{row["true_class"]} | predicted {row["predicted_class"]}'
        if example.get("failure"):
            title += "\nMask differs from reference"
        panels[0].set_title(title)
        if row["true_class"] == "Normal":
            continue
        reference, _ = mask_views(example["image"], Image.fromarray(example["truth"]), COLORS)
        prediction, highlighted = mask_views(example["image"], Image.fromarray(example["prediction"]), COLORS)
        reference_title = ("Known synthetic mask" if synthetic else
                           "AI-generated reference mask" if ai_masks else "Student-marked mask")
        for panel, image, title in zip(panels[1:], [reference, prediction, highlighted],
                                       [reference_title, "Model mask", "Highlighted image"]):
            panel.imshow(image)
            panel.set_title(title)
    figure.savefig(path, dpi=150)


@torch.inference_mode()
def evaluate(dataset: SegmentationDataset, classifier: Classifier, segmenter: Segmenter,
             ledger: dict, directory: Path, figure_path: Path, explanation_path: Path,
             checkpoint_hash: str, stone_threshold: int, marker: str, forced: bool,
             classifier_hash: str | None, *, ai_masks: bool = False, dual_decoding: bool = False) -> dict:
    """Score original-resolution masks under the same missing-class rule for every image."""
    scored = {category: [] for category in ABNORMAL}
    buckets = {bucket: {category: [] for category in ABNORMAL}
               for bucket in ("low", "medium", "high", "unavailable")}
    rows, stone_pairs = [], []
    first_by_class, worst_abnormal, failed_normal = {}, None, None
    false_images = false_pixels = 0
    board = {mode: SegmentationScoreboard(stone_threshold) for mode in ('unconstrained', 'class_conditioned')}
    for index, (item, _) in enumerate(dataset.pairs):
        truth = dataset.labels(index)
        with Image.open(dataset.root / item.image) as source:
            # The classifier expects RGB. The segmenter converts to grayscale itself.
            image = source.convert("RGB")
        output = predict(image, classifier)
        if dual_decoding:
            logits = mask_logits(image, segmenter)
            for mode, condition in (('unconstrained', None), ('class_conditioned', CLASSES.index(output.category))):
                decoded = np.asarray(restore_mask(decode_logits(logits, segmenter.offsets, condition), dataset.box, image.size))
                board[mode].update(truth, decoded, normal=item.category == 'Normal')
                alternate = directory / mode / item.category / (Path(item.image).stem + '.png')
                write_png(alternate, decoded)
                if (mode == 'class_conditioned') == segmenter.class_conditioned:
                    prediction = decoded
        else:
            prediction = np.asarray(predict_mask(image, segmenter))
        active = prediction != 0
        pixels = int(active.sum())
        dominant = CLASSES[1 + int(np.bincount(prediction[active], minlength=4)[1:].argmax())] if pixels else "Normal"
        ys, xs = np.nonzero(active)
        region = (("upper" if ys.mean() < image.height / 2 else "lower") + " " +
                  ("left" if xs.mean() < image.width / 2 else "right")) if pixels else ""
        bucket = _confidence(ledger.get(item.image, {}).get("proposal_confidence", ""))
        mask_path = directory / "masks" / item.category / (Path(item.image).stem + ".png")
        write_png(mask_path, prediction)
        row = {"image": item.image, "true_class": item.category, "predicted_class": output.category,
               "confidence": output.scores[output.category], "mask_dominant_class": dominant,
               "disagreement": output.category != dominant, "predicted_mask": mask_path.relative_to(directory).as_posix(),
               "mask_area_fraction": pixels / prediction.size, "image_region": region,
               "proposal_confidence_bucket": bucket, "checkpoint_sha256": checkpoint_hash}
        for category in ABNORMAL:
            result = pixel_scores(truth, prediction, PIXEL_LABELS[category])
            row[f"{category.lower()}_dice"], row[f"{category.lower()}_iou"] = result or ("", "")
            if result is not None:
                scored[category].append(result)
                if category == item.category:
                    buckets[bucket][category].append(result)
        # Keep only Stone indicator masks for the shared scorer.
        if item.category == "Stone" or dominant == "Stone" or (prediction == 3).any():
            stone_pairs.append((np.where(truth == 3, 3, 0).astype(np.uint8),
                                np.where(prediction == 3, 3, 0).astype(np.uint8)))
        if item.category == "Normal":
            false_images += pixels > 0
            false_pixels += pixels
        rows.append(row)
        differs = bool(np.any(truth != prediction))
        example = {"row": row, "image": image, "truth": truth, "prediction": prediction, "failure": differs}
        first_by_class.setdefault(item.category, example)
        if differs and item.category in ABNORMAL:
            score = row[f"{item.category.lower()}_dice"]
            if worst_abnormal is None or score < worst_abnormal[0]:
                worst_abnormal = (score, example)
        elif item.category == "Normal" and pixels and failed_normal is None:
            failed_normal = example

    selected = list(first_by_class.values())
    failure = worst_abnormal[1] if worst_abnormal else failed_normal
    if failure is not None and all(failure is not entry for entry in selected):
        selected.append(failure)
    if len(selected) < 5:
        included = {e["row"]["image"] for e in selected}
        for row in rows:
            if row["image"] in included:
                continue
            item, truth_path = next(pair for pair in dataset.pairs if pair[0].image == row["image"])
            from .annotation_geometry import read_mask
            with Image.open(dataset.root / item.image) as source, Image.open(directory / row["predicted_mask"]) as pred:
                truth, prediction = read_mask(truth_path, item), np.array(pred)
                selected.append({"row": row, "image": source.convert("RGB"), "truth": truth,
                                 "prediction": prediction, "failure": bool(np.any(truth != prediction))})
            break
    explanations = []
    for example in selected:
        row = example["row"]
        actual, pred = example["truth"], example["prediction"]
        missing = np.any((actual != 0) & (actual != pred))
        extra = np.any((pred != 0) & (actual != pred))
        comparison = ", ".join(text for present, text in [(missing, "misses part"), (extra, "adds extra")] if present)
        category = row["true_class"].lower()
        explanations.append({"image": row["image"], "predicted class": row["predicted_class"],
                             "confidence": row["confidence"], "mask area fraction": row["mask_area_fraction"],
                             "image region": row["image_region"], "Dice": row.get(f"{category}_dice", ""),
                             "IoU": row.get(f"{category}_iou", ""), "comparison": comparison or "matches", "Why": ""})
    metrics = {category: _aggregate(scored[category]) for category in ABNORMAL}
    average = {metric: float(np.mean(values)) if values else None for metric in ("dice", "iou")
               for values in [[stat[metric] for stat in metrics.values() if stat[metric] is not None]]}
    report = {"dataset": "SYNTHETIC" if marker else "real", "checkpoint_sha256": checkpoint_hash, "forced": forced,
              "classifier_checkpoint_sha256": classifier_hash,
              "use_ai_masks_without_review": ai_masks, "mask_disclosure": AI_MASK_BANNER if ai_masks else "",
              "images": len(rows), "per_class": metrics, "average": average,
              "stone_scoring": {"minimum_original_gt_area_px2": stone_threshold,
                                **stone_metrics(stone_pairs, stone_threshold)},
              "by_proposal_confidence": {bucket: {cat: _aggregate(values) for cat, values in group.items()}
                                         for bucket, group in buckets.items()},
              "false_abnormal_images": false_images, "false_abnormal_pixels": false_pixels,
              "classifier_mask_disagreements": sum(r["disagreement"] for r in rows),
              "figure_contains_mask_failure": failure is not None}
    if dual_decoding:
        report['decoding'] = {mode: accumulator.report() for mode, accumulator in board.items()}
        report['app_decoding'] = 'class_conditioned' if segmenter.class_conditioned else 'unconstrained'
        report['logit_offsets'] = list(segmenter.offsets)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    _figure(selected, figure_path, bool(marker), ai_masks)
    write_csv(directory / f"{marker}predictions.csv", rows[0], rows)
    write_csv(explanation_path, explanations[0], explanations)
    _json(directory / f"{marker}test_metrics.json", report)
    LOG.info("%stest metrics %s", marker, report)
    return report

