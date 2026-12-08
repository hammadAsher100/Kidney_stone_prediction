"""Create quantitative reports for human-reviewed annotation evidence."""

import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .annotation_data import ABNORMAL, PIXEL_LABELS, REVIEW_COLUMNS, AnnotationSettings, load_cohorts, load_ledger, read_rows
from .annotation_geometry import dice, polygon_mask, read_mask
from .annotation_review import _proposal_mask, approved_mask, reviewed_geometry
from .files import write_csv
from .preprocessing import Letterbox

LOG = logging.getLogger(__name__)


def compare_proposals(settings: AnnotationSettings) -> list[dict[str, object]]:
    """Aggregate proposal-to-human geometry metrics without exposing blind references."""
    cohort, references = load_cohorts(settings)
    blinded = {Path(item.image).stem.casefold() for item in references}
    ledger = load_ledger(settings.metadata / "annotation_log.csv", cohort, REVIEW_COLUMNS)
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    pending: dict[tuple[str, str], int] = defaultdict(int)
    for item in cohort:
        row = ledger[item.image]
        if item.category not in ABNORMAL or Path(item.image).stem.casefold() in blinded:
            continue
        configured_method = (
            "threshold-in-box" if settings.proposal_methods[item.category] == "threshold" else settings.proposal_tool
        )
        method = row.get("proposal_tool", "").strip() or configured_method
        if row["status"] == "pending" and "below minimum area" in row.get("notes", "").casefold():
            pending[item.category, method] += 1
        if row["status"] not in {"human_corrected", "approved"} or not row.get("proposal_sha256"):
            continue
        proposal = _proposal_mask(settings, item, row)
        if row["status"] == "approved":
            approved_mask(settings, item, row)
            final = read_mask(item.artifact(settings.data, "masks", ".png"), item)
        else:
            final_path = reviewed_geometry(settings, item, row)
            final = polygon_mask(final_path, item)
        label = PIXEL_LABELS[item.category]
        proposed, truth = proposal == label, final == label
        overlap = int(np.count_nonzero(proposed & truth))
        score = dice(proposal, final, label)
        if score is None:
            continue
        union = int(np.count_nonzero(proposed | truth))
        px, py = np.nonzero(proposed)
        tx, ty = np.nonzero(truth)
        centroid_distance = math.hypot(float(ty.mean() - py.mean()), float(tx.mean() - px.mean()))
        proposal_area, final_area = int(proposed.sum()), int(truth.sum())
        area_ratio = final_area / proposal_area if proposal_area else math.inf
        edit = float(row["edit_dice"]) if row.get("edit_dice") else score
        if row.get("review_outcome") == "redraw":
            bucket = "redrawn"
        elif edit == 1.0:
            bucket = "unchanged"
        elif edit >= 0.9:
            bucket = "lightly edited"
        else:
            bucket = "heavily edited"
        groups[item.category, method].append({
            "dice": score, "iou": overlap / union if union else 1.0,
            "centroid_distance_px": centroid_distance, "mask_area_ratio_final_over_proposal": area_ratio,
            "bucket": bucket,
        })

    fields = ("class", "proposal_method", "n_compared", "mean_dice", "mean_iou",
              "mean_centroid_distance_px", "mean_mask_area_ratio_final_over_proposal",
              "unchanged", "lightly_edited", "heavily_edited", "redrawn", "pending_below_minimum_area")
    output = []
    defaults = {
        (category, "threshold-in-box" if settings.proposal_methods[category] == "threshold" else settings.proposal_tool)
        for category in ABNORMAL
    }
    keys = sorted(set(groups) | set(pending) | defaults)
    for category, method in keys:
        values = groups[category, method]
        counts = {name: sum(row["bucket"] == name for row in values) for name in
                  ("unchanged", "lightly edited", "heavily edited", "redrawn")}
        avg = lambda name: (sum(float(row[name]) for row in values) / len(values)) if values else ""
        output.append({
            "class": category, "proposal_method": method, "n_compared": len(values),
            "mean_dice": avg("dice"), "mean_iou": avg("iou"),
            "mean_centroid_distance_px": avg("centroid_distance_px"),
            "mean_mask_area_ratio_final_over_proposal": avg("mask_area_ratio_final_over_proposal"),
            "unchanged": counts["unchanged"], "lightly_edited": counts["lightly edited"],
            "heavily_edited": counts["heavily edited"], "redrawn": counts["redrawn"],
            "pending_below_minimum_area": pending[category, method],
        })
    target = settings.outputs / "reports" / "proposal_quality.csv"
    write_csv(target, fields, output)
    for category in ABNORMAL:
        class_rows = [row for row in output if row["class"] == category]
        LOG.info("Proposal quality %s: %s", category, class_rows or "no reviewed proposals")
    LOG.info("Proposal quality CSV: %s", target)
    return output


def small_lesion_report(settings: AnnotationSettings, config: Path) -> list[dict[str, object]]:
    """Measure approved lesions before and after the configured nearest-neighbor letterbox."""
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    minimum = document["dataset"]["min_lesion_pixels"]
    if type(minimum) is not int or minimum < 0:
        raise ValueError("dataset.min_lesion_pixels must be a nonnegative integer.")
    cohort, _ = load_cohorts(settings)
    ledger = load_ledger(settings.metadata / "annotation_log.csv", cohort, REVIEW_COLUMNS)
    summaries = []
    for category in ABNORMAL:
        areas_by_side: dict[int, list[int]] = {256: [], 384: [], 512: []}
        original_areas = []
        for item in cohort:
            if item.category != category or ledger[item.image]["status"] != "approved":
                continue
            path = approved_mask(settings, item, ledger[item.image])
            mask = read_mask(path, item)
            original_areas.append(int(np.count_nonzero(mask == PIXEL_LABELS[category])))
            for side in areas_by_side:
                resized = np.asarray(Letterbox(side, 0).mask(Image.fromarray(mask)))
                areas_by_side[side].append(int(np.count_nonzero(resized == PIXEL_LABELS[category])))
        n = len(original_areas)
        if n < 20:
            LOG.info("Small-lesion report %s skipped: %d approved masks (<20).", category, n)
            continue
        summaries.append({
            "class": category, "approved_masks": n,
            "original_area_min_px2": min(original_areas),
            "original_area_median_px2": float(np.median(original_areas)),
            "original_area_max_px2": max(original_areas),
            **{f"below_minimum_after_{side}": sum(area < minimum for area in values)
               for side, values in areas_by_side.items()},
        })
    fields = ("class", "approved_masks", "original_area_min_px2", "original_area_median_px2",
              "original_area_max_px2", "below_minimum_after_256", "below_minimum_after_384",
              "below_minimum_after_512")
    target = settings.outputs / "reports" / "small_lesion_report.csv"
    write_csv(target, fields, summaries)
    stone = next((row for row in summaries if row["class"] == "Stone"), None)
    LOG.warning("STONE SMALL-LESION RESULT: %s", stone if stone else "fewer than 20 approved Stone masks")
    LOG.info("Small-lesion report CSV: %s", target)
    return summaries
