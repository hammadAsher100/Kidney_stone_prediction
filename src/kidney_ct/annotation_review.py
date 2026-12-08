"""Record human decisions and publish only reviewed masks for model use."""

import logging
from pathlib import Path

import numpy as np

from .annotation_data import (
    ABNORMAL, PIXEL_LABELS, REFERENCE_COLUMNS, REVIEW_COLUMNS, AnnotationItem, AnnotationSettings,
    load_cohorts, load_ledger, read_rows,
)
from .annotation_geometry import dice, overlay, polygon_mask, read_geometry, read_mask, write_png
from .files import digest, write_csv

LOG = logging.getLogger(__name__)
MASK_COLUMNS = ("image_path", "mask_path", "class", "lesion_pixels", "lesion_fraction")
OUTCOMES = ("accept", "edit", "redraw")


def actor_key(actor: str) -> str:
    """Normalize names for the requirement that two different people review a mask."""
    return " ".join(actor.split()).casefold()


def _choose(items: list[AnnotationItem], image: str) -> AnnotationItem:
    for item in items:
        if item.image == image:
            return item
    raise ValueError(f"{image}: use the image path in the corresponding cohort CSV.")


def reviewed_geometry(
    settings: AnnotationSettings, item: AnnotationItem, row: dict[str, str],
) -> Path:
    """Reject edits made after the human correction was registered."""
    path = item.artifact(settings.data, "annotations", ".json")
    if not row["corrector"] or not row["correction_sha256"] or digest(path) != row["correction_sha256"]:
        raise ValueError("The correction is missing or changed; record the current human correction.")
    return path


def _proposal_mask(settings: AnnotationSettings, item: AnnotationItem, row: dict[str, str]) -> np.ndarray:
    path = item.artifact(settings.data, "ai_proposals", ".json")
    if row.get("proposal_source") == "external":
        if not row["proposal_tool"] or not row["proposal_sha256"] or digest(path) != row["proposal_sha256"]:
            raise ValueError("The original external proposal is missing or changed.")
        return polygon_mask(path, item)
    if row["proposal_tool"] == "threshold-in-box":
        if not row["proposal_sha256"] or digest(path) != row["proposal_sha256"]:
            raise ValueError("The original threshold proposal is missing or changed.")
        return polygon_mask(path, item)
    if (
        row["proposal_tool"] != settings.proposal_tool
        or row["proposal_checkpoint"] != settings.checkpoint.name
        or row["proposal_checkpoint_sha256"] != settings.checkpoint_sha256
        or digest(path) != row["proposal_sha256"]
    ):
        raise ValueError("The original proposal is missing or changed.")
    return polygon_mask(path, item)


def review(
    settings: AnnotationSettings, image: str, status: str, actor: str,
    outcome: str | None = None, notes: str | None = None,
) -> None:
    """Accept review transitions only when the current on-disk evidence agrees."""
    if not actor_key(actor):
        raise ValueError("A human actor identifier is required.")
    actor = " ".join(actor.split())
    items, _ = load_cohorts(settings)
    item = _choose(items, image)
    if item.category not in ABNORMAL:
        raise ValueError("Normal images use deterministic all-zero masks without human lesion review.")
    ledger = settings.metadata / "annotation_log.csv"
    rows = load_ledger(ledger, items, REVIEW_COLUMNS)
    row = rows[image]
    prior = row["status"]
    if status == "prompted":
        external = prior == "ai_proposed" and row.get("proposal_source") == "external"
        if (prior not in ("pending", "prompted") and not external) or outcome is not None:
            raise ValueError("Register a human rectangle from pending or prompted status.")
        prompt = item.artifact(settings.data, "prompts", ".json")
        read_geometry(prompt, item, "rectangle")
        row.update(annotator=actor, prompt_source="human_box", prompt_sha256=digest(prompt))
        if external:
            status = prior
    elif status == "human_corrected":
        if prior not in ("ai_proposed", "human_corrected", "redo") or outcome not in OUTCOMES:
            raise ValueError("Review a proposal or redo using the accept, edit, or redraw outcome.")
        annotation = item.artifact(settings.data, "annotations", ".json")
        mask = polygon_mask(annotation, item)
        proposal = _proposal_mask(settings, item, row)
        unchanged = np.array_equal(mask, proposal)
        if (outcome == "accept" and not unchanged) or (outcome == "edit" and unchanged):
            raise ValueError("Use accept for an unchanged raster and edit for a changed raster.")
        overlay(settings.data, item, mask)
        row.update(
            corrector=actor, checker="", review_outcome=outcome, correction_sha256=digest(annotation),
            review_overlay_sha256=digest(item.artifact(settings.data, "overlays", ".png")),
            approved_mask_sha256="", edit_dice="",
        )
    elif status in ("approved", "redo"):
        if prior != "human_corrected" and not (status == "redo" and prior == "approved"):
            raise ValueError("A checker can approve a human correction or send it back for redo.")
        if not actor_key(row["corrector"]) or actor_key(actor) == actor_key(row["corrector"]):
            raise ValueError("The checker must be a different person from the corrector.")
        if outcome is not None:
            raise ValueError("Record accept, edit, or redraw when registering the human correction.")
        path = reviewed_geometry(settings, item, row)
        if digest(item.artifact(settings.data, "overlays", ".png")) != row["review_overlay_sha256"]:
            raise ValueError("The correction overlay changed; register the current correction before checking.")
        mask = polygon_mask(path, item)
        row["checker"] = actor
        if status == "approved":
            if row.get("proposal_source") == "external":
                prompt = item.artifact(settings.data, "prompts", ".json")
                if (row["prompt_source"] != "human_box" or not actor_key(row["annotator"])
                        or not prompt.is_file() or digest(prompt) != row["prompt_sha256"]):
                    raise ValueError("Register the human rectangle before approving an external proposal.")
            score = dice(_proposal_mask(settings, item, row), mask, PIXEL_LABELS[item.category])
            if score is None:
                raise ValueError("An approved abnormal mask must contain a lesion.")
            target = item.artifact(settings.data, "masks", ".png")
            write_png(target, mask)
            row.update(edit_dice=f"{score:.12g}", approved_mask_sha256=digest(target))
        else:
            row.update(review_outcome="redo", approved_mask_sha256="", edit_dice="")
    else:
        raise ValueError(f"Unsupported human review status: {status}.")
    row["status"] = status
    if notes is not None:
        row["notes"] = notes
    write_csv(ledger, REVIEW_COLUMNS, rows.values())
    LOG.info("%s recorded %s for %s", actor, status, image)


def approve_reference(settings: AnnotationSettings, image: str, actor: str, blinded: bool) -> None:
    """Record a signed-off, independently drawn reference without exposing the proposal."""
    if not blinded or not actor_key(actor):
        raise ValueError("A reference annotator and explicit blinded attestation are required.")
    items, reference = load_cohorts(settings)
    item = _choose(reference, image)
    annotation_rows = load_ledger(settings.metadata / "annotation_log.csv", items, REVIEW_COLUMNS)
    reviewers = annotation_rows[image]
    if actor_key(actor) in {actor_key(reviewers[key]) for key in ("corrector", "checker")}:
        raise ValueError("The blinded annotator must differ from the proposal corrector and checker.")
    rows = load_ledger(settings.metadata / "reference_log.csv", reference, REFERENCE_COLUMNS)
    path = item.artifact(settings.data, "reference_annotations", ".json")
    mask = polygon_mask(path, item)
    target = item.artifact(settings.data, "reference_masks", ".png")
    write_png(target, mask)
    rows[image].update(annotator=" ".join(actor.split()), blinded="true",
                       annotation_sha256=digest(path), mask_sha256=digest(target))
    write_csv(settings.metadata / "reference_log.csv", REFERENCE_COLUMNS, rows.values())


def mask_manifest_row(data: Path, item: AnnotationItem, mask: np.ndarray) -> dict[str, object]:
    pixels = int(np.count_nonzero(mask))
    return {
        "image_path": item.image, "mask_path": item.artifact(data, "masks", ".png").relative_to(data).as_posix(),
        "class": item.category, "lesion_pixels": pixels, "lesion_fraction": pixels / mask.size,
    }


def build_masks(
    settings: AnnotationSettings, available: bool = False, *, selection: set[str] | None = None,
    validate_only: bool = False,
) -> list[str]:
    """Validate all working polygons and export only approved and Normal masks."""
    items, _ = load_cohorts(settings)
    rows = load_ledger(settings.metadata / "annotation_log.csv", items, REVIEW_COLUMNS)
    manifest, errors = [], []
    for item in items:
        if selection is not None and item.image not in selection:
            continue
        row = rows[item.image]
        annotation = item.artifact(settings.data, "annotations", ".json")
        target = item.artifact(settings.data, "masks", ".png")
        try:
            if item.category == "Normal":
                if annotation.exists():
                    raise ValueError("Normal images must have no lesion annotation.")
                mask = np.zeros((item.height, item.width), dtype=np.uint8)
            else:
                if row["status"] == "no_proposal":
                    if annotation.exists() or target.exists():
                        raise ValueError("An explicit no_proposal case cannot have a polygon or mask.")
                    continue
                if not annotation.is_file():
                    if available and row["status"] in ("pending", "prompted"):
                        continue
                    raise ValueError("Missing abnormal LabelMe polygon annotation.")
                if row["status"] in ("human_corrected", "approved"):
                    reviewed_geometry(settings, item, row)
                mask = polygon_mask(annotation, item)
                if row["status"] == "approved":
                    approved_mask(settings, item, row)
                if not validate_only and (row["status"] != "ai_proposed" or not
                                          item.artifact(settings.data, "overlays", ".png").is_file()):
                    overlay(settings.data, item, mask)
                if row["status"] == "ai_proposed" and settings.use_ai_masks_without_review:
                    _verify_ai_polygon(settings, item, row)
                    if not validate_only:
                        if target.exists() and not np.array_equal(mask, read_mask(target, item)):
                            raise ValueError("An existing AI mask differs from the recorded proposal.")
                        if not target.exists():
                            write_png(target, mask)
                elif row["status"] != "approved":
                    continue
            if item.category == "Normal" and not validate_only:
                if target.exists():
                    read_mask(target, item)
                else:
                    write_png(target, mask)
            manifest.append(mask_manifest_row(settings.data, item, mask))
        except (OSError, ValueError) as error:
            errors.append(f"{item.image}: {error}")
    if not errors and selection is None and not validate_only:
        manifest_path = settings.metadata / "image_mask_manifest.csv"
        normalized = [{key: str(value) for key, value in row.items()} for row in manifest]
        if not manifest_path.exists() or read_rows(manifest_path) != normalized:
            write_csv(manifest_path, MASK_COLUMNS, manifest)
    LOG.info("Validated %d eligible image/mask rows with %d errors", len(manifest), len(errors))
    return errors


def approved_mask(settings: AnnotationSettings, item: AnnotationItem, row: dict[str, str]) -> Path:
    """Return a path only for a current, independently approved mask or a valid Normal mask."""
    path = item.artifact(settings.data, "masks", ".png")
    if item.category in ABNORMAL:
        if (
            row["status"] != "approved" or not actor_key(row["checker"]) or
            actor_key(row["checker"]) == actor_key(row["corrector"]) or
            row["review_outcome"] not in OUTCOMES or not row["approved_mask_sha256"]
        ):
            raise ValueError("An independent human approval is missing.")
        reviewed_geometry(settings, item, row)
        prompt = item.artifact(settings.data, "prompts", ".json")
        if row["prompt_source"] != "human_box" or not actor_key(row["annotator"]) or digest(prompt) != row["prompt_sha256"]:
            raise ValueError("The registered human prompt is missing or changed.")
        if digest(path) != row["approved_mask_sha256"]:
            raise ValueError("The approved PNG is missing or changed.")
    read_mask(path, item)
    return path


def _verify_ai_polygon(settings: AnnotationSettings, item: AnnotationItem, row: dict[str, str]) -> Path:
    """Keep AI-only eligibility tied to the exact immutable imported polygon."""
    live = item.artifact(settings.data, "annotations", ".json")
    snapshot = item.artifact(settings.data, "ai_proposals", ".json")
    expected = row["proposal_sha256"]
    if not expected or digest(live) != expected or digest(snapshot) != expected:
        raise ValueError("The recorded AI proposal polygon is missing or changed.")
    return live


def eligible_mask(settings: AnnotationSettings, item: AnnotationItem, row: dict[str, str]) -> Path | None:
    """Permit only the explicitly configured source, and fail closed on silent omissions."""
    if settings.use_ai_masks_without_review and item.category in ABNORMAL:
        path = item.artifact(settings.data, "masks", ".png")
        if row["status"] == "no_proposal":
            if path.exists() or item.artifact(settings.data, "annotations", ".json").exists():
                raise ValueError("A no_proposal case unexpectedly has a mask or annotation.")
            return None
        if row["status"] == "ai_proposed":
            polygon = _verify_ai_polygon(settings, item, row)
            if not np.array_equal(read_mask(path, item), polygon_mask(polygon, item)):
                raise ValueError("AI mask differs from its recorded proposal polygon.")
            return path
    return approved_mask(settings, item, row)
