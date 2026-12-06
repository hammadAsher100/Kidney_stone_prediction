"""Generate auditable proposals with an independent, local SAM checkpoint."""

import logging
import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from .annotation_data import REVIEW_COLUMNS, AnnotationItem, AnnotationSettings, load_cohorts, load_ledger
from .annotation_geometry import Box, clean_polygon, polygon_mask, read_geometry, write_proposal
from .files import atomic_bytes, digest, staging_file, write_csv

LOG = logging.getLogger(__name__)


class BoxPredictor(Protocol):
    def masks(self, rgb: np.ndarray, boxes: Sequence[Box]) -> Sequence[np.ndarray]:
        """Segment original-resolution boxes on a single RGB image."""


class SamBoxPredictor:
    """Use the original SAM API without a downloader or the project's U-Net."""

    def __init__(self, settings: AnnotationSettings) -> None:
        if (settings.proposal_tool, settings.proposal_model) != ("segment-anything", "vit_b"):
            raise ValueError("The configured proposer must be Meta Segment Anything ViT-B.")
        if not settings.checkpoint.is_file():
            raise ValueError(f"Confirmed local SAM checkpoint required at {settings.checkpoint}.")
        if (
            settings.checkpoint.stat().st_size != settings.checkpoint_size
            or digest(settings.checkpoint) != settings.checkpoint_sha256
        ):
            raise ValueError("The local SAM checkpoint failed its expected size or SHA-256 check.")
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        self.torch = torch
        torch.manual_seed(settings.seed)
        device = settings.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(settings.cpu_threads)
        if device == "cuda":
            hardware = f"CUDA GPU: {torch.cuda.get_device_name(0)}"
        elif device == "mps":
            hardware = f"Apple MPS: {platform.processor() or platform.machine()}"
        else:
            hardware = f"CPU: {platform.processor() or platform.machine()}, {torch.get_num_threads()} threads"
        self.device = device
        self.hardware = hardware
        model = sam_model_registry[settings.proposal_model](checkpoint=None)
        weights = torch.load(settings.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        self.predictor = SamPredictor(model.to(device).eval())
        LOG.info("Loaded %s with verified SHA-256 %s on %s (%s)",
                 settings.checkpoint.name, settings.checkpoint_sha256, device, hardware)

    def masks(self, rgb: np.ndarray, boxes: Sequence[Box]) -> Sequence[np.ndarray]:
        """Share one image embedding across all registered rectangles."""
        with self.torch.inference_mode():
            self.predictor.set_image(rgb, image_format="RGB")
            return [
                self.predictor.predict(box=np.asarray(box, dtype=np.float32), multimask_output=False)[0][0]
                for box in boxes
            ]


def _produce(
    settings: AnnotationSettings, item: AnnotationItem, boxes: tuple[Box, ...],
    predictor: BoxPredictor, snapshot: Path,
) -> None:
    with Image.open(settings.data / item.image) as image:
        if image.size != (item.width, item.height):
            raise ValueError("The CT dimensions no longer match the copy manifest.")
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    masks = predictor.masks(rgb, boxes)
    if len(masks) != len(boxes):
        raise ValueError("The proposer did not return one mask per rectangle.")
    polygons = []
    for index, mask in enumerate(masks, 1):
        if mask.shape != (item.height, item.width):
            raise ValueError(f"Rectangle {index}: proposed mask is not at the original CT size.")
        try:
            polygons.append(clean_polygon(mask, settings.tolerance))
        except ValueError as error:
            raise ValueError(f"Rectangle {index}: {error}") from error
    with staging_file(snapshot) as temporary:
        write_proposal(temporary, item, settings.data, settings.labelme_version, polygons)
        polygon_mask(temporary, item)
        temporary.replace(snapshot)


def propose_masks(
    settings: AnnotationSettings, image: str | None = None,
    predictor_factory: Callable[[AnnotationSettings], BoxPredictor] = SamBoxPredictor,
) -> list[str]:
    """Propose only registered prompts and keep a pristine copy for edit Dice."""
    items, _ = load_cohorts(settings)
    ledger = settings.metadata / "annotation_log.csv"
    rows = load_ledger(ledger, items, REVIEW_COLUMNS)
    targets = [item for item in items if item.category != "Normal"
               and rows[item.image]["status"] == "prompted" and (image is None or image == item.image)]
    if not targets:
        if image is not None:
            raise ValueError(f"{image}: expected a registered abnormal prompt with status=prompted.")
        LOG.info("No abnormal prompts have status=prompted.")
        return []
    predictor = None
    errors = []
    timings = []
    for item in targets:
        row = rows[item.image]
        operation_started = time.perf_counter()
        hardware = "uninitialized"
        try:
            prompt = item.artifact(settings.data, "prompts", ".json")
            boxes = read_geometry(prompt, item, "rectangle").boxes
            if digest(prompt) != row["prompt_sha256"] or not row["annotator"]:
                raise ValueError("Register the current human rectangles before proposing a mask.")
            snapshot = item.artifact(settings.data, "ai_proposals", ".json")
            annotation = item.artifact(settings.data, "annotations", ".json")
            if annotation.exists() and (
                not snapshot.exists() or digest(annotation) != digest(snapshot)
            ):
                raise ValueError("An existing annotation differs from the saved proposal; review it in place.")
            if predictor is None:
                predictor = predictor_factory(settings)
            hardware = getattr(predictor, "hardware", getattr(predictor, "device", "custom predictor"))
            operation_started = time.perf_counter()
            if not snapshot.exists():
                _produce(settings, item, boxes, predictor, snapshot)
            else:
                polygon_mask(snapshot, item)
            if not annotation.exists():
                atomic_bytes(annotation, snapshot.read_bytes())
            row.update(
                status="ai_proposed", proposal_tool=settings.proposal_tool,
                proposal_checkpoint=settings.checkpoint.name, proposal_checkpoint_sha256=settings.checkpoint_sha256,
                proposal_sha256=digest(snapshot),
            )
            write_csv(ledger, REVIEW_COLUMNS, rows.values())
            LOG.info("Saved %s with %d rectangle proposals", item.image, len(boxes))
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            errors.append(f"{item.image}: {error}")
            LOG.error("Proposal failed for %s: %s", item.image, error)
        finally:
            elapsed = time.perf_counter() - operation_started
            timings.append(elapsed)
            LOG.info("Proposal timing image=%s seconds=%.3f hardware=%s", item.image, elapsed, hardware)
    if timings:
        LOG.info("Proposal timing summary images=%d total_seconds=%.3f mean_seconds_per_image=%.3f",
                 len(timings), sum(timings), sum(timings) / len(timings))
    return errors
