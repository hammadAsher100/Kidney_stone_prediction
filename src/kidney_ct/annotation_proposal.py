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


def _threshold_box_mask(
    gray: np.ndarray, box: Box, pad: int = 0,
) -> tuple[np.ndarray, float] | None:
    """Threshold a padded original-resolution box and keep its brightest component."""
    import cv2
    from scipy import ndimage

    height, width = gray.shape
    x0, y0, x1, y1 = box
    left = max(0, int(np.floor(x0)) - pad)
    top = max(0, int(np.floor(y0)) - pad)
    right = min(width, int(np.ceil(x1)) + pad + 1)
    bottom = min(height, int(np.ceil(y1)) + pad + 1)
    crop = gray[top:bottom, left:right]
    if crop.size == 0:
        raise ValueError("The padded stone rectangle is empty.")
    threshold, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if int(crop.max()) <= int(crop.min()) or int(crop.max()) <= threshold:
        return None
    labels, count = ndimage.label(binary > 0, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return None
    brightest = np.unravel_index(int(np.argmax(crop)), crop.shape)
    component = int(labels[brightest])
    if component == 0:
        return None
    region = labels == component
    region = ndimage.binary_closing(region, structure=np.ones((3, 3), dtype=bool))
    region = ndimage.binary_fill_holes(region)
    result = np.zeros(gray.shape, dtype=bool)
    result[top:bottom, left:right] = region
    return result, float(threshold)


def _polygon_measurements(mask: np.ndarray, polygon: tuple[tuple[float, float], ...]) -> tuple[float, float]:
    """Measure polygon area and inside minus 3–8 px exterior ring intensity."""
    from scipy import ndimage

    polygon_pixels = Image.new("L", (mask.shape[1], mask.shape[0]))
    from PIL import ImageDraw
    ImageDraw.Draw(polygon_pixels).polygon(list(polygon), fill=1)
    inside = np.asarray(polygon_pixels, dtype=bool)
    area = float(abs(sum(
        x * next_y - next_x * y
        for (x, y), (next_x, next_y) in zip(polygon, (*polygon[1:], polygon[0]))
    )) / 2)
    distances = ndimage.distance_transform_edt(~inside)
    ring = (distances >= 3) & (distances <= 8)
    contrast = float(mask[inside].mean() - mask[ring].mean()) if ring.any() else 0.0
    return area, contrast


def _produce_threshold(
    settings: AnnotationSettings, item: AnnotationItem, boxes: tuple[Box, ...], snapshot: Path,
) -> tuple[float, float, float] | None:
    """Write the first threshold polygon meeting the configured pixel-area floor."""
    from .annotation_geometry import clean_polygon

    with Image.open(settings.data / item.image) as image:
        if image.size != (item.width, item.height):
            raise ValueError("The CT dimensions no longer match the copy manifest.")
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    below_minimum = None
    for index, box in enumerate(boxes, 1):
        proposal = _threshold_box_mask(gray, box, settings.stone_box_pad)
        if proposal is None:
            continue
        mask, threshold = proposal
        try:
            polygon = clean_polygon(mask, settings.tolerance)
        except ValueError:
            area = float(np.count_nonzero(mask))
            if area >= settings.stone_min_area_px2:
                raise
            from scipy import ndimage

            ring = ndimage.binary_dilation(mask, iterations=8) & ~ndimage.binary_dilation(mask, iterations=2)
            contrast = float(gray[mask].mean() - gray[ring].mean()) if ring.any() else 0.0
            below_minimum = threshold, area, contrast
            continue
        area, contrast = _polygon_measurements(gray, polygon)
        if area < settings.stone_min_area_px2:
            LOG.info("%s rectangle %d pending: below minimum area %.2f < %.2f", item.image, index,
                     area, settings.stone_min_area_px2)
            below_minimum = threshold, area, contrast
            continue
        with staging_file(snapshot) as temporary:
            write_proposal(temporary, item, settings.data, settings.labelme_version, [polygon])
            polygon_mask(temporary, item)
            temporary.replace(snapshot)
        return threshold, area, contrast
    return below_minimum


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
            known = next((item for item in items if item.image == image), None)
            if known is not None and rows[image]["status"] in ("pending", "ai_proposed", "human_corrected", "approved"):
                return []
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
            method = settings.proposal_methods.get(item.category, "sam")
            if method == "threshold" and item.category == "Stone":
                if snapshot.exists():
                    polygon_mask(snapshot, item)
                    threshold_result = None
                else:
                    threshold_result = _produce_threshold(settings, item, boxes, snapshot)
                hardware = "CPU threshold"
                if not snapshot.exists():
                    note = "No threshold component met the minimum area."
                    if threshold_result is not None:
                        threshold, area, contrast = threshold_result
                        row.update(proposal_threshold=f"{threshold:.6g}", proposal_area_px2=f"{area:.6g}",
                                   proposal_inside_vs_ring_contrast=f"{contrast:.6g}")
                        note = "below minimum area"
                    row.update(status="pending", proposal_tool="threshold-in-box", notes=note)
                    write_csv(ledger, REVIEW_COLUMNS, rows.values())
                    continue
                if threshold_result is not None:
                    threshold, area, contrast = threshold_result
                    row.update(proposal_threshold=f"{threshold:.6g}", proposal_area_px2=f"{area:.6g}",
                               proposal_inside_vs_ring_contrast=f"{contrast:.6g}")
            else:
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
                status="ai_proposed", proposal_tool=("threshold-in-box" if method == "threshold" else settings.proposal_tool),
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
