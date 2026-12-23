"""Validate CT uploads and run the active classifier-to-specialist pipeline."""

from dataclasses import dataclass
from enum import Enum
from io import BytesIO
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import resnet18

from .config import CLASSES
from .files import digest
from .preprocessing import app_tensor, convert_image_mode, load_app_checkpoint

LOG = logging.getLogger(__name__)
MASK_CLASSES = {1: "Cyst", 2: "Tumor", 3: "Stone"}
UPLOAD_EXTENSIONS = ("jpg", "jpeg", "jfif", "png")


class UploadProblem(str, Enum):
    WRONG_TYPE = "Upload a JPEG (JPG, JPEG, JFIF) or PNG file."
    TOO_LARGE = "This image exceeds the configured upload size or pixel limit."
    EMPTY = "This upload is empty."
    UNREADABLE = "This file could not be decoded as a valid image."
    TOO_SMALL = "This image is smaller than the configured minimum dimensions."
    MULTI_FRAME = "Animated or multi-frame images are unsupported. Upload a single CT slice."
    COLOR_CONTENT = "This image exceeds the training-derived color threshold."
    DISTRIBUTION = "This image differs from the classifier's training embeddings."


class UploadError(ValueError):
    def __init__(self, problem: UploadProblem) -> None:
        self.problem = problem
        super().__init__(problem.value)


@dataclass(frozen=True)
class UploadLimits:
    max_bytes: int
    min_width: int
    min_height: int
    max_pixels: int


def decode_upload(filename: str, content: bytes, limits: UploadLimits) -> Image.Image:
    """Verify an encoded single-frame CT image and return orientation-corrected RGB pixels."""
    if Path(filename).suffix.lower().lstrip(".") not in UPLOAD_EXTENSIONS:
        raise UploadError(UploadProblem.WRONG_TYPE)
    if not content:
        raise UploadError(UploadProblem.EMPTY)
    if len(content) > limits.max_bytes:
        raise UploadError(UploadProblem.TOO_LARGE)
    try:
        with Image.open(BytesIO(content)) as image:
            if getattr(image, "n_frames", 1) != 1 or getattr(image, "is_animated", False):
                raise UploadError(UploadProblem.MULTI_FRAME)
            if image.format not in {"JPEG", "PNG"}:
                raise UploadError(UploadProblem.WRONG_TYPE)
            if image.width * image.height > limits.max_pixels:
                raise UploadError(UploadProblem.TOO_LARGE)
            image.verify()
        with Image.open(BytesIO(content)) as image:
            rgb = convert_image_mode(ImageOps.exif_transpose(image), "RGB")
    except UploadError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadError(UploadProblem.TOO_LARGE) from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise UploadError(UploadProblem.UNREADABLE) from exc
    if rgb.width < limits.min_width or rgb.height < limits.min_height:
        raise UploadError(UploadProblem.TOO_SMALL)
    return rgb


@dataclass(frozen=True)
class Classifier:
    model: nn.Module
    preprocessing: dict
    name: str


@dataclass(frozen=True)
class Prediction:
    category: str
    scores: dict[str, float]
    elapsed_seconds: float
    mask: Image.Image | None = None
    mask_area: float | None = None
    region: str | None = None
    dominant_class: str | None = None

    @property
    def empty_mask(self) -> bool:
        return self.mask is not None and self.dominant_class is None

    @property
    def disagreement(self) -> bool:
        return self.dominant_class is not None and self.dominant_class != self.category


def load_classifier(workspace: Path, settings: dict) -> Classifier:
    """Verify the active classifier hash and restore its recorded preprocessing."""
    payload = load_app_checkpoint(workspace, settings)
    preprocessing = payload["preprocessing"]
    if preprocessing != settings["preprocessing"] or payload["classes"] != list(CLASSES):
        raise ValueError("Classifier preprocessing or class order differs from the app contract.")
    if payload.get("architecture") != "resnet18":
        raise ValueError("Unsupported classifier architecture.")
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(payload["state_dict"], strict=True)
    return Classifier(model.eval(), preprocessing, payload["architecture"])


def load_segmenter(workspace: Path, settings: dict, *, classifier_sha256: str | None = None):
    """Load the active class specialists after checking each checkpoint digest."""
    del classifier_sha256  # Specialist checkpoint hashes are independently verified below.
    from .specialists import load_specialists

    if not settings.get("specialists"):
        raise ValueError("The app requires a configured Cyst, Tumor and Stone specialist set.")
    return load_specialists(workspace, settings["specialists"])


def predict_mask(image: Image.Image, segmenter, *, category: str) -> Image.Image:
    """Run the specialist for the classifier-selected category."""
    from .specialists import SpecialistRouter, specialist_mask

    if not isinstance(segmenter, SpecialistRouter):
        raise ValueError("The configured segmentation pipeline is not a specialist router.")
    return specialist_mask(ImageOps.exif_transpose(image), segmenter, category)


@torch.inference_mode()
def predict(image: Image.Image, classifier: Classifier, segmenter) -> Prediction:
    """Classify one slice and route abnormal predictions to the matching specialist."""
    started = perf_counter()
    image = convert_image_mode(ImageOps.exif_transpose(image), "RGB")
    logits = classifier.model(app_tensor(image, classifier.preprocessing).unsqueeze(0))
    if logits.shape != (1, len(CLASSES)) or not torch.isfinite(logits).all():
        raise ValueError("Classifier returned invalid scores.")
    scores = dict(zip(CLASSES, logits.softmax(dim=1)[0].cpu().tolist()))
    category = max(scores, key=scores.__getitem__)
    mask = None if category == "Normal" else predict_mask(image, segmenter, category=category)
    area = region = dominant = None
    if mask is not None:
        pixels = np.asarray(mask)
        ys, xs = np.nonzero(pixels)
        area = len(xs) / pixels.size
        if len(xs):
            dominant = MASK_CLASSES[int(np.bincount(pixels[ys, xs], minlength=4).argmax())]
            vertical = "upper" if ys.mean() < image.height / 2 else "lower"
            horizontal = "left" if xs.mean() < image.width / 2 else "right"
            region = f"{vertical} {horizontal} of the image"
    elapsed = perf_counter() - started
    LOG.info("Inference class=%s elapsed_seconds=%.3f", category, elapsed)
    return Prediction(category, scores, elapsed, mask, area, region, dominant)


def mask_views(image: Image.Image, mask: Image.Image, colors: dict, opacity: float = 0.38) -> tuple[Image.Image, Image.Image]:
    """Render an indexed mask and its color overlay without modifying mask pixels."""
    if not 0 <= opacity <= 1:
        raise ValueError("Overlay opacity must be between 0 and 1.")
    labels = np.asarray(mask)
    overlay = np.asarray(image.convert("RGB")).copy()
    colored = np.zeros_like(overlay)
    for value, category in MASK_CLASSES.items():
        inside = labels == value
        rgb = np.array(colors[category], dtype=float)
        colored[inside] = rgb
        overlay[inside] = np.rint((1-opacity) * overlay[inside] + opacity * rgb).astype(np.uint8)
        pad = np.pad(inside, 1)
        interior = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        overlay[inside & ~interior] = rgb
    return Image.fromarray(colored), Image.fromarray(overlay)
