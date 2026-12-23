"""Validate CT uploads and run checkpoint inference without writing image files."""

from dataclasses import dataclass
from enum import Enum
from io import BytesIO
import json
import logging
import math
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import resnet18

from .networks import SmallCNN
from .config import CLASSES
from .files import digest
from .preprocessing import Letterbox, app_tensor, convert_image_mode, evaluation_transform, load_app_checkpoint
from .segmentation_artifacts import refuse_partial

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
    """Verify the encoded format before decoding an orientation-corrected RGB frame."""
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
class Segmenter:
    model: Callable[[torch.Tensor], torch.Tensor]
    preprocessing: dict
    name: str
    offsets: tuple[float, float, float, float] = (0., 0., 0., 0.)
    class_conditioned: bool = False


@dataclass(frozen=True)
class Prediction:
    category: str
    scores: dict[str, float]
    elapsed_seconds: float
    mask: Image.Image | None = None
    mask_area: float | None = None
    region: str | None = None
    dominant_class: str | None = None
    approximate: bool = False

    @property
    def empty_mask(self) -> bool:
        return self.mask is not None and self.dominant_class is None

    @property
    def disagreement(self) -> bool:
        return self.dominant_class is not None and self.dominant_class != self.category


def load_classifier(workspace: Path, settings: dict) -> Classifier:
    """Allow only known architectures and check the configured transform against the weights."""
    payload = load_app_checkpoint(workspace, settings)
    preprocessing = payload["preprocessing"]
    if preprocessing != settings["preprocessing"] or payload["classes"] != list(CLASSES):
        raise ValueError("Classifier preprocessing or class order differs from the app contract.")
    architecture = payload["architecture"]
    if architecture == "resnet18":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    elif architecture == "small_cnn":
        model = SmallCNN(len(CLASSES))
    else:
        raise ValueError("Unsupported classifier architecture.")
    model.load_state_dict(payload["state_dict"])
    return Classifier(model.eval(), preprocessing, architecture)


def load_segmenter(workspace: Path, settings: dict, *, classifier_sha256: str | None = None) -> Segmenter | None:
    """Check the configured artifact hash and restore its saved preprocessing."""
    if settings.get("specialists"):
        from .specialists import load_specialists
        return load_specialists(workspace, settings["specialists"])
    if not settings["checkpoint"]:
        return None
    path = workspace / settings["checkpoint"]
    refuse_partial(path)
    if digest(path) != settings["checkpoint_sha256"]:
        raise ValueError("Segmentation checkpoint SHA-256 mismatch.")
    segmenter = load_unet(path)
    if not settings.get("deployment"):
        return segmenter
    deployment = workspace / settings["deployment"]
    if digest(deployment) != settings.get("deployment_sha256"):
        raise ValueError("Segmentation deployment SHA-256 mismatch.")
    parameters = read_segmentation_deployment(deployment, settings["checkpoint_sha256"], classifier_sha256)
    return Segmenter(segmenter.model, segmenter.preprocessing, segmenter.name,
                     tuple(parameters["offsets"]), parameters["class_conditioned"])


def read_segmentation_deployment(path: Path, checkpoint_sha256: str, classifier_sha256: str | None = None) -> dict:
    """Accept post-processing only from the frozen validation selection record."""
    data = json.loads(path.read_text(encoding="utf-8"))
    offsets = data.get("offsets", [])
    if (data.get("selection_split") != "val" or data.get("calibration_split") != "val"
            or data.get("checkpoint_sha256") != checkpoint_sha256
            or (classifier_sha256 is not None and data.get("classifier_sha256") != classifier_sha256)
            or type(data.get("class_conditioned")) is not bool or not isinstance(offsets, list) or len(offsets) != 4
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in offsets)):
        raise ValueError("Segmentation deployment must bind a validation decision to the exact models.")
    return data


def load_unet(path: Path, *, synthetic: bool = False) -> Segmenter:
    from .networks import UNet

    refuse_partial(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    refuse_partial(path, payload)
    params = payload["preprocessing"]
    if (payload["architecture"] != "unet" or payload["classes"] != list(CLASSES)
            or payload["synthetic"] is not synthetic
            or params["spatial_transform"] != "letterbox" or params["channels"] != 1):
        raise ValueError("Segmentation checkpoint does not match this inference pipeline.")
    model = UNet(payload["base_channels"], payload["encoder"])
    model.load_state_dict(payload["state_dict"])
    return Segmenter(model.eval(), params, "U-Net")


def segmenter_tensor(image: Image.Image, params: dict) -> torch.Tensor:
    """Share the grayscale preprocessing used by the segmentation dataset."""
    return evaluation_transform(params)(image)


@torch.inference_mode()
def mask_logits(image: Image.Image, segmenter: Segmenter) -> torch.Tensor:
    """Compute one four-channel letterbox prediction for all decoding modes."""
    image = ImageOps.exif_transpose(image)
    params = segmenter.preprocessing
    logits = segmenter.model(segmenter_tensor(image, params).unsqueeze(0))
    side = params["image_size"]
    if logits.shape != (1, 4, side, side) or not torch.isfinite(logits).all():
        raise ValueError("Segmenter returned invalid mask dimensions or scores.")
    return logits[0]


def decode_logits(logits: torch.Tensor, offsets: tuple[float, float, float, float],
                  condition: int | None = None) -> torch.Tensor:
    """Compare the chosen lesion class with background; preserve background on ties."""
    if condition is None:
        return (logits + logits.new_tensor(offsets)[:, None, None]).argmax(0)
    if condition not in (0, 1, 2, 3):
        raise ValueError("Unknown condition label.")
    if condition == 0:
        return torch.zeros_like(logits[0], dtype=torch.long)
    return ((logits[condition] + offsets[condition]) > (logits[0] + offsets[0])).long() * condition


@torch.inference_mode()
def predict_mask(image: Image.Image, segmenter: Segmenter, *, category: str | None = None) -> Image.Image:
    """Predict class IDs and restore them to the original pixel grid."""
    from .specialists import SpecialistRouter, specialist_mask
    if isinstance(segmenter, SpecialistRouter):
        if category is None:
            raise ValueError("Class-routed specialists require a classifier prediction.")
        return specialist_mask(image, segmenter, category)
    from .preprocessing import restore_mask

    image = ImageOps.exif_transpose(image)
    params = segmenter.preprocessing
    box = Letterbox(params["image_size"], params["padding_value"])
    if segmenter.class_conditioned and category is None:
        raise ValueError("Class-conditioned segmentation requires a classifier prediction.")
    condition = CLASSES.index(category) if segmenter.class_conditioned else None
    return restore_mask(decode_logits(mask_logits(image, segmenter), segmenter.offsets, condition), box, image.size)


@torch.inference_mode()
def predict(image: Image.Image, classifier: Classifier, segmenter: Segmenter | None = None, *,
            stone_segmenter=None,
            localize: Callable[[Image.Image, Segmenter, str], tuple[Image.Image | None, bool]] | None = None) -> Prediction:
    """Run the segmenter only for abnormal predictions and invert its mask geometry."""
    started = perf_counter()
    image = convert_image_mode(ImageOps.exif_transpose(image), "RGB")
    logits = classifier.model(app_tensor(image, classifier.preprocessing).unsqueeze(0))
    if logits.shape != (1, 4) or not torch.isfinite(logits).all():
        raise ValueError("Classifier returned invalid scores.")
    scores = dict(zip(CLASSES, logits.softmax(dim=1)[0].cpu().tolist()))
    category = max(scores, key=scores.__getitem__)
    mask = area = region = dominant = None
    approximate = False
    if category != "Normal" and segmenter is not None:
        if localize is None:
            mask = predict_mask(image, segmenter, category=category)
        else:
            mask, approximate = localize(image, segmenter, category)
    elif category == "Stone" and stone_segmenter is not None:
        # Retain the earlier optional Stone interface for existing callers/tests.
        mask = stone_segmenter.predict(image)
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
    return Prediction(category, scores, elapsed, mask, area, region, dominant, approximate)


def mask_views(image: Image.Image, mask: Image.Image, colors: dict, opacity: float = 0.38) -> tuple[Image.Image, Image.Image]:
    """Color each pixel by its mask ID and trace the inner edge of each region."""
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
