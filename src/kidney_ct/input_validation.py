"""Assess uploads against the saved classifier's training distribution."""

from dataclasses import dataclass
from enum import IntEnum
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .files import digest
from .inference import Classifier, UploadError, UploadProblem
from .preprocessing import app_tensor

WARNING_MESSAGE = "This image differs from the training data. The prediction may be unreliable."


class UploadTier(IntEnum):
    REJECT = 1
    WARN = 2
    NORMAL = 3


@dataclass(frozen=True)
class GateReading:
    tier: UploadTier
    metric: str
    score: float | None
    threshold: float
    hard_threshold: float | None = None


class GateRejection(UploadError):
    """Carry the triggering check so the app can explain a refusal."""

    def __init__(self, problem: UploadProblem, reason: str, reading: GateReading) -> None:
        super().__init__(problem)
        self.reason = reason
        self.reading = reading


def inter_channel_difference(image: Image.Image) -> float:
    """Scale average RGB channel differences in RGB images to the interval [0, 1]."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = np.moveaxis(rgb, -1, 0)
    return float((np.abs(red - green) + np.abs(green - blue) + np.abs(blue - red)).mean() / 765)


def dark_border_fraction(image: Image.Image) -> float:
    """Measure near-black pixels in the outer 5% rim without counting corners twice."""
    gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    dy, dx = max(1, round(height * .05)), max(1, round(width * .05))
    strips = (gray[:dy], gray[height-dy:], gray[dy:height-dy, :dx], gray[dy:height-dy, width-dx:])
    return sum(np.count_nonzero(strip <= 24) for strip in strips) / sum(strip.size for strip in strips)


@torch.inference_mode()
def penultimate_embeddings(classifier: Classifier, inputs: torch.Tensor) -> np.ndarray:
    """Extract normalized features before executing any classification head."""
    model = classifier.model
    if classifier.name == "resnet18":
        output = model.maxpool(model.relu(model.bn1(model.conv1(inputs))))
        output = model.avgpool(model.layer4(model.layer3(model.layer2(model.layer1(output)))))
    elif classifier.name == "small_cnn":
        output = model.features(inputs)
    else:
        raise ValueError("Input validation requires an embedding adapter for the selected classifier.")
    features = torch.flatten(output, 1)
    if not torch.isfinite(features).all() or (torch.linalg.vector_norm(features, dim=1) == 0).any():
        raise ValueError("The classifier returned invalid penultimate features.")
    return torch.nn.functional.normalize(features, dim=1).cpu().numpy()


def neighbor_distances(queries: np.ndarray, bank: np.ndarray, k: int) -> np.ndarray:
    """Return the k-th nearest cosine distance against only training vectors."""
    if bank.ndim != 2 or not 1 <= k <= len(bank) or queries.ndim != 2 or queries.shape[1] != bank.shape[1]:
        raise ValueError("The embedding bank, feature dimension, or neighbor count is invalid.")
    sections = []
    for start in range(0, len(queries), 128):
        distances = np.clip(1 - queries[start:start+128] @ bank.T, 0, 2)
        sections.append(np.partition(distances, k-1, axis=1)[:, k-1])
    return np.concatenate(sections) if sections else np.empty(0)


@dataclass(frozen=True)
class InputValidator:
    bank: np.ndarray
    neighbors: int
    distance_threshold: float
    color_threshold: float
    hard_distance_threshold: float | None = None
    minimum_dark_border_fraction: float = 0.0

    @property
    def hard_cutoff(self) -> float:
        return self.distance_threshold if self.hard_distance_threshold is None else self.hard_distance_threshold

    def __post_init__(self) -> None:
        if (not 0 <= self.distance_threshold <= self.hard_cutoff <= 2
                or not 0 <= self.minimum_dark_border_fraction <= 1):
            raise ValueError("The upload tier thresholds are inconsistent.")


def load_input_validator(workspace: Path, config: dict, bank_bytes: bytes | None = None) -> InputValidator:
    """Bind the fixed validation thresholds to the exact selected classifier."""
    options = config["input_validation"]
    bank_file = workspace / options["bank"]
    bank_digest = sha256(bank_bytes).hexdigest() if bank_bytes is not None else digest(bank_file)
    if options.get("bank_sha256") and bank_digest != options["bank_sha256"]:
        raise ValueError("Input validation bank SHA-256 mismatch.")
    with np.load(BytesIO(bank_bytes) if bank_bytes is not None else bank_file, allow_pickle=False) as record:
        bank = record["embeddings"]
        metadata = json.loads(record["metadata"].item())
    if (metadata["checkpoint_sha256"] != config["checkpoint_sha256"]
            or metadata["neighbors"] != options["neighbors"]
            or metadata["color_threshold"] != options.get("color_threshold")
            or metadata["train_color_quantile"] != options["train_color_quantile"]
            or metadata["minimum_validation_acceptance"] != options["minimum_validation_acceptance"]
            or not np.isfinite(bank).all() or bank.ndim != 2
            or not np.allclose(np.linalg.norm(bank, axis=1), 1.0, atol=1e-5)
            or not 1 <= metadata["neighbors"] <= len(bank)
            or not 0 <= metadata["color_threshold"] <= 1
            or not 0 <= metadata["distance_threshold"] <= 2):
        raise ValueError("The input validation bank does not match the configured classifier and thresholds.")
    bank.setflags(write=False)
    return InputValidator(bank, metadata["neighbors"], metadata["distance_threshold"], metadata["color_threshold"],
                          options.get("calibrated_hard_distance_threshold"),
                          options.get("minimum_dark_border_fraction", 0.0))


@torch.inference_mode()
def validate_input(image: Image.Image, classifier: Classifier, validator: InputValidator) -> GateReading:
    """Refuse failed appearance checks and admit the calibrated distance band with a warning."""
    chroma = inter_channel_difference(image)
    if chroma > validator.color_threshold:
        reading = GateReading(UploadTier.REJECT, "color content", chroma, validator.color_threshold)
        raise GateRejection(UploadProblem.COLOR_CONTENT, "Does not look like a CT slice: strong color content.", reading)
    if validator.minimum_dark_border_fraction:
        dark = dark_border_fraction(image)
        if dark < validator.minimum_dark_border_fraction:
            reading = GateReading(UploadTier.REJECT, "dark border fraction", dark, validator.minimum_dark_border_fraction)
            raise GateRejection(UploadProblem.DISTRIBUTION, "Does not look like a CT slice: little dark background at the border.", reading)
    # Compute distance on the classifier's evaluation tensor, the same input used
    # for prediction and the saved embedding bank. Appearance checks use native pixels.
    embedding = penultimate_embeddings(classifier, app_tensor(image, classifier.preprocessing).unsqueeze(0))
    distance = float(neighbor_distances(embedding, validator.bank, validator.neighbors)[0])
    if distance > validator.hard_cutoff:
        reading = GateReading(UploadTier.REJECT, "embedding distance", distance, validator.distance_threshold,
                              validator.hard_cutoff)
        raise GateRejection(UploadProblem.DISTRIBUTION, "Image differs too much from the training CT slices.", reading)
    tier = UploadTier.NORMAL
    if distance > validator.distance_threshold:
        tier = UploadTier.WARN
    return GateReading(tier, "embedding distance", distance, validator.distance_threshold, validator.hard_cutoff)


def validate_appearance(image: Image.Image, options: dict) -> GateReading:
    """Run limited appearance checks when the private similarity bank is unavailable."""
    chroma = inter_channel_difference(image)
    threshold = options["color_threshold"]
    if chroma > threshold:
        reading = GateReading(UploadTier.REJECT, "color content", chroma, threshold)
        raise GateRejection(UploadProblem.COLOR_CONTENT, "Strong color content does not resemble a grayscale CT slice.", reading)
    minimum = options.get("minimum_dark_border_fraction", 0.0)
    dark = dark_border_fraction(image)
    if dark < minimum:
        reading = GateReading(UploadTier.REJECT, "dark border fraction", dark, minimum)
        raise GateRejection(UploadProblem.DISTRIBUTION, "The image has little dark background at its border.", reading)
    return GateReading(UploadTier.WARN, "appearance only", None, 0.0)
