"""Reject uploads that differ from the saved classifier's training distribution."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .files import digest
from .inference import Classifier, UploadError, UploadProblem
from .preprocessing import app_tensor

REJECTION_MESSAGE = "Unsupported image: this tool only analyses kidney CT slices similar to its training data."


def inter_channel_difference(image: Image.Image) -> float:
    """Scale average RGB channel differences in RGB images to the interval [0, 1]."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = np.moveaxis(rgb, -1, 0)
    return float((np.abs(red - green) + np.abs(green - blue) + np.abs(blue - red)).mean() / 765)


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


def load_input_validator(workspace: Path, config: dict) -> InputValidator:
    """Bind the fixed validation thresholds to the exact selected classifier."""
    options = config["input_validation"]
    bank_file = workspace / options["bank"]
    if options.get("bank_sha256") and digest(bank_file) != options["bank_sha256"]:
        raise ValueError("Input validation bank SHA-256 mismatch.")
    with np.load(bank_file, allow_pickle=False) as record:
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
    return InputValidator(bank, metadata["neighbors"], metadata["distance_threshold"], metadata["color_threshold"])


@torch.inference_mode()
def validate_input(image: Image.Image, classifier: Classifier, validator: InputValidator) -> None:
    """Apply color and feature checks after file decoding and before class or mask prediction."""
    if inter_channel_difference(image) > validator.color_threshold:
        raise UploadError(UploadProblem.COLOR_CONTENT)
    embedding = penultimate_embeddings(classifier, app_tensor(image, classifier.preprocessing).unsqueeze(0))
    distance = float(neighbor_distances(embedding, validator.bank, validator.neighbors)[0])
    if distance > validator.distance_threshold:
        raise UploadError(UploadProblem.DISTRIBUTION)
