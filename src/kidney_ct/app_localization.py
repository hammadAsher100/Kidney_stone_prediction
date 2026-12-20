"""Provide display-only localization when the deployed lesion mask is empty."""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
import torch

from .config import CLASSES
from .inference import Segmenter, decode_logits, mask_logits
from .preprocessing import Letterbox
from .preprocessing import restore_mask

CONNECTIVITY = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class LocalizationPolicy:
    fraction: float
    minimum_peak: float
    min_pixels: int
    max_area_fraction: float
    evidence_source: str = "adjusted_margin"

    def __post_init__(self) -> None:
        if (not 0 < self.fraction <= 1 or not 0 <= self.minimum_peak <= 1
                or type(self.min_pixels) is not int or self.min_pixels < 1
                or not 0 < self.max_area_fraction < 1
                or self.evidence_source not in {"adjusted_margin", "class_probability"}):
            raise ValueError("Invalid app localization policy.")


def load_policy(path: Path, checkpoint_sha: str, deployment_sha: str) -> LocalizationPolicy:
    """Bind the validation-tuned policy to the model and decoding that were audited."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record["split"], record["checkpoint_sha256"], record["deployment_sha256"]) != (
        "val", checkpoint_sha, deployment_sha
    ):
        raise ValueError("App localization policy differs from the audited deployment.")
    return LocalizationPolicy(**record["policy"])


def lesion_evidence(logits: torch.Tensor, offsets: tuple[float, ...], label: int,
                    box: Letterbox, size: tuple[int, int], source: str) -> np.ndarray:
    """Restore the selected probability map to the original pixel grid."""
    if source == "class_probability":
        probability = logits.softmax(0)[label]
    else:
        margin = (logits[label] + offsets[label]) - (logits[0] + offsets[0])
        probability = margin.sigmoid()
    return np.asarray(box.inverse_mask(Image.fromarray(probability.cpu().numpy()), size))


def strongest_region(evidence: np.ndarray, policy: LocalizationPolicy) -> np.ndarray | None:
    """Keep the connected component with the highest peak among suitable areas."""
    peak = float(evidence.max())
    if not np.isfinite(peak) or peak <= 0 or peak < policy.minimum_peak:
        return None
    labels, count = ndimage.label(evidence >= peak * policy.fraction, structure=CONNECTIVITY)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    candidates = np.flatnonzero((areas >= policy.min_pixels) & (areas <= evidence.size * policy.max_area_fraction))
    candidates = candidates[candidates != 0]
    if not len(candidates):
        return None
    peaks = np.atleast_1d(ndimage.maximum(evidence, labels=labels, index=candidates))
    return labels == candidates[np.argmax(peaks)]


def localize_for_display(image: Image.Image, segmenter: Segmenter, category: str,
                         policy: LocalizationPolicy) -> tuple[Image.Image | None, bool]:
    """Use the deployed decoder first and reuse its logits only for empty masks."""
    label = CLASSES.index(category)
    if label == 0:
        return None, False
    image = ImageOps.exif_transpose(image)
    params = segmenter.preprocessing
    box = Letterbox(params["image_size"], params["padding_value"])
    logits = mask_logits(image, segmenter)
    condition = label if segmenter.class_conditioned else None
    decoded = restore_mask(decode_logits(logits, segmenter.offsets, condition), box, image.size)
    if decoded.getbbox() is not None or not segmenter.class_conditioned:
        return decoded, False
    evidence = lesion_evidence(logits, segmenter.offsets, label, box, image.size, policy.evidence_source)
    region = strongest_region(evidence, policy)
    if region is None:
        return decoded, False
    return Image.fromarray(region.astype(np.uint8) * label), True
