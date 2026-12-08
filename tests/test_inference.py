"""Check image validation and all inference branches without project test data."""

from io import BytesIO

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from kidney_ct.config import CLASSES
from kidney_ct.inference import (Classifier, Segmenter, UploadError, UploadLimits,
                                 UploadProblem, decode_upload, predict)

LIMITS = UploadLimits(8192, 64, 64, 1024 * 1024)
PREP = {"spatial_transform": "letterbox", "image_size": 64, "padding_value": 0,
        "interpolation": "bilinear", "mean": [0.5] * 3, "std": [0.5] * 3}


def image_bytes(size=(96, 72), *, frames=False, exif=None) -> bytes:
    with BytesIO() as stream:
        image = Image.new("RGB", size, "blue")
        if frames:
            image.save(stream, format="PNG", save_all=True, append_images=[Image.new("RGB", size, "red")])
        elif exif is not None:
            image.save(stream, format="PNG", exif=exif)
        else:
            image.save(stream, format="PNG")
        return stream.getvalue()


@pytest.mark.parametrize(("name", "data", "problem"), [
    ("image.tif", image_bytes(), UploadProblem.WRONG_TYPE),
    ("image.png", b"x" * 8193, UploadProblem.TOO_LARGE),
    ("image.png", b"bad data", UploadProblem.UNREADABLE),
    ("image.png", image_bytes((32, 64)), UploadProblem.TOO_SMALL),
    ("image.png", image_bytes(frames=True), UploadProblem.MULTI_FRAME),
    ("image.png", b"", UploadProblem.EMPTY),
    ("image.jpg", image_bytes(), UploadProblem.WRONG_TYPE),
])
def test_upload_problems_are_typed(name, data, problem) -> None:
    with pytest.raises(UploadError) as failure:
        decode_upload(name, data, LIMITS)
    assert failure.value.problem == problem


def test_upload_applies_orientation() -> None:
    exif = Image.Exif()
    exif[274] = 6
    assert decode_upload("image.png", image_bytes(exif=exif), LIMITS).size == (72, 96)


class FixedClassifier(nn.Module):
    def __init__(self, label: str) -> None:
        super().__init__()
        self.category = CLASSES.index(label)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(1, 4)
        logits[0, self.category] = 6
        return logits


def classifier(label: str) -> Classifier:
    return Classifier(FixedClassifier(label), PREP, "test classifier")


def test_normal_skips_segmenter_and_softmax_sums_to_one() -> None:
    def forbidden_call(inputs):
        pytest.fail("A Normal prediction must not call segmentation.")
    segment = Segmenter(forbidden_call, PREP, "test segmenter")
    result = predict(Image.new("RGB", (161, 129)), classifier("Normal"), segment)
    assert result.category == "Normal" and result.mask is None
    assert list(result.scores) == list(CLASSES)
    assert sum(result.scores.values()) == pytest.approx(1)


@pytest.mark.parametrize("lesion", [0, 1, 3])
def test_abnormal_mask_geometry_empty_and_disagreement(lesion: int) -> None:
    def model(inputs):
        assert inputs.shape == (1, 3, 64, 64)
        logits = torch.zeros(1, 4, 64, 64)
        logits[0, lesion, 11:25, 2:22] = 4
        return logits

    result = predict(Image.new("RGB", (161, 129)), classifier("Stone"), Segmenter(model, PREP, "stub"))
    assert result.mask.size == (161, 129)
    assert set(np.unique(result.mask)) == {0, lesion}
    assert result.empty_mask == (lesion == 0)
    assert result.disagreement == (lesion == 1)
    assert result.region == ("upper left of the image" if lesion else None)


def test_classification_only_has_no_mask() -> None:
    result = predict(Image.new("RGB", (161, 129)), classifier("Cyst"))
    assert result.category == "Cyst"
    assert result.mask is result.mask_area is result.region is None
    assert not result.empty_mask and not result.disagreement
