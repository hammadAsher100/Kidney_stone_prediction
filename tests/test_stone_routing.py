"""Regression checks for classifier-to-segmenter routing."""
from __future__ import annotations

from PIL import Image
import torch
from torch import nn

from src.kidney_ct.inference import Classifier, predict


class FixedClassifier(nn.Module):
    def __init__(self, class_index: int) -> None:
        super().__init__()
        self.class_index = class_index

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        logits = torch.full((image.shape[0], 4), -10.0, device=image.device)
        logits[:, self.class_index] = 10.0
        return logits


class StoneStub:
    name = "test Stone model"

    def __init__(self, *, empty: bool = False) -> None:
        self.calls = 0
        self.empty = empty

    def predict(self, image: Image.Image) -> Image.Image:
        self.calls += 1
        mask = Image.new("L", image.size, 0)
        if not self.empty:
            mask.putpixel((image.width // 2, image.height // 2), 3)
        return mask


def classifier(class_index: int) -> Classifier:
    preprocessing = {
        "image_size": 32, "resize_size": 32, "channels": 3,
        "interpolation": "bilinear", "normalization": "imagenet",
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    }
    return Classifier(FixedClassifier(class_index).eval(), preprocessing, "test")


def test_stone_prediction_uses_stone_specialist() -> None:
    specialist = StoneStub()
    result = predict(Image.new("RGB", (40, 40)), classifier(3), stone_segmenter=specialist)
    assert result.category == "Stone"
    assert result.dominant_class == "Stone"
    assert specialist.calls == 1


def test_non_stone_prediction_does_not_call_stone_specialist() -> None:
    specialist = StoneStub()
    result = predict(Image.new("RGB", (40, 40)), classifier(1), stone_segmenter=specialist)
    assert result.category == "Cyst"
    assert result.mask is None
    assert specialist.calls == 0


def test_empty_stone_result_stays_empty() -> None:
    specialist = StoneStub(empty=True)
    result = predict(Image.new("RGB", (40, 40)), classifier(3), stone_segmenter=specialist)
    assert result.empty_mask
    assert result.dominant_class is None
