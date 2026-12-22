from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from yolo_seg.kssd_phase2_train import forward_loss, read_pair


def test_kssd_training_loader_preserves_foreground_above_127(tmp_path) -> None:
    image = np.zeros((32, 32), dtype=np.uint8)
    mask = np.zeros_like(image)
    mask[10, 11] = 128
    Image.fromarray(image).save(tmp_path / "image.png")
    Image.fromarray(mask).save(tmp_path / "mask.png")
    pixels, foreground = read_pair(tmp_path, {
        "image": "image.png", "mask": "mask.png", "class": "Stone", "source": "tiny.png"
    })
    assert pixels.shape == foreground.shape == (32, 32)
    assert foreground.sum() == 1


def test_kssd_training_loader_rejects_empty_stone_mask(tmp_path) -> None:
    blank = np.zeros((32, 32), dtype=np.uint8)
    Image.fromarray(blank).save(tmp_path / "image.png")
    Image.fromarray(blank).save(tmp_path / "mask.png")
    with pytest.raises(ValueError, match="lost foreground"):
        read_pair(tmp_path, {
            "image": "image.png", "mask": "mask.png", "class": "Stone", "source": "empty.png"
        })


def test_binary_weighted_dice_loss_is_finite() -> None:
    class TinyModel(nn.Module):
        def forward(self, x):
            return torch.cat((torch.zeros_like(x), x), dim=1)

    x = torch.randn(2, 1, 8, 8)
    target = torch.zeros(2, 8, 8, dtype=torch.long)
    target[:, 2:4, 2:4] = 1
    loss = forward_loss(TinyModel(), x, target)
    assert torch.isfinite(loss)
