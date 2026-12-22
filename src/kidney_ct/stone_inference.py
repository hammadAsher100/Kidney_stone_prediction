"""Two-stage Stone inference used by the deployed application.

The detector proposes regions and the crop U-Net predicts Stone pixels inside
those regions. This module intentionally returns an empty mask when the
detector finds no region; it never invents a display fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .files import digest
from .segmentation_artifacts import refuse_partial


def _block(in_ch: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, width, 3, padding=1, bias=False),
        nn.GroupNorm(1, width), nn.ReLU(inplace=True),
        nn.Conv2d(width, width, 3, padding=1, bias=False),
        nn.GroupNorm(1, width), nn.ReLU(inplace=True),
    )


class StoneCropUNet(nn.Module):
    """ResNet18 encoder and U-Net decoder matching the trained crop checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        widths = [64, 64, 128, 256, 512]
        self.decoder = nn.ModuleList(
            _block(i + o, o) for i, o in zip(widths[:0:-1], widths[-2::-1])
        )
        self.head = nn.Conv2d(64, 4, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        encoder = self.encoder
        first = encoder.relu(encoder.bn1(encoder.conv1(image.expand(-1, 3, -1, -1))))
        features = [first]
        value = encoder.layer1(encoder.maxpool(first)); features.append(value)
        value = encoder.layer2(value); features.append(value)
        value = encoder.layer3(value); features.append(value)
        value = encoder.layer4(value); features.append(value)
        for layer, skip in zip(self.decoder, reversed(features[:-1])):
            value = layer(torch.cat((F.interpolate(value, size=skip.shape[-2:], mode="bilinear",
                                                   align_corners=False), skip), dim=1))
        return F.interpolate(self.head(value), size=image.shape[-2:], mode="bilinear", align_corners=False)


def _crop(image: np.ndarray, box: tuple[int, int, int, int], *, scale: float = 2.0,
          side: int = 256) -> tuple[np.ndarray, int, int, int]:
    height, width = image.shape
    x1, y1, x2, y2 = box
    extent = max(80, int(max(x2 - x1, y2 - y1) * scale))
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
    left, top = center_x - extent // 2, center_y - extent // 2
    square = np.zeros((extent, extent), dtype=np.uint8)
    sx1, sy1, sx2, sy2 = max(0, left), max(0, top), min(width, left + extent), min(height, top + extent)
    if sx2 > sx1 and sy2 > sy1:
        square[sy1 - top:sy2 - top, sx1 - left:sx2 - left] = image[sy1:sy2, sx1:sx2]
    normalized = cv2.resize(square, (side, side), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return (normalized - 0.5) / 0.5, left, top, extent


@dataclass(frozen=True)
class StoneSegmenter:
    detector: Any
    model: StoneCropUNet
    device: torch.device
    name: str = "YOLO11n + Stone crop U-Net"

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Image.Image:
        """Return class-ID mask 3 on the original image grid."""
        source = np.asarray(image.convert("L"), dtype=np.uint8)
        height, width = source.shape
        detector_input = Image.fromarray(source, mode="L")
        detector_device: int | str = 0 if self.device.type == "cuda" else "cpu"
        results = self.detector.predict(detector_input, conf=0.25, iou=0.5, imgsz=640,
                                        device=detector_device, verbose=False)
        result = results[0]
        output = np.zeros((height, width), dtype=np.uint8)
        if result.boxes is None or len(result.boxes) == 0:
            return Image.fromarray(output, mode="L")
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        for coords in boxes:
            x1, y1, x2, y2 = (int(round(float(v))) for v in coords)
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crop, left, top, extent = _crop(source, (x1, y1, x2, y2))
            tensor = torch.from_numpy(crop).to(self.device)[None, None]
            logits = self.model(tensor)
            if logits.shape != (1, 4, 256, 256) or not torch.isfinite(logits).all():
                raise ValueError("Stone crop model returned invalid logits.")
            probability = logits[:, [0, 3]].softmax(1)[0, 1].cpu().numpy()
            full = cv2.resize(probability, (extent, extent), interpolation=cv2.INTER_LINEAR)
            sx1, sy1, sx2, sy2 = max(0, left), max(0, top), min(width, left + extent), min(height, top + extent)
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            region = full[sy1 - top:sy2 - top, sx1 - left:sx2 - left]
            output[sy1:sy2, sx1:sx2] |= (region >= 0.5).astype(np.uint8) * 3
        return Image.fromarray(output, mode="L")


def load_stone_segmenter(workspace: Path, settings: dict) -> StoneSegmenter:
    """Verify model files and construct the routed Stone inference pipeline."""
    detector_path = workspace / settings["detector_checkpoint"]
    crop_path = workspace / settings["crop_checkpoint"]
    for path, expected in ((detector_path, settings["detector_sha256"]),
                           (crop_path, settings["crop_sha256"])):
        refuse_partial(path)
        if digest(path) != expected:
            raise ValueError(f"Stone checkpoint SHA-256 mismatch: {path}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install the pinned Ultralytics dependency to run Stone localization.") from exc
    detector = YOLO(str(detector_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(crop_path, map_location="cpu", weights_only=True)
    if payload.get("architecture") != "E0 ResNet18 U-Net":
        raise ValueError("Unexpected Stone crop checkpoint architecture.")
    model = StoneCropUNet()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return StoneSegmenter(detector=detector, model=model, device=device)
