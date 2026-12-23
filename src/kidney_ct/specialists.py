"""Class-routed binary lesion segmenters used by the current app models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


@dataclass
class SpecialistRouter:
    """The three class specialists, loaded lazily by app startup."""

    cyst: Any
    tumor: nn.Module
    stone: nn.Module
    settings: dict
    name: str = "YOLO11s-seg / U-Net++ / ResNet18 U-Net specialists"
    class_conditioned: bool = True


class ProjectResNet18UNet(nn.Module):
    """Project Stone decoder used to produce `stone_model.pt`."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc = nn.Identity()
        widths = [64, 64, 128, 256, 512]

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(1, cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(1, cout), nn.ReLU(inplace=True),
            )

        self.decoder = nn.ModuleList(
            block(i + o, o) for i, o in zip(widths[:0:-1], widths[-2::-1])
        )
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        encoder = self.encoder
        a = encoder.relu(encoder.bn1(encoder.conv1(x)))
        b = encoder.layer1(encoder.maxpool(a))
        c = encoder.layer2(b)
        d = encoder.layer3(c)
        e = encoder.layer4(d)
        value = e
        for layer, skip in zip(self.decoder, (d, c, b, a)):
            value = layer(torch.cat((F.interpolate(value, size=skip.shape[-2:], mode="bilinear",
                                                   align_corners=False), skip), dim=1))
        return F.interpolate(self.head(value), size=size, mode="bilinear", align_corners=False)


def _load_binary_model(path: Path, model: nn.Module, expected_class: str) -> nn.Module:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("class_name") != expected_class or not isinstance(payload.get("state_dict"), dict):
        raise ValueError(f"Invalid {expected_class} specialist checkpoint: {path}")
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval()


def load_specialists(workspace: Path, config: dict) -> SpecialistRouter:
    """Verify and load trained specialist checkpoints from their recorded hashes."""
    from .files import digest
    import segmentation_models_pytorch as smp
    from ultralytics import YOLO

    paths = {}
    for key in ("cyst", "tumor", "stone"):
        item = config[key]
        path = workspace / item["checkpoint"]
        if not path.is_file() or digest(path) != item["sha256"]:
            raise ValueError(f"Specialist checkpoint hash mismatch: {key}")
        paths[key] = path
    cyst = YOLO(str(paths["cyst"]), task="segment")
    cyst.model.eval()
    tumor = _load_binary_model(
        paths["tumor"],
        smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1,
                         activation=None),
        "Tumor",
    )
    stone = _load_binary_model(paths["stone"], ProjectResNet18UNet(), "Stone")
    return SpecialistRouter(cyst=cyst, tumor=tumor, stone=stone, settings=config)


def _binary_input(image: Image.Image, size: int) -> torch.Tensor:
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)


@torch.inference_mode()
def specialist_mask(image: Image.Image, router: SpecialistRouter, category: str) -> Image.Image:
    """Run exactly the specialist selected by the classifier; return indexed IDs."""
    from PIL import Image as PILImage

    image = image.convert("RGB")
    width, height = image.size
    result_mask = np.zeros((height, width), dtype=np.uint8)
    if category == "Cyst":
        options = router.settings["cyst"]
        results = router.cyst.predict(
            source=np.asarray(image), imgsz=int(options["imgsz"]), conf=float(options["confidence"]),
            iou=float(options["nms_iou"]), retina_masks=True, verbose=False, device="cpu",
        )
        if results and results[0].masks is not None:
            masks = results[0].masks.data.detach().cpu().numpy() > 0.5
            for mask in masks:
                if mask.shape != result_mask.shape:
                    mask = np.asarray(PILImage.fromarray(mask.astype(np.uint8) * 255).resize(
                        (width, height), PILImage.Resampling.NEAREST)) > 0
                result_mask[mask] = 1
        return PILImage.fromarray(result_mask, mode="L")

    if category not in {"Tumor", "Stone"}:
        raise ValueError(f"No segmentation specialist for class {category!r}")
    item = router.settings[category.lower()]
    model = router.tumor if category == "Tumor" else router.stone
    logits = model(_binary_input(image, int(item["size"])))
    if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 1:
        raise ValueError(f"{category} specialist returned invalid logits: {tuple(logits.shape)}")
    small = (torch.sigmoid(logits[0, 0]) >= float(item["threshold"])).to(torch.uint8).cpu().numpy() * 255
    restored = PILImage.fromarray(small, mode="L").resize((width, height), PILImage.Resampling.NEAREST)
    result_mask[np.asarray(restored) > 0] = 2 if category == "Tumor" else 3
    return PILImage.fromarray(result_mask, mode="L")
