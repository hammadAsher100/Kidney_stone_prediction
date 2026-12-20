"""Share checkpoint preprocessing between evaluation and application inference."""

from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms

from .files import digest


def letterbox_geometry(width: int, height: int, side: int) -> tuple[float, int, int, int, int]:
    """Record the rounded resize and padding needed for the inverse mapping."""
    if min(width, height) < 1 or type(side) is not int or side < 32 or side % 32:
        raise ValueError("Image dimensions must be positive and the letterbox side a multiple of 32.")
    scale = side / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    return scale, w, h, (side - w) // 2, (side - h) // 2


class Letterbox:
    """Keep the entire frame and use a separate interpolation rule for class IDs."""

    def __init__(self, side: int, padding_value: int) -> None:
        letterbox_geometry(1, 1, side)
        if type(padding_value) is not int or not 0 <= padding_value <= 255:
            raise ValueError("Letterbox image padding must be an integer from 0 to 255.")
        self.side = side
        self.padding_value = padding_value

    def __call__(self, image: Image.Image) -> Image.Image:
        """Pad an intensity image to the model input dimensions."""
        return self._place(image, Image.Resampling.BILINEAR, self.padding_value)

    def mask(self, mask: Image.Image) -> Image.Image:
        """Pad categorical labels with background, preserving integer IDs."""
        return self._place(mask, Image.Resampling.NEAREST, 0)

    def _place(self, image: Image.Image, sampling: Image.Resampling, value: int) -> Image.Image:
        _, w, h, left, top = letterbox_geometry(*image.size, self.side)
        color = (value,) * 3 if image.mode == "RGB" else value
        canvas = Image.new(image.mode, (self.side, self.side), color)
        if image.mode == "P" and image.getpalette() is not None:
            canvas.putpalette(image.getpalette())
        canvas.paste(image.resize((w, h), sampling), (left, top))
        return canvas

    def inverse_mask(self, mask: Image.Image, original_size: tuple[int, int]) -> Image.Image:
        """Remove padding before mapping a model mask onto the original pixel grid."""
        if mask.size != (self.side, self.side):
            raise ValueError("Predicted mask dimensions must match the letterbox canvas.")
        _, w, h, left, top = letterbox_geometry(*original_size, self.side)
        return mask.crop((left, top, left + w, top + h)).resize(original_size, Image.Resampling.NEAREST)


def evaluation_transform(parameters: dict) -> transforms.Compose:
    """Construct the deterministic transform specified by the checkpoint."""
    mode = parameters.get("spatial_transform", "resize_crop")
    if parameters.get("interpolation") != "bilinear":
        raise ValueError("Unsupported checkpoint image interpolation.")
    channels = parameters.get("channels", len(parameters["mean"]))
    if channels not in (1, 3):
        raise ValueError("Unsupported checkpoint input channel count.")
    convert = transforms.Lambda(partial(convert_image_mode, mode="L" if channels == 1 else "RGB"))
    side = parameters["image_size"]
    if mode == "letterbox":
        spatial = [Letterbox(side, parameters["padding_value"])]
    elif mode == "resize_crop":
        spatial = [
            transforms.Resize(parameters["resize_size"], interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(side),
        ]
    else:
        raise ValueError(f"Unsupported checkpoint spatial transform: {mode}.")
    return transforms.Compose([convert, *spatial, transforms.ToTensor(),
                               transforms.Normalize(parameters["mean"], parameters["std"])])


def convert_image_mode(image: Image.Image, mode: str) -> Image.Image:
    """Convert to the trained 8-bit input domain while preserving native geometry."""
    if image.mode == "I" or image.mode.startswith("I;16"):
        # Pillow's direct 16-bit-to-RGB conversion clips values above 255.
        # Use the fixed unsigned PNG range so equivalent 8-bit and 16-bit slices agree.
        pixels = np.clip(np.asarray(image), 0, 65535).astype(np.uint32)
        image = Image.fromarray(((pixels + 128) // 257).astype(np.uint8))
    return image.convert(mode)


def app_tensor(image: Image.Image, preprocessing: dict) -> torch.Tensor:
    """Use evaluation preprocessing for both the classifier and its embedding gate."""
    return evaluation_transform(preprocessing)(ImageOps.exif_transpose(image))


def load_app_checkpoint(workspace: Path, settings: dict) -> dict:
    """Verify the configured checkpoint bytes before loading inference metadata."""
    path = workspace / settings["checkpoint"]
    if digest(path) != settings["checkpoint_sha256"]:
        raise ValueError(f"App checkpoint SHA-256 mismatch: {path}.")
    return torch.load(path, map_location="cpu", weights_only=True)


def restore_mask(labels: torch.Tensor, box: Letterbox, size: tuple[int, int]) -> Image.Image:
    return box.inverse_mask(Image.fromarray(labels.cpu().numpy().astype(np.uint8)), size)
