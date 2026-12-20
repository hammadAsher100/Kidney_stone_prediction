"""Mark tentative localization with the existing result colors."""

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy import ndimage


def visibility_mask(mask: Image.Image) -> tuple[Image.Image, bool]:
    """Enlarge tiny components on a display copy. Preserve the source labels."""
    labels = np.asarray(mask)
    if labels.ndim != 2:
        raise ValueError("Expected an indexed mask.")
    size = min(labels.shape)
    limit = max(6, round(size * 0.015))
    radius = min(8, max(2, round(size * 0.006)))
    axis = np.arange(-radius, radius + 1)
    disk = axis[:, None] ** 2 + axis[None, :] ** 2 <= radius ** 2
    display = labels.copy()
    for value in np.unique(labels):
        if value == 0:
            continue
        small = np.zeros(labels.shape, dtype=bool)
        components, count = ndimage.label(labels == value, structure=np.ones((3, 3)))
        for index, bounds in enumerate(ndimage.find_objects(components, max_label=count), 1):
            if bounds and max(part.stop - part.start for part in bounds) <= limit:
                small[bounds] |= components[bounds] == index
        if small.any():
            added = (display == 0) & ndimage.binary_dilation(small, structure=disk)
            display[added] = value
    changed = not np.array_equal(display, labels)
    return Image.fromarray(display.astype(np.uint8)), changed


def evidence_overlay(image: Image.Image, evidence: np.ndarray) -> Image.Image:
    """Visualize relative class evidence without creating a segmentation mask."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    values = np.asarray(evidence, dtype=np.float32)
    if values.shape != base.shape[:2] or not np.isfinite(values).all():
        raise ValueError("Invalid evidence map")
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-6:
        return image.convert("RGB")
    relative = np.clip((values - low) / (high - low), 0, 1)
    strength = np.clip((relative - 0.65) / 0.35, 0, 1)
    alpha = (strength * 0.55)[..., None]
    color = np.stack((np.full_like(strength, 255), 180 * strength, np.zeros_like(strength)), axis=-1)
    return Image.fromarray(np.clip(base * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8))


def mark_approximate(image: Image.Image, mask: Image.Image, color: list[int]) -> None:
    """Draw a dashed box on a display copy, leaving the original CT and mask intact."""
    bounds = mask.getbbox()
    if bounds is None:
        return
    left, top, right, bottom = bounds
    left, top = max(0, left - 3), max(0, top - 3)
    right, bottom = min(image.width - 1, right + 2), min(image.height - 1, bottom + 2)
    draw = ImageDraw.Draw(image)
    rgb = tuple(color)
    width = max(1, round(min(image.size) / 320))
    dash = 3 * width + 2
    for x in range(left, right + 1, 2 * dash):
        for y in (top, bottom):
            draw.line((x, y, min(x + dash - 1, right), y), fill=rgb, width=width)
    for y in range(top, bottom + 1, 2 * dash):
        for x in (left, right):
            draw.line((x, y, x, min(y + dash - 1, bottom)), fill=rgb, width=width)
    font = ImageFont.load_default(size=max(12, min(image.size) // 30))
    _, upper, text_right, text_bottom = draw.textbbox((0, 0), "approx.", font=font)
    text_x = max(0, min(left, image.width - text_right - 2))
    text_y = top - (text_bottom - upper) - 3
    if text_y < 0:
        text_y = min(bottom + 3, image.height - (text_bottom - upper))
    draw.text((text_x, max(0, text_y) - upper), "approx.", fill=rgb, font=font,
              stroke_width=1, stroke_fill=(0, 0, 0))
