"""Display-only visibility adjustment for small, non-empty predicted masks."""

from PIL import Image
import numpy as np
from scipy import ndimage


def visibility_mask(mask: Image.Image) -> tuple[Image.Image, bool]:
    """Enlarge tiny components on a display copy without changing source labels."""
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
