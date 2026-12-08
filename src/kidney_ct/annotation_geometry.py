"""Validate LabelMe geometry at the original CT dimensions."""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .annotation_data import ABNORMAL, PIXEL_LABELS, AnnotationItem
from .files import atomic_bytes, staging_file

Box = tuple[float, float, float, float]
Point = tuple[float, float]
COLORS = {"Cyst": (0, 114, 178), "Tumor": (230, 159, 0), "Stone": (0, 158, 115)}


@dataclass(frozen=True)
class LabelMeGeometry:
    boxes: tuple[Box, ...] = ()
    polygons: tuple[tuple[Point, ...], ...] = ()


def _area(points: tuple[Point, ...]) -> float:
    return abs(sum(
        x * next_y - next_x * y
        for (x, y), (next_x, next_y) in zip(points, (*points[1:], points[0]))
    )) / 2


def read_geometry(path: Path, item: AnnotationItem, kind: str) -> LabelMeGeometry:
    """Require finite, in-bounds coordinates and the image-level lesion label."""
    if kind not in ("rectangle", "polygon") or item.category not in ABNORMAL:
        raise ValueError("LabelMe geometry requires a rectangle or polygon for an abnormal image.")
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name}: could not read LabelMe JSON: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{path.name}: LabelMe JSON must be an object.")
    embedded = document.get("imagePath")
    if not isinstance(embedded, str) or (
        PurePosixPath(embedded.replace("\\", "/")).name != PurePosixPath(item.image).name
    ):
        raise ValueError(f"{path.name}: imagePath does not match {item.image}.")
    if any(type(document.get(key)) is not int or document[key] != value for key, value in (
        ("imageWidth", item.width), ("imageHeight", item.height),
    )):
        raise ValueError(f"{path.name}: imageWidth/imageHeight do not match the original CT.")
    shapes = document.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        raise ValueError(f"{path.name}: expected at least one annotated lesion.")
    boxes, polygons, errors = [], [], []
    for index, shape in enumerate(shapes, 1):
        try:
            if not isinstance(shape, dict) or shape.get("shape_type") != kind:
                raise ValueError(f"expected a LabelMe {kind}")
            if shape.get("label") != item.category.lower():
                raise ValueError(f"label must be {item.category.lower()!r}")
            raw_points = shape.get("points")
            if not isinstance(raw_points, list) or (
                len(raw_points) != 2 if kind == "rectangle" else len(raw_points) < 3
            ):
                raise ValueError("a rectangle needs exactly two points; a polygon needs at least three")
            points = []
            for point in raw_points:
                if not isinstance(point, list) or len(point) != 2 or any(
                    type(value) not in (int, float) or not math.isfinite(value) for value in point
                ):
                    raise ValueError("points must be finite coordinate pairs")
                x, y = map(float, point)
                if not 0 <= x <= item.width - 1 or not 0 <= y <= item.height - 1:
                    raise ValueError(f"point ({x:g}, {y:g}) is outside the {item.width} × {item.height} image")
                points.append((x, y))
            if kind == "rectangle":
                x0, x1 = sorted([points[0][0], points[1][0]])
                y0, y1 = sorted([points[0][1], points[1][1]])
                if x0 == x1 or y0 == y1:
                    raise ValueError("rectangle has zero area")
                boxes.append((x0, y0, x1, y1))
            else:
                polygon = tuple(points)
                if _area(polygon) <= 0:
                    raise ValueError("polygon has zero area")
                polygons.append(polygon)
        except (ValueError, OverflowError) as error:
            errors.append(f"shape {index}: {error}")
    if errors:
        raise ValueError(f"{path.name}: " + "; ".join(errors))
    return LabelMeGeometry(tuple(boxes), tuple(polygons))


def polygon_mask(path: Path, item: AnnotationItem) -> np.ndarray:
    """Rasterize polygons into class IDs using LabelMe's Pillow convention."""
    geometry = read_geometry(path, item, "polygon")
    raster = Image.new("L", (item.width, item.height))
    draw = ImageDraw.Draw(raster)
    for polygon in geometry.polygons:
        draw.polygon(list(polygon), fill=PIXEL_LABELS[item.category])
    mask = np.asarray(raster, dtype=np.uint8)
    validate_mask(mask, item)
    return mask


def validate_mask(mask: np.ndarray, item: AnnotationItem) -> None:
    """Enforce one lesion label per image and background-only Normal masks."""
    if mask.dtype != np.uint8 or mask.shape != (item.height, item.width):
        raise ValueError(f"{item.image}: mask must be uint8 at the original CT dimensions.")
    expected = PIXEL_LABELS[item.category]
    values = set(np.unique(mask).tolist())
    if not values <= {0, expected} or (expected and expected not in values):
        raise ValueError(f"{item.image}: mask pixels {sorted(values)} are invalid for {item.category}.")


def read_mask(path: Path, item: AnnotationItem) -> np.ndarray:
    """Validate actual PNG encoding, original dimensions, and pixel IDs."""
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "L":
            raise ValueError(f"{path.name}: expected a single-channel uint8 PNG.")
        mask = np.array(image, dtype=np.uint8)
    validate_mask(mask, item)
    return mask


def write_png(path: Path, pixels: np.ndarray) -> None:
    """Publish complete masks and QA overlays without touching the CT images."""
    with staging_file(path) as temporary:
        Image.fromarray(pixels).save(temporary, format="PNG")
        temporary.replace(path)


def overlay(data: Path, item: AnnotationItem, mask: np.ndarray) -> None:
    """Blend only lesion pixels on an original-resolution QC image."""
    with Image.open(data / item.image) as image:
        rgb = np.array(image.convert("RGB"))
    active = mask != 0
    if np.any(active):
        rgb[active] = np.rint(0.55 * rgb[active] + 0.45 * np.asarray(COLORS[item.category]))
    write_png(item.artifact(data, "overlays", ".png"), rgb)


def clean_polygon(mask: np.ndarray, tolerance: float) -> tuple[Point, ...]:
    """Keep one component and one external contour for each model prompt."""
    import cv2

    if mask.ndim != 2:
        raise ValueError("The proposer must return a two-dimensional lesion mask.")
    components, count = ndimage.label(mask.astype(bool))
    if count == 0:
        raise ValueError("The proposer returned an empty lesion; adjust the rectangle and retry.")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    filled = ndimage.binary_fill_holes(components == int(sizes.argmax()))
    contours, _ = cv2.findContours(filled.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    simplified = cv2.approxPolyDP(contour, epsilon=tolerance, closed=True)
    for candidate in (simplified, contour):
        points = tuple((float(x), float(y)) for x, y in candidate.reshape(-1, 2))
        if len(points) >= 3 and _area(points) > 0:
            return points
    raise ValueError("The proposed component is too thin for a valid polygon; adjust the rectangle and retry.")


def write_proposal(
    path: Path, item: AnnotationItem, data: Path, version: str, polygons: list[tuple[Point, ...]],
) -> None:
    """Store external-image LabelMe JSON with no embedded image data."""
    image_path = Path(os.path.relpath(data / item.image, path.parent)).as_posix()
    document = {
        "version": version, "flags": {}, "shapes": [
            {"label": item.category.lower(), "points": polygon, "group_id": None,
             "description": "", "shape_type": "polygon", "flags": {}, "mask": None}
            for polygon in polygons
        ],
        "imagePath": image_path, "imageData": None, "imageHeight": item.height, "imageWidth": item.width,
    }
    atomic_bytes(path, (json.dumps(document, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def dice(first: np.ndarray, second: np.ndarray, label: int) -> float | None:
    """Skip labels absent from both masks and score one-sided presence zero."""
    if first.shape != second.shape:
        raise ValueError("Dice requires masks at the same dimensions.")
    a, b = first == label, second == label
    total = int(a.sum()) + int(b.sum())
    return 2 * int(np.count_nonzero(a & b)) / total if total else None
