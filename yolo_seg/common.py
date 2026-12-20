"""Shared geometry, file discovery and safe output helpers for YOLO segmentation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image

CLASSES = ("Normal", "Cyst", "Tumor", "Stone")
CLASS_IDS = {name.casefold(): i for i, name in enumerate(CLASSES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
Point = tuple[float, float]


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def images_under(root: Path) -> list[Path]:
    if not root.is_dir():
        raise ValueError(f"Image directory not found: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def require_unique_stems(images: list[Path], root: Path) -> None:
    """LabelMe and YOLO use one label per relative stem."""
    seen: set[str] = set()
    for image in images:
        key = image.relative_to(root).with_suffix("").as_posix().casefold()
        if key in seen:
            raise ValueError(f"Multiple images share a label stem: {key}")
        seen.add(key)


def image_info(path: Path) -> tuple[int, int, str, str]:
    """Hash file bytes and decoded RGB pixels, including dimensions."""
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        if image.getexif().get(274, 1) != 1:
            raise ValueError(f"EXIF rotation must be resolved before annotation: {path}")
        rgb = image.convert("RGB")
        width, height = rgb.size
        digest = hashlib.sha256(f"{width}x{height}:RGB:".encode())
        digest.update(rgb.tobytes())
    return width, height, file_hash, digest.hexdigest()


def class_from_path(path: Path, root: Path) -> int | None:
    for part in reversed(path.relative_to(root).parts[:-1]):
        if part.casefold() in CLASS_IDS:
            return CLASS_IDS[part.casefold()]
    return None


def new_output(path: Path, inputs: list[Path]) -> Path:
    """Refuse overwrites and outputs inside source trees."""
    path = path.resolve()
    for source in inputs:
        source = source.resolve()
        if path == source or path.is_relative_to(source) or source.is_relative_to(path):
            raise ValueError(f"Output overlaps an input: {path} and {source}")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Output already exists and is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _on(a: Point, b: Point, p: Point, eps: float) -> bool:
    return (abs(_cross(a, b, p)) <= eps and min(a[0], b[0])-eps <= p[0] <= max(a[0], b[0])+eps
            and min(a[1], b[1])-eps <= p[1] <= max(a[1], b[1])+eps)


def _intersects(a: Point, b: Point, c: Point, d: Point, eps: float) -> bool:
    x, y, z, w = _cross(a,b,c), _cross(a,b,d), _cross(c,d,a), _cross(c,d,b)
    return ((x*y < 0 and z*w < 0) or _on(a,b,c,eps) or _on(a,b,d,eps)
            or _on(c,d,a,eps) or _on(c,d,b,eps))


def polygon_area(points: list[Point]) -> float:
    return abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(points, points[1:]+points[:1]))) / 2


def polygon_error(points: list[Point], width: float, height: float) -> str | None:
    """Check finite bounds, nonzero area and crossings of nonadjacent edges."""
    if len(points) < 3 or len(set(points)) != len(points):
        return "fewer than three distinct vertices or repeated vertices"
    if any(not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= width
           or not 0 <= y <= height for x, y in points):
        return "nonfinite or out-of-bounds coordinates"
    if polygon_area(points) <= 1e-10:
        return "zero-area polygon"
    n = len(points)
    for i in range(n):
        for j in range(i+1, n):
            if j == i+1 or (i == 0 and j == n-1):
                continue
            if _intersects(points[i], points[(i+1)%n], points[j], points[(j+1)%n], 1e-10):
                return "self-intersecting polygon"
    return None


def clean_points(raw: Any) -> list[Point]:
    if not isinstance(raw, list):
        raise ValueError("points must be a list")
    points = []
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("expected coordinate pairs")
        try:
            x, y = float(pair[0]), float(pair[1])
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid coordinates") from exc
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("nonfinite coordinates")
        points.append((x, y))
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    return points


def labelme_polygons(data: dict, width: int, height: int, *, clamp: bool = False
                     ) -> tuple[list[tuple[int, list[Point]]], list[str]]:
    """Parse lesion polygons. Unknown labels are logged and skipped."""
    if data.get("imageWidth") != width or data.get("imageHeight") != height:
        raise ValueError("LabelMe dimensions differ from the image")
    if not isinstance(data.get("shapes"), list):
        raise ValueError("LabelMe shapes must be a list")
    polygons, warnings = [], []
    for shape in data["shapes"]:
        if not isinstance(shape, dict):
            raise ValueError("invalid shape")
        label = str(shape.get("label", "")).casefold()
        if label not in CLASS_IDS:
            warnings.append(f"unknown label: {label}")
            continue
        idx = CLASS_IDS[label]
        if idx == 0:
            raise ValueError("Normal is background and cannot have an instance polygon")
        if shape.get("shape_type", "polygon") != "polygon":
            raise ValueError("only polygon shapes are supported")
        points = clean_points(shape.get("points"))
        if clamp:
            bounded = [(min(width, max(0.0, x)), min(height, max(0.0, y))) for x,y in points]
            if bounded != points:
                warnings.append("coordinates clamped to image bounds")
            points = bounded
        error = polygon_error(points, width, height)
        if error:
            raise ValueError(error)
        polygons.append((idx, points))
    return polygons, warnings


def yolo_polygons(text: str) -> list[tuple[int, list[Point]]]:
    result = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 7 or len(parts) % 2 != 1:
            raise ValueError("YOLO row needs a class and at least three xy pairs")
        try:
            idx = int(parts[0])
            if str(idx) != parts[0] or idx not in (1, 2, 3):
                raise ValueError("instance class must be 1, 2 or 3")
            coords = [float(x) for x in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"invalid YOLO row: {exc}") from exc
        points = list(zip(coords[::2], coords[1::2]))
        error = polygon_error(points, 1.0, 1.0)
        if error:
            raise ValueError(error)
        result.append((idx, points))
    return result


def label_index(root: Path) -> dict[str, list[Path]]:
    if not root.is_dir():
        raise ValueError(f"Annotation directory not found: {root}")
    index: dict[str, list[Path]] = {}
    for p in sorted(root.rglob("*.json")):
        index.setdefault(p.stem.casefold(), []).append(p)
    return index


def matching_label(image: Path, index: dict[str, list[Path]], image_root: Path,
                   label_root: Path) -> Path | None:
    candidates = index.get(image.stem.casefold(), [])
    relative = image.relative_to(image_root).with_suffix(".json")
    exact = label_root / relative
    if exact in candidates:
        return exact
    if len(candidates) > 1:
        raise ValueError(f"ambiguous JSON for {image}")
    return candidates[0] if candidates else None
