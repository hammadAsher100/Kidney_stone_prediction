"""Build CT descriptors from the verified working images alone."""

import csv
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import yaml
from PIL import Image, __version__ as pillow_version
from scipy import ndimage

from .config import CLASSES, SPLITS
from .dedup import _perceptual_hash
from .files import digest, staging_file

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PixelSettings:
    workspace: Path
    data: Path
    outputs: Path
    seed: int
    size: int
    body_threshold: int
    min_body_fraction: float
    pair_floor: float
    chunk: int
    threads: int
    ncc_group: float
    ncc_conflict: float
    max_group_size: int
    split_ratios: tuple[float, ...]
    stone_loss_warning: float

    @classmethod
    def load(cls, config: Path) -> "PixelSettings":
        """Resolve the working directories without consulting the source tree."""
        document = yaml.safe_load(config.read_text(encoding="utf-8"))
        paths, options = document["paths"], document["dedup"]
        workspace = (config.resolve().parent / paths["workspace"]).resolve()
        data = (workspace / paths["project_data"]).resolve()
        outputs = (workspace / paths["outputs"]).resolve()
        if data.is_relative_to(outputs) or outputs.is_relative_to(data):
            raise ValueError("The working data and output directories must be disjoint.")
        ratios = tuple(float(document["split"][name]) for name in SPLITS)
        size, crop_threshold, chunk, threads, max_size = (
            options[name] for name in
            ("descriptor_size", "body_threshold", "pair_chunk_size", "ncc_threads", "max_group_size")
        )
        body_fraction = float(options["min_body_fraction"])
        floor = float(options["pair_floor"])
        group = float(options["ncc_group"])
        conflict = float(options["ncc_conflict"])
        stone = float(options["stone_loss_warning_fraction"])
        if (
            any(type(value) is not int for value in (size, crop_threshold, chunk, threads, max_size))
            or min(size, chunk, threads, max_size) < 1
            or not 0 <= crop_threshold <= 255
            or not 0 < body_fraction <= 1
            or not 0 < floor <= group <= conflict <= 1
            or any(ratio <= 0 for ratio in ratios)
            or abs(sum(ratios) - 1) > 1e-9
            or not 0 <= stone <= 1
        ):
            raise ValueError("Invalid descriptor, NCC, group-size, or split settings.")
        return cls(
            workspace, data, outputs, int(document["seed"]), size, crop_threshold,
            body_fraction, floor, chunk, threads, group, conflict, max_size, ratios, stone,
        )


@dataclass(frozen=True)
class WorkingImage:
    path: str
    category: str
    sha256: str
    width: int
    height: int


def read_working_manifest(data: Path) -> list[WorkingImage]:
    """Use the verified manifest's deterministic order and working image paths."""
    with (data / "metadata" / "copy_manifest.csv").open(encoding="utf-8", newline="") as handle:
        records = [
            WorkingImage(row["new_relative_path"], row["class"], row["sha256"],
                         int(row["width"]), int(row["height"]))
            for row in csv.DictReader(handle)
        ]
    if not records or len({record.path for record in records}) != len(records):
        raise ValueError("The copy manifest must identify each working image once.")
    root = (data / "images").resolve()
    for record in records:
        path = Path(record.path)
        if (
            record.category not in CLASSES
            or len(path.parts) != 3
            or path.parts[:2] != ("images", record.category)
            or not path.stem.startswith(f"{record.category.lower()}_")
            or not (data / path).resolve().is_relative_to(root)
        ):
            raise ValueError(f"Unexpected working image path: {record.path}")
    return records


def pixel_descriptor(
    image: Image.Image, size: int, body_threshold: int, min_body_fraction: float
) -> np.ndarray:
    """Center and normalize a body crop so the dot product is Pearson NCC."""
    gray = image.convert("L")
    components, count = ndimage.label(np.asarray(gray) > body_threshold)
    if count:
        areas = np.bincount(components.ravel())
        areas[0] = 0
        body = ndimage.find_objects(components == areas.argmax(), max_label=1)[0]
        rows, columns = body
        if (
            columns.stop - columns.start >= gray.width * min_body_fraction
            and rows.stop - rows.start >= gray.height * min_body_fraction
        ):
            gray = gray.crop((columns.start, rows.start, columns.stop, rows.stop))
    scale = size / max(gray.size)
    width, height = (max(1, min(size, round(dimension * scale))) for dimension in gray.size)
    resized = gray.resize((width, height), Image.Resampling.LANCZOS)
    square = Image.new("L", (size, size))
    square.paste(resized, ((size - width) // 2, (size - height) // 2))
    values = np.array(square, dtype=np.float32).reshape(-1)
    values -= values.mean(dtype=np.float64)
    norm = np.linalg.norm(values)
    if norm == 0:
        raise ValueError("Pearson NCC is undefined for a constant descriptor")
    return values / norm


@dataclass(frozen=True)
class DescriptorData:
    matrix: np.ndarray
    phashes: np.ndarray
    cache_hit: bool
    load_seconds: float
    build_seconds: float
    key: str


def load_descriptors(data: Path, records: list[WorkingImage], settings: PixelSettings) -> DescriptorData:
    """Reuse only descriptors built from the same manifest, files, and parameters."""
    started = perf_counter()
    signature = {
        "version": 1, "manifest": digest(data / "metadata" / "copy_manifest.csv"),
        "size": settings.size, "body_threshold": settings.body_threshold,
        "min_body_fraction": settings.min_body_fraction,
        "pillow": pillow_version, "numpy": np.__version__, "scipy": scipy.__version__,
    }
    key_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode())
    for record in records:
        stat = (data / record.path).stat()
        key_hash.update(f"{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    key = key_hash.hexdigest()
    cache = data / "metadata" / "descriptor_cache.npy"
    dtype = np.dtype([
        ("key", "S64"), ("vectors", "<f4", (len(records), settings.size**2)),
        ("phashes", "<u8", (len(records),)), ("build_seconds", "<f8"),
    ])
    try:
        storage = np.load(cache, allow_pickle=False)
        if storage.shape == () and storage.dtype == dtype and storage["key"].item() == key.encode():
            return DescriptorData(
                storage["vectors"], storage["phashes"], True, perf_counter() - started,
                float(storage["build_seconds"]), key,
            )
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as error:
        LOG.warning("Rebuilding unreadable descriptor cache: %s", error)

    storage = np.empty((), dtype=dtype)
    matrix, hashes = storage["vectors"], storage["phashes"]
    failures = []
    for index, record in enumerate(records):
        try:
            with Image.open(data / record.path) as image:
                if image.size != (record.width, record.height):
                    raise ValueError("image dimensions differ from the verified manifest")
                matrix[index] = pixel_descriptor(
                    image, settings.size, settings.body_threshold, settings.min_body_fraction
                )
                hashes[index] = _perceptual_hash(image)
        except (OSError, ValueError) as error:
            failures.append(f"{record.path}: {error}")
        if (index + 1) % 2000 == 0:
            LOG.info("Built descriptors for %d/%d working images", index + 1, len(records))
    if failures:
        for failure in failures:
            LOG.error("%s", failure)
        raise ValueError(f"{len(failures)} working images could not be described.")
    storage["key"] = key.encode()
    build_seconds = perf_counter() - started
    storage["build_seconds"] = build_seconds
    with staging_file(cache) as temporary:
        with temporary.open("wb") as handle:
            np.save(handle, storage, allow_pickle=False)
        temporary.replace(cache)
    return DescriptorData(matrix, hashes, False, perf_counter() - started, build_seconds, key)
