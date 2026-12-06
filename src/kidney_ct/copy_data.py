"""Protect the source tree while producing resumable, byte-verified copies."""

import logging
import os
import shutil
import stat
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image

from .config import CLASSES
from .files import digest, long_path, make_read_only, staging_file, write_csv

LOG = logging.getLogger(__name__)
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
MANIFEST_COLUMNS = (
    "original_relative_path", "new_relative_path", "class", "sha256",
    "size_bytes", "width", "height", "channels",
)


@dataclass(frozen=True)
class CopyEntry:
    source: Path
    original_relative: Path
    new_relative: Path
    category: str
    size: int


@dataclass(frozen=True)
class CopiedImage:
    relative_path: str
    category: str
    sha256: str
    width: int
    height: int
    channels: int
    format: str


@dataclass
class CopyReport:
    raw_counts: Counter[str] = field(default_factory=Counter)
    copied: int = 0
    skipped_verified: int = 0
    mismatches: int = 0
    read_only_verified: int = 0
    free_bytes: int = 0
    pending_logical_bytes: int = 0
    pending_allocated_bytes_estimate: int = 0
    failures: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        """Include aggregate and individual failures for diagnosis on resume."""
        result = asdict(self)
        result["raw_counts"] = {name: self.raw_counts[name] for name in CLASSES}
        result["total_failures"] = len(self.failures)
        return result


class CopyMismatch(OSError):
    """An existing or staged image does not match the source bytes."""


def _inventory(source: Path, report: CopyReport) -> list[CopyEntry]:
    entries = []
    directories: dict[str, list[Path]] = {}
    for folder in source.iterdir():
        if folder.is_dir():
            directories.setdefault(folder.name.casefold(), []).append(folder)
    for category in CLASSES:
        candidates = directories.get(category.casefold(), [])
        if len(candidates) != 1:
            report.failures.append(f"Expected one source directory for {category}; got {len(candidates)}")
            continue
        folder = candidates[0]
        if folder.is_symlink() or folder.is_junction():
            report.failures.append(f"Source class directory is a link: {category}")
            continue
        paths = []

        def record_walk_error(error: OSError) -> None:
            report.failures.append(f"Unable to enumerate files in {category}: {error.strerror}")

        for parent, children, files in folder.walk(on_error=record_walk_error):
            for child in children[:]:
                if (parent / child).is_junction():
                    children.remove(child)
                    report.failures.append(f"Source traversal encountered a junction in {category}")
            paths.extend(parent / name for name in files if Path(name).suffix.lower() in IMAGE_SUFFIXES)
        paths.sort(key=lambda path: path.relative_to(source).as_posix())
        report.raw_counts[category] = len(paths)
        if len(paths) > 99_999:
            report.failures.append(f"{category} exceeds the five-digit filename capacity")
            continue
        for index, path in enumerate(paths, 1):
            target = Path("images") / category / f"{category.lower()}_{index:05d}{path.suffix}"
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise OSError("source image is not a regular file")
            except OSError as error:
                report.failures.append(f"{target.as_posix()}: {error.strerror or str(error)}")
                continue
            entries.append(CopyEntry(path, path.relative_to(source), target, category, info.st_size))
    return entries


def _verify_existing(source: Path, destination: Path, expected: str) -> None:
    if (
        destination.is_symlink()
        or not destination.is_file()
        or source.samefile(destination)
        or digest(destination) != expected
    ):
        raise CopyMismatch("existing destination is linked, invalid, or has a different SHA-256")


def _copy_one(entry: CopyEntry, destination: Path, expected: str) -> bool:
    if destination.exists() or destination.is_symlink():
        _verify_existing(entry.source, destination, expected)
        return False
    with staging_file(destination) as temporary:
        shutil.copy2(entry.source, temporary)
        if digest(temporary) != expected:
            raise CopyMismatch("staged copy SHA-256 differs from source")
        if os.name == "nt" and not temporary.stat().st_mode & stat.S_IWUSR:
            temporary.chmod(temporary.stat().st_mode | stat.S_IWUSR)
        try:
            destination.hardlink_to(temporary)
        except FileExistsError:
            _verify_existing(entry.source, destination, expected)
            return False
    return True


def copy_dataset(
    source: Path, data: Path, report: CopyReport | None = None
) -> tuple[list[CopiedImage], CopyReport]:
    """Hash both trees, preserve mismatching destinations, and audit working images."""
    if report is None:
        report = CopyReport()
    source, data = source.resolve(), data.resolve()
    if source.is_relative_to(data) or data.is_relative_to(source):
        raise ValueError("The source and project data directories overlap.")
    source, data = long_path(source), long_path(data)
    entries = _inventory(source, report)
    images_root = data / "images"
    for folder in [images_root, *(images_root / name for name in CLASSES), data / "metadata"]:
        if folder.is_symlink() or folder.is_junction():
            report.failures.append(f"Working output directory is a link: {folder}")
            return [], report

    pending = [
        entry.size for entry in entries
        if not (data / entry.new_relative).exists()
        and not (data / entry.new_relative).is_symlink()
    ]
    existing_parent = next(path for path in (data, *data.parents) if path.is_dir())
    report.free_bytes = shutil.disk_usage(existing_parent).free
    report.pending_logical_bytes = sum(pending)
    allocation_unit = os.statvfs(existing_parent).f_frsize if hasattr(os, "statvfs") else 4096
    report.pending_allocated_bytes_estimate = sum(
        (size + allocation_unit - 1) // allocation_unit * allocation_unit for size in pending
    )
    if report.free_bytes < report.pending_allocated_bytes_estimate:
        report.failures.append(
            f"Insufficient disk space. {report.free_bytes:,} bytes free; "
            f"about {report.pending_allocated_bytes_estimate:,} bytes needed for pending copies."
        )
        return [], report

    LOG.info("Disk preflight passed with %s bytes free and %s estimated bytes to copy",
             f"{report.free_bytes:,}", f"{report.pending_allocated_bytes_estimate:,}")
    images = []
    manifest = []
    for position, entry in enumerate(entries, 1):
        relative = entry.new_relative.as_posix()
        destination = data / entry.new_relative
        try:
            sha256 = digest(entry.source)
            if _copy_one(entry, destination, sha256):
                report.copied += 1
            else:
                report.skipped_verified += 1
            with Image.open(destination) as image:
                image.load()
                width, height = image.size
                channels = len(image.getbands())
                image_format = image.format or "unknown"
            make_read_only(entry.source)
            report.read_only_verified += 1
            images.append(CopiedImage(relative, entry.category, sha256, width, height, channels, image_format))
            manifest.append({
                "original_relative_path": entry.original_relative.as_posix(),
                "new_relative_path": relative,
                "class": entry.category,
                "sha256": sha256,
                "size_bytes": entry.size,
                "width": width,
                "height": height,
                "channels": channels,
            })
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            if isinstance(error, CopyMismatch):
                report.mismatches += 1
            message = str(error).replace(str(entry.source), "<source>")
            report.failures.append(f"{relative}: {message}")
        if position % 1000 == 0:
            LOG.info("Audited %d/%d source and working file pairs", position, len(entries))
    if not report.failures:
        write_csv(data / "metadata" / "copy_manifest.csv", MANIFEST_COLUMNS, manifest)
    return images, report
