"""Publish complete reports and verified file copies without partial results."""

import csv
import hashlib
import os
import stat
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path


def long_path(path: Path) -> Path:
    """Use the Win32 extended syntax even when the long-path policy is off."""
    if os.name != "nt":
        return path
    absolute = str(path.absolute())
    prefix = "\\\\?\\"
    if absolute.startswith(prefix):
        return path
    if absolute.startswith("\\\\"):
        return Path(prefix + "UNC\\" + absolute[2:])
    return Path(prefix + absolute)


def digest(path: Path) -> str:
    """Stream hashes so copying does not depend on the size of an image."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def make_read_only(path: Path) -> None:
    """Use each platform's file-level write protection after verification."""
    write_bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    mode = path.stat().st_mode
    if mode & write_bits:
        path.chmod(mode & ~write_bits)
    if path.stat().st_mode & write_bits:
        raise OSError("could not verify the source file's read-only mode")


@contextmanager
def staging_file(destination: Path) -> Iterator[Path]:
    """Stage in the same directory so publication stays on one filesystem."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".stage-", suffix=".part", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
    finally:
        if os.name == "nt" and temporary.exists():
            mode = temporary.stat().st_mode
            if not mode & stat.S_IWUSR:
                temporary.chmod(mode | stat.S_IWUSR)
        temporary.unlink(missing_ok=True)


def atomic_bytes(destination: Path, content: bytes) -> None:
    """Keep a prior report readable until its replacement is fully written."""
    with staging_file(destination) as temporary:
        temporary.write_bytes(content)
        temporary.replace(destination)


def write_csv(
    destination: Path, columns: Iterable[str], rows: Iterable[Mapping[str, object]]
) -> None:
    """Close complete CSVs before replacing them on Windows."""
    with staging_file(destination) as temporary:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(destination)
