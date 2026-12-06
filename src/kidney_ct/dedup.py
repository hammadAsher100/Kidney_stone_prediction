"""Treat confirmed identity and perceptual similarity as distinct evidence."""

import hashlib
import logging
from array import array
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import CLASSES
from .copy_data import CopiedImage

LOG = logging.getLogger(__name__)
DCT_SIZE = 32
DCT_KEEP = 8
_frequency = np.arange(DCT_KEEP, dtype=np.float64)[:, None]
_positions = np.arange(DCT_SIZE, dtype=np.float64)[None, :] + 0.5
_DCT = np.cos(np.pi * _frequency * _positions / DCT_SIZE) * np.sqrt(2 / DCT_SIZE)
_DCT[0] /= np.sqrt(2)


class UnionFind:
    """Track transitive image relationships without requiring pairwise equivalence."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.sizes = [1] * size

    def find(self, position: int) -> int:
        while position != self.parent[position]:
            self.parent[position] = self.parent[self.parent[position]]
            position = self.parent[position]
        return position

    def union(self, first: int, second: int) -> None:
        first, second = self.find(first), self.find(second)
        if first == second:
            return
        if self.sizes[first] < self.sizes[second]:
            first, second = second, first
        self.parent[second] = first
        self.sizes[first] += self.sizes[second]

    def components(self) -> list[list[int]]:
        """Return components by lowest original position for stable group IDs."""
        groups: dict[int, list[int]] = {}
        for position in range(len(self.parent)):
            groups.setdefault(self.find(position), []).append(position)
        return list(groups.values())


@dataclass(frozen=True)
class Fingerprint:
    relative_path: str
    category: str
    sha256: str
    pixel_sha256: str
    perceptual: int


def _decoded_sha256(image: Image.Image) -> str:
    # Palette indices alone can be identical for differently colored images.
    if image.mode == "P":
        image = image.convert("RGBA")
    sha256 = hashlib.sha256()
    sha256.update(f"{image.mode}:{image.width}:{image.height}\0".encode("ascii"))
    sha256.update(image.tobytes())
    return sha256.hexdigest()


def _perceptual_hash(image: Image.Image) -> int:
    small = image.convert("L").resize((DCT_SIZE, DCT_SIZE), Image.Resampling.LANCZOS)
    coefficients = _DCT @ np.asarray(small, dtype=np.float64) @ _DCT.T
    bits = np.packbits((coefficients > np.median(coefficients)).reshape(-1))
    return int.from_bytes(bits.tobytes(), "big")


def fingerprints(data: Path, images: Sequence[CopiedImage]) -> tuple[list[Fingerprint], list[str]]:
    """Use only the new paths and report unreadable working images together."""
    results = []
    failures = []
    for position, entry in enumerate(images, 1):
        try:
            with Image.open(data / entry.relative_path) as image:
                results.append(Fingerprint(
                    entry.relative_path, entry.category, entry.sha256,
                    _decoded_sha256(image), _perceptual_hash(image),
                ))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            failures.append(f"{entry.relative_path}: {error}")
        if position % 2000 == 0:
            LOG.info("Computed fingerprints for %d/%d working images", position, len(images))
    return results, failures


def removal_representatives(records: Sequence[Fingerprint], threshold: int) -> list[int]:
    """Require a byte or pixel hash match even when pHash distance is zero."""
    groups = UnionFind(len(records))
    by_bytes: dict[str, int] = {}
    by_pixels: dict[str, int] = {}
    for index, record in enumerate(records):
        for lookup, key in ((by_bytes, record.sha256), (by_pixels, record.pixel_sha256)):
            prior = lookup.setdefault(key, index)
            if (record.perceptual ^ records[prior].perceptual).bit_count() <= threshold:
                groups.union(prior, index)
    representatives = list(range(len(records)))
    for component in groups.components():
        # Within a class, sorted copy names have the same order as their indices.
        representative = min(component, key=lambda index: (
            Path(records[index].relative_path).stem.rsplit("_", 1)[-1],
            records[index].relative_path,
        ))
        for index in component:
            representatives[index] = representative
    return representatives


@dataclass(frozen=True)
class HammingPairs:
    count: int
    bands: tuple[array, ...]

    def indices(self, distance: int) -> Iterator[tuple[int, int]]:
        for pair in self.bands[distance]:
            yield divmod(pair, self.count)


def scan_hamming(records: Sequence[Fingerprint], max_distance: int) -> HammingPairs:
    """Count each unordered pair once, retaining only candidates within the sweep."""
    hashes = np.asarray([record.perceptual for record in records], dtype=np.uint64)
    bands = tuple(array("Q") for _ in range(max_distance + 1))
    for first, value in enumerate(hashes[:-1]):
        distances = np.bitwise_count(value ^ hashes[first + 1:])
        candidates = np.flatnonzero(distances <= max_distance)
        offset = first * len(hashes) + first + 1
        for second in candidates:
            bands[int(distances[second])].append(offset + int(second))
    return HammingPairs(len(hashes), bands)


@dataclass(frozen=True)
class Group:
    group_id: str
    members: tuple[int, ...]
    classes: tuple[str, ...]

    @property
    def mixed(self) -> bool:
        return len(self.classes) > 1


def _groups(union: UnionFind, records: Sequence[Fingerprint]) -> list[Group]:
    result = []
    for members in union.components():
        categories = {records[index].category for index in members}
        group_id = f"group_{members[0] + 1:05d}"
        result.append(Group(group_id, tuple(members), tuple(name for name in CLASSES if name in categories)))
    return result


def stage_counts(
    records: Sequence[Fingerprint], representatives: Sequence[int], groups: Sequence[Group]
) -> dict[str, dict[str, int]]:
    """Separate overlap from incremental loss so exclusion totals reconcile."""
    counts = {name: dict(raw=0, after_removal=0, mixed_members=0, mixed_after_removal=0,
                         final_retained=0) for name in CLASSES}
    for group in groups:
        for index in group.members:
            count = counts[records[index].category]
            count["raw"] += 1
            if group.mixed:
                count["mixed_members"] += 1
            if representatives[index] == index:
                count["after_removal"] += 1
                count["mixed_after_removal" if group.mixed else "final_retained"] += 1
    return counts


def sensitivity_sweep(
    records: Sequence[Fingerprint], representatives: Sequence[int], pairs: HammingPairs,
    sensitivity: Sequence[int], group_threshold: int,
) -> tuple[list[dict[str, object]], list[Group]]:
    """Reuse the edge scan while reporting the effect of each threshold."""
    union = UnionFind(len(records))
    for index, representative in enumerate(representatives):
        union.union(index, representative)
    thresholds = set(sensitivity) | {group_threshold}
    table = []
    selected = []
    pair_count = 0
    for distance in range(max(thresholds) + 1):
        pair_count += len(pairs.bands[distance])
        for first, second in pairs.indices(distance):
            union.union(first, second)
        if distance not in thresholds:
            continue
        groups = _groups(union, records)
        if distance == group_threshold:
            selected = groups
        if distance in sensitivity:
            counts = stage_counts(records, representatives, groups)
            table.append({
                "hamming_max": distance,
                "pairs_found": pair_count,
                "groups_formed": sum(len(group.members) > 1 for group in groups),
                "largest_group_size": max((len(group.members) for group in groups), default=0),
                "mixed_label_groups": sum(group.mixed for group in groups),
                **{f"{name}_excluded": counts[name]["raw"] - counts[name]["final_retained"]
                   for name in CLASSES},
            })
    return table, selected


def duplicate_rows(
    records: Sequence[Fingerprint], representatives: Sequence[int], groups: Sequence[Group]
) -> Iterator[dict[str, object]]:
    """Log every affected member, including kept representatives and neighbors."""
    byte_counts = Counter(record.sha256 for record in records)
    pixel_byte_versions: dict[str, set[str]] = {}
    for record in records:
        pixel_byte_versions.setdefault(record.pixel_sha256, set()).add(record.sha256)
    for group in groups:
        if len(group.members) <= 1:
            continue
        perceptual_group = len({representatives[index] for index in group.members}) > 1
        for index in group.members:
            record = records[index]
            representative = representatives[index]
            evidence = []
            if byte_counts[record.sha256] > 1:
                evidence.append("identical_file_bytes")
            if len(pixel_byte_versions[record.pixel_sha256]) > 1:
                evidence.append("identical_decoded_pixels")
            if perceptual_group:
                evidence.append("perceptual_group")
            reason = "mixed_label_group" if group.mixed else "removal_duplicate" if representative != index else ""
            yield {
                "relative_path": record.relative_path,
                "class": record.category,
                "group_id": group.group_id,
                "group_size": len(group.members),
                "group_classes": "|".join(group.classes),
                "removal_representative": records[representative].relative_path,
                "evidence": "|".join(evidence),
                "is_mixed_label": str(group.mixed).lower(),
                "is_duplicate_excluded": str(bool(reason)).lower(),
                "exclusion_reason": reason,
                "file_sha256": record.sha256,
                "pixel_sha256": record.pixel_sha256,
                "phash": f"{record.perceptual:016x}",
            }
