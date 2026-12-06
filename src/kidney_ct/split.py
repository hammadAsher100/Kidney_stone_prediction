"""Assign whole duplicate groups to a single, reproducible split."""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from .config import CLASSES, SPLITS
from .dedup import Fingerprint, Group, HammingPairs


@dataclass(frozen=True)
class SplitRow:
    relative_path: str
    category: str
    group_id: str
    split: str
    excluded: bool

    def csv_row(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "class": self.category,
            "group_id": self.group_id,
            "split": self.split,
            "is_duplicate_excluded": str(self.excluded).lower(),
        }


def _targets(size: int, ratios: Sequence[float]) -> list[int]:
    expected = [size * ratio for ratio in ratios]
    targets = [math.floor(value) for value in expected]
    remainders = sorted(range(len(targets)), key=lambda i: expected[i] - targets[i], reverse=True)
    for index in remainders[:size - sum(targets)]:
        targets[index] += 1
    return targets


def assign_splits(
    records: Sequence[Fingerprint], representatives: Sequence[int], groups: Sequence[Group],
    ratios: Sequence[float], seed: int,
) -> list[SplitRow]:
    """Place large groups first and use seeded order to break equal-size ties."""
    rng = random.Random(seed)
    assignments = {}
    for category in CLASSES:
        candidates = [
            (group, sum(representatives[i] == i for i in group.members))
            for group in groups if group.classes == (category,)
        ]
        rng.shuffle(candidates)
        candidates.sort(key=lambda item: item[1], reverse=True)
        deficits = _targets(sum(size for _, size in candidates), ratios)
        for group, size in candidates:
            split_index = max(range(len(SPLITS)), key=deficits.__getitem__)
            assignments[group.group_id] = SPLITS[split_index]
            deficits[split_index] -= size
    by_path = {}
    for group in groups:
        assigned = assignments.get(group.group_id, "")
        for index in group.members:
            record = records[index]
            by_path[record.relative_path] = SplitRow(
                record.relative_path, record.category, group.group_id,
                assigned, group.mixed or representatives[index] != index,
            )
    return [by_path[record.relative_path] for record in records]


def verify_splits(
    records: Sequence[Fingerprint], rows: Sequence[SplitRow], pairs: HammingPairs,
    group_threshold: int, seed: int,
) -> dict[str, object]:
    """Check path coverage, pairwise disjointness, and actual cross-split edges."""
    paths = {row.relative_path for row in rows}
    expected = {record.relative_path for record in records}
    if len(rows) != len(paths) or paths != expected:
        raise ValueError("Split rows must cover every working image exactly once.")
    row_by_path = {row.relative_path: row for row in rows}
    group_splits: dict[str, set[str]] = {}
    split_paths: dict[str, set[str]] = {split: set() for split in SPLITS}
    for row in rows:
        if row.split:
            group_splits.setdefault(row.group_id, set()).add(row.split)
        if row.split not in SPLITS and not (row.excluded and row.split == ""):
            raise ValueError(f"Invalid split for {row.relative_path}.")
        if not row.excluded:
            split_paths[row.split].add(row.relative_path)
    leakage = sum(len(values) > 1 for values in group_splits.values())
    if leakage or sum(map(len, split_paths.values())) != len(set.union(*split_paths.values())):
        raise ValueError(f"Split leakage detected in {leakage} duplicate groups.")

    names = [row_by_path[record.relative_path].split for record in records]
    cross_by_distance = {}
    sample = []
    cross_candidates = 0
    rng = random.Random(seed)
    for distance in range(len(pairs.bands)):
        cross_count = 0
        for first, second in pairs.indices(distance):
            if names[first] and names[second] and names[first] != names[second]:
                cross_count += 1
                cross_candidates += 1
                candidate = {
                    "hamming": distance,
                    "first": records[first].relative_path,
                    "first_split": names[first],
                    "second": records[second].relative_path,
                    "second_split": names[second],
                }
                index = rng.randrange(cross_candidates)
                if len(sample) < 5:
                    sample.append(candidate)
                elif index < len(sample):
                    sample[index] = candidate
        cross_by_distance[str(distance)] = cross_count
    cross_at_threshold = sum(cross_by_distance[str(distance)] for distance in range(group_threshold + 1))
    if cross_at_threshold:
        raise ValueError(f"{cross_at_threshold} at-threshold near-duplicate pairs cross splits.")
    return {
        "split_paths_disjoint": True,
        "groups_crossing_splits": leakage,
        "cross_split_pairs_at_or_below_threshold": cross_at_threshold,
        "cross_split_pairs_by_hamming": cross_by_distance,
        "cross_split_pair_examples": sample,
    }
