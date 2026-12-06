"""Refine similarity clusters while preserving all qualifying split constraints."""

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.cluster import AgglomerativeClustering
from threadpoolctl import threadpool_limits

from .config import CLASSES, SPLITS
from .dedup import UnionFind
from .pair_similarity import ncc_cutoff
from .pixel_data import WorkingImage
from .split import _targets

SPLIT_TOLERANCE = 0.02


def identity_representatives(records: Sequence[WorkingImage]) -> list[int]:
    """Preserve the verified byte-identity removals from the original copy run."""
    by_hash: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        by_hash.setdefault(record.sha256, []).append(index)
    representatives = list(range(len(records)))
    for members in by_hash.values():
        first = min(members, key=lambda index: (
            Path(records[index].path).stem.rsplit("_", 1)[-1], records[index].path
        ))
        for index in members:
            representatives[index] = first
    return representatives


def label_conflicts(pairs: np.ndarray, threshold: float) -> tuple[np.ndarray, set[int]]:
    """Flag only the two endpoints of each independently qualifying mixed pair."""
    conflicts = pairs[~pairs["same_label"] & (pairs["ncc"] >= ncc_cutoff(threshold))]
    return conflicts, set(conflicts["first"].tolist()) | set(conflicts["second"].tolist())


def _capped_average_linkage(matrix: np.ndarray, members: list[int], limit: int) -> list[tuple[int, ...]]:
    """Select maximal size-bounded subtrees from an average-linkage dendrogram."""
    count = len(members)
    vectors = matrix[members]
    distances = vectors @ vectors.T
    np.clip(distances, -1, 1, out=distances)
    np.subtract(1, distances, out=distances)
    np.fill_diagonal(distances, 0)
    model = AgglomerativeClustering(
        n_clusters=None, metric="precomputed", linkage="average",
        distance_threshold=0, compute_full_tree=True,
    ).fit(distances)
    sizes = [1] * count
    children = model.children_.tolist()
    for left, right in children:
        sizes.append(sizes[left] + sizes[right])
    frontier = [len(sizes) - 1]
    chosen = []
    while frontier:
        root = frontier.pop()
        if sizes[root] > limit:
            frontier.extend(children[root - count])
            continue
        subtree, leaves = [root], []
        while subtree:
            node = subtree.pop()
            if node < count:
                leaves.append(members[node])
            else:
                subtree.extend(children[node - count])
        chosen.append(tuple(sorted(leaves)))
    return sorted(chosen)


@dataclass(frozen=True)
class PixelGroups:
    groups: tuple[tuple[int, ...], ...]
    allocation_components: tuple[tuple[int, ...], ...]
    oversized_components: int
    refined_edge_count: int


def similarity_groups(
    matrix: np.ndarray, pairs: np.ndarray, active: np.ndarray, threshold: float,
    max_group_size: int, threads: int,
) -> PixelGroups:
    """Keep refined clusters together whenever a direct threshold edge connects them."""
    edge_mask = (
        pairs["same_label"] & (pairs["ncc"] >= ncc_cutoff(threshold))
        & active[pairs["first"]] & active[pairs["second"]]
    )
    edges = pairs[edge_mask]
    union = UnionFind(len(active))
    for first, second in zip(edges["first"].tolist(), edges["second"].tolist()):
        union.union(first, second)
    components = [members for members in union.components() if active[members[0]]]
    refined = []
    oversized = 0
    with threadpool_limits(limits=threads, user_api="blas"):
        for members in components:
            if len(members) > max_group_size:
                oversized += 1
                refined.extend(_capped_average_linkage(matrix, members, max_group_size))
            else:
                refined.append(tuple(members))
    refined.sort()
    group_number = np.full(len(active), -1, dtype=np.int32)
    for number, members in enumerate(refined):
        group_number[list(members)] = number
    crossing = int(np.count_nonzero(group_number[edges["first"]] != group_number[edges["second"]]))
    return PixelGroups(tuple(refined), tuple(map(tuple, components)), oversized, crossing)


def _constrained_bins(
    sizes: list[int], ratios: Sequence[float], tolerance: float,
) -> list[int]:
    """Find a feasible assignment when whole components defeat the greedy pass."""
    counts = Counter(sizes)
    distinct = sorted(counts)
    total = sum(sizes)
    columns = len(distinct) * len(SPLITS)
    coefficients = np.zeros((len(distinct) + len(SPLITS), columns))
    for index, size in enumerate(distinct):
        for split in range(len(SPLITS)):
            position = index * len(SPLITS) + split
            coefficients[index, position] = 1
            coefficients[len(distinct) + split, position] = size
    by_size = [counts[size] for size in distinct]
    lower = by_size + [math.ceil(total * (ratio - tolerance) - 1e-9) for ratio in ratios]
    upper = by_size + [math.floor(total * (ratio + tolerance) + 1e-9) for ratio in ratios]
    if any(low > high for low, high in zip(lower, upper)):
        raise ValueError("Integer split counts cannot meet the configured proportion tolerance.")
    result = milp(
        np.zeros(columns), integrality=np.ones(columns),
        bounds=Bounds(np.zeros(columns), np.repeat(by_size, len(SPLITS))),
        constraints=LinearConstraint(coefficients, lower, upper),
        options={"time_limit": 30},
    )
    if not result.success:
        raise ValueError(f"No tolerance-compliant whole-component assignment found: {result.message}")
    available = {
        size: np.rint(result.x[index * len(SPLITS):(index + 1) * len(SPLITS)]).astype(int)
        for index, size in enumerate(distinct)
    }
    result_bins = []
    for size in sizes:
        split = int(np.flatnonzero(available[size] > 0)[0])
        available[size][split] -= 1
        result_bins.append(split)
    return result_bins


def assign_pixel_splits(
    records: Sequence[WorkingImage], groups: PixelGroups, ratios: Sequence[float], seed: int,
) -> tuple[dict[int, str], dict[str, object]]:
    """Stratify by retained image counts and hold every threshold component together."""
    rng = random.Random(seed)
    allocations = {}
    report = {}
    for category in CLASSES:
        components = [component for component in groups.allocation_components
                      if records[component[0]].category == category]
        rng.shuffle(components)
        components.sort(key=len, reverse=True)
        sizes = list(map(len, components))
        total = sum(sizes)
        if not total:
            raise ValueError(f"No {category} images are eligible for the shared split.")
        initial_counts = [0] * len(SPLITS)
        targets = _targets(total, ratios)
        bins = []
        for size in sizes:
            choice = max(range(len(SPLITS)), key=lambda index: targets[index] - initial_counts[index])
            bins.append(choice)
            initial_counts[choice] += size
        needs_adjustment = any(abs(count / total - ratio) > SPLIT_TOLERANCE + 1e-9
                               for count, ratio in zip(initial_counts, ratios))
        if needs_adjustment:
            try:
                bins = _constrained_bins(sizes, ratios, SPLIT_TOLERANCE)
            except ValueError as error:
                raise ValueError(f"{category}: {error}") from error
        counts = [0] * len(SPLITS)
        for component, choice in zip(components, bins):
            counts[choice] += len(component)
            for index in component:
                allocations[index] = SPLITS[choice]
        deviations = [100 * (count / total - ratio) for count, ratio in zip(counts, ratios)]
        if max(map(abs, deviations)) > 100 * SPLIT_TOLERANCE + 1e-7:
            raise ValueError(f"{category} has a split outside tolerance.")
        report[category] = {
            "counts": dict(zip(SPLITS, counts)),
            "proportions": dict(zip(SPLITS, (count / total for count in counts))),
            "deviations_pp": dict(zip(SPLITS, deviations)),
            "greedy_counts": dict(zip(SPLITS, initial_counts)),
            "adjusted": needs_adjustment,
        }
    return allocations, report


def split_rows(
    records: Sequence[WorkingImage], representatives: Sequence[int], conflicted: set[int],
    groups: PixelGroups, allocations: dict[int, str],
) -> list[dict[str, object]]:
    """Give pairwise conflict precedence in the exclusion reason for overlapping cases."""
    memberships: dict[int, tuple[str, int]] = {}
    for group in groups.groups:
        identifier = f"group_{group[0] + 1:05d}"
        for index in group:
            if index in memberships:
                raise ValueError("An image has more than one refined group.")
            memberships[index] = identifier, len(group)
    result = []
    groups_seen: dict[str, set[str]] = {}
    paths_seen: dict[str, set[str]] = {split: set() for split in SPLITS}
    for index, record in enumerate(records):
        reason = (
            "label_conflict" if index in conflicted
            else "identical_copy" if representatives[index] != index else "none"
        )
        group_id, group_size = memberships.get(index, ("", 0))
        split = allocations.get(index, "")
        if (reason == "none") != bool(split and group_id):
            raise ValueError(f"Exclusion and split assignment disagree for {record.path}.")
        if split:
            groups_seen.setdefault(group_id, set()).add(split)
            paths_seen[split].add(record.path)
        result.append({
            "relative_path": record.path, "class": record.category, "group_id": group_id,
            "split": split, "is_duplicate_excluded": str(reason != "none").lower(),
            "group_size": group_size, "exclusion_reason": reason,
        })
    if (
        any(len(splits) > 1 for splits in groups_seen.values())
        or sum(map(len, paths_seen.values())) != len(set.union(*paths_seen.values()))
    ):
        raise ValueError("An image or similarity cluster crosses splits.")
    return result
