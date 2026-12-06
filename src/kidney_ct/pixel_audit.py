"""Measure the nearest training image for every eligible validation and test image."""

from collections.abc import Sequence
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .pair_similarity import ncc_cutoff, quantiles
from .pixel_data import PixelSettings, WorkingImage


def audit_train_neighbors(
    matrix: np.ndarray, records: Sequence[WorkingImage], allocations: dict[int, str],
    settings: PixelSettings,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    """Use all training descriptors regardless of their pHash or export status."""
    started = perf_counter()
    train = np.array(sorted(index for index, split in allocations.items() if split == "train"))
    if not train.size:
        raise ValueError("At least one training image is required for leakage verification.")
    train_matrix = matrix[train]
    labels = np.array([record.category for record in records])
    train_labels = labels[train]
    group_cutoff = ncc_cutoff(settings.ncc_group)
    conflict_cutoff = ncc_cutoff(settings.ncc_conflict)
    details = []
    top = []
    report: dict[str, object] = {}
    with threadpool_limits(limits=settings.threads, user_api="blas"):
        for split in ("val", "test"):
            query = np.array(sorted(index for index, label in allocations.items() if label == split))
            maxima, label_maxima = [], []
            group_pairs = conflict_pairs = 0
            for start in range(0, len(query), settings.chunk):
                indices = query[start:start + settings.chunk]
                scores = matrix[indices] @ train_matrix.T
                np.clip(scores, -1, 1, out=scores)
                same = labels[indices, None] == train_labels[None, :]
                top_column = np.argmax(scores, axis=1)
                row = np.arange(len(indices))
                nearest_scores = scores[row, top_column]
                group_pairs += int(np.count_nonzero(same & (scores >= group_cutoff)))
                conflict_pairs += int(np.count_nonzero(scores >= conflict_cutoff))
                scores[~same] = -np.inf
                same_label_scores = scores.max(axis=1)
                maxima.extend(nearest_scores.tolist())
                label_maxima.extend(same_label_scores.tolist())
                for index, neighbor, ncc, same_ncc in zip(
                    indices.tolist(), train[top_column].tolist(), nearest_scores.tolist(),
                    same_label_scores.tolist(),
                ):
                    first, second = records[index], records[neighbor]
                    if not np.isfinite(same_ncc):
                        raise ValueError(f"{first.category} has no training images for the leakage audit.")
                    details.append({
                        "relative_path": first.path, "class": first.category, "split": split,
                        "nearest_train_path": second.path, "nearest_train_class": second.category,
                        "max_ncc": f"{ncc:.8f}", "max_same_label_ncc": f"{same_ncc:.8f}",
                    })
                    top.append({"first": first.path, "second": second.path, "ncc": ncc,
                                "same_label": first.category == second.category, "query_split": split})
            all_max = np.asarray(maxima, dtype=np.float32)
            same_max = np.asarray(label_maxima, dtype=np.float32)
            report[split] = {
                "images": len(query),
                "train_comparisons": len(query) * len(train),
                "max_ncc_quantiles": quantiles(all_max),
                "max_same_label_ncc_quantiles": quantiles(same_max),
                "images_at_group_threshold_same_label": int(np.count_nonzero(same_max >= group_cutoff)),
                "images_at_conflict_threshold_any_label": int(np.count_nonzero(all_max >= conflict_cutoff)),
                "pairs_at_group_threshold_same_label": group_pairs,
                "pairs_at_conflict_threshold_any_label": conflict_pairs,
            }
            if group_pairs or conflict_pairs:
                raise ValueError(
                    f"{split} leakage audit found {group_pairs} same-label grouping edges and "
                    f"{conflict_pairs} conflict-threshold pairs to train."
                )
    report["seconds"] = perf_counter() - started
    top.sort(key=lambda row: (-float(row["ncc"]), str(row["first"]), str(row["second"])))
    return report, details, top[:10]
