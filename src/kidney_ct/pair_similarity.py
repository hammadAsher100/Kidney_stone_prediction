"""Measure all unordered NCC pairs in bounded float32 matrix blocks."""

import csv
import gzip
import io
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .config import CLASSES
from .files import staging_file
from .pixel_data import DescriptorData, PixelSettings, WorkingImage

LOG = logging.getLogger(__name__)
HAMMING_BANDS = ("0", "1–2", "3–4", "5–6", "7–8", "9–10")
NCC_BINS = (">=0.995", "0.98–0.995", "0.95–0.98", "0.90–0.95")
PERCENTILES = (0, 5, 25, 50, 75, 95, 100)
QUANTILE_NAMES = ("min", "p05", "p25", "p50", "p75", "p95", "max")
PAIR_DTYPE = np.dtype([
    ("first", "u4"), ("second", "u4"), ("ncc", "f4"), ("hamming", "u1"),
    ("same_label", "?"), ("same_dimensions", "?"),
])
PAIR_LIMIT = 5_000_000
FALLBACK_FLOOR = 0.95
HIGH_BINS = np.linspace(0.80, 1.0, 41)


def ncc_cutoff(value: float) -> np.float32:
    """Round a decimal lower bound up to the first legal float32 NCC."""
    limit = np.float32(value)
    if float(limit) < value:
        limit = np.nextafter(limit, np.float32(np.inf))
    return limit


def quantiles(values: np.ndarray) -> dict[str, float | None]:
    """Represent an empty sample explicitly so it cannot be mistaken for zero NCC."""
    if not values.size:
        return dict.fromkeys(QUANTILE_NAMES)
    return dict(zip(QUANTILE_NAMES, map(float, np.percentile(values, PERCENTILES))))


def _pair_records(
    rows: np.ndarray, columns: np.ndarray, similarities: np.ndarray, distances: np.ndarray,
    same: np.ndarray, start: int, widths: np.ndarray, heights: np.ndarray,
) -> np.ndarray:
    first = rows + start
    second = columns + start + 1
    pairs = np.empty(len(rows), dtype=PAIR_DTYPE)
    pairs["first"], pairs["second"] = first, second
    pairs["ncc"] = similarities[rows, columns]
    pairs["hamming"] = distances[rows, columns]
    pairs["same_label"] = same[rows, columns]
    pairs["same_dimensions"] = (widths[first] == widths[second]) & (heights[first] == heights[second])
    return pairs


class ContactSamples:
    """Keep a fixed-size uniform sample per NCC bin and label relationship."""

    def __init__(self, seed: int, samples_per_bin: int = 6) -> None:
        self.rng = np.random.default_rng(seed)
        self.sample_size = samples_per_bin
        self.bins: dict[tuple[int, bool], tuple[np.ndarray, np.ndarray]] = {}
        self.counts: Counter[tuple[int, bool]] = Counter()

    def add(self, pairs: np.ndarray) -> None:
        scores = pairs["ncc"]
        lower = (0.995, 0.98, 0.95, 0.90)
        higher = (np.inf, 0.995, 0.98, 0.95)
        for bin_index, (low, high) in enumerate(zip(lower, higher)):
            bright = (scores >= ncc_cutoff(low)) & (scores < ncc_cutoff(high))
            for same in (True, False):
                selected = pairs[bright & (pairs["same_label"] == same)]
                if not selected.size:
                    continue
                key = bin_index, same
                self.counts[key] += len(selected)
                priorities = self.rng.random(len(selected))
                if key in self.bins:
                    old_priorities, old = self.bins[key]
                    priorities = np.concatenate((old_priorities, priorities))
                    selected = np.concatenate((old, selected))
                limit = min(self.sample_size, len(selected))
                indices = np.argpartition(priorities, limit - 1)[:limit]
                indices = indices[np.argsort(priorities[indices])]
                self.bins[key] = priorities[indices], selected[indices]


@dataclass(frozen=True)
class PairAudit:
    pairs: np.ndarray
    all_pairs: int
    requested_count: int
    effective_floor: float
    evidence: list[dict[str, object]]
    band_values: dict[tuple[int, bool], np.ndarray]
    high_histograms: dict[str, list[int]]
    dimension_share: float
    samples: ContactSamples
    seconds: float


def exhaustive_pairs(
    descriptors: DescriptorData, records: Sequence[WorkingImage], settings: PixelSettings,
) -> PairAudit:
    """Keep exact band quantiles and compact edge records while scanning each pair once."""
    started = perf_counter()
    matrix, phashes = descriptors.matrix, descriptors.phashes
    size = len(records)
    labels = np.array([CLASSES.index(record.category) for record in records])
    widths = np.array([record.width for record in records])
    heights = np.array([record.height for record in records])
    band_values: dict[tuple[int, bool], list[np.ndarray]] = {
        (band, same): [] for band in range(len(HAMMING_BANDS)) for same in (True, False)
    }
    matching_dimensions: Counter[tuple[int, bool]] = Counter()
    retained = []
    samples = ContactSamples(settings.seed)
    histograms = {"same_label": np.zeros(len(HIGH_BINS) - 1, dtype=np.int64),
                  "mixed_label": np.zeros(len(HIGH_BINS) - 1, dtype=np.int64)}
    requested_count = all_pairs = 0
    effective_floor = settings.pair_floor
    requested_cutoff = ncc_cutoff(settings.pair_floor)
    candidate_cutoff = ncc_cutoff(min(settings.pair_floor, 0.90))
    effective_cutoff = requested_cutoff
    with threadpool_limits(limits=settings.threads, user_api="blas"):
        for start in range(0, size - 1, settings.chunk):
            end = min(start + settings.chunk, size - 1)
            left = np.arange(start, end)[:, None]
            right = np.arange(start + 1, size)[None, :]
            valid = left < right
            all_pairs += int(np.count_nonzero(valid))
            similarities = matrix[start:end] @ matrix[start + 1:].T
            np.clip(similarities, -1, 1, out=similarities)
            hamming = np.bitwise_count(phashes[left] ^ phashes[right])
            same = labels[left] == labels[right]
            row, col = np.nonzero(valid & (hamming <= 10))
            band = (hamming[row, col] + 1) // 2
            same_label = same[row, col]
            ncc = similarities[row, col]
            first, second = row + start, col + start + 1
            dimension_equal = (widths[first] == widths[second]) & (heights[first] == heights[second])
            for key, parts in band_values.items():
                mask = (band == key[0]) & (same_label == key[1])
                if np.any(mask):
                    parts.append(ncc[mask])
                    matching_dimensions[key] += int(np.count_nonzero(dimension_equal[mask]))

            high = valid & (similarities >= HIGH_BINS[0])
            for name, relation in (("same_label", same), ("mixed_label", ~same)):
                histograms[name] += np.histogram(similarities[high & relation], bins=HIGH_BINS)[0]

            candidate = valid & (similarities >= candidate_cutoff)
            row, col = np.nonzero(candidate)
            pairs = _pair_records(row, col, similarities, hamming, same, start, widths, heights)
            samples.add(pairs)
            requested_count += int(np.count_nonzero(pairs["ncc"] >= requested_cutoff))
            if requested_count > PAIR_LIMIT and effective_floor < FALLBACK_FLOOR:
                effective_floor = FALLBACK_FLOOR
                effective_cutoff = ncc_cutoff(effective_floor)
                retained = [part[part["ncc"] >= effective_cutoff] for part in retained]
                LOG.warning("More than %s pairs at the requested floor; using NCC %.2f for export.",
                            f"{PAIR_LIMIT:,}", effective_floor)
            retained.append(pairs[pairs["ncc"] >= effective_cutoff])
            if (start // settings.chunk + 1) % 20 == 0:
                LOG.info("Computed NCC for %s unordered pairs", f"{all_pairs:,}")
    if all_pairs != size * (size - 1) // 2:
        raise ValueError("The matrix scan did not cover every unordered pair once.")

    values = {key: np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
              for key, parts in band_values.items()}
    evidence = []
    for (band, same), ncc in values.items():
        evidence.append({
            "hamming_band": HAMMING_BANDS[band],
            "label_relation": "same_label" if same else "mixed_label",
            "pairs": len(ncc),
            "same_dimensions_share": matching_dimensions[band, same] / len(ncc) if len(ncc) else None,
            **quantiles(ncc),
        })
    counts = Counter(zip(widths.tolist(), heights.tolist()))
    equal_pairs = sum(count * (count - 1) // 2 for count in counts.values())
    combined = np.concatenate(retained) if retained else np.empty(0, dtype=PAIR_DTYPE)
    return PairAudit(
        combined, all_pairs, requested_count, effective_floor, evidence, values,
        {name: counts.tolist() for name, counts in histograms.items()},
        equal_pairs / all_pairs if all_pairs else 0.0, samples, perf_counter() - started,
    )


def pair_details(pair: np.void, records: Sequence[WorkingImage]) -> dict[str, object]:
    """Keep the image identifiers relative to project_data for export."""
    first, second = records[int(pair["first"])], records[int(pair["second"])]
    return {
        "first": first.path, "second": second.path, "ncc": float(pair["ncc"]),
        "hamming": int(pair["hamming"]), "same_label": bool(pair["same_label"]),
        "same_dimensions": bool(pair["same_dimensions"]),
    }


def export_pairs(path: Path, pairs: np.ndarray, records: Sequence[WorkingImage]) -> None:
    """Publish a deterministic gzip CSV without building CSV text in memory."""
    paths = [record.path for record in records]
    booleans = ("false", "true")
    with staging_file(path) as temporary:
        with temporary.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=3, mtime=0) as archive:
                with io.TextIOWrapper(archive, encoding="utf-8", newline="") as text:
                    writer = csv.writer(text, lineterminator="\n")
                    writer.writerow(("first", "second", "ncc", "hamming", "same_label", "same_dimensions"))
                    for start in range(0, len(pairs), 8192):
                        writer.writerows(
                            (paths[first], paths[second], score, hamming,
                             booleans[same], booleans[dimensions])
                            for first, second, score, hamming, same, dimensions
                            in pairs[start:start + 8192].tolist()
                        )
        temporary.replace(path)
