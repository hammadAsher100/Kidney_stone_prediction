"""Render audit figures from working copies without creating training assets."""

import random
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image

from .config import CLASSES
from .dedup import Fingerprint, HammingPairs
from .files import staging_file


def class_counts_figure(stages: dict[str, dict[str, int]], destination: Path) -> None:
    """Show how exclusion changes class balance before model training."""
    figure, axis = plt.subplots(figsize=(9, 5))
    positions = range(len(CLASSES))
    for offset, stage, label in (
        (-0.25, "raw", "Raw"), (0, "after_removal", "After exact/pixel removal"),
        (0.25, "final_retained", "Retained for splits"),
    ):
        bars = axis.bar([position + offset for position in positions],
                        [stages[name][stage] for name in CLASSES], width=0.25, label=label)
        axis.bar_label(bars, padding=2, fontsize=8)
    axis.set(xticks=list(positions), xticklabels=CLASSES, xlabel="Image-level class",
             ylabel="Images", title="Kidney CT image counts by deduplication stage")
    axis.margins(y=0.15)
    axis.legend()
    figure.tight_layout()
    with staging_file(destination) as temporary:
        figure.savefig(temporary, dpi=150, format="png")
        temporary.replace(destination)
    plt.close(figure)


def _sample_band(
    pairs: HammingPairs, records: Sequence[Fingerprint], low: int, high: int,
    sample_size: int, rng: random.Random,
) -> tuple[int, list[tuple[int, int, int]]]:
    size = sum(len(pairs.bands[distance]) for distance in range(low, high + 1))
    indices = set(rng.sample(range(size), min(size, sample_size)))
    samples = []
    mixed = None
    position = 0
    mixed_seen = 0
    for distance in range(low, high + 1):
        for first, second in pairs.indices(distance):
            pair = distance, first, second
            if position in indices:
                samples.append(pair)
            if records[first].category != records[second].category:
                mixed_seen += 1
                if rng.randrange(mixed_seen) == 0:
                    mixed = pair
            position += 1
    contains_mixed = any(records[a].category != records[b].category for _, a, b in samples)
    if mixed is not None and samples and not contains_mixed:
        samples[-1] = mixed
    return size, sorted(samples)


def duplicate_contact_sheet(
    data: Path, records: Sequence[Fingerprint], pairs: HammingPairs, thresholds: Sequence[int],
    sample_size: int, seed: int, destination: Path,
) -> list[dict[str, object]]:
    """Make the sampled pair identities and distances visible for human review."""
    rng = random.Random(seed)
    figure, raw_axes = plt.subplots(
        len(thresholds), sample_size * 2 + 1, squeeze=False,
        figsize=(4 * sample_size + 1.5, 2.15 * len(thresholds)),
        gridspec_kw={"width_ratios": [0.6] + [1.0] * (2 * sample_size)},
    )
    samples = []
    low = 0
    for axes, high in zip(raw_axes, thresholds):
        count, selected = _sample_band(pairs, records, low, high, sample_size, rng)
        label = str(high) if low == high else f"{low}–{high}"
        for axis in axes:
            axis.axis("off")
        axes[0].text(0.07, 0.5, f"Hamming {label}\n{count:,} pairs", va="center", fontsize=9)
        for column, (distance, first, second) in enumerate(selected):
            members = records[first], records[second]
            for offset, record in enumerate(members):
                axis = axes[1 + 2 * column + offset]
                with Image.open(data / record.relative_path) as image:
                    display = image.convert("RGB")
                    display.thumbnail((256, 256), Image.Resampling.LANCZOS)
                    axis.imshow(display)
                axis.set_title(f"{Path(record.relative_path).name}\nd = {distance}", fontsize=8)
            samples.append({
                "band": label, "hamming": distance,
                "first": members[0].relative_path, "second": members[1].relative_path,
                "mixed_label_pair": members[0].category != members[1].category,
            })
        low = high + 1
    figure.suptitle("Perceptual duplicate candidates by Hamming distance", fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    with staging_file(destination) as temporary:
        figure.savefig(temporary, dpi=140, format="png")
        temporary.replace(destination)
    plt.close(figure)
    return samples
