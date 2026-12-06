"""Show pixel-similarity evidence using only the working images."""

import math
from collections.abc import Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from .figures import plt
from .files import staging_file
from .pair_similarity import HAMMING_BANDS, HIGH_BINS, NCC_BINS, PairAudit


def _publish_figure(figure: Figure, destination: Path, dpi: int = 135) -> None:
    with staging_file(destination) as temporary:
        figure.savefig(temporary, dpi=dpi, format="png")
        temporary.replace(destination)
    plt.close(figure)


def ncc_histograms(audit: PairAudit, destination: Path) -> None:
    """Show the Hamming-conditioned distributions and the exhaustive high-NCC tail."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    bins = np.linspace(-1, 1, 81)
    for column, (same, relation, key) in enumerate((
        (True, "Same-label pairs", "same_label"), (False, "Mixed-label pairs", "mixed_label")
    )):
        axis = axes[0, column]
        for band, title in enumerate(HAMMING_BANDS):
            values = audit.band_values[band, same]
            if values.size:
                counts, _ = np.histogram(values, bins=bins)
                axis.stairs(counts / len(values), bins, label=f"Hamming {title}")
        axis.set(title=relation, xlabel="Pearson NCC", ylabel="Share within Hamming band")
        axis.legend()
        tail = axes[1, column]
        tail.stairs(audit.high_histograms[key], HIGH_BINS, label="All Hamming distances")
        tail.set(title=f"{relation} at NCC ≥ 0.80", xlabel="Pearson NCC", ylabel="Pairs")
        tail.legend()
    figure.suptitle("CT descriptor NCC by perceptual Hamming distance")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    _publish_figure(figure, destination)


def _show(axis: Axes, path: Path, title: str) -> None:
    with Image.open(path) as source:
        display = source.convert("L")
        display.thumbnail((256, 256), Image.Resampling.LANCZOS)
        axis.imshow(display, cmap="gray", vmin=0, vmax=255)
    axis.set_title(title, fontsize=8)


def _display_pair(
    data: Path, axes: Sequence[Axes], pair: dict[str, object], suffixes: tuple[str, str] = ("", "")
) -> None:
    for axis, side, suffix in zip(axes, ("first", "second"), suffixes):
        path = Path(str(pair[side]))
        _show(axis, data / path, f"{path.stem}{suffix}\nNCC {float(pair['ncc']):.5f}")


def ncc_contact_sheet(
    data: Path, bands: dict[tuple[int, bool], Sequence[dict[str, object]]],
    counts: dict[tuple[int, bool], int], destination: Path,
) -> None:
    """Display the independently sampled same-label and mixed-label bins."""
    heights = [1.0 if bands.get((band, same)) else 0.38
               for band in range(len(NCC_BINS)) for same in (True, False)]
    figure, axes = plt.subplots(
        8, 13, figsize=(24, 2.15 * sum(heights) + 0.8), squeeze=False,
        gridspec_kw={"width_ratios": [1.2] + [1.0] * 12, "height_ratios": heights},
    )
    for band, title in enumerate(NCC_BINS):
        for offset, same in enumerate((True, False)):
            row = axes[band * 2 + offset]
            for axis in row:
                axis.axis("off")
            relation = "Same label" if same else "Mixed labels"
            row[0].text(0.02, 0.5, f"NCC {title}\n{relation}\n{counts.get((band, same), 0):,} pairs",
                        va="center", fontsize=10)
            for index, pair in enumerate(bands.get((band, same), ())):
                _display_pair(data, row[1 + index * 2:3 + index * 2], pair)
    figure.suptitle("Random CT pairs by NCC and label relationship")
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    _publish_figure(figure, destination)


def pair_contact_sheet(
    data: Path, pairs: Sequence[dict[str, object]], destination: Path, title: str,
) -> None:
    """Display a finite evidence list and identify query splits when present."""
    columns = min(5, max(1, len(pairs)))
    rows = max(1, math.ceil(len(pairs) / columns))
    figure, axes = plt.subplots(rows, 2 * columns, figsize=(max(7, 4 * columns), 2.7 * rows + 0.85),
                                squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for position, pair in enumerate(pairs):
        row, column = divmod(position, columns)
        suffixes = (
            (f" ({pair['query_split']})", " (train)") if "query_split" in pair else ("", "")
        )
        _display_pair(data, axes[row, column * 2:column * 2 + 2], pair, suffixes)
    if not pairs:
        figure.text(0.5, 0.45, "No qualifying pairs", ha="center")
    figure.suptitle(title)
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.86, hspace=0.52, wspace=0.14)
    _publish_figure(figure, destination)
