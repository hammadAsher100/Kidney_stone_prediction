"""Resolve the dataset location independently of the current shell directory."""

from dataclasses import dataclass
from pathlib import Path

import yaml

CLASSES = ("Normal", "Cyst", "Tumor", "Stone")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Settings:
    workspace: Path
    raw: Path
    data: Path
    outputs: Path
    seed: int
    expected_counts: dict[str, int]
    num_workers: int
    remove_hamming: int
    group_hamming: int
    sensitivity: tuple[int, ...]
    contact_pairs: int
    stone_loss_warning: float
    split_ratios: tuple[float, ...]

    @classmethod
    def load(cls, config: Path) -> "Settings":
        """Reject overlapping data trees before the pipeline creates anything."""
        document = yaml.safe_load(config.read_text(encoding="utf-8"))
        paths = document["paths"]
        workspace = (config.resolve().parent / paths["workspace"]).resolve()
        raw, data, outputs = (
            (workspace / paths[key]).resolve()
            for key in ("dataset_raw", "project_data", "outputs")
        )
        if any(
            first.is_relative_to(second) or second.is_relative_to(first)
            for first, second in ((raw, data), (raw, outputs), (data, outputs))
        ):
            raise ValueError("The raw, working data, and output directories must be disjoint.")
        if not raw.is_dir():
            raise ValueError(f"The configured raw source is not a directory: {raw}")

        dataset = document["dataset"]
        counts = dataset["expected_counts"]
        if set(counts) != set(CLASSES) or any(
            type(count) is not int or count < 0 for count in counts.values()
        ):
            raise ValueError("Expected counts must give a nonnegative integer for each class.")
        workers = dataset["num_workers"]
        if type(workers) is not int or workers < 0:
            raise ValueError("dataset.num_workers must be a nonnegative integer.")
        dedup = document["dedup"]
        remove = dedup["remove_hamming"]
        group = dedup["group_hamming"]
        sensitivity = sorted(set(dedup["sensitivity_hamming"]))
        if (
            not sensitivity
            or any(type(value) is not int or not 0 <= value <= 64
                   for value in [remove, group, *sensitivity])
            or remove > group
        ):
            raise ValueError("Hamming thresholds must be integers in 0–64 with remove <= group.")
        contacts = dedup["contact_pairs_per_band"]
        warning = float(dedup["stone_loss_warning_fraction"])
        if type(contacts) is not int or contacts < 1 or not 0 <= warning <= 1:
            raise ValueError("Set at least one contact pair and a Stone warning fraction in 0–1.")
        ratios = tuple(float(document["split"][name]) for name in SPLITS)
        if any(ratio <= 0 for ratio in ratios) or abs(sum(ratios) - 1) > 1e-9:
            raise ValueError("Split ratios must be positive and sum to one.")

        return cls(
            workspace, raw, data, outputs, int(document["seed"]), counts, workers,
            remove, group, tuple(sensitivity), contacts, warning, ratios,
        )
