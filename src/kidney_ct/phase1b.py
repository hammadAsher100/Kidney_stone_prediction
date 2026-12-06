"""Run, record, and verify the pixel-based Phase 1 revision."""

import csv
import logging
import subprocess
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import CLASSES
from .files import digest, long_path, write_csv
from .pair_similarity import HIGH_BINS, PairAudit, exhaustive_pairs, export_pairs, ncc_cutoff, pair_details
from .phase1 import SPLIT_COLUMNS, _json, _run_lock, _snapshot
from .pixel_audit import audit_train_neighbors
from .pixel_data import DescriptorData, PixelSettings, WorkingImage, load_descriptors, read_working_manifest
from .pixel_figures import ncc_contact_sheet, ncc_histograms, pair_contact_sheet
from .pixel_split import (
    PixelGroups, assign_pixel_splits, identity_representatives, label_conflicts, similarity_groups,
    split_rows,
)

LOG = logging.getLogger(__name__)
PIXEL_DUPLICATE_COLUMNS = (
    "relative_path", "class", "related_path", "related_class", "reason", "ncc",
    "is_duplicate_excluded",
)


def _original_identity_indices(
    data: Path, records: list[WorkingImage], representatives: list[int],
) -> None:
    """Ensure the redesign carries forward the original identity removals exactly."""
    archived = data / "metadata" / "duplicates_h6_rejected.csv"
    if not (data / "metadata" / "splits_h6_rejected.csv").is_file():
        raise ValueError("Archive the rejected Hamming-6 split before publishing a revision.")
    with archived.open(encoding="utf-8", newline="") as handle:
        removed = {
            row["relative_path"] for row in csv.DictReader(handle)
            if row["relative_path"] != row["removal_representative"]
        }
    current = {record.path for index, record in enumerate(records) if representatives[index] != index}
    if current != removed:
        raise ValueError("Byte-identity removals differ from the archived verified removal set.")


def _group_report(groups: PixelGroups) -> dict[str, object]:
    sizes = [len(group) for group in groups.groups]
    intervals = ((1, 1), (2, 2), (3, 5), (6, 10), (11, 25), (26, 50))
    distribution = {
        str(low) if low == high else f"{low}-{high}": sum(low <= size <= high for size in sizes)
        for low, high in intervals
    }
    if any(size > 50 for size in sizes):
        distribution[">50"] = sum(size > 50 for size in sizes)
    return {
        "size_distribution": distribution,
        "largest_group": max(sizes, default=0),
        "total_groups": len(sizes),
        "oversized_components_reclustered": groups.oversized_components,
        "threshold_edges_between_refined_groups": groups.refined_edge_count,
        "largest_split_allocation_component": max(map(len, groups.allocation_components), default=0),
    }


def _stage_counts(
    records: list[WorkingImage], representatives: list[int], conflicted: set[int],
) -> dict[str, dict[str, int | float]]:
    counts = {name: dict(raw=0, identical_removals=0, label_conflict_images=0,
                         additional_label_conflicts=0, final_retained=0) for name in CLASSES}
    for index, record in enumerate(records):
        values = counts[record.category]
        identical = representatives[index] != index
        conflict = index in conflicted
        values["raw"] += 1
        values["identical_removals"] += identical
        values["label_conflict_images"] += conflict
        values["additional_label_conflicts"] += conflict and not identical
        values["final_retained"] += not identical and not conflict
    return {
        name: {
            **values,
            "loss_fraction": (values["raw"] - values["final_retained"]) / values["raw"]
            if values["raw"] else 0.0,
        } for name, values in counts.items()
    }


def _duplicate_rows(
    records: list[WorkingImage], representatives: list[int], conflicts: np.ndarray,
) -> list[dict[str, object]]:
    rows = []
    for index, representative in enumerate(representatives):
        if index != representative:
            first, second = records[index], records[representative]
            rows.append({
                "relative_path": first.path, "class": first.category,
                "related_path": second.path, "related_class": second.category,
                "reason": "identical_copy", "ncc": "1.00000000", "is_duplicate_excluded": "true",
            })
    for first, second, ncc, *_ in conflicts.tolist():
        for left, right in ((records[first], records[second]), (records[second], records[first])):
            rows.append({
                "relative_path": left.path, "class": left.category,
                "related_path": right.path, "related_class": right.category,
                "reason": "label_conflict", "ncc": f"{ncc:.8f}", "is_duplicate_excluded": "true",
            })
    return rows


def _save_evidence(
    settings: PixelSettings, run: Path, records: list[WorkingImage], audit: PairAudit, summary: dict[str, object],
    evidence_only: bool,
) -> None:
    destination = run if evidence_only else long_path(settings.outputs) / "figures"
    metadata = run if evidence_only else long_path(settings.data) / "metadata"
    ncc_histograms(audit, destination / "ncc_by_hamming.png")
    write_csv(metadata / "ncc_by_hamming.csv", audit.evidence[0], audit.evidence)
    exported_mixed = audit.pairs[~audit.pairs["same_label"]]
    mixed = exported_mixed[exported_mixed["ncc"] >= ncc_cutoff(0.98)]
    ordered = np.argsort(-mixed["ncc"], kind="stable")[:60]
    label_samples = [pair_details(pair, records) for pair in mixed[ordered]]
    pair_contact_sheet(
        long_path(settings.data), label_samples, destination / "label_conflicts.png",
        f"Mixed-label CT pairs at NCC ≥ 0.98 ({len(mixed):,} total, {len(label_samples)} shown)",
    )
    bands = {key: [pair_details(pair, records) for pair in selected]
             for key, (_, selected) in audit.samples.bins.items()}
    ncc_contact_sheet(long_path(settings.data), bands, dict(audit.samples.counts),
                      destination / "ncc_samples.png")
    summary.update({
        "all_unordered_pairs": audit.all_pairs,
        "requested_pair_floor": settings.pair_floor,
        "pairs_at_requested_floor": audit.requested_count,
        "effective_pair_floor": audit.effective_floor,
        "pairs_retained_for_export": len(audit.pairs),
        "all_pairs_same_dimensions_share": audit.dimension_share,
        "pair_scan_seconds": audit.seconds,
        "ncc_evidence": audit.evidence,
        "high_ncc_edges": HIGH_BINS.tolist(),
        "high_ncc_counts": audit.high_histograms,
        "highest_mixed_pair_at_export_floor": pair_details(
            exported_mixed[int(np.argmax(exported_mixed["ncc"]))], records
        ) if len(exported_mixed) else None,
        "mixed_pairs_at_0_98": len(mixed),
        "mixed_pairs_at_0_98_shown": len(label_samples),
        "mixed_pairs_at_0_98_examples": label_samples,
        "sample_counts": [{"bin_index": key[0], "same_label": key[1], "available": audit.samples.counts[key],
                           "shown": len(rows)} for key, rows in sorted(bands.items())],
    })


def _save_split(
    settings: PixelSettings, records: list[WorkingImage], descriptors: DescriptorData,
    audit: PairAudit, summary: dict[str, object], prepare_commit: bool,
) -> None:
    if audit.effective_floor > min(settings.ncc_group, settings.ncc_conflict, 0.98):
        raise ValueError("The pair export floor would omit required grouping or conflict evidence.")
    data, output = long_path(settings.data), long_path(settings.outputs)
    representatives = identity_representatives(records)
    _original_identity_indices(data, records, representatives)
    conflicts, conflicted = label_conflicts(audit.pairs, settings.ncc_conflict)
    counts = _stage_counts(records, representatives, conflicted)
    active = np.asarray([index == rep and index not in conflicted
                         for index, rep in enumerate(representatives)], dtype=bool)
    groups = similarity_groups(descriptors.matrix, audit.pairs, active, settings.ncc_group,
                               settings.max_group_size, settings.threads)
    summary["stage_counts"] = counts
    summary["groups"] = _group_report(groups)
    allocations, split_summary = assign_pixel_splits(records, groups, settings.split_ratios, settings.seed)
    rows = split_rows(records, representatives, conflicted, groups, allocations)
    summary["class_splits"] = split_summary
    leakage, neighbors, top = audit_train_neighbors(descriptors.matrix, records, allocations, settings)
    by_class_pair = Counter({"-".join(sorted(pair)): 0 for pair in combinations(CLASSES, 2)})
    by_class_pair.update(
        "-".join(sorted((records[int(pair["first"])].category, records[int(pair["second"])].category)))
        for pair in conflicts
    )
    summary.update({
        "ncc_group": settings.ncc_group, "ncc_conflict": settings.ncc_conflict,
        "max_group_size": settings.max_group_size,
        "stone_loss_warning": counts["Stone"]["loss_fraction"] > settings.stone_loss_warning,
        "stone_loss_warning_fraction": settings.stone_loss_warning,
        "split_paths_disjoint": True, "groups_crossing_splits": 0,
        "leakage_audit": leakage, "nearest_train_pairs": top,
        "patient_ids_available": False,
        "label_conflict_pairs": len(conflicts),
        "label_conflict_counts": dict(by_class_pair),
        "first_20_label_conflicts": [pair_details(pair, records) for pair in conflicts[:20]],
    })
    if summary["stone_loss_warning"]:
        LOG.warning("Stone loss %.2f%% exceeds the warning threshold.",
                    100 * counts["Stone"]["loss_fraction"])
    metadata = data / "metadata"
    pair_contact_sheet(data, top, output / "figures" / "nearest_train_pairs.png",
                       "Highest NCC pairs between held-out images and training images")
    if not prepare_commit:
        started = perf_counter()
        export = metadata / "pair_similarity.csv.gz"
        export_pairs(export, audit.pairs, records)
        summary["pair_export_seconds"] = perf_counter() - started
        summary["pair_export"] = {"bytes": export.stat().st_size, "sha256": digest(export)}
    write_csv(metadata / "splits.csv", (*SPLIT_COLUMNS, "group_size", "exclusion_reason"), rows)
    write_csv(metadata / "duplicates.csv", PIXEL_DUPLICATE_COLUMNS,
              _duplicate_rows(records, representatives, conflicts))
    write_csv(metadata / "nearest_train_ncc.csv", neighbors[0], neighbors)
    summary["metadata_sha256"] = {
        name: digest(metadata / name) for name in (
            "copy_manifest.csv", "splits_h6_rejected.csv", "duplicates_h6_rejected.csv",
            "dedup_sensitivity.csv", "ncc_by_hamming.csv", "splits.csv", "duplicates.csv",
            "nearest_train_ncc.csv",
        )
    }
    summary["figure_sha256"] = {
        name: digest(output / "figures" / name) for name in (
            "class_counts.png", "ncc_by_hamming.png", "ncc_samples.png",
            "label_conflicts.png", "nearest_train_pairs.png",
        )
    }
    LOG.info("Retained %s images; %s pairwise label conflicts; leakage check passed.",
             f"{len(allocations):,}", f"{len(conflicts):,}")


def run_phase1b(config: Path, settings: PixelSettings, mode: str) -> int:
    """Keep exploratory, pre-commit and final audits separately reproducible."""
    data, outputs = long_path(settings.data), long_path(settings.outputs)
    with _run_lock(outputs):
        run = outputs / "runs" / (datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z") + "_phase1b")
        run.mkdir(parents=True)
        handler = logging.FileHandler(run / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        root = logging.getLogger()
        root.addHandler(handler)
        summary: dict[str, object] = {"phase": "1b", "mode": mode, "status": "failed"}
        started = perf_counter()
        result = 1
        try:
            LOG.info("Phase 1b %s run %s", mode, run.name)
            summary["provenance"] = _snapshot(run, config, settings.workspace)
            records = read_working_manifest(data)
            descriptors = load_descriptors(data, records, settings)
            summary["descriptors"] = {
                "images": len(records), "size": settings.size, "body_threshold": settings.body_threshold,
                "min_body_fraction": settings.min_body_fraction, "dtype": str(descriptors.matrix.dtype),
                "matrix_bytes": descriptors.matrix.nbytes, "cache_hit": descriptors.cache_hit,
                "cache_key": descriptors.key, "load_seconds": descriptors.load_seconds,
                "initial_build_seconds": descriptors.build_seconds,
            }
            audit = exhaustive_pairs(descriptors, records, settings)
            LOG.info("Exhaustive pass took %.2fs and kept %s of %s pairs at NCC >= %.3f.",
                     audit.seconds, f"{len(audit.pairs):,}", f"{audit.all_pairs:,}", audit.effective_floor)
            _save_evidence(settings, run, records, audit, summary, mode == "evidence")
            if mode != "evidence":
                _save_split(settings, records, descriptors, audit, summary, mode == "prepare")
            summary["status"] = "complete"
            result = 0
        except KeyboardInterrupt:
            summary["status"] = "interrupted"
            LOG.warning("Interrupted the Phase 1b run.")
            result = 130
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            summary["error"] = str(error)
            LOG.error("%s", error)
        finally:
            summary["total_seconds"] = perf_counter() - started
            _json(run / "summary.json", summary)
            root.removeHandler(handler)
            handler.close()
        return result
