"""Run the copy, duplicate audit, and shared split as one guarded workflow."""

import json
import logging
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .config import CLASSES, SPLITS, Settings
from .copy_data import CopiedImage, CopyReport, copy_dataset
from .dedup import (
    duplicate_rows, fingerprints, removal_representatives, scan_hamming,
    sensitivity_sweep, stage_counts,
)
from .figures import class_counts_figure, duplicate_contact_sheet
from .files import atomic_bytes, digest, long_path, write_csv
from .split import assign_splits, verify_splits

LOG = logging.getLogger(__name__)
DUPLICATE_COLUMNS = (
    "relative_path", "class", "group_id", "group_size", "group_classes",
    "removal_representative", "evidence", "is_mixed_label", "is_duplicate_excluded",
    "exclusion_reason", "file_sha256", "pixel_sha256", "phash",
)
SPLIT_COLUMNS = ("relative_path", "class", "group_id", "split", "is_duplicate_excluded")


def _json(path: Path, data: dict[str, object]) -> None:
    atomic_bytes(path, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))


@contextmanager
def _run_lock(outputs: Path, filename: str = ".phase1.lock") -> Iterator[None]:
    """Serialize writers and let Windows or POSIX release the lock on interruption."""
    outputs.mkdir(parents=True, exist_ok=True)
    with (outputs / filename).open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise OSError("Could not acquire the Phase 1 output lock.") from error
        yield


def _snapshot(run: Path, config: Path, workspace: Path) -> dict[str, object]:
    """Capture the actual interpreter environment without attempting installation."""
    atomic_bytes(run / "config.yaml", config.read_bytes())
    environment = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INDEX="1")
    pip = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, check=True,
        cwd=workspace, env=environment,
    )
    atomic_bytes(run / "pip-freeze.txt", pip.stdout)
    head = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "HEAD"], capture_output=True,
        text=True, cwd=workspace, check=False,
    )
    status = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain"], capture_output=True,
        text=True, cwd=workspace, check=False,
    )
    provenance = {
        "python": sys.version,
        "interpreter": sys.executable,
        "git_commit": head.stdout.strip() if head.returncode == 0 else None,
        "git_worktree_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "git_status": status.stdout.splitlines(),
    }
    _json(run / "environment.json", provenance)
    return provenance


def _image_audit(images: list[CopiedImage]) -> dict[str, object]:
    sizes = Counter((image.width, image.height) for image in images)
    return {
        "detected_formats": dict(Counter(image.format for image in images)),
        "channel_counts": dict(Counter(image.channels for image in images)),
        "image_sizes": [
            {"width": width, "height": height, "count": count}
            for (width, height), count in sorted(sizes.items())
        ],
    }


def _prepare_splits(
    settings: Settings, images: list[CopiedImage], summary: dict[str, object]
) -> None:
    data = long_path(settings.data)
    records, errors = fingerprints(data, images)
    if errors:
        summary["fingerprint_failures"] = errors
        for error in errors:
            LOG.error("%s", error)
        raise ValueError(f"Unable to fingerprint {len(errors)} working images.")
    representatives = removal_representatives(records, settings.remove_hamming)
    maximum = max(settings.group_hamming, *settings.sensitivity)
    pairs = scan_hamming(records, maximum)
    sensitivity, groups = sensitivity_sweep(
        records, representatives, pairs, settings.sensitivity, settings.group_hamming
    )
    rows = assign_splits(records, representatives, groups, settings.split_ratios, settings.seed)
    audit = verify_splits(records, rows, pairs, settings.group_hamming, settings.seed)
    stages = stage_counts(records, representatives, groups)
    counts = {name: {split: 0 for split in SPLITS} for name in CLASSES}
    for row in rows:
        if not row.excluded:
            counts[row.category][row.split] += 1
    summary.update({
        "group_hamming": settings.group_hamming,
        "remove_hamming": settings.remove_hamming,
        "all_unordered_pairs_examined": len(records) * (len(records) - 1) // 2,
        "sensitivity": sensitivity,
        "stage_counts": stages,
        "split_counts": counts,
        "split_audit": audit,
        "patient_ids_available": False,
    })
    loss = {}
    for category, values in stages.items():
        raw = values["raw"]
        loss[category] = {
            "removal_fraction": (raw - values["after_removal"]) / raw if raw else 0.0,
            "additional_mixed_fraction": values["mixed_after_removal"] / raw if raw else 0.0,
            "total_fraction": (raw - values["final_retained"]) / raw if raw else 0.0,
        }
        LOG.info("%s counts %s; retained splits %s", category, values, counts[category])
    summary["loss_by_class"] = loss
    summary["stone_loss_warning_fraction"] = settings.stone_loss_warning
    stone_loss = loss["Stone"]["total_fraction"]
    summary["stone_loss_warning"] = stone_loss > settings.stone_loss_warning
    if stone_loss > settings.stone_loss_warning:
        LOG.warning("Stone lost %.2f%% of raw images; review the threshold sensitivity.",
                    100 * stone_loss)
    LOG.info("Verified zero group leakage and zero cross-split pairs at Hamming <= %d",
             settings.group_hamming)

    outputs = long_path(settings.outputs)
    figures = outputs / "figures"
    class_counts_figure(stages, figures / "class_counts.png")
    summary["contact_sheet_samples"] = duplicate_contact_sheet(
        data, records, pairs, settings.sensitivity, settings.contact_pairs, settings.seed,
        figures / "dup_samples.png",
    )
    metadata = data / "metadata"
    write_csv(metadata / "duplicates.csv", DUPLICATE_COLUMNS,
              duplicate_rows(records, representatives, groups))
    write_csv(metadata / "dedup_sensitivity.csv", sensitivity[0], sensitivity)
    write_csv(metadata / "splits.csv", SPLIT_COLUMNS, (row.csv_row() for row in rows))
    summary["metadata_sha256"] = {
        name: digest(metadata / name)
        for name in ("copy_manifest.csv", "splits.csv", "duplicates.csv", "dedup_sensitivity.csv")
    }
    summary["figure_sha256"] = {
        name: digest(figures / name) for name in ("class_counts.png", "dup_samples.png")
    }


def run_phase1(config: Path, settings: Settings) -> int:
    """Leave a durable result and a resumable working tree even after failures."""
    outputs = long_path(settings.outputs)
    with _run_lock(outputs):
        run = outputs / "runs" / datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
        run.mkdir(parents=True)
        handler = logging.FileHandler(run / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger = logging.getLogger()
        logger.addHandler(handler)
        report = CopyReport()
        summary: dict[str, object] = {"status": "failed"}
        result = 1
        try:
            LOG.info("Phase 1 run %s", run.name)
            summary["provenance"] = _snapshot(run, config, settings.workspace)
            images, report = copy_dataset(settings.raw, settings.data, report)
            summary["expected_counts"] = settings.expected_counts
            summary["count_differences"] = {
                name: report.raw_counts[name] - settings.expected_counts[name] for name in CLASSES
            }
            for name in CLASSES:
                if report.raw_counts[name] != settings.expected_counts[name]:
                    LOG.warning("%s has %d source images; expected %d",
                                name, report.raw_counts[name], settings.expected_counts[name])
            LOG.info("Copy counts: %d copied; %d already verified; %d mismatches; %d failures",
                     report.copied, report.skipped_verified, report.mismatches, len(report.failures))
            if report.failures:
                for issue in report.failures:
                    LOG.error("%s", issue)
                raise ValueError("Copy audit failed; correct the reported issues before deduplication.")
            if not images:
                raise ValueError("No images were available for deduplication.")
            summary["image_audit"] = _image_audit(images)
            _prepare_splits(settings, images, summary)
            summary["status"] = "complete"
            LOG.info("Phase 1 complete")
            result = 0
        except KeyboardInterrupt:
            summary["status"] = "interrupted"
            LOG.warning("Interrupted. Run the same command to resume verified copying.")
            result = 130
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            summary["error"] = str(error)
            LOG.error("%s", error)
        finally:
            summary["copy"] = report.summary()
            _json(run / "summary.json", summary)
            logger.removeHandler(handler)
            handler.close()
        return result
