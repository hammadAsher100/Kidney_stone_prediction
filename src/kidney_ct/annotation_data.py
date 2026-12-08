"""Freeze an annotation cohort inside the verified Phase 1b split."""

import csv
import hashlib
import io
import logging
import json
import random
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

import yaml

from .config import CLASSES, SPLITS
from .files import atomic_bytes, digest, write_csv
from .split import _targets

ABNORMAL = CLASSES[1:]
PIXEL_LABELS = {name: index for index, name in enumerate(CLASSES)}
COHORT_COLUMNS = ("image", "class", "split", "group_id", "width", "height", "split_sha256", "cohort_round")
STATUSES = frozenset(("pending", "prompted", "ai_proposed", "human_corrected", "approved", "redo", "no_proposal"))
AI_MASK_BANNER = "MASKS ARE AI-GENERATED AND NOT HUMAN-REVIEWED"
PROPOSAL_LESION_COLUMNS = ("polygon_area_fraction", "inside_vs_ring_contrast", "solidity")
EXTERNAL_PROPOSAL_COLUMNS = ("proposal_source", "proposal_confidence", *PROPOSAL_LESION_COLUMNS)
REVIEW_COLUMNS = (
    "image", "annotator", "checker", "status", "difficulty", "notes", "proposal_tool",
    "proposal_checkpoint", "proposal_checkpoint_sha256", "prompt_source", "edit_dice", "corrector", "review_outcome",
    "prompt_sha256", "proposal_sha256", "correction_sha256", "review_overlay_sha256",
    "approved_mask_sha256", "cohort_round", *EXTERNAL_PROPOSAL_COLUMNS,
    "proposal_threshold", "proposal_area_px2", "proposal_inside_vs_ring_contrast",
)
ASSIGNMENT_COLUMNS = ("image", "cohort_round", "class", "split", "annotator", "corrector", "checker")
REFERENCE_COLUMNS = ("image", "annotator", "blinded", "annotation_sha256", "mask_sha256")


@dataclass(frozen=True)
class AnnotationSettings:
    workspace: Path
    data: Path
    outputs: Path
    seed: int
    counts: dict[str, int]
    split_ratios: tuple[float, ...]
    blinded_reference_per_class: int
    round2_seed: int
    max_per_group: int
    train_rounds: tuple[int, ...]
    assignment_people: tuple[str, ...]
    labelme_version: str
    tolerance: float
    proposal_tool: str
    proposal_model: str
    checkpoint: Path
    checkpoint_size: int
    checkpoint_sha256: str
    device: str
    cpu_threads: int
    proposal_methods: dict[str, str]
    stone_box_pad: int
    stone_min_area_px2: float
    use_ai_masks_without_review: bool = False

    @classmethod
    def load(cls, config: Path) -> "AnnotationSettings":
        """Resolve only the working tree and its frozen split."""
        options = yaml.safe_load(config.read_text(encoding="utf-8"))
        paths = options["paths"]
        annotation = options["annotation"]
        proposal = annotation["proposal"]
        methods = proposal.get("method_by_class", {category: "sam" for category in CLASSES[1:]})
        stone_box_pad = annotation.get("stone_box_pad", 0)
        stone_min_area_px2 = annotation.get("stone_min_area_px2", 6)
        ai_masks = annotation.get("use_ai_masks_without_review", False)
        workspace = (config.resolve().parent / paths["workspace"]).resolve()
        data, outputs = ((workspace / paths[key]).resolve() for key in ("project_data", "outputs"))
        counts = annotation["counts"]
        ratios = tuple(float(options["split"][name]) for name in SPLITS)
        tolerance = float(annotation["polygon_tolerance_px"])
        refs = annotation["blinded_reference_per_class"]
        round2_seed = annotation.get("round2_seed")
        max_per_group = annotation.get("max_per_group", 1)
        train_rounds = annotation.get("train_rounds", [1])
        people = annotation.get("assignment_people", [])
        if (
            data.is_relative_to(outputs) or outputs.is_relative_to(data)
            or set(counts) != set(CLASSES)
            or any(type(value) is not int or value < 1 for value in counts.values())
            or type(refs) is not int or refs < 0
            or type(ai_masks) is not bool
            or type(round2_seed) is not int or round2_seed == int(options["seed"])
            or type(max_per_group) is not int or max_per_group < 1
            or not train_rounds or any(type(value) is not int or value not in (1, 2) for value in train_rounds)
            or len(set(train_rounds)) != len(train_rounds) or not people or len(set(people)) != len(people)
            or any(not isinstance(value, str) or not value.strip() for value in people)
            or not 0 <= tolerance < float("inf")
            or any(ratio <= 0 for ratio in ratios) or abs(sum(ratios) - 1) > 1e-9
            or proposal["device"] not in ("auto", "cpu", "cuda", "mps")
            or type(proposal["cpu_threads"]) is not int or proposal["cpu_threads"] < 1
            or type(proposal["size_bytes"]) is not int or proposal["size_bytes"] < 1
            or re.fullmatch(r"[0-9a-f]{64}", proposal["sha256"]) is None
            or set(methods) != set(CLASSES[1:])
            or any(method not in ("sam", "threshold") for method in methods.values())
            or methods["Stone"] not in ("sam", "threshold")
            or type(stone_box_pad) is not int or stone_box_pad < 0
            or type(stone_min_area_px2) not in (int, float) or stone_min_area_px2 < 0
        ):
            raise ValueError("Invalid annotation settings, cohort counts, or checkpoint metadata.")
        checkpoint = (workspace / proposal["checkpoint"]).resolve()
        if not checkpoint.is_relative_to(outputs):
            raise ValueError("Place the proposer checkpoint in the configured output tree.")
        return cls(
            workspace, data, outputs, int(options["seed"]), counts, ratios, refs, round2_seed,
            max_per_group,
            tuple(train_rounds), tuple(value.strip() for value in people),
            str(annotation["labelme_version"]), tolerance, proposal["tool"], proposal["model"],
            checkpoint, proposal["size_bytes"], proposal["sha256"], proposal["device"],
            proposal["cpu_threads"],
            dict(methods), stone_box_pad, float(stone_min_area_px2), ai_masks,
        )

    @property
    def metadata(self) -> Path:
        return self.data / "metadata"


@dataclass(frozen=True)
class AnnotationItem:
    image: str
    category: str
    split: str
    group_id: str
    width: int
    height: int
    split_sha256: str
    cohort_round: int = 1

    def artifact(self, data: Path, directory: str, extension: str) -> Path:
        """Keep prompts, proposals, masks, and references paired by the new stem."""
        return data / directory / self.category / Path(self.image).with_suffix(extension).name

    def row(self) -> dict[str, str]:
        return dict(zip(COHORT_COLUMNS, (
            self.image, self.category, self.split, self.group_id,
            str(self.width), str(self.height), self.split_sha256, str(self.cohort_round),
        )))


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read the CSV format used by the copy, split, and annotation metadata."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _image_name(image: str, category: str) -> PurePosixPath:
    path = PurePosixPath(image)
    if (
        category not in CLASSES or len(path.parts) != 3 or path.parts[:2] != ("images", category)
        or re.fullmatch(rf"{category.lower()}_[0-9]{{5}}", path.stem) is None
    ):
        raise ValueError(f"{image}: expected a renamed image under images/{category}.")
    return path


def _select(settings: AnnotationSettings) -> tuple[list[AnnotationItem], list[AnnotationItem]]:
    split_path = settings.metadata / "splits.csv"
    split_sha = digest(split_path)
    source = {row["new_relative_path"]: row for row in read_rows(settings.metadata / "copy_manifest.csv")}
    candidates: dict[tuple[str, str], list[AnnotationItem]] = {
        (category, split): [] for category in CLASSES for split in SPLITS
    }
    seen = set()
    for row in read_rows(split_path):
        image, category, split = row["relative_path"], row["class"], row["split"]
        _image_name(image, category)
        if image in seen or row["is_duplicate_excluded"] not in ("true", "false"):
            raise ValueError(f"{image}: duplicate split row or invalid exclusion flag.")
        seen.add(image)
        if row["is_duplicate_excluded"] == "true" or row.get("exclusion_reason", "none") != "none":
            continue
        if split not in SPLITS or not row["group_id"] or source[image]["class"] != category:
            raise ValueError(f"{image}: invalid retained split membership.")
        width, height = (int(source[image][dimension]) for dimension in ("width", "height"))
        if min(width, height) < 1:
            raise ValueError(f"{image}: invalid image dimensions.")
        candidates[category, split].append(
            AnnotationItem(image, category, split, row["group_id"], width, height, split_sha, 1)
        )
    if not seen or seen != set(source):
        raise ValueError("The Phase 1b split and copy manifest cover different images.")

    rng = random.Random(settings.seed)
    selected = []
    frozen_path = settings.metadata / "annotation_set.csv"
    if frozen_path.is_file():
        by_image = {item.image: item for pool in candidates.values() for item in pool}
        frozen_rows = [row for row in read_rows(frozen_path) if row.get("cohort_round", "1") == "1"]
        if not frozen_rows:
            raise ValueError("annotation_set.csv exists but has no frozen round-one rows.")
        for row in frozen_rows:
            item = by_image.get(row["image"])
            if item is None or any(row.get(key) != value for key, value in item.row().items()
                                   if key != "cohort_round"):
                raise ValueError(f"{row.get('image')}: frozen round-one assignment differs from splits.csv.")
            selected.append(item)
    else:
        for category in CLASSES:
            quotas = _targets(settings.counts[category], settings.split_ratios)
            if category in ABNORMAL:
                quotas[SPLITS.index("test")] = max(
                    quotas[SPLITS.index("test")], settings.blinded_reference_per_class
                )
            for split, count in zip(SPLITS, quotas):
                pool = sorted(candidates[category, split], key=lambda item: item.image)
                if len(pool) < count:
                    raise ValueError(f"{category} {split}: need {count} retained images, found {len(pool)}.")
                selected.extend(sorted(rng.sample(pool, count), key=lambda item: item.image))
    reference_rng = random.Random(settings.seed)
    reference = []
    for category in ABNORMAL:
        pool = [item for item in selected if item.category == category and item.split == "test"]
        if len(pool) < settings.blinded_reference_per_class:
            raise ValueError(
                f"{category}: need {settings.blinded_reference_per_class} test references, found {len(pool)}."
            )
        reference.extend(sorted(
            reference_rng.sample(pool, settings.blinded_reference_per_class), key=lambda item: item.image
        ))
    return selected, reference


def load_ledger(
    path: Path, items: list[AnnotationItem], columns: tuple[str, ...],
) -> dict[str, dict[str, str]]:
    """Require exactly one row per selected image before updating an audit log."""
    rows = read_rows(path)
    indexed = {row["image"]: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != {item.image for item in items}:
        raise ValueError(f"{path.name} must have exactly one row per selected image.")
    for item, row in indexed.items():
        if columns == REVIEW_COLUMNS:
            optional = set(EXTERNAL_PROPOSAL_COLUMNS) | {
                "proposal_threshold", "proposal_area_px2", "proposal_inside_vs_ring_contrast",
            }
            missing = set(columns) - set(row)
            if missing <= optional and set(row) == set(columns) - missing:
                row.update(dict.fromkeys(missing, ""))
        if set(row) != set(columns) or any(value is None for value in row.values()):
            raise ValueError(f"{item}: invalid columns in {path.name}.")
        if "status" in row and row["status"] not in STATUSES:
            raise ValueError(f"{item}: invalid annotation status {row['status']!r}.")
    return indexed


def initialize_cohorts(settings: AnnotationSettings) -> tuple[list[AnnotationItem], list[AnnotationItem]]:
    """Create the cohort once and preserve all human audit entries on rerun."""
    selected, reference = _select(settings)
    _migrate_round_column(settings.metadata / "annotation_set.csv", "annotation_set.csv")
    _migrate_round_column(settings.metadata / "annotation_log.csv", "annotation_log.csv")
    _migrate_reference_set(settings, reference)
    for name, items in (("annotation_set.csv", selected), ("reference_set.csv", reference)):
        target = settings.metadata / name
        expected = [item.row() if name == "annotation_set.csv" else _reference_row(item) for item in items]
        if target.exists():
            actual = read_rows(target)
            round_one = [row for row in actual if row.get("cohort_round", "1") == "1"]
            if round_one != expected:
                raise ValueError(f"{name} already exists with a different split or cohort configuration.")
        else:
            write_csv(target, tuple(expected[0]) if expected else COHORT_COLUMNS, expected)
    for name, items, columns in (
        ("annotation_log.csv", selected, REVIEW_COLUMNS),
        ("reference_log.csv", reference, REFERENCE_COLUMNS),
    ):
        target = settings.metadata / name
        if target.exists():
            expected_items = items if name == "reference_log.csv" else _items_from_csv(
                settings, read_rows(settings.metadata / "annotation_set.csv")
            )
            load_ledger(target, expected_items, columns)
        else:
            rows = []
            for item in items:
                row = dict.fromkeys(columns, "")
                row["image"] = item.image
                if "status" in row:
                    row["status"] = "pending"
                rows.append(row)
            write_csv(target, columns, rows)
    assignment_path = settings.metadata / "assignments.csv"
    if not assignment_path.exists():
        assignment_rows = assign_people(settings, selected)
        write_csv(assignment_path, ASSIGNMENT_COLUMNS, assignment_rows)
    directories = ("prompts", "annotations", "ai_proposals", "reference_annotations", "reference_masks")
    for directory in directories:
        for category in ABNORMAL:
            (settings.data / directory / category).mkdir(parents=True, exist_ok=True)
    return selected, reference


def _migrate_reference_set(settings: AnnotationSettings, reference: list[AnnotationItem]) -> None:
    """Reduce an untouched legacy reference list to the configured blinded sample."""
    target = settings.metadata / "reference_set.csv"
    expected = [_reference_row(item) for item in reference]
    if not target.is_file() or read_rows(target) == expected:
        return
    old_rows = read_rows(target)
    old_images = {row["image"] for row in old_rows}
    new_images = {row["image"] for row in expected}
    old_log_path = settings.metadata / "reference_log.csv"
    old_log = read_rows(old_log_path) if old_log_path.is_file() else []
    retained_log = {row["image"]: row for row in old_log if row["image"] in new_images}
    dropped = old_images - new_images
    if any(any(value for key, value in row.items() if key != "image") for row in old_log if row["image"] in dropped):
        raise ValueError("Cannot shrink the blinded subset: dropped reference images already have human work.")
    for row in old_rows:
        if row["image"] not in dropped:
            continue
        category = row["class"]
        stem = Path(row["image"]).stem
        if any((settings.data / folder / category / f"{stem}{extension}").exists()
               for folder, extension in (("reference_annotations", ".json"), ("reference_masks", ".png"))):
            raise ValueError("Cannot shrink the blinded subset: dropped reference artifacts already exist.")
    write_csv(target, tuple(key for key in COHORT_COLUMNS if key != "cohort_round"), expected)
    rows = []
    for row in expected:
        rows.append(retained_log.get(row["image"], {key: (row["image"] if key == "image" else "")
                                                     for key in REFERENCE_COLUMNS}))
    write_csv(old_log_path, REFERENCE_COLUMNS, rows)


def load_cohorts(settings: AnnotationSettings) -> tuple[list[AnnotationItem], list[AnnotationItem]]:
    """Reject stale metadata before any annotation or evaluation consumes it."""
    selected, reference = _select(settings)
    rows = read_rows(settings.metadata / "annotation_set.csv")
    round_one_rows = [row for row in rows if row.get("cohort_round") == "1"]
    if round_one_rows != [item.row() for item in selected]:
        raise ValueError("Round 1 annotation rows disagree with the frozen Phase 1b cohort.")
    retained = {row["relative_path"]: row for row in read_rows(settings.metadata / "splits.csv")}
    source = {row["new_relative_path"]: row for row in read_rows(settings.metadata / "copy_manifest.csv")}
    round_two, seen = [], {item.image for item in selected}
    round_one_groups = {item.group_id for item in selected}
    split_sha = digest(settings.metadata / "splits.csv")
    for row in rows:
        if row.get("cohort_round") != "2":
            if row.get("cohort_round") != "1":
                raise ValueError(f"{row.get('image')}: cohort_round must be 1 or 2.")
            continue
        image, category, split, group = row["image"], row["class"], row["split"], row["group_id"]
        _image_name(image, category)
        split_row = retained.get(image, {})
        if (
            image in seen or category not in CLASSES or split not in SPLITS or not group
            or split_row.get("exclusion_reason") != "none" or split_row.get("is_duplicate_excluded") != "false"
            or split_row.get("group_id") != group or split_row.get("class") != category
                or group in round_one_groups or row["split_sha256"] != split_sha
            or source.get(image, {}).get("class") != category
            or row["width"] != source[image]["width"] or row["height"] != source[image]["height"]
        ):
            raise ValueError(f"{image}: invalid, excluded, duplicate, or round-1-overlapping round-2 row.")
        seen.add(image)
        round_two.append(AnnotationItem(image, category, split, group, int(row["width"]),
                                        int(row["height"]), split_sha, 2))
    round_two_groups = {item.group_id for item in round_two}
    round_two_paths = {item.image for item in round_two}
    if any(
        row["group_id"] in round_two_groups and row["relative_path"] not in round_two_paths
        for row in retained.values()
    ):
        raise ValueError("A retained duplicate group is only partially represented in round 2.")
    expected = [item.row() for item in selected + round_two]
    if rows != expected:
        raise ValueError("annotation_set.csv has invalid order, columns, or row values.")
    if read_rows(settings.metadata / "reference_set.csv") != [_reference_row(item) for item in reference]:
        raise ValueError("reference_set.csv disagrees with the frozen Phase 1b cohort.")
    load_ledger(settings.metadata / "annotation_log.csv", selected + round_two, REVIEW_COLUMNS)
    validate_assignments(settings, selected + round_two)
    return selected + round_two, reference


def _reference_row(item: AnnotationItem) -> dict[str, str]:
    """Keep the blinded reference manifest schema stable across annotation rounds."""
    return {key: value for key, value in item.row().items() if key != "cohort_round"}


def _items_from_csv(settings: AnnotationSettings, rows: list[dict[str, str]]) -> list[AnnotationItem]:
    """Rebuild typed cohort records when validating an append-only log."""
    return [AnnotationItem(row["image"], row["class"], row["split"], row["group_id"],
                           int(row["width"]), int(row["height"]), row["split_sha256"],
                           int(row["cohort_round"])) for row in rows]


def _migrate_round_column(path: Path, name: str) -> None:
    """Add the requested schema marker without changing existing row values."""
    if not path.is_file():
        return
    rows = read_rows(path)
    columns = tuple(rows[0]) if rows else ()
    if "cohort_round" in columns:
        return
    new_columns = (*columns, "cohort_round")
    for row in rows:
        row["cohort_round"] = "1"
    write_csv(path, new_columns, rows)


def assign_people(settings: AnnotationSettings, items: list[AnnotationItem]) -> list[dict[str, str]]:
    """Balance named placeholder assignments while keeping checker and corrector distinct."""
    people = settings.assignment_people
    if len(people) < 2:
        raise ValueError("At least two distinct assignment people are required.")
    existing = read_rows(settings.metadata / "assignments.csv") if (settings.metadata / "assignments.csv").exists() else []
    loads = {role: {person: 0 for person in people} for role in ("annotator", "corrector", "checker")}
    for row in existing:
        for role in loads:
            if row[role] in loads[role]:
                loads[role][row[role]] += 1
    targets = sorted((item for item in items if item.category in ABNORMAL), key=lambda item: (item.cohort_round, item.image))
    pending = []
    for item in targets:
        annotator = min(people, key=lambda person: (loads["annotator"][person], people.index(person)))
        corrector = min(people, key=lambda person: (loads["corrector"][person], people.index(person)))
        eligible = [person for person in people if person != corrector]
        checker = min(eligible, key=lambda person: (loads["checker"][person], people.index(person)))
        row = {"image": item.image, "cohort_round": str(item.cohort_round), "class": item.category,
               "split": item.split, "annotator": annotator, "corrector": corrector, "checker": checker}
        pending.append(row)
        for role in loads:
            loads[role][row[role]] += 1
    return pending


def validate_assignments(settings: AnnotationSettings, items: list[AnnotationItem]) -> list[dict[str, str]]:
    """Reject missing, unbalanced, or same-person correction/checking assignments."""
    rows = read_rows(settings.metadata / "assignments.csv")
    expected = {item.image: item for item in items if item.category in ABNORMAL}
    indexed = {row.get("image", ""): row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != set(expected):
        raise ValueError("assignments.csv must contain exactly one row per abnormal cohort image.")
    loads = {role: {person: 0 for person in settings.assignment_people}
             for role in ("annotator", "corrector", "checker")}
    for image, row in indexed.items():
        item = expected[image]
        if (
            tuple(row) != ASSIGNMENT_COLUMNS
            or row["cohort_round"] != str(item.cohort_round)
            or row["class"] != item.category or row["split"] != item.split
            or any(row[role] not in settings.assignment_people for role in loads)
            or row["checker"] == row["corrector"]
        ):
            raise ValueError(f"{image}: invalid assignment or checker/corrector separation.")
        for role in loads:
            loads[role][row[role]] += 1
    if any(max(values.values()) - min(values.values()) > 1 for values in loads.values()):
        raise ValueError("Assignment loads must remain balanced within one task for each role.")
    return rows


def _cohort_rows_hash(rows: list[dict[str, str]], *, test_only: bool = False) -> str:
    """Hash a canonical CSV projection so later appended rounds can be distinguished."""
    columns = COHORT_COLUMNS
    selected = [row for row in rows if not test_only or row["split"] == "test"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(selected)
    return hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


def freeze_cohort(settings: AnnotationSettings) -> Path:
    """Record immutable round-one and current evaluation cohort fingerprints."""
    items, _ = load_cohorts(settings)
    rows = read_rows(settings.metadata / "annotation_set.csv")
    round_one = [row for row in rows if row["cohort_round"] == "1"]
    round_one_test = [row for row in round_one if row["split"] == "test"]
    test_rows = [row for row in rows if row["split"] == "test"]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=settings.workspace,
                            check=True, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=settings.workspace,
                                check=True, capture_output=True, text=True).stdout.strip())
    payload = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "round1_sha256": _cohort_rows_hash(round_one),
        "round1_test_sha256": _cohort_rows_hash(round_one_test),
        "test_rows_sha256": _cohort_rows_hash(test_rows),
        "round1_rows": len(round_one), "round1_test_rows": len(round_one_test),
        "test_rows": len(test_rows),
    }
    target = settings.metadata / "cohort_freeze.json"
    if target.exists():
        previous = json.loads(target.read_text(encoding="utf-8"))
        if "blinded_reference_retirement" in previous:
            payload["blinded_reference_retirement"] = previous["blinded_reference_retirement"]
    atomic_bytes(target, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return target


def retire_blinded_references(settings: AnnotationSettings, reason: str) -> Path:
    """Retire an unused reference protocol without redrawing any cohort rows."""
    if settings.blinded_reference_per_class != 0 or not reason.strip():
        raise ValueError("Retirement requires zero blinded references and an explicit reason.")
    verify_test_freeze(settings, verify_masks=False)
    metadata = settings.metadata
    archived = metadata / "retired_blinded_references"
    originals = [metadata / name for name in ("reference_set.csv", "reference_log.csv", "cohort_freeze.json")]
    saved = [archived / path.name for path in originals]
    freeze = json.loads(originals[-1].read_text(encoding="utf-8"))
    if "blinded_reference_retirement" in freeze:
        if freeze["blinded_reference_retirement"]["reason"] != reason:
            raise ValueError("The recorded retirement reason differs.")
        load_cohorts(settings)
        return saved[0]
    historic = read_rows(originals[0])
    if not historic or "masks" in freeze:
        raise ValueError("Retirement requires a nonempty reference list and an unfrozen mask set.")
    for current, backup in zip(originals, saved):
        content = current.read_bytes()
        if backup.exists() and backup.read_bytes() != content:
            raise ValueError(f"{backup}: archived source differs.")
        if not backup.exists():
            atomic_bytes(backup, content)
    try:
        _migrate_reference_set(settings, [])
        path = freeze_cohort(settings)
        updated = json.loads(path.read_text(encoding="utf-8"))
        updated["blinded_reference_retirement"] = {
            "reason": reason, "retired_count": len(historic),
            "original_reference_set_sha256": digest(saved[0]),
            "active_reference_set_sha256": digest(originals[0]),
        }
        atomic_bytes(path, (json.dumps(updated, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    except (ValueError, OSError, subprocess.CalledProcessError):
        for current, backup in zip(originals, saved):
            atomic_bytes(current, backup.read_bytes())
        raise
    return saved[0]


def _current_mask_snapshot(settings: AnnotationSettings) -> tuple[dict[str, str], str]:
    """Hash each approved test mask and a canonical sorted path/hash manifest."""
    from .annotation_review import eligible_mask

    cohort, _ = load_cohorts(settings)
    ledger = load_ledger(settings.metadata / "annotation_log.csv", cohort, REVIEW_COLUMNS)
    hashes: dict[str, str] = {}
    for item in cohort:
        if item.split != "test":
            continue
        mask = eligible_mask(settings, item, ledger[item.image])
        if mask is None:
            continue
        hashes[mask.relative_to(settings.workspace).as_posix()] = digest(mask)
    canonical = "".join(f"{path}\0{value}\n" for path, value in sorted(hashes.items()))
    return hashes, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _raw_test_mask_snapshot(settings: AnnotationSettings) -> tuple[dict[str, str], list[str]]:
    """Hash current test PNG paths without trusting review metadata, for precise drift reports."""
    cohort, _ = load_cohorts(settings)
    ledger = load_ledger(settings.metadata / "annotation_log.csv", cohort, REVIEW_COLUMNS)
    hashes: dict[str, str] = {}
    missing: list[str] = []
    for item in cohort:
        if item.split != "test":
            continue
        path = item.artifact(settings.data, "masks", ".png")
        relative = path.relative_to(settings.workspace).as_posix()
        if (settings.use_ai_masks_without_review and item.category in ABNORMAL
                and ledger[item.image]["status"] == "no_proposal" and not path.exists()):
            continue
        if not path.is_file():
            missing.append(relative)
        else:
            hashes[relative] = digest(path)
    return hashes, missing


def freeze_masks(settings: AnnotationSettings) -> Path:
    """Freeze approved test masks only after the full mask and blinded-reference gates pass."""
    from .annotation_validation import annotation_gate

    annotation_gate(settings, "test", verify_masks=False)
    hashes, aggregate = _current_mask_snapshot(settings)
    target = settings.metadata / "cohort_freeze.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    previous = payload.get("masks", {})
    if (previous.get("aggregate_sha256") == aggregate and previous.get("sha256") == hashes
            and previous.get("use_ai_masks_without_review", False) is settings.use_ai_masks_without_review):
        return target
    payload["masks"] = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=settings.workspace, check=True,
            capture_output=True, text=True,
        ).stdout.strip(),
        "sha256": hashes,
        "aggregate_sha256": aggregate,
        "use_ai_masks_without_review": settings.use_ai_masks_without_review,
    }
    atomic_bytes(target, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return target


def refresh_freeze_provenance(settings: AnnotationSettings) -> Path:
    """Refresh commit provenance only when every pre-existing cohort/mask hash still matches."""
    path = settings.metadata / "cohort_freeze.json"
    if not path.is_file():
        raise ValueError("Cannot refresh provenance without metadata/cohort_freeze.json.")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    rows = read_rows(settings.metadata / "annotation_set.csv")
    round_one = [row for row in rows if row["cohort_round"] == "1"]
    round_one_test = [row for row in round_one if row["split"] == "test"]
    test_rows = [row for row in rows if row["split"] == "test"]
    checks = {
        "round1_sha256": _cohort_rows_hash(round_one),
        "round1_test_sha256": _cohort_rows_hash(round_one_test),
        "test_rows_sha256": _cohort_rows_hash(test_rows),
    }
    mismatches = [name for name, current in checks.items() if frozen.get(name) != current]
    if frozen.get("masks"):
        try:
            current_files, current_aggregate = _current_mask_snapshot(settings)
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot refresh provenance: frozen test masks are invalid: {error}") from error
        if current_files != frozen["masks"].get("sha256") or current_aggregate != frozen["masks"].get("aggregate_sha256"):
            mismatches.append("masks")
    if mismatches:
        raise ValueError(f"Stored freeze hashes do not match current files: {', '.join(mismatches)}.")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=settings.workspace,
                            check=True, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=settings.workspace,
                                check=True, capture_output=True, text=True).stdout.strip())
    frozen["git_commit"] = commit
    frozen["git_dirty"] = dirty
    atomic_bytes(path, (json.dumps(frozen, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return path


def verify_test_freeze(settings: AnnotationSettings, *, verify_masks: bool = True) -> None:
    """Block evaluation if cohort membership or the frozen approved masks changed."""
    path = settings.metadata / "cohort_freeze.json"
    if not path.is_file():
        raise ValueError("Final test evaluation requires metadata/cohort_freeze.json; run freeze_cohort first.")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    rows = read_rows(settings.metadata / "annotation_set.csv")
    round_one = [row for row in rows if row.get("cohort_round") == "1"]
    round_one_test = [row for row in round_one if row["split"] == "test"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if (
        frozen.get("round1_sha256") != _cohort_rows_hash(round_one)
        or frozen.get("round1_test_sha256") != _cohort_rows_hash(round_one_test)
        or frozen.get("test_rows_sha256") != _cohort_rows_hash(test_rows)
    ):
        raise ValueError("Frozen test cohort changed; inspect the rows and run freeze_cohort to explicitly re-freeze.")
    if verify_masks:
        mask_record = frozen.get("masks")
        if not isinstance(mask_record, dict):
            raise ValueError("Final test evaluation requires freeze_masks after masks and blinded references are approved.")
        if mask_record.get("use_ai_masks_without_review", False) is not settings.use_ai_masks_without_review:
            raise ValueError("Mask policy changed after the test mask freeze.")
        current_files, missing = _raw_test_mask_snapshot(settings)
        expected_files = mask_record.get("sha256", {})
        changed = sorted(path for path in set(expected_files) | set(current_files)
                         if expected_files.get(path) != current_files.get(path))
        changed.extend(path for path in missing if path not in changed)
        canonical = "".join(f"{path}\0{value}\n" for path, value in sorted(current_files.items()))
        current_aggregate = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if current_aggregate != mask_record.get("aggregate_sha256"):
            changed.append("<aggregate hash>")
        if changed:
            raise ValueError("Frozen test masks changed: " + ", ".join(changed))


def _sample_group_images(
    groups: dict[str, list[AnnotationItem]], count: int, rng: random.Random,
    max_per_group: int = 1,
) -> list[AnnotationItem]:
    """Randomly cap each group's contribution so duplicate groups stay bounded."""
    order = sorted(groups.items())
    rng.shuffle(order)
    selected: list[AnnotationItem] = []
    for group_id, images in order:
        candidates = list(images)
        rng.shuffle(candidates)
        selected.extend(candidates[:max_per_group])
        if len(selected) >= count:
            break
    return sorted(selected[:count], key=lambda item: item.image)


def extend_cohort(
    settings: AnnotationSettings, abnormal_count: int, normal_count: int,
    allowed_splits: tuple[str, ...] = ("train",), allow_eval_splits: bool = False,
) -> int:
    """Append one immutable, deterministic second-round cohort to the frozen first round."""
    if type(abnormal_count) is not int or abnormal_count < 0 or type(normal_count) is not int or normal_count < 0:
        raise ValueError("Round-2 class counts must be non-negative integers.")
    if abnormal_count + normal_count == 0:
        raise ValueError("Round 2 must request at least one image.")
    if not allowed_splits or len(set(allowed_splits)) != len(allowed_splits) or any(
        split not in SPLITS for split in allowed_splits
    ):
        raise ValueError(f"Allowed splits must be a unique non-empty subset of {SPLITS}.")
    eval_splits = set(allowed_splits) & {"val", "test"}
    if eval_splits and not allow_eval_splits:
        raise ValueError("Adding validation or test images requires --allow-eval-splits.")
    if eval_splits:
        logging.getLogger(__name__).warning(
            "Round 2 adds %s images and changes the evaluation set; re-freeze before final evaluation.",
            ", ".join(sorted(eval_splits)),
        )
    initialize_cohorts(settings)
    current, _ = load_cohorts(settings)
    request_path = settings.metadata / "cohort_round2.json"
    request = {
        "seed": settings.round2_seed, "abnormal_count": abnormal_count, "normal_count": normal_count,
        "allowed_splits": list(allowed_splits),
    }
    previous = json.loads(request_path.read_text(encoding="utf-8")) if request_path.is_file() else None
    existing_round_two = [item for item in current if item.cohort_round == 2]
    if previous is not None:
        if previous != request:
            raise ValueError("Round 2 is already frozen with different counts, seed, or allowed splits.")
        logging.getLogger(__name__).info("Round 2 already exists for this seed and request; no images added.")
        return 0
    if existing_round_two:
        raise ValueError("Round-2 rows exist without their cohort_round2.json request record.")
    retained = {
        row["relative_path"]: row for row in read_rows(settings.metadata / "splits.csv")
        if row.get("is_duplicate_excluded") == "false" and row.get("exclusion_reason") == "none"
    }
    source = {row["new_relative_path"]: row for row in read_rows(settings.metadata / "copy_manifest.csv")}
    split_sha = digest(settings.metadata / "splits.csv")
    used_images = {item.image for item in current}
    candidates: dict[tuple[str, str], dict[str, list[AnnotationItem]]] = {}
    for row in read_rows(settings.metadata / "splits.csv"):
        image, category, split = row["relative_path"], row["class"], row["split"]
        if image in used_images or split not in allowed_splits or image not in retained:
            continue
        _image_name(image, category)
        info = source[image]
        item = AnnotationItem(image, category, split, row["group_id"], int(info["width"]),
                              int(info["height"]), split_sha, 2)
        candidates.setdefault((category, split), {}).setdefault(item.group_id, []).append(item)
    weights = [settings.split_ratios[SPLITS.index(split)] for split in allowed_splits]
    ratio_sum = sum(weights)
    ratios = tuple(weight / ratio_sum for weight in weights)
    rng = random.Random(settings.round2_seed)
    new_items: list[AnnotationItem] = []
    for category, count in [(name, abnormal_count) for name in ABNORMAL] + [("Normal", normal_count)]:
        per_split = dict(zip(allowed_splits, _targets(count, ratios)))
        selected_category: list[AnnotationItem] = []
        selected_groups: set[tuple[str, str]] = set()
        for split in allowed_splits:
            groups = candidates.get((category, split), {})
            selected = _sample_group_images(groups, per_split[split], rng, settings.max_per_group)
            selected_category.extend(selected)
            selected_groups.update((split, item.group_id) for item in selected)
        remaining = count - len(selected_category)
        if remaining:
            residual: dict[str, list[AnnotationItem]] = {}
            for split in allowed_splits:
                for group_id, images in candidates.get((category, split), {}).items():
                    if (split, group_id) in selected_groups:
                        continue
                    residual[f"{split}:{group_id}"] = images
            selected_category.extend(_sample_group_images(residual, remaining, rng, settings.max_per_group))
        if len(selected_category) > count:
            selected_category = selected_category[:count]
        shortfall = count - len(selected_category)
        if shortfall:
            logging.getLogger(__name__).warning(
                "Round 2 class=%s requested=%d added=%d shortfall=%d eligible_groups=%d",
                category, count, len(selected_category), shortfall,
                sum(len(groups) for (name, _), groups in candidates.items() if name == category),
            )
        new_items.extend(selected_category)
    manifest_path = settings.metadata / "image_mask_manifest.csv"
    if not manifest_path.is_file():
        from .annotation_review import build_masks

        errors = build_masks(settings, available=True)
        if errors:
            raise ValueError(f"Cannot extend cohort while {len(errors)} existing mask artifacts are invalid.")
    assignment_path = settings.metadata / "assignments.csv"
    assignments = validate_assignments(settings, current)
    round_two_assignments = assign_people(settings, new_items)
    combined_assignments = assignments + round_two_assignments
    for row in round_two_assignments:
        if row["checker"] == row["corrector"]:
            raise ValueError(f"{row['image']}: assigned checker must differ from corrector.")
    assignment_columns = ASSIGNMENT_COLUMNS
    write_csv(assignment_path, assignment_columns, combined_assignments)

    cohort_path = settings.metadata / "annotation_set.csv"
    cohort_rows = read_rows(cohort_path)
    cohort_rows.extend(item.row() for item in new_items)
    write_csv(cohort_path, COHORT_COLUMNS, cohort_rows)
    log_path = settings.metadata / "annotation_log.csv"
    log_rows = read_rows(log_path)
    log_rows.extend({**dict.fromkeys(REVIEW_COLUMNS, ""), "image": item.image,
                     "status": "pending", "cohort_round": "2"} for item in new_items)
    write_csv(log_path, REVIEW_COLUMNS, log_rows)

    manifest_rows = read_rows(manifest_path)
    from .annotation_review import mask_manifest_row
    from .annotation_geometry import read_mask, write_png
    import numpy as np
    for item in new_items:
        for directory in ("prompts", "annotations", "ai_proposals", "reference_annotations", "reference_masks"):
            if item.category in ABNORMAL:
                (settings.data / directory / item.category).mkdir(parents=True, exist_ok=True)
        if item.category == "Normal":
            mask = item.artifact(settings.data, "masks", ".png")
            if mask.exists():
                read_mask(mask, item)
            else:
                write_png(mask, np.zeros((item.height, item.width), dtype=np.uint8))
            manifest_rows.append(mask_manifest_row(settings.data, item, np.zeros((item.height, item.width), dtype=np.uint8)))
    write_csv(manifest_path, ("image_path", "mask_path", "class", "lesion_pixels", "lesion_fraction"), manifest_rows)
    atomic_bytes(request_path, (json.dumps(request, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return len(new_items)


def progress(settings: AnnotationSettings) -> tuple[dict[tuple[str, ...], int], dict[tuple[str, ...], int]]:
    """Summarize annotation state by round, class, split, status, and assigned person."""
    items, _ = load_cohorts(settings)
    logs = load_ledger(settings.metadata / "annotation_log.csv", items, REVIEW_COLUMNS)
    assignment_rows = read_rows(settings.metadata / "assignments.csv")
    by_state, by_person = {}, {}
    for item in items:
        row = logs[item.image]
        key = (str(item.cohort_round), item.category, item.split, row["status"])
        by_state[key] = by_state.get(key, 0) + 1
    for row in assignment_rows:
        for role in ("annotator", "corrector", "checker"):
            key = (row["cohort_round"], row["class"], row["split"], role, row[role])
            by_person[key] = by_person.get(key, 0) + 1
    return by_state, by_person
