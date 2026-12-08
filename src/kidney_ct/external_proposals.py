"""Validate and import external proposal polygons and their audit records."""

import csv
import hashlib
from io import StringIO
import json
import logging
import math
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from .annotation_data import (
    ABNORMAL, PROPOSAL_LESION_COLUMNS, REVIEW_COLUMNS, AnnotationSettings, load_cohorts, load_ledger, read_rows,
)
from .annotation_geometry import read_geometry
from .files import atomic_bytes, digest, write_csv

LOG = logging.getLogger(__name__)
UNKNOWN = "model picker name unavailable"


def _csv(content: bytes, label: str) -> list[dict[str, str]]:
    reader = csv.DictReader(StringIO(content.decode("utf-8-sig")), strict=True)
    if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"{label}: CSV columns must be nonempty and unique.")
    rows = list(reader)
    for row in rows:
        if None in row or None in row.values():
            raise ValueError(f"{row.get('stem') or label}: malformed CSV row in {label}.")
    return rows


def _lesions(stem: str, field: str, raw: str, count: int) -> str:
    """Canonicalize lists while accepting legacy scalar cells for a single lesion."""
    if not raw.strip():
        return ""
    try:
        value = json.loads(raw)
        if not isinstance(value, list):
            if type(value) not in (float, int):
                raise ValueError
            value = [] if count == 0 and value == 0 else [value]
        if len(value) != count or any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
            raise ValueError
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{stem}: {field} must contain {count} finite numeric value(s), one per lesion.") from exc


def _tool(stem: str, reported: str, override: str | None) -> str:
    text = reported.strip()
    if not text or text.casefold() == UNKNOWN:
        if override:
            LOG.info("%s: used --proposal-tool-override (%s)", stem, override)
            return override
        return UNKNOWN
    return text


def _candidate_rows(target: Path, incoming: list[dict[str, str]], tools: dict[str, str]) -> tuple[list[str], list[dict]]:
    """Keep alternate candidates as audit metadata and deduplicate exact rows."""
    prior = read_rows(target) if target.is_file() else []
    fields = list(dict.fromkeys(["stem", "proposal_tool", *(key for row in prior + incoming for key in row)]))
    combined = list(prior)
    for row in incoming:
        stem = row.get("stem", "").strip().casefold()
        if stem not in tools:
            raise ValueError(f"{stem or 'candidates.csv'}: candidate has no matching proposal log row.")
        combined.append({**row, "stem": stem, "proposal_tool": tools[stem]})
    unique = {tuple(row.get(key, "") for key in fields): None for row in combined}
    return fields, [dict(zip(fields, values)) for values in unique]


def import_external_proposals(settings: AnnotationSettings, source: Path, batch: str,
                              override: str | None = None, *, dry_run: bool = False) -> int:
    """Validate all returned records and publish only batch-bound top polygons."""
    if not re.fullmatch(r"batch_[0-9]+_[a-z0-9_]+", batch):
        raise ValueError("Use a batch name from batches_index.csv.")
    if override is not None and not override.strip():
        raise ValueError("--proposal-tool-override requires a nonempty proposer name.")
    override = override.strip() if override else None
    batches = settings.outputs / "ai_batches"
    batch_path = batches / f"{batch}.zip"
    indexed = [row for row in read_rows(batches / "batches_index.csv") if row["batch"] == batch]
    if len(indexed) != 1 or digest(batch_path) != indexed[0]["zip_sha256"]:
        raise ValueError(f"{batch}: outgoing batch missing or its SHA-256 differs from the index.")
    try:
        with ZipFile(batch_path) as archive:
            cohort = _csv(archive.read("cohort.csv"), "cohort.csv")
        with ZipFile(source) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
            if len(names) != len(set(names)):
                raise ValueError("Returned ZIP contains duplicate member names.")
            matching = [name for name in names if PurePosixPath(name).name == "proposals_log.csv"]
            if len(matching) != 1:
                raise ValueError("Returned ZIP must contain exactly one proposals_log.csv.")
            prefix = PurePosixPath(matching[0]).parent
            logs = _csv(archive.read(matching[0]), "proposals_log.csv")
            candidate_path = (prefix / "candidates.csv").as_posix()
            candidates = _csv(archive.read(candidate_path), "candidates.csv") if candidate_path in names else []
            annotations = {}
            for name in names:
                path = PurePosixPath(name)
                if path.suffix.lower() != ".json" or "annotations" not in path.parts:
                    continue
                local = path.relative_to(prefix)
                if len(local.parts) != 3 or local.parts[0] != "annotations" or local.parts[1] not in ABNORMAL:
                    raise ValueError(f"{name}: expected annotations/<Class>/<stem>.json.")
                stem = local.stem.casefold()
                if stem in annotations:
                    raise ValueError(f"{stem}: multiple top annotations.")
                annotations[stem] = (local.parts[1], archive.read(name))
    except (BadZipFile, csv.Error) as exc:
        raise ValueError(f"Invalid proposal ZIP or CSV: {exc}") from exc

    allowed = {row["stem"].casefold(): row for row in cohort}
    items, references = load_cohorts(settings)
    protected = {PurePosixPath(item.image).stem.casefold() for item in references}
    item_by_stem = {PurePosixPath(item.image).stem.casefold(): item for item in items if item.category in ABNORMAL}
    ledger = settings.metadata / "annotation_log.csv"
    reviews = load_ledger(ledger, items, REVIEW_COLUMNS)
    writes = {}
    tools = {}
    changed = False
    imported = 0
    seen = set()
    with TemporaryDirectory() as temp:
        for log in logs:
            stem = log.get("stem", "").strip().casefold()
            item = item_by_stem.get(stem)
            row = allowed.get(stem)
            if stem in protected:
                raise ValueError(f"{stem}: blinded-reference stems cannot receive external proposals.")
            if item is None:
                raise ValueError(f"{stem or 'proposals_log.csv'}: stem is not in annotation_set.csv.")
            if row is None:
                raise ValueError(f"{stem}: stem is not a member of the selected outgoing batch.")
            if (stem in seen or log.get("class") != item.category
                    or log.get("split") != item.split or (row["class"], row["split"]) != (item.category, item.split)):
                raise ValueError(f"{stem}: duplicate row or class/split differs from annotation_set.csv and the outgoing batch.")
            seen.add(stem)
            raw_count = log.get("n_lesions", "").strip()
            if not re.fullmatch(r"[0-9]+", raw_count):
                raise ValueError(f"{stem}: n_lesions must be a nonnegative integer.")
            count = int(raw_count)
            original = reviews[item.image]
            prior_tool = original["proposal_tool"] if original.get("proposal_source") == "external" else ""
            reported = log.get("proposal_tool", "").strip()
            tool = _tool(stem, reported if override or not prior_tool or
                         (reported and reported.casefold() != UNKNOWN) else prior_tool, override)
            tools[stem] = tool
            metrics = {field: _lesions(stem, field, log.get(field, ""), count) for field in PROPOSAL_LESION_COLUMNS}
            confidence = log.get("confidence", "").strip()
            # Only a numeric image-level confidence supports the evaluation buckets.
            try:
                numeric_confidence = float(confidence)
            except ValueError:
                numeric_confidence = -1
            confidence = confidence if 0 <= numeric_confidence <= 1 else ""
            annotation = annotations.pop(stem, None)
            if not count:
                if annotation is not None:
                    raise ValueError(f"{stem}: no-lesion log row has a top annotation.")
                if original["status"] in {"pending", "prompted"}:
                    new = {"proposal_source": "external", "proposal_tool": tool, **metrics}
                    if log.get("status") == "no_proposal" and settings.use_ai_masks_without_review:
                        if (item.artifact(settings.data, "annotations", ".json").exists()
                                or item.artifact(settings.data, "masks", ".png").exists()):
                            raise ValueError(f"{stem}: an explicit abstention cannot replace an existing mask or polygon.")
                        new.update(status="no_proposal", notes=log.get("evidence", ""))
                    changed |= any(original[key] != value for key, value in new.items())
                    original.update(new)
                continue
            if annotation is None or annotation[0] != item.category:
                raise ValueError(f"{stem}: missing top polygon JSON or annotation folder class mismatch.")
            document = json.loads(annotation[1].decode("utf-8-sig"))
            if not isinstance(document, dict) or document.get("imageData") is not None:
                raise ValueError(f"{stem}: use a LabelMe object without embedded image data.")
            safe_path = item.artifact(settings.data, "annotations", ".json")
            snapshot = item.artifact(settings.data, "ai_proposals", ".json")
            staged = Path(temp) / safe_path.name
            staged.write_bytes(annotation[1])
            if len(read_geometry(staged, item, "polygon").polygons) != count:
                raise ValueError(f"{stem}: polygon count does not match n_lesions.")
            document["imagePath"] = Path(os.path.relpath(settings.data / item.image, safe_path.parent)).as_posix()
            content = (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            sha = hashlib.sha256(content).hexdigest()
            if original.get("proposal_source") == "external" and original["proposal_sha256"]:
                if (original["proposal_sha256"] != sha or original["proposal_tool"] != tool
                        or any(original[field] != value for field, value in metrics.items())
                        or not snapshot.is_file() or digest(snapshot) != sha):
                    raise ValueError(f"{stem}: external proposal differs from the recorded import.")
                continue
            if (original["status"] not in {"pending", "prompted"} or original["correction_sha256"]
                    or original["approved_mask_sha256"] or item.artifact(settings.data, "masks", ".png").exists()):
                raise ValueError(f"{stem}: refusing to overwrite a human-corrected or approved mask/proposal.")
            for path in (snapshot, safe_path):
                if path.exists() and digest(path) != sha:
                    raise ValueError(f"{stem}: refusing to replace existing annotation evidence.")
                if not path.exists():
                    writes[path] = content
            original.update(status="ai_proposed", proposal_source="external", proposal_tool=tool,
                            proposal_sha256=sha, proposal_confidence=confidence, **metrics)
            if log.get("evidence"):
                original["notes"] = log["evidence"]
            changed = True
            imported += 1
    if annotations:
        raise ValueError(f"Top polygons without matching proposal log rows: {', '.join(sorted(annotations))}.")
    candidate_target = settings.metadata / "proposal_candidates.csv"
    candidate_fields, candidate_data = _candidate_rows(candidate_target, candidates, tools)
    if not dry_run:
        for path, content in writes.items():
            atomic_bytes(path, content)
        if changed:
            write_csv(ledger, REVIEW_COLUMNS, reviews.values())
        # Validate the exact imported proposal set through the same polygon-to-mask
        # path used by the annotation workflow before the import is considered done.
        validation_selection = {item_by_stem[stem].image for stem in seen}
        if validation_selection:
            from .annotation_review import build_masks

            errors = build_masks(settings, available=True, selection=validation_selection, validate_only=True)
            if errors:
                raise ValueError("Imported proposal failed build_masks validation: " + "; ".join(errors))
        if candidates and (not candidate_target.is_file() or read_rows(candidate_target) != candidate_data):
            write_csv(candidate_target, candidate_fields, candidate_data)
    LOG.info("%s%d new top proposal(s); %d candidate metadata row(s).",
             "Dry run: " if dry_run else "Imported ", imported, len(candidates))
    return imported
