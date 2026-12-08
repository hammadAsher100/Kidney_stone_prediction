"""Package each selected AI proposal for the existing batch-bound importer."""

import argparse
from collections import Counter
import csv
from io import BytesIO, StringIO
import json
import logging
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import yaml

from .ai_batches import make_ai_batches
from .annotation_data import AnnotationSettings, load_cohorts, read_rows
from .external_proposals import import_external_proposals
from .files import atomic_bytes

LOG = logging.getLogger(__name__)
FIELDS = ("stem", "class", "split", "n_lesions", "proposal_tool", "status", "confidence", "evidence")
PREFERRED = {"Cyst": ("M1", "M2"), "Tumor": ("M1", "M2"), "Stone": ("M2", "M3")}


def import_recovered(settings: AnnotationSettings, batch_work: Path, recovery: Path, *, dry_run: bool) -> Counter:
    """Use one deterministic class-matched proposal per image and preserve abstentions."""
    cohort, reference = load_cohorts(settings)
    if reference or not settings.use_ai_masks_without_review:
        raise ValueError("AI-only import requires explicit AI-mask mode and an inactive blinded set.")
    eligible = {Path(item.image).stem for item in cohort if item.category in PREFERRED}
    recovery_rows = {row["stem"]: row for row in read_rows(recovery / "recovery_log.csv")}
    first = {row["stem"]: row for row in read_rows(batch_work / "annotation_coverage.csv")}
    for stem in eligible:
        if stem not in first or first[stem]["status"] != "ai_proposed":
            if recovery_rows.get(stem, {}).get("status") not in {"ai_proposed", "no_proposal"}:
                raise ValueError(f"{stem}: missing a final recovery decision.")
    if (set(recovery_rows) | set(first)) != eligible:
        raise ValueError("The combined proposal inventory differs from the abnormal cohort.")
    batches_root = settings.outputs / "ai_batches"
    plan = []
    counts = Counter()
    seen = set()
    for entry in read_rows(batches_root / "batches_index.csv"):
        batch = entry["batch"]
        with ZipFile(batches_root / f"{batch}.zip") as outgoing:
            members = read_batch_members(outgoing)
        rows, archives = [], []
        for member in members:
            stem, category = member["stem"], member["class"]
            if stem not in eligible or stem in seen:
                raise ValueError(f"{stem}: unexpected or duplicated indexed image.")
            seen.add(stem)
            if stem in recovery_rows:
                recovery_row = recovery_rows[stem]
                method, status = recovery_row["method"], recovery_row["status"]
                confidence, evidence = recovery_row["confidence"], recovery_row["evidence"]
                proposal = recovery / "annotations" / category / f"{stem}.json"
                if status == "no_proposal" and (proposal.exists() or
                        (recovery / "masks" / category / f"{stem}.png").exists()):
                    raise ValueError(f"{stem}: recovery abstention has a mask or polygon.")
            else:
                output = batch_work / first[stem]["batch"] / "outputs" / "auto_trial"
                result = {row["method"]: row for row in read_rows(output / "trial_log.csv")
                          if row["stem"] == stem and row["target"] == category and row["status"] == "ai_proposed"}
                choice = next(name for name in PREFERRED[category] if name in result)
                method = f"{result[choice]['proposal_tool']} ({choice})"
                status, confidence, evidence = "ai_proposed", "", result[choice]["flags"]
                proposal = output / "polygons" / choice / category / f"{stem}.json"
            count = 0
            if status == "ai_proposed":
                content = proposal.read_bytes()
                count = len(json.loads(content)["shapes"])
                if not count:
                    raise ValueError(f"{stem}: proposed row has no geometry.")
                archives.append((f"annotations/{category}/{stem}.json", content))
            rows.append({**member, "n_lesions": count, "proposal_tool": method, "status": status,
                         "confidence": confidence, "evidence": evidence})
            counts[status] += 1
        plan.append((batch, rows, archives))
    if seen != eligible:
        raise ValueError("Indexed batches do not cover the entire abnormal cohort exactly once.")
    for batch, rows, archives in plan:
        stream = StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        content = BytesIO()
        with ZipFile(content, "w") as archive:
            archive.writestr(ZipInfo("proposals_log.csv"), stream.getvalue())
            for name, data in archives:
                archive.writestr(ZipInfo(name), data)
        source = recovery / "returned_batches" / f"{batch}.zip"
        if source.exists() and source.read_bytes() != content.getvalue():
            raise ValueError(f"{source}: saved return archive differs from the current proposal selection.")
        if not source.exists():
            atomic_bytes(source, content.getvalue())
        import_external_proposals(settings, source, batch, dry_run=dry_run)
    return counts


def read_batch_members(archive: ZipFile) -> list[dict[str, str]]:
    return list(csv.DictReader(StringIO(archive.read("cohort.csv").decode("utf-8-sig"))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "batch-work", "recovery"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = AnnotationSettings.load(args.config)
    options = yaml.safe_load(args.config.read_text(encoding="utf-8"))["annotation"]
    make_ai_batches(settings, options["ai_batch_size"], options["ai_zip_max_mb"])
    LOG.info("Combined proposal dispositions: %s",
             dict(import_recovered(settings, args.batch_work, args.recovery, dry_run=args.dry_run)))


if __name__ == "__main__":
    main()
