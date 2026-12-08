"""Wire annotation operations to auditable, independently callable commands."""

import argparse
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path

from .annotation_data import (
    AnnotationSettings, extend_cohort, freeze_cohort, freeze_masks, initialize_cohorts, load_cohorts,
    progress, refresh_freeze_provenance,
)
from .annotation_proposal import propose_masks
from .annotation_review import approve_reference, build_masks, review
from .annotation_validation import agreement, annotation_gate, annotation_metrics, export_annotation
from .config import CLASSES, SPLITS
from .phase1 import _json, _run_lock, _snapshot

LOG = logging.getLogger(__name__)


def _initialize(settings: AnnotationSettings, config: Path) -> None:
    initialize_cohorts(settings)
    cohort, references = load_cohorts(settings)
    failures = build_masks(settings, available=True)
    for failure in failures:
        LOG.error("%s", failure)
    if failures:
        raise ValueError(f"Phase 2 initialization found {len(failures)} invalid annotation files.")
    run = settings.outputs / "runs" / (datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z") + "_phase2")
    run.mkdir(parents=True)
    provenance = _snapshot(run, config, settings.workspace)
    counts = Counter((item.category, item.split) for item in cohort)
    per_class = {name: {split: counts[name, split] for split in SPLITS} for name in CLASSES}
    _json(run / "summary.json", {
        "status": "cohort_ready", "cohort": per_class, "reference_images": len(references),
        "frozen_split_sha256": cohort[0].split_sha256, "provenance": provenance,
    })
    LOG.info("Phase 2 cohort %s, blinded test references %d. Run record %s", per_class, len(references), run)


def _require_output(errors: list[str], operation: str) -> None:
    for issue in errors:
        LOG.error("%s", issue)
    if errors:
        raise ValueError(f"{operation} found {len(errors)} errors.")


def dispatch(args: argparse.Namespace) -> int:
    """Lock metadata and mask writes so a review cannot race a proposal."""
    config = args.config.resolve()
    settings = AnnotationSettings.load(config)
    with _run_lock(settings.outputs):
        match args.phase:
            case "prepare_auto_trial":
                from .auto_trial import prepare_auto_trial

                prepare_auto_trial(settings)
            case "review_sheet":
                from .auto_trial import review_sheet, trial_root

                LOG.info("Review template: %s", review_sheet(trial_root(settings), args.stems, args.method, args.target))
            case "record_trial_reviews":
                from .auto_trial import record_trial_reviews, trial_root

                LOG.info("Recorded %d non-expert visual verdicts.", record_trial_reviews(trial_root(settings), args.sheet))
            case "auto_trial":
                import yaml
                from .annotation_proposal import SamBoxPredictor
                from .auto_trial import run_trial, trial_root
                from .biomedparse_v1 import load_text_predictor, model_record

                if (trial_root(settings) / "trial_log.csv").is_file():
                    LOG.info("The existing auto trial is unchanged.")
                else:
                    options = yaml.safe_load(config.read_text(encoding="utf-8"))["auto_trial"]
                    predictor = load_text_predictor(args.biomedparse_source, args.checkpoint, args.clip_tokenizer)
                    run_trial(settings, predictor, SamBoxPredictor(settings), "SAM ViT-B",
                              set(options["published_ct_prompts"]), options, provenance=model_record())
            case "import_external_proposals":
                from .external_proposals import import_external_proposals

                import_external_proposals(settings, args.archive, args.batch,
                                          args.proposal_tool_override, dry_run=args.dry_run)
            case "make_ai_batches":
                import yaml
                from .ai_batches import make_ai_batches

                options = yaml.safe_load(config.read_text(encoding="utf-8"))["annotation"]
                make_ai_batches(settings, options.get("ai_batch_size", 40), options.get("ai_zip_max_mb", 25))
            case "phase2":
                _initialize(settings, config)
            case "propose_masks":
                _require_output(propose_masks(settings, args.image), "Proposal generation")
            case "review_annotation":
                review(settings, args.image, args.status, args.actor, args.outcome, args.notes)
                if args.status == "approved":
                    from .proposal_reports import small_lesion_report

                    small_lesion_report(settings, config)
            case "build_masks":
                _require_output(build_masks(settings, args.available), "Mask validation")
            case "compare_proposals":
                from .proposal_reports import compare_proposals

                compare_proposals(settings)
            case "small_lesion_report":
                from .proposal_reports import small_lesion_report

                small_lesion_report(settings, config)
            case "record_reference":
                approve_reference(settings, args.image, args.actor, args.blinded)
            case "annotation_gate":
                annotation_gate(settings, args.mode)
            case "agreement":
                if args.reference_set:
                    annotation_gate(settings, "test")
                    _, items = load_cohorts(settings)
                else:
                    items = None
                result = agreement(args.first.resolve(), args.second.resolve(), items)
                LOG.info("Mean per-image Dice by lesion class: %s", result)
            case "annotation_report":
                report = annotation_metrics(settings)
                target = settings.outputs / "reports" / "annotation_metrics.json"
                _json(target, report)
                from .proposal_reports import small_lesion_report

                small_lesion_report(settings, config)
                LOG.info("Wrote measured annotation statistics to %s", target)
            case "export_annotation":
                LOG.info("Wrote submission annotation evidence to %s", export_annotation(settings))
            case "extend_cohort":
                added = extend_cohort(
                    settings, args.abnormal_count, args.normal_count,
                    tuple(args.allowed_splits), args.allow_eval_splits,
                )
                LOG.info("Round 2 added %d images using seed %d", added, settings.round2_seed)
            case "freeze_cohort":
                LOG.info("Recorded cohort freeze at %s", freeze_cohort(settings))
            case "freeze_masks":
                LOG.info("Recorded eligible test-mask freeze at %s", freeze_masks(settings))
            case "refresh_freeze_provenance":
                LOG.info("Refreshed freeze commit provenance at %s", refresh_freeze_provenance(settings))
            case "progress":
                by_state, by_person = progress(settings)
                for key, count in sorted(by_state.items()):
                    LOG.info("round=%s class=%s split=%s status=%s images=%d", *key, count)
                for key, count in sorted(by_person.items()):
                    LOG.info("round=%s class=%s split=%s role=%s person=%s assignments=%d", *key, count)
    return 0


def add_annotation_arguments(phases: argparse._SubParsersAction) -> None:
    """Expose the manual workflow without inventing options for external tools."""
    def command(name: str, description: str) -> argparse.ArgumentParser:
        parser = phases.add_parser(name, help=description)
        parser.add_argument("--config", type=Path, required=True)
        return parser

    external = command("import_external_proposals", "Import top LabelMe polygons from a verified AI batch return")
    external.add_argument("--archive", type=Path, required=True, help="Returned proposal ZIP")
    external.add_argument("--batch", required=True, help="Outgoing batch name from batches_index.csv")
    external.add_argument("--proposal-tool-override", help="Proposer name for rows where that name is unavailable")
    external.add_argument("--dry-run", action="store_true", help="Validate without writing proposal files or logs")
    command("make_ai_batches", "Export verified ZIP batches for eligible abnormal cohort images")
    command("prepare_auto_trial", "Freeze the 30-image TRAIN-only automatic annotation sample")
    auto = command("auto_trial", "Run isolated automatic proposals with a verified local text adapter")
    auto.add_argument("--biomedparse-source", type=Path, required=True, help="Pinned local BiomedParse v1 checkout")
    auto.add_argument("--checkpoint", type=Path, required=True, help="Verified BiomedParse v1 checkpoint")
    auto.add_argument("--clip-tokenizer", type=Path, required=True, help="Local CLIP tokenizer files")
    sheets = command("review_sheet", "Generate overlay sheets and a visual verdict template")
    sheets.add_argument("--stems", nargs="+", required=True)
    sheets.add_argument("--method", choices=("M1", "M2", "M3"), required=True)
    sheets.add_argument("--target", choices=("Cyst", "Tumor", "Stone"), required=True)
    verdicts = command("record_trial_reviews", "Record visual verdicts in the isolated trial ledger")
    verdicts.add_argument("--sheet", type=Path, required=True)
    command("phase2", "Create and verify the frozen annotation and blinded test cohorts")
    propose = command("propose_masks", "Run the configured proposer on registered rectangles")
    propose.add_argument("--image", help="Optional image path from annotation_set.csv")
    human = command("review_annotation", "Record a prompt, correction, approval, or redo")
    human.add_argument("status", choices=("prompted", "human_corrected", "approved", "redo"))
    human.add_argument("--image", required=True)
    human.add_argument("--actor", required=True)
    human.add_argument("--outcome", choices=("accept", "edit", "redraw"))
    human.add_argument("--notes")
    masks = command("build_masks", "Validate polygons and populate the approved mask manifest")
    masks.add_argument("--available", action="store_true", help="Allow missing annotations for unstarted images")
    observer = command("record_reference", "Register an independently drawn test reference")
    observer.add_argument("--image", required=True)
    observer.add_argument("--actor", required=True)
    observer.add_argument("--blinded", action="store_true", help="Attest no proposal or approved overlay was seen")
    gate = command("annotation_gate", "Check mask eligibility before training or final test evaluation")
    gate.add_argument("--mode", choices=("train", "test"), required=True)
    comparison = command("agreement", "Compute per-class Dice between paired PNG mask directories")
    comparison.add_argument("--first", type=Path, required=True)
    comparison.add_argument("--second", type=Path, required=True)
    comparison.add_argument("--reference-set", action="store_true", help="Require the complete blinded test subset")
    command("annotation_report", "Write measured mask-edit and blinded-reference statistics")
    command("compare_proposals", "Compare eligible proposal masks with human corrections")
    command("small_lesion_report", "Report approved lesion areas and letterbox survival")
    command("export_annotation", "Export completed annotation and prompt evidence for submission")
    extension = command("extend_cohort", "Append an immutable round-two sample to the annotation cohort")
    extension.add_argument("--abnormal-count", type=int, required=True, help="Images per abnormal class")
    extension.add_argument("--normal-count", type=int, required=True, help="Normal images to add")
    extension.add_argument("--allowed-splits", nargs="+", choices=SPLITS, default=("train",))
    extension.add_argument("--allow-eval-splits", action="store_true",
                            help="Allow val/test additions and warn that the evaluation set changes")
    command("freeze_cohort", "Freeze round-one and current test cohort hashes with Git provenance")
    command("freeze_masks", "Freeze approved test masks after the final annotation gate passes")
    command("refresh_freeze_provenance", "Refresh freeze commit fields without changing stored hashes")
    command("progress", "Summarize cohort status and assignment loads")
