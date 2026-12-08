"""Guard the CLI entry point so Windows workers can safely import the package."""

import argparse
import logging
from pathlib import Path

from .annotation_cli import add_annotation_arguments, dispatch as dispatch_annotation
from .config import Settings
from .phase1 import run_phase1


def main() -> int:
    """Resolve configuration before making changes to the working data."""
    parser = argparse.ArgumentParser(description="Kidney CT image pipeline")
    phases = parser.add_subparsers(dest="phase", required=True)
    phase1 = phases.add_parser("phase1", help="Copy, audit, deduplicate, and split the dataset")
    phase1.add_argument("--config", type=Path, required=True, help="Path to the YAML configuration")
    phase1b = phases.add_parser("phase1b", help="Audit pixel similarity and rebuild the shared split")
    phase1b.add_argument("--config", type=Path, required=True, help="Path to the YAML configuration")
    mode = phase1b.add_mutually_exclusive_group()
    mode.add_argument("--evidence-only", action="store_true", help="Measure similarity without creating a split")
    mode.add_argument("--prepare-commit", action="store_true", help="Build metadata for committing before the final export")
    classification = phases.add_parser("classification", help="Train and evaluate the four-class CT classifier")
    classification.add_argument("--config", type=Path, required=True, help="Path to the YAML configuration")
    classification.add_argument("--final", action="store_true", required=True,
                                 help="Acquire the checkpoint-scoped lock before final test evaluation")
    classification.add_argument("--force", action="store_true", help="Allow a repeated final evaluation and log it")
    prediction = phases.add_parser("saved_predictions", help="Save per-image probabilities from an existing checkpoint")
    prediction.add_argument("--config", type=Path, required=True)
    prediction.add_argument("--checkpoint", type=Path, required=True)
    prediction.add_argument("--final", action="store_true", required=True)
    prediction.add_argument("--force", action="store_true", help="Required to re-run inference after test metrics exist")
    bootstrap = phases.add_parser("bootstrap_predictions", help="Bootstrap saved per-image predictions without inference")
    bootstrap.add_argument("--predictions", type=Path, required=True)
    bootstrap.add_argument("--output-dir", type=Path, required=True)
    bootstrap.add_argument("--samples", type=int, default=2000)
    bootstrap.add_argument("--seed", type=int, default=42)
    shortcut = phases.add_parser("shortcut_audit", help="Run train/validation-only shortcut checks")
    shortcut.add_argument("--config", type=Path, required=True)
    shortcut.add_argument("--model-dir", type=Path, required=True)
    benchmark = phases.add_parser("efficientnet_benchmark", help="Time one EfficientNet-B0 train/validation epoch")
    benchmark.add_argument("--config", type=Path, required=True)
    benchmark.add_argument("--model-dir", type=Path, required=True)
    unet_timing = phases.add_parser("unet_cpu_timing", help="Time random-weight U-Net steps on synthetic CPU tensors")
    unet_timing.add_argument("--config", type=Path, required=True)
    unet_timing.add_argument("--images", type=int, default=385)
    unet_timing.add_argument("--validation-images", type=int, default=84)
    unet_timing.add_argument("--steps", type=int, default=3)
    add_annotation_arguments(phases)
    from .segmentation_cli import add_arguments

    add_arguments(phases)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.phase == "phase1b":
            from .phase1b import run_phase1b
            from .pixel_data import PixelSettings

            run_mode = "evidence" if args.evidence_only else "prepare" if args.prepare_commit else "final"
            return run_phase1b(args.config.resolve(), PixelSettings.load(args.config), run_mode)
        if args.phase == "phase1":
            return run_phase1(args.config.resolve(), Settings.load(args.config))
        if args.phase == "classification":
            from .classification import train_classification

            train_classification(args.config, final=args.final, force=args.force)
            return 0
        if args.phase == "saved_predictions":
            from .classification import save_checkpoint_predictions

            save_checkpoint_predictions(args.config, args.checkpoint, force=args.force)
            return 0
        if args.phase == "bootstrap_predictions":
            from .phase3_audit import bootstrap_saved_predictions

            result = bootstrap_saved_predictions(args.predictions.resolve(), args.output_dir.resolve(),
                                                 samples=args.samples, seed=args.seed)
            logging.info("Saved bootstrap intervals for %d predictions", result["images_per_resample"])
            return 0
        if args.phase == "shortcut_audit":
            from .phase3_audit import shortcut_audit

            result = shortcut_audit(args.config.resolve(), args.model_dir.resolve())
            logging.info("Shortcut audit numbers: %s", result)
            return 0
        if args.phase == "efficientnet_benchmark":
            from .phase3_audit import benchmark_efficientnet_epoch

            result = benchmark_efficientnet_epoch(args.config.resolve(), args.model_dir.resolve())
            logging.info("EfficientNet-B0 one-epoch benchmark: %s", result)
            return 0
        if args.phase == "unet_cpu_timing":
            from .phase3_audit import benchmark_unet_cpu
            from .classification import _load_config
            from .files import atomic_bytes
            import json

            result = benchmark_unet_cpu(images=args.images, validation_images=args.validation_images,
                                        measured_steps=args.steps)
            _, _, _, outputs = _load_config(args.config.resolve())
            target = outputs / "reports/unet_cpu_timing.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_bytes(target, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            logging.info("U-Net timing report saved to %s: %s", target, result["resolution_timings"])
            return 0
        if args.phase in {"train_segmentation", "evaluate_segmentation", "segmentation_cpu_timing",
                          "segmentation_overfit", "segmentation_ablation"}:
            from .segmentation_cli import dispatch

            return dispatch(args)
        return dispatch_annotation(args)
    except (KeyError, OSError, ValueError) as error:
        logging.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
