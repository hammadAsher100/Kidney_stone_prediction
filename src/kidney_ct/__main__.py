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
    add_annotation_arguments(phases)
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

            train_classification(args.config)
            return 0
        return dispatch_annotation(args)
    except (KeyError, OSError, ValueError) as error:
        logging.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
