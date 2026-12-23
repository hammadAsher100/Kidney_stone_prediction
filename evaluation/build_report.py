"""Combine saved validation summaries into a concise, reproducible Markdown report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", type=Path, help="Classifier validation metrics JSON.")
    parser.add_argument("--specialists", type=Path, help="Specialist internal holdout metrics JSON.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite report: {args.out}")
    if not args.classifier and not args.specialists:
        parser.error("Provide --classifier and/or --specialists.")

    lines = ["# Model evaluation summary", "", "Generated from the supplied metric JSON files.", ""]
    if args.classifier:
        report = load(args.classifier)
        if report.get("split") != "val":
            raise ValueError("Classifier report must be validation-only.")
        lines += ["## Classifier", "", f"- Split: `{report['split']}` ({report['n_images']} images)",
                  f"- Accuracy: {report['accuracy']:.4f}",
                  f"- Macro precision: {report['macro_precision']:.4f}",
                  f"- Macro recall: {report['macro_recall']:.4f}",
                  f"- Macro F1: {report['macro_f1']:.4f}", ""]
        lines += ["| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
        for name, metrics in report["per_class"].items():
            lines.append(f"| {name} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | "
                         f"{metrics['f1']:.4f} | {metrics['support']} |")
        lines.append("")
    if args.specialists:
        report = load(args.specialists)
        if report.get("frozen_test_partition_read") is not False:
            raise ValueError("Specialist report does not certify frozen-test isolation.")
        lines += ["## Segmentation specialists", "",
                  "Internal holdout images are drawn only from the prior frozen training split.", "",
                  "| Class | Images | Dice | IoU | Precision | Sensitivity | Small-mask Dice |", "|---|---:|---:|---:|---:|---:|---:|"]
        for name, metrics in report["metrics"].items():
            small = metrics["small_reference_mean_dice"]
            small_text = "not applicable" if small is None else f"{small:.4f}"
            lines.append(f"| {name} | {metrics['n_images']} | {metrics['mean_per_image_dice']:.4f} | "
                         f"{metrics['mean_per_image_iou']:.4f} | {metrics['mean_per_image_precision']:.4f} | "
                         f"{metrics['mean_per_image_sensitivity']:.4f} | {small_text} |")
        lines += ["", "Reference masks are automatic or source-derived and are not independent medical ground truth.", ""]
    lines += ["## Interpretation", "",
              "These values measure model agreement with the supplied labels. They do not establish clinical accuracy. "
              "Patient identifiers are unavailable, so patient-level independence cannot be demonstrated. "
              "The final frozen test partition is intentionally not evaluated by these scripts.", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
