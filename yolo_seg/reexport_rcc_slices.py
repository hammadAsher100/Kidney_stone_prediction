"""Create a new RCC-AID 2D export with corrected radiological slice orientation.

The source cohort is read-only. Existing canonical NIfTI volumes are reused;
the corrected axial rendering and identically transformed labels are written to
a new output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rcc_aid_external import audit_project_overlap, export_slices, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--project-data", type=Path, default=Path("project_data"))
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    source_manifest = source / "manifest.csv"
    if not source_manifest.is_file():
        raise FileNotFoundError(source_manifest)
    with source_manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    out.mkdir(parents=True, exist_ok=True)
    existing_manifest = out / "manifest.csv"
    existing_slices = out / "slice_manifest.csv"
    if existing_slices.exists():
        if not existing_manifest.exists() or sha256(existing_manifest) != sha256(source_manifest):
            raise ValueError("Existing output is not a matching resumable export")
        with existing_slices.open(encoding="utf-8-sig", newline="") as stream:
            old_rows = list(csv.DictReader(stream))
        if not old_rows:
            raise ValueError("Existing slice manifest is empty")
        exports = {split: {"slices": 0, "cyst_positive": 0, "tumor_positive": 0,
                           "cyst_pixels": 0, "tumor_pixels": 0}
                    for split in ("train", "external_validation")}
        for row in old_rows:
            with Image.open(out / row["mask"]) as handle:
                mask = np.asarray(handle.convert("L"))
            cyst_pixels = int(np.count_nonzero(mask == 1))
            tumor_pixels = int(np.count_nonzero(mask == 2))
            summary = exports[row["split"]]
            summary["slices"] += 1
            summary["cyst_positive"] += int(cyst_pixels > 0)
            summary["tumor_positive"] += int(tumor_pixels > 0)
            summary["cyst_pixels"] += cyst_pixels
            summary["tumor_pixels"] += tumor_pixels
    else:
        if any(out.iterdir()):
            raise FileExistsError(f"Refusing to overwrite partial output: {out}")
        shutil.copy2(source_manifest, existing_manifest)
        exports = export_slices(rows, out, input_root=source)
    leakage = audit_project_overlap(out, args.project_data.resolve())
    report = {
        "source_cohort": str(source),
        "source_manifest_sha256": sha256(source_manifest),
        "slice_exports": exports,
        "cross_source_similarity": leakage,
        "orientation": "canonical RAS axial; transpose and reverse R/A axes; anterior top; patient right display-left",
        "sealed_project_test_accessed": False,
        "source_masks_modified": False,
    }
    (out / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
