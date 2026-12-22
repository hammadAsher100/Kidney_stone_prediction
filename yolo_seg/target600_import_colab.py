"""Verify and extract a returned Colab study without overwriting local artifacts."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
from PIL import Image
import yaml

from common import CLASSES, file_sha256, image_info, new_output, read_json, write_json
from target600_data import csv_rows, load_reference


def import_study(bundle: Path, checksum: str, destination: Path, seed: Path, data: Path) -> None:
    if file_sha256(bundle) != checksum.lower():
        raise ValueError("Returned bundle checksum differs")
    out = new_output(destination, [bundle])
    with zipfile.ZipFile(bundle) as archive:
        for name in archive.namelist():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe archive member: {name}")
        archive.extractall(out)
    from target600_repair_geometry import repair
    repair(out / "expanded", seed, data)
    verify_study(out, checksum)


def verify_study(out: Path, checksum: str) -> None:
    expanded = out / "expanded"
    rows = csv_rows(expanded / "manifest.csv")
    seen, groups = set(), {"train": set(), "val": set()}
    for row in rows:
        if row["split"] not in groups or row["pixel_sha256"] in seen:
            raise ValueError("Duplicate pixels or invalid split")
        seen.add(row["pixel_sha256"])
        groups[row["split"]].add(row["group_id"])
        image = expanded / row["image"]
        _, _, file_hash, pixel_hash = image_info(image)
        if (file_hash, pixel_hash) != (row["image_sha256"], row["pixel_sha256"]):
            raise ValueError(f"Image hash mismatch: {row['source']}")
        mask, _, _ = load_reference(image, expanded / row["mask"], expanded / row["annotation"], row["class"])
        if not (expanded / row["overlay"]).is_file():
            raise ValueError(f"Missing overlay: {row['source']}")
        if row["class"] != "Normal" and not np.any(mask):
            raise ValueError(f"Empty abnormal mask: {row['source']}")
    if groups["train"] & groups["val"]:
        raise ValueError("Training and validation groups overlap")
    for name in ("seed", "expanded"):
        run = out / "runs" / name
        summary = read_json(run / "run_summary.json")
        if file_sha256(run / "weights/best.pt") != summary["best_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
    config = yaml.safe_load((expanded / "data.yaml").read_text(encoding="utf-8"))
    config["path"] = str(expanded.resolve())
    (expanded / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    counts = Counter((r["split"], r["class"]) for r in rows)
    write_json(out / "import_verification.json", {"bundle_sha256": checksum, "image_count": len(rows),
               "counts": {s: {c: counts[s,c] for c in CLASSES} for s in groups},
               "image_hashes_verified": True, "checkpoint_hashes_verified": True,
               "group_overlap": False, "medical_verification": False})
    print(f"Verified {len(rows)} images and both checkpoints in {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify-existing", action="store_true", help="Verify an already extracted and repaired copy")
    p.add_argument("--seed", type=Path, default=Path(__file__).parent / "target_600/seed")
    p.add_argument("--project-data", type=Path, default=Path("project_data"))
    args = p.parse_args()
    try:
        if args.verify_existing:
            if file_sha256(args.bundle) != args.sha256.lower():
                raise ValueError("Returned bundle checksum differs")
            verify_study(args.out.resolve(), args.sha256)
        else:
            import_study(args.bundle, args.sha256, args.out, args.seed, args.project_data)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
