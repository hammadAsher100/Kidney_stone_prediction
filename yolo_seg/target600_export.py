"""Create a portable Colab bundle containing permitted training and validation data only."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from common import file_sha256
from convert_labelme_to_yolo import read_manifest
from target600_data import csv_rows

SCRIPTS = ("common.py", "convert_labelme_to_yolo.py", "train_yolo_seg.py", "target600_data.py",
           "target600_propose.py", "target600_assemble.py", "target600_evaluate.py", "target600_pipeline.py")


def export(seed: Path, data: Path, destination: Path) -> None:
    seed, data, destination = seed.resolve(), data.resolve(), destination.resolve()
    if destination.exists() or destination.is_relative_to(seed) or destination.is_relative_to(data):
        raise ValueError("Bundle must be a new file outside the source trees")
    split = data / "metadata/splits.csv"
    import json
    if file_sha256(split) != json.loads((seed / "summary.json").read_text(encoding="utf-8"))["split_sha256"]:
        raise ValueError("Frozen split metadata changed")
    frozen = read_manifest(split, True)
    pool = csv_rows(seed / "pool.csv")
    files = []
    for row in pool:
        key = row["source"]
        meta = frozen.get(key.removeprefix("images/"))
        path = (data / key).resolve()
        if (not key.startswith("images/") or not path.is_relative_to(data / "images") or not meta
                or meta["split"] != "train" or meta["group_id"] != row["group_id"]
                or meta["class"] != row["class"] or meta.get("is_duplicate_excluded", "false") == "true"
                or meta.get("exclusion_reason", "none") not in ("none", "")):
            raise ValueError(f"Ineligible pool entry: {key}")
        if not path.is_file():
            raise ValueError(f"Missing training image: {key}")
        files.append((path, "project_data/" + key))
    scripts = Path(__file__).resolve().parent
    files.extend((scripts / name, "yolo_seg/" + name) for name in SCRIPTS)
    files.append((scripts / "weights/yolo11n-seg.pt", "yolo_seg/weights/yolo11n-seg.pt"))
    files.append((split, "project_data/metadata/splits.csv"))
    pool_keys = {r["source"] for r in pool}
    qc_file, log_file = data / "metadata/qc_flags.csv", data / "metadata/annotation_log.csv"
    metadata = {}
    if qc_file.is_file() and log_file.is_file():
        qc_rows = [r for r in csv_rows(qc_file) if r.get("split") == "train" and r["image"] in pool_keys
                   and r.get("exclude_from_training") == "false" and not r.get("flags")]
        qc_keys = {r["image"] for r in qc_rows}
        log_rows = [r for r in csv_rows(log_file) if r["image"] in qc_keys and r.get("status") == "annotated"]
        for name, rows in (("qc_flags.csv", qc_rows), ("annotation_log.csv", log_rows)):
            if rows:
                buffer = io.StringIO(newline="")
                writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
                metadata["project_data/metadata/" + name] = buffer.getvalue()
        for row in qc_rows:
            key = row["image"]
            cls, stem = row["class"], Path(key).stem
            for folder, ext in (("masks", ".png"), ("annotations", ".json")):
                relative = Path(folder) / cls / (stem + ext)
                if (data / relative).is_file():
                    files.append((data / relative, "project_data/" + relative.as_posix()))
    for path in seed.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".json", ".csv", ".txt", ".yaml"}:
            files.append((path, "yolo_seg/target_600/seed/" + path.relative_to(seed).as_posix()))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x", allowZip64=True) as archive:
        for name, content in metadata.items():
            archive.writestr(name, content, compress_type=ZIP_DEFLATED)
        for path, name in files:
            mode = ZIP_STORED if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".pt"} else ZIP_DEFLATED
            archive.write(path, name, compress_type=mode)
    print(f"Wrote {len(files)} files to {destination}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=Path, default=Path(__file__).parent / "target_600/seed")
    p.add_argument("--project-data", type=Path, default=Path("project_data"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    try:
        export(args.seed, args.project_data, args.out)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
