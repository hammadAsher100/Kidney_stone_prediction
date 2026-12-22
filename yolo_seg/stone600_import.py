"""Import a verified private study without changing the original cohort."""
import argparse
from pathlib import Path
import shutil
import zipfile

from common import file_sha256, image_info, read_json, write_json
from convert_labelme_to_yolo import read_manifest
from target600_data import csv_rows, load_reference
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "base", "split", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output must be new")
    frozen = read_manifest(args.split, True)
    base = csv_rows(args.base/"manifest.csv")
    known = {r["source"] for r in base}
    pixels = {r["pixel_sha256"] for r in base}
    args.out.mkdir(parents=True)
    imported = args.out/"imported"
    imported.mkdir()
    with zipfile.ZipFile(args.bundle) as archive:
        for member in archive.namelist():
            if not (imported/member).resolve().is_relative_to(imported.resolve()):
                raise ValueError("Unsafe archive path")
        archive.extractall(imported)
    cohort = args.out/"cohort"
    shutil.copytree(args.base, cohort)
    shutil.copytree(imported/"cohort", cohort, dirs_exist_ok=True)
    rows = csv_rows(cohort/"manifest.csv")
    if rows[:len(base)] != base:
        raise ValueError("Historical records changed")
    for row in rows[len(base):]:
        key = row["source"]
        meta = frozen.get(key.removeprefix("images/"))
        if (not meta or meta["split"] != "train" or row["split"] != "train"
                or meta["group_id"] != row["group_id"] or meta["class"] != row["class"]
                or meta.get("is_duplicate_excluded") != "false"
                or meta.get("exclusion_reason", "none") not in ("none", "")
                or key in known or row["pixel_sha256"] in pixels):
            raise ValueError("Ineligible or duplicate new record: "+key)
        _, _, file_hash, pixel_hash = image_info(cohort/row["image"])
        if file_hash != row["image_sha256"] or pixel_hash != row["pixel_sha256"]:
            raise ValueError("Image checksum mismatch: "+key)
        load_reference(cohort/row["image"], cohort/row["mask"], cohort/row["annotation"], row["class"])
        if not (cohort/row["overlay"]).is_file():
            raise ValueError("Missing overlay: "+key)
        known.add(key)
        pixels.add(pixel_hash)
    (cohort/"data.yaml").write_text(yaml.safe_dump(
        {"path": str(cohort.resolve()), "train": "train/images", "val": "val/images",
         "names": {0:"Normal",1:"Cyst",2:"Tumor",3:"Stone"}}, sort_keys=False), encoding="utf-8")
    write_json(args.out/"import_verification.json", {"bundle_sha256": file_sha256(args.bundle),
               "split_sha256": file_sha256(args.split), "new_records_verified": len(rows)-len(base),
               "medical_verification": False, "sealed_test_used": False,
               "counts": read_json(cohort/"summary.json")["counts"]})
    print("Verified", len(rows)-len(base), "new records in", cohort)


if __name__ == "__main__":
    main()
