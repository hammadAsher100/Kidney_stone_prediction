"""Package only the cohort images and preprocessing needed for classifier training."""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import yaml

from common import file_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, help="Hashed frozen train/validation source manifest")
    p.add_argument("--config", type=Path, default=Path("app/config.yaml"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    params = yaml.safe_load(args.config.read_text(encoding="utf-8"))["app"]["preprocessing"]
    manifest = args.manifest or args.data / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if args.out.exists():
        p.error("Bundle already exists")
    with zipfile.ZipFile(args.out, "x", allowZip64=True) as archive:
        archive.write(manifest, "classifier_data/manifest.csv", compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("preprocessing.json", json.dumps(params))
        archive.write(Path(__file__).parent / "target600_classify.py", "target600_classify.py")
        for row in rows:
            if row["split"] not in ("train", "val"):
                raise ValueError("Unexpected split")
            source = args.data / row["image"]
            if file_sha256(source) != row["image_sha256"]:
                raise ValueError("Image hash mismatch")
            archive.write(source, "classifier_data/" + row["image"])
    print("Classifier bundle:", args.out, "SHA256", file_sha256(args.out))


if __name__ == "__main__":
    main()
