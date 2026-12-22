"""Download one pinned KSSD2025 Kaggle release without exposing credentials."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import requests

DATASET = "murillobouzon/kssd2025-kidney-stone-segmentation-dataset"
VERSION = 1
EXPECTED_PAIRS = 838


def download(destination: Path, credential_file: Path | None = None) -> dict:
    credential_file = credential_file or Path.home() / ".kaggle" / "kaggle.json"
    if not credential_file.is_file():
        raise FileNotFoundError(f"Kaggle credentials were not found at {credential_file}")
    credentials = json.loads(credential_file.read_text(encoding="utf-8"))
    username, key = credentials.get("username"), credentials.get("key")
    if not isinstance(username, str) or not isinstance(key, str) or not username or not key:
        raise ValueError("Kaggle credential file is missing username/key fields")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    url = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}?datasetVersionNumber={VERSION}"
    hasher = hashlib.sha256()
    total = 0
    with requests.get(url, auth=(username, key), stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for block in response.iter_content(1024 * 1024):
                if block:
                    output.write(block)
                    hasher.update(block)
                    total += len(block)
    try:
        with zipfile.ZipFile(temporary) as archive:
            names = set(archive.namelist())
            images = [name for name in names if name.startswith("data/image/") and name.lower().endswith(".tif")]
            if len(images) != EXPECTED_PAIRS or any(
                f"data/label/{Path(name).name}" not in names for name in images
            ):
                raise ValueError(f"Archive index has {len(images)} matched pairs; expected {EXPECTED_PAIRS}")
    except (zipfile.BadZipFile, OSError, ValueError):
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(destination)
    return {"dataset": DATASET, "version": VERSION, "bytes": total,
            "sha256": hasher.hexdigest(), "credential_file_used": str(credential_file),
            "license_note": "Kaggle metadata reports Unknown; dataset description says datafiles © Nazmul Islam. See paper/license notes before redistribution."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/stone_two_stage/kssd2025_v1.zip"))
    parser.add_argument("--credentials", type=Path)
    args = parser.parse_args()
    print(json.dumps(download(args.out, args.credentials), indent=2))


if __name__ == "__main__":
    main()
