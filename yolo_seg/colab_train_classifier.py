"""Colab CLI entry point for the 3,000-draw-per-class classifier experiment."""
from __future__ import annotations

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

BUNDLE = Path("/content/classifier_3000_bundle_v1.zip")
EXPECTED_SHA256 = "a3db8fb527039641fbcf53836373f8fd579fba56233bf69e0c0fc61ac20b7b18"
ROOT = Path("/content/classifier_3000_v1")


def main():
    digest = hashlib.sha256()
    with BUNDLE.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != EXPECTED_SHA256:
        raise ValueError("Uploaded classifier bundle SHA-256 mismatch")
    ROOT.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(BUNDLE) as archive:
        archive.extractall(ROOT)
    command = [sys.executable, str(ROOT / "target600_classify.py"),
               "--data", str(ROOT / "classifier_data"),
               "--manifest", str(ROOT / "classifier_data/manifest.csv"),
               "--preprocessing", str(ROOT / "preprocessing.json"),
               "--out", str(ROOT / "run"), "--device", "cuda",
               "--epochs", "12", "--batch", "32"]
    print("Starting four-class ResNet18 fine-tune with 3,000 draws per class and epoch",
          flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
