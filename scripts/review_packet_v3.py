"""Build and ingest a blinded, versioned Cyst review packet from train-only CTs.

Packet files contain original images only. Eight groups are reserved for a
single post-lock candidate evaluation; all 42 groups must be withheld from new
candidate fitting. Historical E0 exposure cannot be ruled out by this packet.
"""
from __future__ import annotations

import argparse
import base64
import csv
from datetime import date
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cyst_review_v3"
SCHEMA = "cyst-review-2"
SEED = 20261223
DEVELOPMENT = 34
RESERVED = 8


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def inventory() -> list[dict[str, object]]:
    rows = read_rows(ROOT / "project_data/metadata/splits.csv")
    candidates = [row for row in rows if row["class"] == "Cyst" and row["split"] == "train"
                  and row["is_duplicate_excluded"].lower() == "false"
                  and row.get("exclusion_reason", "none") == "none"]
    by_group: dict[str, list[dict[str, str]]] = {}
    for row in candidates:
        by_group.setdefault(row["group_id"], []).append(row)
    if len(by_group) < DEVELOPMENT + RESERVED:
        raise ValueError("Not enough eligible, group-distinct Cyst training images")
    import random
    rng = random.Random(SEED)
    selected_groups = sorted(by_group)
    rng.shuffle(selected_groups)
    chosen = []
    for group in selected_groups[:DEVELOPMENT + RESERVED]:
        options = sorted(by_group[group], key=lambda row: row["relative_path"])
        row = options[rng.randrange(len(options))]
        path = ROOT / "project_data" / row["relative_path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            width, height = image.size
        chosen.append({"image": row["relative_path"], "group": row["group_id"],
                       "width": width, "height": height, "sha256": digest(path),
                       "split": row["split"], "role": "development"})
    for row in chosen[DEVELOPMENT:]:
        row["role"] = "reserved"
    chosen.sort(key=lambda row: (row["role"], row["group"]))
    return chosen


def packet_key(records: list[dict[str, object]]) -> str:
    packed = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return digest_bytes(packed)


def build() -> Path:
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    key_path = out / "packet_key.json"
    if key_path.exists():
        key_records = json.loads(key_path.read_text(encoding="utf-8"))
    else:
        key_records = inventory()
        key_path.write_text(json.dumps(key_records, indent=2), encoding="utf-8")
    packet = packet_key(key_records)
    blind_dir = out / "blind"
    blind_dir.mkdir(exist_ok=True)
    frames = []
    for index, row in enumerate(key_records, 1):
        code = f"R{index:03d}"
        source = ROOT / "project_data" / str(row["image"])
        if digest(source) != row["sha256"]:
            raise ValueError(f"Frozen source image changed: {row['image']}")
        target = blind_dir / f"{code}.jpg"
        if target.exists() and digest(target) != row["sha256"]:
            raise ValueError(f"Blind image already differs: {code}")
        if not target.exists():
            shutil.copyfile(source, target)
        frames.append({"id": code, "width": row["width"], "height": row["height"],
                       "sha256": row["sha256"],
                       "src": "data:image/jpeg;base64," + base64.b64encode(target.read_bytes()).decode()})
    template = (Path(__file__).with_name("reference_reader.html")).read_text(encoding="utf-8")
    html = template.replace("__FRAMES__", json.dumps(frames)).replace("__PACK__", packet)
    (out / "CystReview.html").write_text(html, encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "schema": SCHEMA, "packet": packet, "seed": SEED,
        "development_cases": DEVELOPMENT, "reserved_cases": RESERVED,
        "groups_are_disjoint": True, "source_split": "frozen project train only",
        "sealed_test_accessed": False, "e0_prior_exposure": "unknown; do not call this independent E0 evaluation",
        "candidate_training_rule": "withhold all 42 selected groups from any new candidate training",
        "medical_verification": "not established by packet generation",
    }, indent=2), encoding="utf-8")
    guide = (ROOT / "REVIEWER_START.txt").read_text(encoding="utf-8")
    note = ("Packet v3: 34 development and 8 reserved Cyst cases from the frozen project training split. "
            "Do not show AI masks or predictions. The reserved cases are for one final comparison after "
            "candidate settings are locked. They are not proven independent of historical E0 training. "
            "All 42 groups must be withheld from new candidate fitting. Reviewer credentials/provenance "
            "must be real; the application cannot verify qualifications.\n")
    archive = out / "CystReview-v3.zip"
    temp = out / ".CystReview-v3.tmp.zip"
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        z.write(out / "CystReview.html", "CystReview.html")
        z.writestr("READ_ME.txt", guide + "\n" + note)
    if archive.exists() and digest(archive) != digest(temp):
        raise FileExistsError("Existing review package differs; preserve it before replacing")
    if not archive.exists():
        temp.replace(archive)
    else:
        temp.unlink()
    print(json.dumps({"package": str(archive), "sha256": digest(archive), "packet": packet,
                      "development": DEVELOPMENT, "reserved": RESERVED}, indent=2))
    return archive


def strict_json(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return data
    obj = json.loads(raw, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Invalid number")))
    if type(obj) is not dict:
        raise ValueError("Expected review object")
    return obj, raw


def ingest(path: Path, version: str) -> Path:
    if not re.fullmatch(r"v[1-9][0-9]*", version):
        raise ValueError("Version must be v1, v2, ...")
    key_records = json.loads((OUT / "packet_key.json").read_text(encoding="utf-8"))
    expected_packet = packet_key(key_records)
    obj, raw = strict_json(path)
    required = {"schema", "packet", "final", "reviewer", "role", "date", "independent", "cases"}
    if set(obj) != required or obj["schema"] != SCHEMA or obj["packet"] != expected_packet:
        raise ValueError("Submission fields/schema/packet mismatch")
    if obj["final"] is not True or obj["independent"] is not True:
        raise ValueError("A completed, independently read submission is required")
    for field in ("reviewer", "role", "date"):
        if not isinstance(obj[field], str) or not obj[field].strip():
            raise ValueError(f"Missing reviewer {field}")
    reviewed = date.fromisoformat(obj["date"])
    if reviewed.isoformat() != obj["date"] or reviewed > date.today():
        raise ValueError("Invalid reviewer date")
    cases = obj["cases"]
    expected_ids = {f"R{i:03d}" for i in range(1, len(key_records) + 1)}
    if type(cases) is not dict or set(cases) != expected_ids:
        raise ValueError("Case identifiers differ from frozen packet")
    from scripts.reference_review import validate_case
    import cv2
    stage_root = OUT / "releases"
    stage_root.mkdir(exist_ok=True)
    destination = stage_root / version
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=stage_root) as temp_dir:
        staged = Path(temp_dir) / version
        staged.mkdir()
        completed = 0
        for role in ("development", "reserved"):
            folder = staged / role
            folder.mkdir()
            responses = {}
            for index, meta in enumerate(key_records, 1):
                if meta["role"] != role:
                    continue
                code = f"R{index:03d}"
                response = cases[code]
                if (response.get("sha256") != meta["sha256"] or response.get("width") != meta["width"]
                        or response.get("height") != meta["height"]):
                    raise ValueError(f"{code}: image identity or geometry mismatch")
                status = response.get("status")
                if status == "pending":
                    if response.get("lesions") != [] or response.get("ambiguous") or response.get("notes"):
                        raise ValueError(f"{code}: unfinished pending response")
                    continue
                normalized = {**response, "role": role}
                mask = validate_case(normalized, {**meta, "role": role})
                saved = dict(status=status, ambiguous=response["ambiguous"], notes=response["notes"],
                             lesions=response["lesions"], width=meta["width"], height=meta["height"],
                             sha256=meta["sha256"])
                completed += 1
                if mask is not None:
                    mask_path = folder / f"{code}.png"
                    if not cv2.imwrite(str(mask_path), mask):
                        raise OSError(f"Could not write {mask_path}")
                    saved["mask_sha256"] = digest(mask_path)
                responses[code] = saved
            (folder / "annotations.json").write_text(json.dumps({
                "version": version, "partition": role, "verification": "submitted_not_credential_verified",
                "submitted_sha256": digest_bytes(raw), "reviewer": obj["reviewer"], "role": obj["role"],
                "date": obj["date"], "independent": True, "responses": responses,
            }, indent=2), encoding="utf-8")
        if completed == 0:
            raise ValueError("No submission content")
        staged.rename(destination)
    print(f"Imported submitted review as {destination}; credentials were not independently verified.")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build")
    submit = commands.add_parser("import")
    submit.add_argument("file", type=Path)
    submit.add_argument("version")
    args = parser.parse_args()
    if args.command == "build":
        build()
    else:
        ingest(args.file, args.version)


if __name__ == "__main__":
    main()
