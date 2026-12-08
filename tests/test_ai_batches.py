"""Verify batch eligibility, bytes, index integrity, and immutable reruns."""

import csv
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from kidney_ct.ai_batches import make_ai_batches
from kidney_ct.annotation_data import AnnotationSettings, read_rows
from kidney_ct.files import write_csv


@pytest.fixture
def batch_settings(tmp_path: Path) -> AnnotationSettings:
    config = Path(__file__).resolve().parents[1] / "configs/config.yaml"
    settings = replace(AnnotationSettings.load(config), data=tmp_path / "data", outputs=tmp_path / "outputs")
    cohort, assignments, reviews, manifest, references = [], [], [], [], []
    for category in ("Normal", "Cyst", "Tumor", "Stone"):
        for index in range(1, 13):
            name = f"images/{category}/{category.lower()}_{index:05d}.jpg"
            split = "test" if index <= 8 else "val" if index <= 10 else "train"
            item = {"image": name, "class": category, "split": split, "cohort_round": "1"}
            cohort.append(item)
            assignments.append({**item, "annotator": "one", "corrector": "one", "checker": "two"})
            if category != "Normal" and index == 1:
                references.append(item)
            status = {2: "human_corrected", 3: "approved", 4: "redo"}.get(index, "pending")
            reviews.append({"image": name, "status": status, "correction_sha256": "prior" if index == 4 else "",
                            "approved_mask_sha256": ""})
            source = settings.data / name
            source.parent.mkdir(parents=True, exist_ok=True)
            content = name.encode("utf-8") * 25
            source.write_bytes(content)
            manifest.append({"new_relative_path": name, "class": category,
                             "sha256": hashlib.sha256(content).hexdigest()})
    for filename, rows in (("annotation_set", cohort), ("assignments", assignments), ("reference_set", references),
                           ("annotation_log", reviews), ("copy_manifest", manifest)):
        write_csv(settings.metadata / f"{filename}.csv", rows[0].keys(), rows)
    return settings


@pytest.fixture(autouse=True)
def schema_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kidney_ct.ai_batches._schema", lambda *_: json.dumps(
        {"version": "5.8.1", "imageData": None, "shapes": [{}]},
    ).encode())


def test_batches_exclude_protected_images_and_match_index(batch_settings: AnnotationSettings) -> None:
    settings = batch_settings
    output = settings.outputs / "ai_batches"
    rows = make_ai_batches(settings, 2, 25)
    assert rows[0]["batch"] == "batch_00_pilot"
    assert rows[0]["n_images"] == "10"
    assert read_rows(output / "batches_index.csv") == rows

    prior = {}
    seen = set()
    for row in rows:
        path = output / f"{row['batch']}.zip"
        content = path.read_bytes()
        prior[path] = content
        assert str(len(content)) == row["size_bytes"]
        assert hashlib.sha256(content).hexdigest() == row["zip_sha256"]
        with ZipFile(path) as archive:
            cohort = list(csv.DictReader(StringIO(archive.read("cohort.csv").decode())))
            assert len(cohort) == int(row["n_images"])
            assert {r["split"] for r in cohort} == {row["split"]}
            if row["class"] != "Mixed":
                assert {r["class"] for r in cohort} == {row["class"]}
                assert len(cohort) <= 2
            else:
                assert {c: sum(r["class"] == c for r in cohort) for c in ("Stone", "Cyst", "Tumor")} == {
                    "Stone": 4, "Cyst": 3, "Tumor": 3,
                }
            assert set(archive.namelist()) == {"cohort.csv", "schema_example.json"} | {
                f"images/{r['stem']}.jpg" for r in cohort
            }
            for item in cohort:
                stem = item["stem"]
                assert stem not in seen
                assert item["class"] != "Normal"
                assert int(stem.split("_")[1]) not in (1, 2, 3, 4)
                seen.add(stem)
                name = f"{stem}.jpg"
                assert archive.read(f"images/{name}") == (settings.data / "images" / item["class"] / name).read_bytes()
    assert len(seen) == 24
    assert [r["split"] for r in rows] == sorted((r["split"] for r in rows), key=("test", "val", "train").index)
    assert make_ai_batches(settings, 999, 25) == rows
    assert all(path.read_bytes() == before for path, before in prior.items())


def test_size_cap_splits_batches_including_pilot(batch_settings: AnnotationSettings) -> None:
    rows = make_ai_batches(batch_settings, 40, 0.003)
    pilot = [r for r in rows if r["batch"].startswith("batch_00_pilot")]
    assert len(pilot) > 1
    assert sum(int(r["n_images"]) for r in pilot) == 10
    assert sum(int(r["n_images"]) for r in rows) == 24
    assert all(int(r["size_bytes"]) <= 3000 for r in rows)
    assert make_ai_batches(batch_settings, 40, 0.003) == rows


def test_manifest_mismatch_blocks_publication(batch_settings: AnnotationSettings) -> None:
    image = batch_settings.data / "images/Stone/stone_00005.jpg"
    image.write_bytes(b"changed after copying")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        make_ai_batches(batch_settings, 40, 25)
    assert not list((batch_settings.outputs / "ai_batches").glob("*.zip"))
