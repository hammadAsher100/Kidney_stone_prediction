"""Exercise external proposal import, numeric arrays, override provenance and reruns."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from kidney_ct.annotation_data import AnnotationItem, PROPOSAL_LESION_COLUMNS, REVIEW_COLUMNS, load_ledger, read_rows
from kidney_ct.external_proposals import import_external_proposals
from kidney_ct.files import digest, write_csv


LOG_FIELDS = ("stem", "class", "split", "n_lesions", "confidence", "method",
              "polygon_area_fraction", "inside_vs_ring_contrast", "solidity", "notes", "proposal_tool", "proposal_date")


def _returned_zip(settings, batch: str, item, *, malformed: bool = False, tool: str = "model picker name unavailable",
                  with_candidates: bool = True) -> Path:
    output = settings.outputs / "ai_batches"
    output.mkdir(parents=True, exist_ok=True)
    batch_path = output / f"{batch}.zip"
    with ZipFile(batch_path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("cohort.csv", f"stem,class,split\n{Path(item.image).stem},{item.category},{item.split}\n")
        archive.writestr("schema_example.json", "{}")
        archive.writestr(f"images/{Path(item.image).name}", b"image fixture")
    write_csv(output / "batches_index.csv",
              ("batch", "class", "split", "n_images", "zip_sha256", "size_bytes"),
              [{"batch": batch, "class": item.category, "split": item.split, "n_images": 1,
                "zip_sha256": digest(batch_path), "size_bytes": batch_path.stat().st_size}])
    archive_path = settings.outputs / "returned.zip"
    log = dict(stem=Path(item.image).stem, **{"class": item.category, "split": item.split},
               n_lesions="1", confidence="0.8", method="polygon", polygon_area_fraction="[0.002062,0.000126]" if malformed else "[0.002062]",
               inside_vs_ring_contrast="[0.14]", solidity="[0.83]", notes="", proposal_tool=tool,
               proposal_date="2026-12-06")
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=LOG_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerow(log)
    document = {"version": "5.8.1", "flags": {}, "shapes": [
        {"label": item.category.lower(), "points": [[7, 7], [25, 7], [25, 22], [7, 22]],
         "group_id": None, "description": "", "shape_type": "polygon", "flags": {}, "mask": None}
    ], "imagePath": Path(item.image).name, "imageData": None, "imageHeight": item.height, "imageWidth": item.width}
    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("return/proposals_log.csv", buffer.getvalue())
        archive.writestr(f"return/annotations/{item.category}/{Path(item.image).stem}.json",
                         json.dumps(document))
        if with_candidates:
            archive.writestr("return/candidates.csv",
                             f"stem,rank,score\n{Path(item.image).stem},2,0.4\n")
    return archive_path


def test_external_proposal_lists_override_candidates_and_rerun(cohort, caplog, monkeypatch) -> None:
    settings, items, _ = cohort
    settings = cohort[0]
    blinded = {Path(row["image"]).stem for row in read_rows(settings.metadata / "reference_set.csv")}
    item = next(row for row in items if row.category == "Cyst" and row.split == "train"
                and Path(row.image).stem not in blinded)
    archive = _returned_zip(settings, "batch_07_train_cyst", item)
    from kidney_ct import annotation_review

    real_build_masks = annotation_review.build_masks
    validations = []

    def checked_build_masks(*args, **kwargs):
        validations.append(kwargs.get("selection"))
        return real_build_masks(*args, **kwargs)

    monkeypatch.setattr(annotation_review, "build_masks", checked_build_masks)
    with caplog.at_level("INFO"):
        assert import_external_proposals(settings, archive, "batch_07_train_cyst",
                                         "Demo Proposer") == 1
    assert "used --proposal-tool-override" in caplog.text
    log = next(row for row in read_rows(settings.metadata / "annotation_log.csv") if row["image"] == item.image)
    assert log["proposal_tool"] == "Demo Proposer"
    assert log["proposal_source"] == "external"
    assert log["status"] == "ai_proposed"
    assert validations == [{item.image}]
    assert json.loads(log["polygon_area_fraction"]) == [0.002062]
    assert json.loads(log["inside_vs_ring_contrast"]) == [0.14]
    assert json.loads(log["solidity"]) == [0.83]
    candidates = read_rows(settings.metadata / "proposal_candidates.csv")
    assert candidates == [{"stem": Path(item.image).stem, "proposal_tool": "Demo Proposer", "rank": "2", "score": "0.4"}]
    paths = (item.artifact(settings.data, "annotations", ".json"),
             item.artifact(settings.data, "ai_proposals", ".json"),
             settings.metadata / "annotation_log.csv",
             settings.metadata / "proposal_candidates.csv")
    before = [path.read_bytes() for path in paths]
    assert import_external_proposals(settings, archive, "batch_07_train_cyst", "Demo Proposer") == 0
    assert [path.read_bytes() for path in paths] == before


def _unselected_item(settings, *, reference: bool) -> AnnotationItem:
    source = read_rows(settings.metadata / ("reference_set.csv" if reference else "annotation_set.csv"))
    selected = {row["image"] for row in source}
    from kidney_ct.annotation_data import load_cohorts

    cohort, references = load_cohorts(settings)
    pool = references if reference else cohort
    return pool[0]


def test_external_proposals_reject_blinded_reference_stems(cohort) -> None:
    settings, _, _ = cohort
    item = _unselected_item(settings, reference=True)
    archive = _returned_zip(settings, "batch_07_test_cyst", item)
    with pytest.raises(ValueError, match="blinded-reference"):
        import_external_proposals(settings, archive, "batch_07_test_cyst", "Demo Proposer")


def test_external_proposals_reject_stems_outside_annotation_set(cohort) -> None:
    settings, items, _ = cohort
    selected = {row["image"] for row in read_rows(settings.metadata / "annotation_set.csv")}
    all_splits = read_rows(settings.metadata / "splits.csv")
    manifest = {row["new_relative_path"]: row for row in read_rows(settings.metadata / "copy_manifest.csv")}
    row = next(row for row in all_splits if row["relative_path"] not in selected
               and row["class"] == "Cyst" and row["is_duplicate_excluded"] == "false")
    item = AnnotationItem(row["relative_path"], row["class"], row["split"], row["group_id"],
                          int(manifest[row["relative_path"]]["width"]),
                          int(manifest[row["relative_path"]]["height"]), items[0].split_sha256)
    archive = _returned_zip(settings, "batch_07_train_cyst", item)
    with pytest.raises(ValueError, match="not in annotation_set.csv"):
        import_external_proposals(settings, archive, "batch_07_train_cyst", "Demo Proposer")


@pytest.mark.parametrize("status", ["human_corrected", "approved"])
def test_external_import_never_overwrites_human_evidence(cohort, status) -> None:
    settings, items, _ = cohort
    item = next(row for row in items if row.category == "Cyst" and row.split == "train")
    archive = _returned_zip(settings, "batch_07_train_cyst", item)
    annotation = item.artifact(settings.data, "annotations", ".json")
    annotation.parent.mkdir(parents=True, exist_ok=True)
    annotation.write_text("human annotation evidence", encoding="utf-8")
    rows = read_rows(settings.metadata / "annotation_log.csv")
    for row in rows:
        if row["image"] == item.image:
            row["status"] = status
            row["correction_sha256"] = "human-correction-recorded"
    write_csv(settings.metadata / "annotation_log.csv", REVIEW_COLUMNS, rows)
    before = annotation.read_bytes()
    with pytest.raises(ValueError, match="refusing to overwrite"):
        import_external_proposals(settings, archive, "batch_07_train_cyst", "Demo Proposer")
    assert annotation.read_bytes() == before
    log = next(row for row in read_rows(settings.metadata / "annotation_log.csv") if row["image"] == item.image)
    assert log["status"] == status


def test_malformed_per_lesion_array_names_stem_and_writes_nothing(cohort) -> None:
    settings, items, _ = cohort
    settings = cohort[0]
    blinded = {Path(row["image"]).stem for row in read_rows(settings.metadata / "reference_set.csv")}
    item = next(row for row in items if row.category == "Cyst" and row.split == "train"
                and Path(row.image).stem not in blinded)
    archive = _returned_zip(settings, "batch_07_train_cyst", item, malformed=True)
    with pytest.raises(ValueError, match=Path(item.image).stem):
        import_external_proposals(settings, archive, "batch_07_train_cyst", "Demo Proposer")
    row = next(row for row in read_rows(settings.metadata / "annotation_log.csv") if row["image"] == item.image)
    assert row["status"] == "pending"
    assert not item.artifact(settings.data, "annotations", ".json").exists()
    assert not item.artifact(settings.data, "ai_proposals", ".json").exists()


def test_legacy_annotation_log_migrates_when_multiple_optional_columns_are_missing(cohort) -> None:
    settings, items, _ = cohort
    path = settings.metadata / "annotation_log.csv"
    legacy_columns = tuple(column for column in REVIEW_COLUMNS if column not in set(PROPOSAL_LESION_COLUMNS) | {
        "proposal_source", "proposal_threshold", "proposal_area_px2", "proposal_inside_vs_ring_contrast",
    })
    rows = read_rows(path)
    write_csv(path, legacy_columns, ({key: row[key] for key in legacy_columns} for row in rows))
    ledger = load_ledger(path, items, REVIEW_COLUMNS)
    assert all(not ledger[item.image][column] for item in items for column in REVIEW_COLUMNS
               if column not in legacy_columns)
from dataclasses import replace
import yaml
from PIL import Image
from kidney_ct.annotation_data import AnnotationSettings, initialize_cohorts
from kidney_ct.config import CLASSES


@pytest.fixture
def cohort(tmp_path: Path):
    source = Path(__file__).resolve().parents[1] / "configs/config.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["paths"]["workspace"] = "."
    config["annotation"]["counts"] = dict.fromkeys(CLASSES, 3)
    config["annotation"]["blinded_reference_per_class"] = 1
    config["split"] = {"train": 0.34, "val": 0.33, "test": 0.33}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    settings = AnnotationSettings.load(config_path)
    manifest, splits = [], []
    for category in CLASSES:
        for index, split in enumerate(("train", "train", "train", "val", "val", "test", "test"), 1):
            relative = f"images/{category}/{category.lower()}_{index:05d}.jpg"
            target = settings.data / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (36, 32), "gray").save(target)
            manifest.append({"new_relative_path": relative, "class": category, "width": 36,
                             "height": 32, "size_bytes": target.stat().st_size, "sha256": digest(target)})
            splits.append({"relative_path": relative, "class": category, "split": split,
                           "group_id": f"{category}_{index}", "is_duplicate_excluded": "false",
                           "exclusion_reason": "none"})
    write_csv(settings.metadata / "copy_manifest.csv", manifest[0].keys(), manifest)
    write_csv(settings.metadata / "splits.csv", splits[0].keys(), splits)
    items, _ = initialize_cohorts(settings)
    return settings, items, []


