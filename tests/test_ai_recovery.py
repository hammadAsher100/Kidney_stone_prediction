"""Keep visually rejected cases out of the segmentation label set."""

import json
from dataclasses import replace
from pathlib import Path

from PIL import Image
import pytest

from kidney_ct.annotation_data import REVIEW_COLUMNS, read_rows
from kidney_ct.annotation_geometry import write_proposal
from kidney_ct.annotation_review import build_masks, eligible_mask
from kidney_ct.annotation_validation import annotation_gate
from kidney_ct.files import digest, write_csv
from kidney_ct.recover_ai_masks import FIELDS, record_stone_inspections

from test_annotation_workflow import cohort


def test_stone_inspection_validates_geometry_and_leaves_abstentions_maskless(cohort):
    settings, selected, _ = cohort
    first, second, *_ = [item for item in selected if item.category == "Stone"]
    root = settings.outputs / "ai_recovery"
    panels = root / "stone_review"
    panels.mkdir(parents=True)
    rows = []
    for item in (first, second):
        stem = Path(item.image).stem
        Image.new("RGB", (100, 100)).save(panels / f"{stem}.png")
        rows.append({**dict.fromkeys(FIELDS, ""), "image": item.image, "stem": stem,
                     "class": "Stone", "status": "awaiting_visual_inspection"})
    log = root / "recovery_log.csv"
    write_csv(log, FIELDS, rows)
    proposed = {"stem": rows[0]["stem"], "evidence": "Fixture square.", "confidence": "high",
                "polygon": [[1, 1], [4, 1], [4, 4], [1, 4]]}
    rejected = {"stem": rows[1]["stem"], "evidence": "Fixture abstention.", "confidence": "low"}
    with pytest.raises(ValueError, match="outside"):
        record_stone_inspections(settings, root, [{**proposed, "polygon": [[-1, 1], [4, 1], [4, 4]]}])
    assert not first.artifact(root, "masks", ".png").exists()
    assert record_stone_inspections(settings, root, [proposed, rejected]) == 2
    polygons = json.loads(first.artifact(root, "annotations", ".json").read_text(encoding="utf-8"))
    assert polygons["shapes"][0]["label"] == "stone"
    assert [row["status"] for row in read_rows(log)] == ["ai_proposed", "no_proposal"]
    assert all(not second.artifact(root, folder, suffix).exists()
               for folder, suffix in (("masks", ".png"), ("annotations", ".json")))
    before = digest(log)
    assert record_stone_inspections(settings, root, [proposed, rejected]) == 0
    assert digest(log) == before


def test_ai_masks_require_opt_in_and_explicit_abstention(cohort):
    settings, items, _ = cohort
    ai_settings = replace(settings, use_ai_masks_without_review=True)
    ledger = settings.metadata / "annotation_log.csv"
    rows = read_rows(ledger)
    by_image = {row["image"]: row for row in rows}
    for item in items:
        if item.category == "Normal" or item.split == "test":
            continue
        row = by_image[item.image]
        if item.category == "Stone" and item.split == "val":
            row["status"] = "no_proposal"
            continue
        path = item.artifact(settings.data, "annotations", ".json")
        write_proposal(path, item, settings.data, settings.labelme_version,
                       [[(3, 2), (10, 2), (10, 8), (3, 8)]])
        item.artifact(settings.data, "ai_proposals", ".json").write_bytes(path.read_bytes())
        row.update(status="ai_proposed", proposal_sha256=digest(path))
    write_csv(ledger, REVIEW_COLUMNS, rows)
    assert not build_masks(ai_settings, available=True)
    pairs = annotation_gate(ai_settings, "train")
    skipped = next(item for item in items if item.category == "Stone" and item.split == "val")
    assert all(item != skipped for item, _ in pairs)
    assert not skipped.artifact(settings.data, "masks", ".png").exists()
    cyst, mask = next((item, mask) for item, mask in pairs if item.category == "Cyst")
    with pytest.raises(ValueError, match="approval"):
        eligible_mask(settings, cyst, by_image[cyst.image])
    before = digest(settings.metadata / "image_mask_manifest.csv")
    assert not build_masks(ai_settings, available=True)
    assert digest(settings.metadata / "image_mask_manifest.csv") == before
    altered = Image.new("L", (cyst.width, cyst.height))
    altered.putpixel((1, 1), 1)
    altered.save(mask)
    with pytest.raises(ValueError, match="differs from"):
        eligible_mask(ai_settings, cyst, by_image[cyst.image])
