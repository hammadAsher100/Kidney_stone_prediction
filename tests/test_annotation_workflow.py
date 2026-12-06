import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from kidney_ct.annotation_data import (
    AnnotationItem, AnnotationSettings, extend_cohort, freeze_cohort, freeze_masks, initialize_cohorts,
    progress, read_rows, verify_test_freeze, _sample_group_images,
)
from kidney_ct.annotation_geometry import clean_polygon, polygon_mask, read_geometry, read_mask
from kidney_ct.annotation_proposal import propose_masks
from kidney_ct.annotation_review import approve_reference, build_masks, review
from kidney_ct.annotation_validation import agreement, annotation_gate, annotation_metrics, export_annotation
from kidney_ct.config import CLASSES, SPLITS
from kidney_ct.files import write_csv


@pytest.fixture
def cohort(tmp_path: Path) -> tuple[AnnotationSettings, list[AnnotationItem], list[AnnotationItem]]:
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "config.yaml").read_text())
    config["paths"]["workspace"] = "."
    config["annotation"]["counts"] = dict.fromkeys(CLASSES, 3)
    config["annotation"]["blinded_reference_per_class"] = 1
    config["split"] = {"train": 0.34, "val": 0.33, "test": 0.33}
    location = tmp_path / "config.yaml"
    location.write_text(yaml.safe_dump(config), encoding="utf-8")
    settings = AnnotationSettings.load(location)
    manifest, splits = [], []
    for category in CLASSES:
        split_rows = ("train", "train", "train", "val", "val", "test", "test")
        for index, split in enumerate(split_rows, 1):
            path = f"images/{category}/{category.lower()}_{index:05d}.jpg"
            image = settings.data / path
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (36, 32), (100, 110, 120)).save(image)
            manifest.append({"new_relative_path": path, "class": category, "width": 36, "height": 32})
            splits.append({"relative_path": path, "class": category, "split": split,
                           "group_id": f"{category}_{index}", "is_duplicate_excluded": "false",
                           "exclusion_reason": "none"})
    manifest_path = settings.metadata / "copy_manifest.csv"
    write_csv(manifest_path, manifest[0], manifest)
    write_csv(settings.metadata / "splits.csv", splits[0], splits)
    items, reference = initialize_cohorts(settings)
    return settings, items, reference


def _labelme_file(settings: AnnotationSettings, item: AnnotationItem, folder: str, shape_type: str, points: list) -> Path:
    pytest.importorskip("labelme")
    from labelme.label_file import LabelFile

    path = item.artifact(settings.data, folder, ".json")
    image = (settings.data / item.image).relative_to(path.parent, walk_up=True).as_posix()
    LabelFile().save(
        str(path),
        shapes=[{"label": item.category.lower(), "points": points, "group_id": None,
                 "description": "", "shape_type": shape_type, "flags": {}, "mask": None}],
        imagePath=image, imageHeight=item.height, imageWidth=item.width,
    )
    return path


class FakePredictor:
    """Exercise raster-to-polygon processing without assigning AI evidence to real CTs."""

    def masks(self, rgb, boxes):
        proposals = []
        for _ in boxes:
            shape = np.zeros(rgb.shape[:2], dtype=bool)
            shape[6:22, 7:25] = True
            shape[10:15, 13:17] = False
            shape[25:28, 29:32] = True
            proposals.append(shape)
        return proposals


def _propose(settings: AnnotationSettings, item: AnnotationItem) -> None:
    pytest.importorskip("cv2")
    _labelme_file(settings, item, "prompts", "rectangle", [[4, 4], [26, 23]])
    review(settings, item.image, "prompted", "box-drawer")
    assert not propose_masks(settings, item.image, lambda _: FakePredictor())


def test_labelme_proposal_passes_mask_validation_and_preserves_bounds(cohort) -> None:
    settings, items, _ = cohort
    item = next(item for item in items if item.category == "Stone" and item.split == "train")
    _propose(settings, item)
    from labelme.label_file import LabelFile

    annotation = item.artifact(settings.data, "annotations", ".json")
    labelme = LabelFile()
    labelme.load(str(annotation))
    assert labelme.shapes[0]["label"] == "stone"
    points = read_geometry(annotation, item, "polygon").polygons[0]
    assert all(0 <= x < item.width and 0 <= y < item.height for x, y in points)
    mask = polygon_mask(annotation, item)
    assert set(np.unique(mask)) == {0, 3}
    assert mask[12, 14] == 3
    assert mask[26, 30] == 0
    assert not build_masks(settings, available=True)
    assert item.artifact(settings.data, "overlays", ".png").is_file()
    assert not item.artifact(settings.data, "masks", ".png").exists()
    review(settings, item.image, "human_corrected", "corrector", "accept")
    with pytest.raises(ValueError, match="different person"):
        review(settings, item.image, "approved", "  CORRECTOR  ")
    review(settings, item.image, "approved", "checker")
    assert not build_masks(settings, available=True)
    final = read_mask(item.artifact(settings.data, "masks", ".png"), item)
    np.testing.assert_array_equal(final, mask)
    record = next(row for row in read_rows(settings.metadata / "annotation_log.csv") if row["image"] == item.image)
    assert float(record["edit_dice"]) == 1
    assert annotation_metrics(settings)["per_class"]["Stone"]["share_accepted_unchanged"] == 1


def test_outside_prompts_are_rejected_and_the_cohort_is_idempotent(cohort) -> None:
    settings, items, reference = cohort
    item = next(item for item in items if item.category == "Cyst")
    _labelme_file(settings, item, "prompts", "rectangle", [[4, 4], [36, 23]])
    with pytest.raises(ValueError, match="outside the 36 × 32 image"):
        review(settings, item.image, "prompted", "box-drawer")
    assert initialize_cohorts(settings) == (items, reference)


def test_polygon_simplification_stays_inside_the_original_image() -> None:
    pytest.importorskip("cv2")
    mask = np.zeros((15, 16), dtype=bool)
    mask[0:12, 0:16] = True
    mask[5:7, 4:9] = False
    points = clean_polygon(mask, tolerance=60)
    assert len(points) >= 3
    assert all(0 <= x <= 15 and 0 <= y <= 14 for x, y in points)


def test_final_gate_requires_approved_and_complete_blinded_references(cohort, monkeypatch) -> None:
    settings, items, reference = cohort
    monkeypatch.setattr("kidney_ct.annotation_data.subprocess.run",
                        lambda *args, **kwargs: SimpleNamespace(stdout="fixture-commit\n"))
    assert not build_masks(settings, available=True)
    with pytest.raises(ValueError, match="train annotation gate blocked"):
        annotation_gate(settings, "train")
    for item in items:
        if item.category == "Normal":
            continue
        _propose(settings, item)
        review(settings, item.image, "human_corrected", "corrector", "accept")
        review(settings, item.image, "approved", "checker")
    assert len(annotation_gate(settings, "train")) == 8
    freeze_cohort(settings)
    with pytest.raises(ValueError, match="3 missing or invalid masks"):
        freeze_masks(settings)
    with pytest.raises(ValueError, match="3 missing or invalid masks"):
        annotation_gate(settings, "test")
    for item in reference:
        _labelme_file(settings, item, "reference_annotations", "polygon",
                      [[7, 6], [24, 6], [24, 21], [7, 21]])
        with pytest.raises(ValueError, match="explicit blinded"):
            approve_reference(settings, item.image, "reference-annotator", False)
        approve_reference(settings, item.image, "reference-annotator", True)
    freeze_cohort(settings)
    freeze_masks(settings)
    assert len(annotation_gate(settings, "test")) == 4
    verify_test_freeze(settings)
    frozen_item = next(item for item in items if item.split == "test" and item.category == "Cyst")
    frozen_mask = frozen_item.artifact(settings.data, "masks", ".png")
    mask_bytes = frozen_mask.read_bytes()
    Image.new("L", (frozen_item.width, frozen_item.height), 0).save(frozen_mask)
    with pytest.raises(ValueError, match=Path("project_data/masks").as_posix()):
        verify_test_freeze(settings)
    frozen_mask.write_bytes(mask_bytes)
    verify_test_freeze(settings)
    results = agreement(settings.data / "reference_masks", settings.data / "masks", reference)
    assert {name: values["mean_dice"] for name, values in results.items()} == dict.fromkeys(("Cyst", "Tumor", "Stone"), 1)
    assert annotation_metrics(settings)["human_reference_check"]["complete"]
    assert export_annotation(settings).is_file()
    damaged = reference[0].artifact(settings.data, "annotations", ".json")
    payload = json.loads(damaged.read_text())
    damaged.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="gate blocked"):
        annotation_gate(settings, "test")


def test_round_two_extension_is_append_only_capped_reports_shortfall_and_is_idempotent(cohort, caplog) -> None:
    settings, round_one, _ = cohort
    assert not build_masks(settings, available=True)
    first_rows = read_rows(settings.metadata / "annotation_set.csv")
    first_log = read_rows(settings.metadata / "annotation_log.csv")
    first_assignments = read_rows(settings.metadata / "assignments.csv")
    first_masks = {
        path.relative_to(settings.data).as_posix(): path.read_bytes()
        for path in (settings.data / "masks").rglob("*.png")
    }
    with pytest.raises(ValueError, match="--allow-eval-splits"):
        extend_cohort(settings, 1, 1, ("test",))
    assert extend_cohort(settings, 99, 99) == 8
    after = read_rows(settings.metadata / "annotation_set.csv")
    assert after[:len(first_rows)] == first_rows
    new_rows = after[len(first_rows):]
    assert len(new_rows) == 8 and all(row["cohort_round"] == "2" for row in new_rows)
    assert {row["class"] for row in new_rows} == set(CLASSES)
    assert all(row["split"] == "train" for row in new_rows)
    assert len({row["image"] for row in new_rows}) == len(new_rows)
    assert all(count <= settings.max_per_group for count in __import__("collections").Counter(
        (row["class"], row["split"], row["group_id"]) for row in new_rows
    ).values())
    assert "shortfall=97" in caplog.text
    assert read_rows(settings.metadata / "annotation_log.csv")[:len(first_log)] == first_log
    assignments = read_rows(settings.metadata / "assignments.csv")
    assert assignments[:len(first_assignments)] == first_assignments
    assert all(row["checker"] != row["corrector"] for row in assignments)
    assert extend_cohort(settings, 99, 99) == 0
    assert read_rows(settings.metadata / "annotation_set.csv") == after
    assert all((settings.data / path).read_bytes() == content for path, content in first_masks.items())
    for row in new_rows:
        if row["class"] == "Normal":
            mask = np.asarray(Image.open(settings.data / "masks" / "Normal" / f"{Path(row['image']).stem}.png"))
            assert mask.dtype == np.uint8 and not np.any(mask)
    states, people = progress(settings)
    assert sum(count for key, count in states.items() if key[0] == "2") == 8
    assert sum(people.values()) == 3 * len(assignments)


def test_group_sampler_caps_duplicate_group_contribution() -> None:
    members = [
        AnnotationItem(f"images/Stone/stone_{index:05d}.jpg", "Stone", "train", "duplicate_pair",
                       12, 10, "split", 2)
        for index in (9, 10)
    ]
    selected = _sample_group_images({"duplicate_pair": members}, 2, random.Random(7), max_per_group=1)
    assert len(selected) == 1 and selected[0] in members


def test_freeze_rejects_a_modified_test_row_and_eval_extension_is_explicit(cohort, monkeypatch) -> None:
    settings, _, _ = cohort
    monkeypatch.setattr("kidney_ct.annotation_data.subprocess.run",
                        lambda *args, **kwargs: SimpleNamespace(stdout="fixture-commit\n"))
    freeze_cohort(settings)
    verify_test_freeze(settings, verify_masks=False)
    assert extend_cohort(settings, 1, 0, ("test",), allow_eval_splits=True) == 3
    with pytest.raises(ValueError, match="evaluation set|Frozen test cohort changed"):
        verify_test_freeze(settings, verify_masks=False)
    freeze_cohort(settings)
    rows = read_rows(settings.metadata / "annotation_set.csv")
    test_row = next(row for row in rows if row["cohort_round"] == "1" and row["split"] == "test")
    test_row["group_id"] += "_changed"
    from kidney_ct.files import write_csv

    write_csv(settings.metadata / "annotation_set.csv", rows[0], rows)
    with pytest.raises(ValueError, match="Frozen test cohort changed"):
        verify_test_freeze(settings)
