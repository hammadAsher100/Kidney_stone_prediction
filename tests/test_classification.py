import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torchvision import transforms

from kidney_ct.classification import (
    SmallCNN,
    _save_checkpoint,
    _transforms,
    class_weight_values,
    letterbox_geometry,
    map_points_from_letterbox,
    map_points_to_letterbox,
    train_classification,
    claim_final_lock,
)
from kidney_ct.config import CLASSES
from kidney_ct.files import write_csv


def test_letterbox_round_trip_restores_coordinates() -> None:
    points = [(0.0, 0.0), (100.25, 70.5), (399.0, 299.0)]
    geometry = letterbox_geometry(400, 300, 256)
    mapped = map_points_to_letterbox(points, 400, 300, 256)
    restored = map_points_from_letterbox(mapped, 400, 300, 256)
    assert geometry[1:3] == (256, 192)
    assert np.allclose(restored, points, atol=1e-12)


def test_transform_parameters_survive_checkpoint_save_and_load(tmp_path: Path) -> None:
    _, _, preprocessing = _transforms(128, True, "imagenet")
    model = SmallCNN(len(CLASSES))
    path = tmp_path / "checkpoint.pt"
    _save_checkpoint(path, {"architecture": "small_cnn", "state_dict": model.state_dict(),
                            "classes": list(CLASSES), "preprocessing": preprocessing})
    restored = torch.load(path, map_location="cpu", weights_only=True)
    assert restored["preprocessing"] == preprocessing
    assert preprocessing["image_size"] == 128
    assert preprocessing["resize_size"] == 160
    assert preprocessing["mean"] == [0.485, 0.456, 0.406]
    assert preprocessing["std"] == [0.229, 0.224, 0.225]


def test_class_weights_use_train_counts() -> None:
    weights = class_weight_values({"Normal": 4, "Cyst": 2, "Tumor": 2, "Stone": 1})
    assert weights == [0.5625, 1.125, 1.125, 2.25]


def test_validation_and_test_transforms_have_no_random_augmentation() -> None:
    train, evaluation, metadata = _transforms(128, True, "imagenet")
    random_transforms = (transforms.RandomCrop, transforms.RandomHorizontalFlip, transforms.RandomRotation)
    assert any(isinstance(transform, random_transforms) for transform in train.transforms)
    assert not any(isinstance(transform, random_transforms) for transform in evaluation.transforms)
    assert metadata["validation_test_augmentation"] == []


def test_final_lock_rejects_repeat_without_force(tmp_path: Path) -> None:
    checkpoint_hash = "a" * 64
    lock = claim_final_lock(tmp_path, checkpoint_hash)
    with pytest.raises(ValueError, match="pass --force"):
        claim_final_lock(tmp_path, checkpoint_hash)
    claim_final_lock(tmp_path, checkpoint_hash, force=True)
    events = json.loads(lock.read_text(encoding="utf-8"))["events"]
    assert [event["forced"] for event in events] == [False, True]


@pytest.mark.parametrize("threshold", [None, 1.0])
def test_one_epoch_smoke_on_64_images(tmp_path: Path, threshold: float | None) -> None:
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/config.yaml").read_text())
    config["paths"] = {"workspace": ".", "project_data": "project_data", "outputs": "outputs"}
    config["classification"].update({
        "architecture": "small_cnn", "pretrained": False, "normalization": "imagenet",
        "image_size": 32, "batch_size": 8, "num_workers": 0, "epochs": 1, "patience": 1,
    })
    if threshold is not None:
        # Deliberately contradictory images preclude a perfect validation score.
        config["classification"]["minimum_validation_macro_f1_for_test"] = threshold
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    metadata = tmp_path / "project_data/metadata"
    image_root = tmp_path / "project_data/images"
    metadata.mkdir(parents=True)
    manifest, split_rows = [], []
    rng = np.random.default_rng(42)
    for category in CLASSES:
        for index in range(16):
            path = f"images/{category}/{category.lower()}_{index + 1:05d}.png"
            image_path = tmp_path / "project_data" / path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            pixels = (np.zeros((40, 40, 3), dtype=np.uint8) if threshold is not None
                      else rng.integers(0, 256, (40, 40, 3), dtype=np.uint8))
            Image.fromarray(pixels).save(image_path)
            manifest.append({"new_relative_path": path, "class": category, "width": 40, "height": 40})
            split = "train" if index < 8 else "val" if index < 12 else "test"
            split_rows.append({"relative_path": path, "class": category, "group_id": path,
                               "split": split, "is_duplicate_excluded": "false",
                               "exclusion_reason": "none"})
    write_csv(metadata / "copy_manifest.csv", manifest[0].keys(), manifest)
    write_csv(metadata / "splits.csv", split_rows[0].keys(), split_rows)
    write_csv(metadata / "image_mask_manifest.csv", ("image_path", "mask_path", "class", "lesion_pixels", "lesion_fraction"), [])
    run_dir = train_classification(config_path, final=True)
    run_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert run_summary["status"] == "complete"
    assert run_summary["epochs_trained"] == 1
    model_dir = (tmp_path / run_summary["checkpoint_path"]).parent
    if threshold is None:
        assert run_summary["test_metrics_path"]
        import csv
        with (model_dir / "test_predictions.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 16
        assert {row["checkpoint_sha256"] for row in rows} == {run_summary["checkpoint_sha256"]}
        assert sum(float(rows[0][f"prob_{name}"]) for name in CLASSES) == pytest.approx(1)
    else:
        assert run_summary["test_metrics_path"] is None
        assert run_summary["final_evaluation_lock"] is None
        assert not (model_dir / "test_predictions.csv").exists()
        assert not (model_dir / "test_metrics.json").exists()

def test_letterbox_mask_resize_inverse_preserves_labels() -> None:
    from kidney_ct.preprocessing import Letterbox

    labels = np.zeros((161, 319), dtype=np.uint8)
    labels[15:145, 10:95] = 1
    labels[15:145, 115:205] = 2
    labels[15:145, 225:305] = 3
    letterbox = Letterbox(192, padding_value=47)
    resized = letterbox.mask(Image.fromarray(labels))
    restored = letterbox.inverse_mask(resized, (319, 161))
    assert restored.size == (319, 161)
    assert set(np.unique(resized)) == set(np.unique(restored)) == {0, 1, 2, 3}
    assert (np.asarray(restored)[80, [50, 160, 265]] == [1, 2, 3]).all()
    assert letterbox(Image.new("RGB", (319, 161))).getpixel((0, 0)) == (47, 47, 47)


@pytest.mark.parametrize("mode", ["resize_crop", "letterbox"])
def test_app_and_training_evaluation_produce_identical_tensors(tmp_path: Path, mode: str) -> None:
    from kidney_ct.classification import KidneyImageDataset
    from kidney_ct.files import digest
    from kidney_ct.preprocessing import app_tensor, load_app_checkpoint

    _, evaluation, parameters = _transforms(192, True, spatial_transform=mode, padding_value=23)
    checkpoint = tmp_path / "fixture.pt"
    _save_checkpoint(checkpoint, {"preprocessing": parameters})
    payload = load_app_checkpoint(tmp_path, {"checkpoint": checkpoint.name,
                                             "checkpoint_sha256": digest(checkpoint)})
    assert payload["preprocessing"] == parameters
    if mode == "letterbox":
        assert parameters["image_size"] == 192 and parameters["padding_value"] == 23
        assert parameters["mask_interpolation"] == "nearest"
    pixels = np.random.default_rng(42).integers(0, 256, (99, 151), dtype=np.uint8)
    image = tmp_path / "image.png"
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(pixels).save(image, exif=exif)
    expected, _, _ = KidneyImageDataset(tmp_path, [{"relative_path": "image.png", "class": "Normal"}],
                                        evaluation)[0]
    with Image.open(image) as original:
        actual = app_tensor(original, payload["preprocessing"])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_letterbox_rejects_non_multiple_of_32() -> None:
    from kidney_ct.preprocessing import Letterbox

    with pytest.raises(ValueError, match="multiple of 32"):
        Letterbox(190, 0)
