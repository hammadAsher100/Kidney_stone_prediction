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


def test_one_epoch_smoke_on_64_images(tmp_path: Path) -> None:
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/config.yaml").read_text())
    config["paths"] = {"workspace": ".", "project_data": "project_data", "outputs": "outputs"}
    config["classification"].update({
        "architecture": "small_cnn", "pretrained": False, "normalization": "imagenet",
        "image_size": 32, "batch_size": 8, "num_workers": 0, "epochs": 1, "patience": 1,
    })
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
            pixels = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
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
    assert run_summary["test_metrics_path"]
    assert len(list((tmp_path / "outputs/models").glob("*/best_checkpoint.pt"))) == 1
