"""Exercise Phase 4 gates, coordinate handling, and isolated entry points."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest
import torch
from torchvision import tv_tensors
import yaml

from kidney_ct.annotation_data import AnnotationSettings
from kidney_ct.inference import Segmenter, predict_mask, segmenter_tensor
from kidney_ct.segmentation import CappedBatches, SegmentationDataset, crop_pair, joint_augmentation, pixel_scores
from kidney_ct.segmentation_cli import _fixtures, _options, dispatch
from kidney_ct.segmentation_scoring import stone_metrics
from test_annotation_workflow import cohort

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


@pytest.mark.parametrize(("truth", "prediction", "expected"), [
    ([0, 0], [0, 0], None),
    ([3, 0], [0, 0], (0, 0)),
    ([0, 0], [3, 0], (0, 0)),
    ([3, 3], [3, 0], (2 / 3, 0.5)),
])
def test_missing_class_rule(truth, prediction, expected) -> None:
    assert pixel_scores(np.array(truth), np.array(prediction), 3) == expected


def test_stone_original_area_subset_includes_exact_threshold() -> None:
    large = np.r_[np.full(20, 3), 0]
    tiny = np.r_[3, np.zeros(20)]
    empty = np.zeros_like(large)
    scores = stone_metrics([(large, large), (tiny, empty), (empty, tiny)], 20)
    assert scores["all_stones"] == {"images_scored": 3, "dice": 1 / 3, "iou": 1 / 3}
    assert scores["stones_at_or_above_minimum_area"] == {"images_scored": 1, "dice": 1., "iou": 1.}


def test_joint_augmentation_alignment() -> None:
    torch.manual_seed(42)
    labels = torch.zeros((64, 64), dtype=torch.uint8)
    labels[12:32, 10:28] = 3
    augment = joint_augmentation()
    for _ in range(8):
        x, y = augment(tv_tensors.Image(((labels > 0) * 255).to(torch.uint8)[None]), tv_tensors.Mask(labels))
        assert set(y.unique().tolist()) == {0, 3}
        active = x[0] > 120
        assert (active & (y > 0)).sum() / (active | (y > 0)).sum() > .95


def test_lesion_crop_probability() -> None:
    target = torch.zeros((128, 128), dtype=torch.uint8)
    target[3, 4] = 3
    image = target.clone()[None]
    rng = random.Random(42)
    positives = 0
    for _ in range(1500):
        x, y = crop_pair(image, target, 32, .7, rng)
        assert torch.equal(x[0], y)
        positives += bool(y.any())
    assert .66 < positives / 1500 < .74
    assert crop_pair(image, target, 32, 1, rng)[1].any()


def test_inverse_and_app_tensor_match_training_preprocessing(tmp_path) -> None:
    options, _ = _options(yaml.safe_load(CONFIG.read_text(encoding="utf-8")), True)
    pairs = _fixtures(tmp_path, 42, {"train"})
    dataset = SegmentationDataset(tmp_path, pairs, options)
    index = next(i for i, (item, _) in enumerate(pairs) if item.category == "Stone")
    item, _ = pairs[index]
    x, truth, _ = dataset[index]
    with Image.open(tmp_path / item.image) as image:
        assert torch.equal(x, segmenter_tensor(image, dataset.params))
        training = SegmentationDataset(tmp_path, pairs, {**options, "train_crop_size": options["image_size"]},
                                       train=True)
        training.augment = lambda image, mask: (image, mask)
        assert torch.equal(training[index][0], segmenter_tensor(image, training.params))
        labels = torch.from_numpy(np.array(dataset.box.mask(Image.fromarray(truth.numpy().astype(np.uint8))))).long()
        logits = torch.nn.functional.one_hot(labels, 4).permute(2, 0, 1)[None].float()
        restored = np.asarray(predict_mask(image, Segmenter(lambda _: logits, dataset.params, "fixture")))
    assert restored.shape == (item.height, item.width)
    assert set(np.unique(restored)) == {0, 3}
    assert np.max(np.abs(np.argwhere(restored == 3).mean(0) - np.argwhere(truth.numpy() == 3).mean(0))) < 1


def test_normal_fraction_on_every_training_batch(tmp_path) -> None:
    pairs = _fixtures(tmp_path, 42, {"train"})
    sampler = CappedBatches(pairs[:-1], 4, .25, 42)
    indices = []
    for batch in sampler:
        assert sum(pairs[i][0].category == "Normal" for i in batch) <= len(batch) * .25
        indices.extend(i for i in batch if pairs[i][0].category != "Normal")
    assert sorted(indices) == sampler.abnormal


def test_real_training_is_blocked_by_actual_approval_gate(cohort) -> None:
    settings, _, _ = cohort
    with pytest.raises(ValueError, match="train annotation gate blocked"):
        dispatch(argparse.Namespace(phase="train_segmentation", config=settings.workspace / "config.yaml",
                                    synthetic=False))
    assert not (settings.outputs / "segmentation").exists()


def test_synthetic_refuses_project_data_checkpoint(tmp_path) -> None:
    doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    doc["paths"]["workspace"] = "."
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(doc), encoding="utf-8")
    project_data = tmp_path / "project_data"
    project_data.mkdir()
    checkpoint = project_data / "SYNTHETIC_protected.pt"
    checkpoint.write_bytes(b"do not read as a checkpoint")
    with pytest.raises(ValueError, match="--synthetic refuses"):
        dispatch(argparse.Namespace(phase="evaluate_segmentation", config=config, synthetic=True,
                                    checkpoint=checkpoint, final=True, force=False))
    assert checkpoint.read_bytes() == b"do not read as a checkpoint"
    assert list(project_data.iterdir()) == [checkpoint]


def test_one_epoch_smoke_and_final_lock(tmp_path) -> None:
    doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    doc["paths"]["workspace"] = "."
    doc["segmentation"]["synthetic"] = {"epochs": 1, "cpu_threads": 2}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert dispatch(argparse.Namespace(phase="train_segmentation", config=config, synthetic=True)) == 0
    settings = AnnotationSettings.load(config)
    root = settings.outputs / "smoke"
    checkpoint = next(root.glob("SYNTHETIC_*/SYNTHETIC_best_checkpoint.pt"))
    args = argparse.Namespace(phase="evaluate_segmentation", config=config, synthetic=True,
                              checkpoint=checkpoint, final=True, force=False)
    assert dispatch(args) == 0
    metrics = next(root.glob("SYNTHETIC_test_*/SYNTHETIC_test_metrics.json"))
    report = json.loads(metrics.read_text(encoding="utf-8"))
    assert report["dataset"] == "SYNTHETIC" and report["images"] == 8
    assert len(list(metrics.parent.glob("masks/*/*.png"))) == 8
    assert (metrics.parent / "SYNTHETIC_examples.png").is_file()
    with pytest.raises(ValueError, match="pass --force"):
        dispatch(args)
    args.force = True
    assert dispatch(args) == 0
    assert len(list(root.glob("SYNTHETIC_test_*/SYNTHETIC_test_metrics.json"))) == 2
    assert set(settings.outputs.iterdir()) == {root}
    assert not settings.data.exists()

