"""Verify that development weights cannot enter final outputs and CPU resume is exact."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
import yaml

from kidney_ct import annotation_validation, segmentation
from kidney_ct.annotation_review import build_masks, review
from kidney_ct.files import digest, write_csv
from kidney_ct.inference import load_segmenter
from kidney_ct.segmentation_artifacts import load_final_report
from kidney_ct.segmentation_ablation import _batch
from kidney_ct.segmentation_cli import committed_decision_rules, dispatch, verify_training_isolation
from kidney_ct.segmentation_overfit import _phantoms, validate_phantoms
from kidney_ct.segmentation_scoring import ValidationStoneMetrics
from test_annotation_workflow import _propose, cohort

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def _args(config, *, synthetic=False, partial=False, resume=None):
    return argparse.Namespace(phase="train_segmentation", config=config, synthetic=synthetic,
                              partial=partial, resume=resume)


def _commit_fixture_rules(workspace: Path) -> Path:
    path = workspace / "README.md"
    source = (CONFIG.parents[1] / path.name).read_text(encoding="utf-8")
    begin, end = "<!-- BEGIN PHASE4 RULES -->", "<!-- END PHASE4 RULES -->"
    protocol = begin + source.split(begin, 1)[1].split(end, 1)[0] + end
    path.write_text("# Fixture\n\n" + protocol + "\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet"], cwd=workspace, check=True)
    subprocess.run(["git", "add", "--", path.name], cwd=workspace, check=True)
    subprocess.run(["git", "-c", "user.email=fixture@example.invalid", "-c", "user.name=Fixture",
                    "commit", "--quiet", "-m", "Commit fixture rules"], cwd=workspace, check=True)
    return path


def test_training_rules_require_a_clean_committed_revision(tmp_path) -> None:
    with pytest.raises(ValueError, match="Commit the exact Phase 4"):
        committed_decision_rules(tmp_path)
    rules = _commit_fixture_rules(tmp_path)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    assert committed_decision_rules(tmp_path) == actual
    rules.write_text("# Fixture\n\nUncommitted replacement\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Commit the exact Phase 4"):
        committed_decision_rules(tmp_path)


def test_validation_stone_trigger_metrics_and_plateau_rule() -> None:
    metrics = ValidationStoneMetrics(20)
    assert metrics.report()["val_stone_detection_rate"] is None
    truth = np.zeros((8, 8), dtype=np.uint8)
    truth[:2, :] = 3
    off_target = np.zeros_like(truth)
    off_target[7, :] = 3
    metrics.update(truth, off_target, normal=False)
    large = truth.copy()
    large[2, :4] = 3  # Exactly 20 original Stone pixels.
    metrics.update(large, large, normal=False)
    normal = np.zeros_like(truth)
    metrics.update(normal, off_target, normal=True)
    metrics.update(normal, normal, normal=True)
    report = metrics.report()
    assert report["val_stone_detection_rate"] == 1.
    assert report["val_stone_gt_images"] == 2
    assert report["val_stone_dice_all"] == pytest.approx(1 / 3)
    assert report["val_stone_dice_subset"] == 1.
    assert report["val_false_stone_pixels_on_normal"] == 8
    assert not segmentation.validation_decision(4, .49)["val_plateaued"]
    assert segmentation.validation_decision(5, .49)["val_stone_followup_trigger"]
    assert segmentation.validation_decision(5, .5)["val_plateaued"]
    assert not segmentation.validation_decision(5, .5)["val_stone_followup_trigger"]
    assert not segmentation.validation_decision(5, None)["val_stone_followup_trigger"]


def test_non_square_phantoms_round_trip_exactly_and_use_correct_class_colours(tmp_path) -> None:
    cases = _phantoms(tmp_path, 42)
    assert all(image.width != image.height for image, _ in cases)
    validate_phantoms(cases)


def test_ablation_preserves_tiny_full_frame_stones_in_fixed_crops(tmp_path) -> None:
    images, labels, counts = _batch(tmp_path, 42, 256)
    assert images.shape == (8, 1, 256, 256)
    assert counts.sum() == 8 * 512**2
    widths = [int(np.ptp(np.nonzero(mask.numpy() == 3)[1])) + 1 for mask in labels[4:]]
    assert widths == [3, 4, 5, 6]
    assert int((labels == 3).sum()) == counts[3] == 74


def test_weight_record_preserves_unclipped_values_and_absent_class(tmp_path) -> None:
    record = segmentation.class_weight_statistics(np.array([10_000, 200, 0, 1]), .2, 10.)
    assert sum(record["train_pixel_fractions"].values()) == pytest.approx(1)
    assert record["class_weights_raw"]["Stone"] > record["class_weights_clipped"]["Stone"] == 10.
    assert record["class_weights_raw"]["Tumor"] is None
    assert record["class_weights_clipped"]["Tumor"] == 10.


def test_partial_requires_each_class_in_both_splits(cohort, caplog) -> None:
    settings, _, _ = cohort
    with pytest.raises(ValueError, match="train annotation gate blocked by 6"):
        annotation_validation.annotation_gate(settings, "train", partial_minimums={"train": 20, "val": 8})
    assert "train Cyst: 0/20" in caplog.text
    assert "val Cyst: 0/8" in caplog.text
    with pytest.raises(ValueError, match="only for training"):
        annotation_validation.annotation_gate(settings, "test", partial_minimums={"train": 20, "val": 8})


def test_partial_run_is_isolated_and_opens_no_test_mask(cohort, monkeypatch) -> None:
    settings, items, _ = cohort
    config = settings.workspace / "config.yaml"
    _commit_fixture_rules(settings.workspace)
    options = yaml.safe_load(config.read_text(encoding="utf-8"))
    options["segmentation"].update(image_size=256, epochs=1, base_channels=4, cpu_threads=2,
                                   device="cpu", partial_min_train=1, partial_min_val=1)
    config.write_text(yaml.safe_dump(options), encoding="utf-8")
    for item in items:
        if item.split in ("train", "val") and item.category != "Normal":
            _propose(settings, item)
            review(settings, item.image, "human_corrected", "corrector", "accept")
            review(settings, item.image, "approved", "checker")
    assert not build_masks(settings, available=True)
    approved_mask = annotation_validation.approved_mask

    def check_training_only(settings, item, row):
        assert item.split != "test"
        return approved_mask(settings, item, row)

    monkeypatch.setattr(annotation_validation, "approved_mask", check_training_only)
    assert dispatch(_args(config, partial=True)) == 0
    directory = next((settings.outputs / "dev_runs").glob("PARTIAL_*"))
    assert all(path.name.startswith("PARTIAL_") for path in directory.iterdir())
    run = json.loads((directory / "PARTIAL_run.json").read_text())
    assert run["dataset"] == "PARTIAL"
    assert run["phase4_decision_rules_commit"] == committed_decision_rules(settings.workspace)
    validation = run["validation"]["best"]
    assert validation["val_stone_gt_images"] == 1
    assert validation["val_stone_subset_minimum_gt_area_px2"] == 20
    assert "val_false_stone_pixels_on_normal" in validation
    assert run["partial_minimums"] == {"train": 1, "val": 1}
    assert sum(run["train_pixel_fractions"].values()) == pytest.approx(1)
    assert run["class_weight_clip_bounds"] == {"minimum": .2, "maximum": 10.}
    for label, raw in run["class_weights_raw"].items():
        assert run["class_weights_clipped"][label] == max(.2, min(10., raw))
    copied = settings.workspace / "renamed.pt"
    copied.write_bytes((directory / "PARTIAL_best_checkpoint.pt").read_bytes())
    with pytest.raises(ValueError, match="PARTIAL.*development only"):
        load_segmenter(settings.workspace, {"checkpoint": copied.name, "checkpoint_sha256": digest(copied)})
    with pytest.raises(ValueError, match="PARTIAL.*development only"):
        dispatch(argparse.Namespace(phase="evaluate_segmentation", config=config, synthetic=False,
                                    checkpoint=copied, final=True, force=True))
    metrics = settings.workspace / "renamed.json"
    metrics.write_bytes((directory / "PARTIAL_run.json").read_bytes())
    with pytest.raises(ValueError, match="PARTIAL.*development only"):
        load_final_report(metrics)
    assert not (settings.outputs / "segmentation").exists()


def test_startup_checks_frozen_test_and_reference_membership(cohort) -> None:
    settings, items, _ = cohort
    test_item = next(item for item in items if item.split == "test")
    with pytest.raises(ValueError, match=Path(test_item.image).stem):
        verify_training_isolation(settings, [(replace(test_item, split="train"), Path("unused"))])
    train_item = next(item for item in items if item.split == "train")
    write_csv(settings.metadata / "reference_set.csv", ("image",), [{"image": train_item.image}])
    with pytest.raises(ValueError, match=Path(train_item.image).stem):
        verify_training_isolation(settings, [(train_item, Path("unused"))])


def test_cpu_resume_matches_uninterrupted_run_after_epoch_two(tmp_path, monkeypatch) -> None:
    config = tmp_path / "config.yaml"
    options = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    options["paths"]["workspace"] = "."
    options["segmentation"]["synthetic"] = {"epochs": 4, "cpu_threads": 2}
    config.write_text(yaml.safe_dump(options), encoding="utf-8")
    root = tmp_path / "outputs" / "smoke"

    assert dispatch(_args(config, synthetic=True)) == 0
    complete = next(root.glob("SYNTHETIC_*/*last.ckpt"))
    original = segmentation.run_epoch
    calls = 0

    def interrupt_after_two(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 5:
            raise InterruptedError("simulated interruption at epoch 3")
        return original(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(segmentation, "run_epoch", interrupt_after_two)
        with pytest.raises(InterruptedError, match="epoch 3"):
            dispatch(_args(config, synthetic=True))
    interrupted = next(path for path in root.glob("SYNTHETIC_*/*last.ckpt") if path != complete)
    assert torch.load(interrupted, weights_only=True)["epoch"] == 2
    assert dispatch(_args(config, synthetic=True, resume=interrupted)) == 0
    a, b = (torch.load(path, weights_only=True) for path in (complete, interrupted))
    assert a["epoch"] == b["epoch"] == 4
    assert a["history"] == b["history"]
    assert a["scheduler"] == b["scheduler"]
    assert a["sampler_epoch"] == b["sampler_epoch"]
    assert a["best_score"] == b["best_score"]
    assert all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
    assert (complete.parent / "SYNTHETIC_history.csv").read_bytes() == (
        interrupted.parent / "SYNTHETIC_history.csv").read_bytes()
