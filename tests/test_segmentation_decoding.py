"""Exercise validation-only calibration and the class channel contract."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kidney_ct.annotation_data import PIXEL_LABELS
from kidney_ct.files import digest
from kidney_ct.inference import decode_logits, read_segmentation_deployment
from kidney_ct.preprocessing import Letterbox
from kidney_ct.segmentation import mask_loss
from kidney_ct import segmentation_experiments
from kidney_ct.segmentation_experiments import grid_search, score_cases


def test_class_positions_match_mask_loss_and_conditioned_output():
    scores = torch.zeros((4, 4, 4))
    scores[1, 0] = 4
    scores[2, 1] = 5
    scores[3, 2] = 6
    scores[3, 0] = 9
    for label in PIXEL_LABELS.values():
        expected = torch.full((1, 4, 4), label, dtype=torch.long)
        matching = torch.zeros((1, 4, 4, 4))
        matching[:, label] = 5
        assert mask_loss(matching, expected, torch.ones(4)) < mask_loss(matching.roll(1, 1), expected, torch.ones(4))
        predicted = decode_logits(scores, (0., 0., 0., 0.), label)
        assert set(predicted.unique().tolist()) <= {0, label}
        if label:
            assert torch.all(predicted[label - 1] == label)


def test_offsets_match_original_pixel_scoring_and_refuse_test_cases(tmp_path):
    rng = np.random.default_rng(42)
    logits = torch.from_numpy(rng.standard_normal((4, 32, 32), dtype=np.float32))
    gt = rng.integers(0, 4, size=(43, 29), dtype=np.uint8)
    item = SimpleNamespace(split='val', category='Stone')
    case = (item, gt, logits, Letterbox(32, 0), 3)
    grid = [(0., 0., 0., 0.), (0., 0., 0., 1.)]
    assert grid_search([case], 20, grid) == [score_cases([case], off, 20) for off in grid]
    item.split = 'test'
    with pytest.raises(ValueError, match='validation'):
        grid_search([case], 20, grid)
    deployment = tmp_path / 'deployment.json'
    payload = {'checkpoint_sha256': 'a' * 64, 'classifier_sha256': 'b' * 64, 'offsets': [0, 0, 0, 1],
               'selection_split': 'val', 'calibration_split': 'test', 'class_conditioned': True}
    deployment.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='validation'):
        read_segmentation_deployment(deployment, 'a' * 64, 'b' * 64)
    payload['calibration_split'] = 'val'
    deployment.write_text(json.dumps(payload), encoding='utf-8')
    assert read_segmentation_deployment(deployment, 'a' * 64, 'b' * 64)['offsets'] == [0, 0, 0, 1]


def test_saved_selection_is_reused_without_loading_data_or_rewriting(tmp_path, monkeypatch):
    v1, e1 = tmp_path / 'v1.pt', tmp_path / 'e1.pt'
    v1.write_bytes(b'v1 checkpoint')
    e1.write_bytes(b'e1 checkpoint')
    provenance = {'split_sha256': 'a' * 64}
    classifier_sha = 'b' * 64
    saved = {'sources': {'V1': digest(v1), 'E1': digest(e1)}, 'data': provenance,
             'classifier_sha256': classifier_sha, 'chosen_experiment': 'E1'}
    deployment = tmp_path / 'deployment.json'
    deployment.write_text(json.dumps(saved), encoding='utf-8')
    before = deployment.read_bytes(), deployment.stat().st_mtime_ns
    monkeypatch.setattr(segmentation_experiments, '_data_provenance', lambda settings: provenance)

    def unexpected_load(*args):
        pytest.fail('Reusing a frozen selection must not load any data.')

    monkeypatch.setattr(segmentation_experiments, 'annotation_gate', unexpected_load)
    settings = SimpleNamespace(use_ai_masks_without_review=True)
    doc = {'app': {'checkpoint_sha256': classifier_sha}}
    assert segmentation_experiments.select(settings, doc, v1, e1, tmp_path) == saved
    assert (deployment.read_bytes(), deployment.stat().st_mtime_ns) == before
    e1.write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError, match='different checkpoints or data'):
        segmentation_experiments.select(settings, doc, v1, e1, tmp_path)
