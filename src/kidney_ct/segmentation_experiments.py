"""Select segmentation decoding on validation and lock one dual-decoding test pass."""

import argparse
from dataclasses import replace
from itertools import product
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

from .annotation_data import AI_MASK_BANNER, AnnotationSettings, REVIEW_COLUMNS, load_cohorts, load_ledger
from .annotation_validation import annotation_gate
from .classification import claim_final_lock
from .config import CLASSES
from .files import digest, write_csv
from .inference import decode_logits, load_classifier, load_unet, mask_logits, predict, read_segmentation_deployment
from .phase1 import _json, _run_lock
from .segmentation import SegmentationDataset, restore_mask
from .segmentation_cli import committed_decision_rules
from .segmentation_eval import evaluate
from .segmentation_scoring import SegmentationScoreboard

LOG = logging.getLogger(__name__)
ZERO = (0., 0., 0., 0.)
GRID = tuple(sorted(((0., *values) for values in product((-2., -1., 0., 1., 2.), repeat=3)),
                    key=lambda offsets: (sum(map(abs, offsets)), offsets)))


def _data_provenance(settings):
    return {'split_sha256': digest(settings.metadata / 'splits.csv'),
            'image_mask_manifest_sha256': digest(settings.metadata / 'image_mask_manifest.csv'),
            'cohort_freeze_sha256': digest(settings.metadata / 'cohort_freeze.json'),
            'decision_rules_commit': committed_decision_rules(settings.workspace)}


def _validation_cases(settings, pairs, source, classifier):
    if any(item.split != 'val' for item, _ in pairs):
        raise ValueError('Offsets and decoding may be selected on validation only.')
    model = load_unet(source)
    options = model.preprocessing
    dataset = SegmentationDataset(settings.data, pairs, options)
    for index, (item, _) in enumerate(pairs):
        with Image.open(settings.data / item.image) as image:
            rgb = image.convert('RGB')
        truth = dataset.labels(index)
        logits = mask_logits(rgb, model).cpu()
        category = CLASSES.index(predict(rgb, classifier).category)
        yield item, truth, logits, dataset.box, category


def score_cases(cases, offsets, threshold, mode=None):
    board = SegmentationScoreboard(threshold)
    for item, truth, logits, box, category in cases:
        if item.split != 'val':
            raise ValueError('Experiment scores require validation cases only.')
        label = category if mode == 'classifier' else CLASSES.index(item.category) if mode == 'oracle' else None
        prediction = np.asarray(restore_mask(decode_logits(logits, offsets, label), box, truth.shape[::-1]))
        board.update(truth, prediction, normal=item.category == 'Normal')
    return board.report()


def grid_search(cases, threshold, grid=GRID):
    """Score each relative offset on validation on exactly the original pixel grid."""
    if not cases or any(item.split != 'val' for item, *_ in cases):
        raise ValueError('Offset tuning requires nonempty validation cases only.')
    scores = [SegmentationScoreboard(threshold) for _ in grid]
    numeric = np.asarray(grid, dtype=np.float32)
    for index_case, (item, truth, logits, box, _) in enumerate(cases, 1):
        width, height = truth.shape[::-1]
        index = np.arange(box.side**2, dtype=np.int32).reshape(box.side, box.side)
        lookup = np.asarray(box.inverse_mask(Image.fromarray(index), (width, height))).ravel()
        weights = np.bincount(lookup * 4 + truth.ravel(), minlength=box.side**2 * 4).reshape(-1, 4)
        used = weights.sum(1) != 0
        weights = weights[used].T.copy()
        features = logits.numpy().reshape(4, -1).T[used]
        labels = np.flatnonzero(weights.sum(1))
        for start in range(0, len(grid), 8):
            predictions = (features[None] + numeric[start:start+8, None, :]).argmax(2)
            for board, prediction in zip(scores[start:start+8], predictions):
                matrix = np.zeros((4, 4), dtype=np.int64)
                for label in labels:
                    matrix[label] = np.bincount(prediction, weights=weights[label], minlength=4).astype(np.int64)
                board.update_matrix(matrix, normal=item.category == 'Normal')
        if index_case % 20 == 0 or index_case == len(cases):
            LOG.info('E2 grid scored %d/%d validation images at %d offset settings', index_case, len(cases), len(grid))
    return [board.report() for board in scores]


def select(settings, doc, v1, e1, output):
    if not settings.use_ai_masks_without_review:
        raise ValueError('This experiment protocol requires the frozen AI-reference cohort.')
    LOG.warning(AI_MASK_BANNER)
    provenance = _data_provenance(settings)
    sources = {'V1': v1.resolve(), 'E1': e1.resolve()}
    fingerprints = {key: digest(value) for key, value in sources.items()}
    target = output / 'deployment.json'
    if target.exists():
        saved = json.loads(target.read_text(encoding='utf-8'))
        if saved['sources'] != fingerprints or saved['data'] != provenance or saved['classifier_sha256'] != doc['app']['checkpoint_sha256']:
            raise ValueError('The existing validation selection refers to different checkpoints or data.')
        return saved
    pairs = [(item, path) for item, path in annotation_gate(settings, 'train') if item.split == 'val']
    classifier = load_classifier(settings.workspace, doc['app'])
    threshold = doc['stone_scoring']['stone_min_area_px2_for_subset']
    candidates = []
    raw_best, best_cases = None, None
    for key, checkpoint in sources.items():
        cases = list(_validation_cases(settings, pairs, checkpoint, classifier))
        result = score_cases(cases, ZERO, threshold)
        row = {'experiment': key, 'source': key, 'offsets': ZERO, 'class_conditioned': False, **result}
        candidates.append(row)
        if raw_best is None or result['average']['dice'] > raw_best['average']['dice']:
            raw_best, best_cases = row, cases
    reports = grid_search(best_cases, threshold)
    index = max(range(len(GRID)), key=lambda i: reports[i]['average']['dice'])
    offsets = GRID[index]
    tuned = {'experiment': 'E2', 'source': raw_best['source'], 'offsets': offsets,
             'class_conditioned': False, **reports[index]}
    candidates.append(tuned)
    e3_source = max((raw_best, tuned), key=lambda row: row['average']['dice'])
    conditioned = score_cases(best_cases, e3_source['offsets'], threshold, 'classifier')
    candidates.append({'experiment': 'E3', 'source': raw_best['source'], 'offsets': e3_source['offsets'],
                       'class_conditioned': True, **conditioned})
    oracle = score_cases(best_cases, e3_source['offsets'], threshold, 'oracle')
    chosen = max(candidates, key=lambda row: row['average']['dice'])
    source = chosen['source']
    deploy = {'checkpoint': sources[source].relative_to(settings.workspace).as_posix(),
              'checkpoint_sha256': fingerprints[source], 'classifier_sha256': doc['app']['checkpoint_sha256'],
              'calibration_split': 'val', 'selection_split': 'val', 'seed': settings.seed,
              'data': provenance, 'sources': fingerprints,
              'chosen_experiment': chosen['experiment'], 'offsets': chosen['offsets'],
              'class_conditioned': chosen['class_conditioned'], 'validation_mean_dice': chosen['average']['dice']}
    grid_rows = [{'background': off[0], 'cyst': off[1], 'tumor': off[2], 'stone': off[3],
                  'validation_mean_dice': report['average']['dice']} for off, report in zip(GRID, reports)]
    write_csv(output / 'E2' / 'grid.csv', grid_rows[0], grid_rows)
    _json(output / 'E2' / 'validation.json', {'split': 'val', 'seed': settings.seed, **tuned})
    _json(output / 'E3' / 'validation.json', {'split': 'val', 'seed': settings.seed, 'classifier_predictions': conditioned, 'oracle': oracle,
                                            'source': e3_source['experiment'], 'offsets': e3_source['offsets']})
    _json(output / 'validation_comparison.json', {'split': 'val', 'images': len(pairs), 'candidates': candidates,
                                                  'oracle_for_diagnosis_only': oracle})
    _json(target, deploy)
    return deploy


def final(settings, doc, deployment, output):
    LOG.warning(AI_MASK_BANNER)
    params = json.loads(deployment.read_text(encoding='utf-8'))
    checkpoint = settings.workspace / params['checkpoint']
    sha = digest(checkpoint)
    chosen = read_segmentation_deployment(deployment, sha, doc['app']['checkpoint_sha256'])
    if chosen['data'] != _data_provenance(settings):
        raise ValueError('The frozen protocol changed after validation selection.')
    pairs = annotation_gate(settings, 'test')
    if any(item.split != 'test' for item, _ in pairs):
        raise ValueError('The locked test runner requires test cases only.')
    classifier = load_classifier(settings.workspace, doc['app'])
    segmenter = replace(load_unet(checkpoint), offsets=tuple(chosen['offsets']),
                        class_conditioned=chosen['class_conditioned'])
    items, _ = load_cohorts(settings)
    ledger = load_ledger(settings.metadata / 'annotation_log.csv', items, REVIEW_COLUMNS)
    threshold = doc['stone_scoring']['stone_min_area_px2_for_subset']
    identity = digest(deployment)
    lock_root = settings.outputs / 'segmentation' / 'locks'
    legacy = lock_root / 'final_locks' / f'{sha}.json'
    lock_key = identity if legacy.exists() and sha == chosen['sources']['V1'] else sha
    if legacy.exists() and lock_key == identity and not (any(chosen['offsets']) or chosen['class_conditioned']):
        raise ValueError('The unchanged V1 checkpoint is already locked. Its prior test result is the record.')
    with _run_lock(settings.outputs):
        claim_final_lock(lock_root, lock_key, force=False)
        _json(output / 'evaluation_provenance.json', {'deployment_sha256': identity, 'final_lock_sha256': lock_key,
                                                     'use_ai_masks_without_review': settings.use_ai_masks_without_review,
                                                     'disclosure': AI_MASK_BANNER, **chosen})
        report = evaluate(SegmentationDataset(settings.data, pairs, segmenter.preprocessing), classifier, segmenter,
                          ledger, output, output / 'test_examples.png', output / 'explanations.csv', sha,
                          threshold, '', False, doc['app']['checkpoint_sha256'], ai_masks=True, dual_decoding=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('select', 'test'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--v1', type=Path)
    parser.add_argument('--e1', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = AnnotationSettings.load(args.config)
    doc = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    torch.set_num_threads(doc['segmentation']['cpu_threads'])
    root = settings.outputs / 'segmentation' / 'experiments_v2'
    if args.phase == 'select':
        if not args.v1 or not args.e1 or args.final:
            parser.error('Selection requires --v1 and --e1.')
        LOG.info('Selected %s', select(settings, doc, args.v1, args.e1, root))
    else:
        if not args.final:
            parser.error('Testing requires --final.')
        final(settings, doc, root / 'deployment.json', root / 'final')


if __name__ == '__main__':
    main()
