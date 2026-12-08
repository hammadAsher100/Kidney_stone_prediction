"""Assemble submission paths and tables from the saved experiment artifacts."""

import argparse
import json
import logging
from pathlib import Path

import torch
import yaml

from .annotation_data import AnnotationSettings, read_rows
from .files import atomic_bytes, digest, write_csv
from .phase1 import _json

LOG = logging.getLogger(__name__)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _stable_bytes(path, data):
    if not path.is_file() or path.read_bytes() != data:
        atomic_bytes(path, data)


def publish(config: Path) -> Path:
    settings = AnnotationSettings.load(config)
    doc = yaml.safe_load(config.read_text(encoding='utf-8'))
    base = settings.outputs / 'segmentation' / 'experiments_v2'
    directory = base / 'final'
    deploy = _read(base / 'deployment.json')
    proof = _read(directory / 'evaluation_provenance.json')
    if proof['deployment_sha256'] != digest(base / 'deployment.json'):
        raise ValueError('The final test report belongs to a different deployment.')
    metrics = _read(directory / 'test_metrics.json')
    if metrics['checkpoint_sha256'] != deploy['checkpoint_sha256'] or 'decoding' not in metrics:
        raise ValueError('Both test decodings must have been scored for the chosen model.')
    out = settings.outputs / 'submission'
    out.mkdir(parents=True, exist_ok=True)
    workspace = settings.workspace
    train = workspace / deploy['checkpoint']
    classify = workspace / doc['app']['checkpoint']
    saved_preprocessing = torch.load(train, weights_only=True, map_location='cpu')['preprocessing']
    _json(out / 'segmentation_preprocessing.json', saved_preprocessing)
    cmetrics = _read(classify.parent / 'test_metrics.json')
    rows = [{'class': key, **value} for key, value in cmetrics['per_class'].items()]
    write_csv(out / 'classification_metrics.csv', rows[0], rows)
    masks = {row['image_path']: row['mask_path'] for row in read_rows(settings.metadata / 'image_mask_manifest.csv')}
    frozen_splits = read_rows(settings.metadata / 'splits.csv')
    for split in ('train', 'val', 'test'):
        rows = [{**row, 'segmentation_mask': masks.get(row['relative_path'], '')} for row in frozen_splits
                if row['split'] == split and row['is_duplicate_excluded'] == 'false' and row['exclusion_reason'] == 'none']
        write_csv(out / f'{split}_images.csv', rows[0], rows)

    crun = _read(classify.parent / 'training_config.json')
    srun = _read(train.parent / 'run.json')
    sopts = srun['options']
    rows = [{'model': 'classification', 'architecture': crun['architecture'], 'loss': crun['loss'],
             'optimizer': crun['optimizer'], 'learning_rate': crun['learning_rate_initial'],
             'batch_size': crun['batch_size'], 'epochs_configured': crun['epochs_configured'],
             'epochs_completed': len(read_rows(classify.parent / 'history.csv')),
             'class_handling': json.dumps(crun['class_weights_used_by_class'], sort_keys=True)},
            {'model': 'segmentation', 'architecture': 'U-Net with ImageNet ResNet18',
             'loss': 'Pixel-weighted cross entropy plus soft lesion Dice', 'optimizer': srun['optimizer'],
             'learning_rate': sopts['learning_rate'], 'batch_size': sopts['batch_size'],
             'epochs_configured': sopts['epochs'], 'epochs_completed': len(read_rows(train.parent / 'history.csv')),
             'class_handling': json.dumps(srun['class_weights_clipped'], sort_keys=True)}]
    write_csv(out / 'model_settings.csv', rows[0], rows)

    explanations = directory / 'explanations.csv'
    example_rows = read_rows(explanations)
    if len(example_rows) < 5 or any(row['Why'] for row in example_rows):
        raise ValueError('Final examples are incomplete or the Why column is already filled.')
    final_explanations = settings.outputs / 'explanations.csv'
    if final_explanations.exists() and final_explanations.read_bytes() != explanations.read_bytes():
        v1_lock_dirs = [path for path in settings.outputs.joinpath('segmentation').glob('test_*/test_metrics.json')
                        if _read(path).get('checkpoint_sha256') == deploy['sources']['V1']]
        if len(v1_lock_dirs) != 1:
            raise ValueError('Cannot unambiguously archive the existing V1 explanation file.')
        legacy = v1_lock_dirs[0].parent / 'explanations.csv'
        if legacy.exists() and legacy.read_bytes() != final_explanations.read_bytes():
            raise ValueError('Existing explanation edits would be lost.')
        _stable_bytes(legacy, final_explanations.read_bytes())
    _stable_bytes(final_explanations, explanations.read_bytes())

    figure = settings.outputs / 'figures'
    entries = {
        'Class-count bar chart': figure / 'class_counts.png',
        'Classification learning curves': figure / f'{classify.parent.name}_loss_accuracy.png',
        'Classification confusion matrix': figure / f'{classify.parent.name}_confusion_matrix.png',
        'Classification metrics table': out / 'classification_metrics.csv',
        'Classification overall test metrics and checkpoint provenance': classify.parent / 'test_metrics.json',
        'Segmentation learning curves': train.parent / 'learning_curves.png',
        'Segmentation test Dice and IoU for both decodings': directory / 'test_metrics.json',
        'First segmentation test result (V1)': settings.outputs / 'segmentation' / 'test_metrics.json',
        'Segmentation test examples': directory / 'test_examples.png',
        'Explanations with blank Why': final_explanations,
        'Train image list': out / 'train_images.csv', 'Validation image list': out / 'val_images.csv',
        'Test image list': out / 'test_images.csv',
        'Image-to-mask list': settings.metadata / 'image_mask_manifest.csv',
        'PNG masks': settings.data / 'masks', 'Original AI proposals (LabelMe JSON)': settings.data / 'ai_proposals',
        'LabelMe annotations used to build masks': settings.data / 'annotations',
        'Classifier checkpoint': classify, 'Classifier preprocessing': classify.parent / 'preprocessing.json',
        'Segmentation checkpoint': train, 'Segmentation preprocessing': out / 'segmentation_preprocessing.json',
        'Segmentation deployment': base / 'deployment.json', 'Run instructions': workspace / 'README.md',
        'Model settings table': out / 'model_settings.csv',
    }
    checklist = out / 'deliverable_checklist.csv'
    write_csv(checklist, ('item', 'path'), [{'item': label, 'path': path.relative_to(workspace).as_posix()
                                           if path.exists() else 'MISSING'} for label, path in entries.items()])
    return checklist


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    logging.basicConfig(level=logging.INFO)
    LOG.info('Checklist at %s', publish(parser.parse_args().config.resolve()))
