"""Diagnose v1 with real masks and an unchanged validation checkpoint."""

import argparse
from collections import defaultdict
import logging
from pathlib import Path
import random

import numpy as np
from PIL import Image
from scipy import ndimage
import yaml

from .annotation_data import AnnotationSettings, PIXEL_LABELS, load_cohorts, read_rows
from .annotation_geometry import COLORS, read_mask
from .files import digest, write_csv
from .phase1 import _json

LOG = logging.getLogger(__name__)


def _rows(s):
    cohort, _ = load_cohorts(s)
    masks = {row['image_path']: s.data / row['mask_path']
             for row in read_rows(s.metadata / 'image_mask_manifest.csv')}
    return [(item, masks[item.image]) for item in cohort if item.image in masks]


def mapping_check(settings, options, model, output):
    """Assert the exact label IDs used by loss, score, and image restoration."""
    import torch
    from .segmentation import SegmentationDataset, mask_loss, pixel_scores

    train = [p for p in _rows(settings) if p[0].split == 'train']
    rng = random.Random(settings.seed)
    rows = []
    for category, label in PIXEL_LABELS.items():
        sample = rng.sample([p for p in train if p[0].category == category], 5)
        full = SegmentationDataset(settings.data, sample, options)
        cropped = SegmentationDataset(settings.data, sample, options, train=True)
        for index, (item, _) in enumerate(sample):
            x, gt, _ = full[index]
            expected = {0, label}
            crop = set(cropped[index][1].unique().tolist())
            if set(gt.unique().tolist()) != expected or not crop <= expected:
                raise AssertionError(f'{item.image}: input labels violate the channel contract.')
            with torch.inference_mode():
                logits = model.model(x[None])
            if logits.shape != (1, 4, *x.shape[-2:]) or not torch.isfinite(logits).all():
                raise AssertionError(f'{item.image}: invalid v1 output channels.')
            rows.append({'image': item.image, 'class': category, 'gt_ids': str(sorted(expected)),
                         'crop_ids': str(sorted(crop)), 'output_channel': label})
        right = torch.full((1, 4, 4, 4), -8.)
        right[:, label] = 8.
        gt = torch.full((1, 4, 4), label, dtype=torch.long)
        assert mask_loss(right, gt, torch.ones(4)) < mask_loss(right.roll(1, 1), gt, torch.ones(4))
        assert torch.all(right.argmax(1) == label)
        if label:
            assert pixel_scores(gt[0].numpy(), right.argmax(1)[0].numpy(), label) == (1., 1.)
    write_csv(output / 'class_mapping.csv', rows[0], rows)
    LOG.info('Passed real mapping checks for %d images.', len(rows))


def scan(settings, options, model, output, history):
    from matplotlib.figure import Figure
    from .inference import mask_views, predict_mask
    from .segmentation import pixel_scores

    groups = defaultdict(list)
    rows = _rows(settings)
    for item, path in rows:
        mask = read_mask(path, item) != 0
        groups[item.split, item.category].append((float(mask.mean()), int(ndimage.label(mask)[1]),
                                                   bool(mask[[0, -1]].any() or mask[:, [0, -1]].any())))
    quantiles = (0, .1, .25, .5, .75, .9, 1)
    def summary(index, samples):
        return {f'q{100*q:g}': float(np.quantile([sample[index] for sample in samples], q)) for q in quantiles}
    metrics = [{'split': split, 'class': category, 'n': len(samples),
                **{f'area_{k}': v for k, v in summary(0, samples).items()},
                **{f'components_{k}': v for k, v in summary(1, samples).items()},
                'border_touch_share': float(np.mean([p[2] for p in samples]))}
               for (split, category), samples in sorted(groups.items())]
    write_csv(output / 'mask_statistics.csv', metrics[0], metrics)

    picks = set()
    rng = random.Random(settings.seed)
    for category in PIXEL_LABELS:
        choices = [p[0].image for p in rows if p[0].split == 'val' and p[0].category == category]
        picks.update(rng.sample(choices, 6))
    panels, cyst_rows = defaultdict(list), []
    confusion = np.zeros((4, 4), dtype=np.int64)
    counts = np.zeros(4, dtype=np.int64)
    values = {split: defaultdict(list) for split in ('train', 'val')}
    for item, path in rows:
        if item.split not in values:
            continue
        truth = read_mask(path, item)
        with Image.open(settings.data / item.image) as image:
            rgb = image.convert('RGB')
        pred = np.asarray(predict_mask(rgb, model))
        if item.split == 'val':
            confusion += np.bincount((truth * 4 + pred).ravel(), minlength=16).reshape(4, 4)
            counts[np.unique(pred)] += 1
        for category, label in PIXEL_LABELS.items():
            if not label:
                continue
            score = pixel_scores(truth, pred, label)
            if score is not None:
                values[item.split][category].append(score[0])
            if item.split == 'val' and category == 'Cyst':
                cyst_rows.append({'image': item.image, 'class': item.category,
                                  'gt_pixels': int((truth == label).sum()),
                                  'predicted_pixels': int((pred == label).sum()),
                                  'cyst_dice': score[0] if score is not None else ''})
        if item.image in picks:
            _, gt_overlay = mask_views(rgb, Image.fromarray(truth), COLORS)
            _, pred_overlay = mask_views(rgb, Image.fromarray(pred), COLORS)
            panels[item.category].append((item.image, rgb, gt_overlay, pred_overlay))
    classes = ('Background', 'Cyst', 'Tumor', 'Stone')
    write_csv(output / 'validation_pixel_confusion.csv', ('gt', *classes),
              [{'gt': name, **dict(zip(classes, row.tolist()))} for name, row in zip(classes, confusion)])
    write_csv(output / 'validation_cyst_dice.csv', cyst_rows[0], cyst_rows)
    _json(output / 'diagnostics.json', {'predicted_images': dict(zip(classes, counts.tolist())),
                                       'full_frame_dice': {split: {k: float(np.mean(v)) for k, v in data.items()}
                                                           for split, data in values.items()}})
    sheet = Figure(figsize=(13, 32), layout='constrained')
    axes = sheet.subplots(12, 6)
    for index, (name, ct, gt, pred) in enumerate(p for category in PIXEL_LABELS for p in panels[category]):
        for j, (visual, title) in enumerate(zip((ct, gt, pred), (name, 'AI reference overlay', 'V1 prediction overlay'))):
            axis = axes[index // 2, (index % 2) * 3 + j]
            axis.imshow(visual)
            axis.set_title(title, fontsize=9)
            axis.axis('off')
    sheet.savefig(output / 'validation_contact_sheet.png', dpi=135)
    hist = read_rows(history)
    figure = Figure(figsize=(12, 4), layout='constrained')
    loss, dice = figure.subplots(1, 2)
    epochs = [int(row['epoch']) for row in hist]
    for split in ('train', 'val'):
        loss.plot(epochs, [float(row[f'{split}_loss']) for row in hist], label=split)
    dice.plot(epochs, [float(row['train_mean_dice']) for row in hist], label='Train macro (crops)')
    best = max(hist, key=lambda row: float(row['val_mean_dice']))
    for category in classes[1:]:
        curve, = dice.plot(epochs, [float(row[f'val_mean_dice_{category.lower()}']) for row in hist],
                           label=f'Val {category}')
        dice.scatter([int(best['epoch'])], [np.mean(values['train'][category])], color=curve.get_color(),
                     marker='x', label=f'Train {category} (best checkpoint, full images)')
    for axis, title, ylabel in ((loss, 'Training and validation loss', 'Loss'), (dice, 'V1 Dice', 'Dice')):
        axis.set(xlabel='Epoch', ylabel=ylabel, title=title)
        axis.legend(fontsize=7)
    figure.savefig(output / 'v1_curves.png', dpi=160)


def kidneys(settings, output):
    from .biomedparse_v1 import load_text_predictor, model_record

    candidates = _rows(settings)
    root = settings.outputs / 'auto_local_cpu'
    rng = random.Random(settings.seed)
    target = output / 'kidney_prompt_iou.csv'
    rows = read_rows(target) if target.exists() else []
    done = {row['image'] for row in rows}
    predictor = None
    for category in list(PIXEL_LABELS)[1:]:
        samples = rng.sample([p for p in candidates if p[0].split == 'train' and p[0].category == category], 30)
        for item, path in samples:
            if item.image in done:
                continue
            if predictor is None:
                predictor = load_text_predictor(root / 'BiomedParse', settings.checkpoint.parent / 'biomedparse_v1.pt',
                                                root / 'clip_tokenizer', device='cpu')
            with Image.open(settings.data / item.image) as image:
                rgb = np.asarray(image.convert('RGB'))
            mask = read_mask(path, item) != 0
            kidney = np.asarray(predictor(rgb, 'kidney')) > .5
            score = float((mask & kidney).sum() / (mask | kidney).sum())
            rows.append({'image': item.image, 'class': category, 'iou': score,
                         'likely_whole_kidney': score > .9, 'kidney_pixels': int(kidney.sum())})
            write_csv(target, rows[0], rows)
            LOG.info('%d/90 kidney prompts scored', len(rows))
    _json(output / 'kidney_prompt_summary.json', {'model': model_record(), 'threshold': .5,
          'classes': {cat: {'images': len(vals), 'mean_iou': float(np.mean(vals)), 'median_iou': float(np.median(vals)),
                            'above_0.9': sum(v > .9 for v in vals), 'share_above_0.9': float(np.mean(np.array(vals) > .9))}
                      for cat in list(PIXEL_LABELS)[1:]
                      for vals in [[float(row['iou']) for row in rows if row['class'] == cat]]}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('mapping', 'scan', 'kidneys'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, help='Explicit V1 checkpoint for reproducible re-runs')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = AnnotationSettings.load(args.config)
    output = settings.outputs / 'segmentation' / 'diagnostics_v1'
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'kidneys':
        kidneys(settings, output)
        return
    import torch
    from .inference import load_unet

    torch.set_num_threads(4)
    options = yaml.safe_load(args.config.read_text(encoding='utf-8'))['segmentation']
    if args.checkpoint is None and options.get('deployment'):
        parser.error('The app uses a new deployment. Pass the original V1 --checkpoint.')
    checkpoint = args.checkpoint or settings.workspace / options['checkpoint']
    if args.checkpoint is None and digest(checkpoint) != options['checkpoint_sha256']:
        raise ValueError('V1 checkpoint SHA-256 mismatch.')
    seg = load_unet(checkpoint)
    options.update(seg.preprocessing)
    if args.stage == 'mapping':
        random.seed(settings.seed)
        torch.manual_seed(settings.seed)
        mapping_check(settings, options, seg, output)
    else:
        scan(settings, options, seg, output, checkpoint.parent / 'history.csv')


if __name__ == '__main__':
    main()
