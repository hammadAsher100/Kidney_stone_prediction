"""Paired, group-aware comparison of KSSD E0 experiment outputs."""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def read(path: Path) -> dict[tuple[str, str], dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    return {(r['source'], r['lesion']): r for r in rows}


def num(row: dict, key: str) -> float:
    return float(row[key]) if row[key] not in ('', None) else 0.0


def bootstrap(base: dict, candidate: dict, repeats: int = 5000) -> dict:
    grouped = defaultdict(list)
    for key, left in base.items():
        if left['image_class'] != left['lesion']:
            continue
        right = candidate[key]
        grouped[left['group_id']].append((left['lesion'], num(right, 'dice') - num(left, 'dice')))
    keys = sorted(grouped)
    rng = np.random.default_rng(42)
    values = {c: [] for c in ('Cyst', 'Tumor', 'Stone')}
    macros = []
    for _ in range(repeats):
        draws = rng.integers(0, len(keys), size=len(keys))
        per_class = defaultdict(list)
        for index in draws:
            for cls, delta in grouped[keys[index]]:
                per_class[cls].append(delta)
        if all(per_class[c] for c in values):
            class_means = [float(np.mean(per_class[c])) for c in values]
            for cls, result in zip(values, class_means):
                values[cls].append(result)
            macros.append(float(np.mean(class_means)))
    return {**{c: np.quantile(v, [.025, .975]).tolist() for c, v in values.items()},
            'macro': np.quantile(macros, [.025, .975]).tolist(),
            'groups': len(keys), 'resamples': repeats}


def summary(rows: dict) -> dict:
    result = {}
    for cls in ('Cyst', 'Tumor', 'Stone'):
        subset = [r for r in rows.values() if r['lesion'] == cls]
        positives = [r for r in subset if r['image_class'] == cls]
        normal = [r for r in subset if r['image_class'] == 'Normal']
        tp, fp, fn = (sum(int(r[k]) for r in subset) for k in ('tp', 'fp', 'fn'))
        result[cls] = {
            'positive_cases': len(positives),
            'mean_positive_dice': float(np.mean([num(r, 'dice') for r in positives])),
            'mean_positive_iou': float(np.mean([num(r, 'iou') for r in positives])),
            'sensitivity': sum(int(r['detected']) for r in positives) / max(1, len(positives)),
            'pooled_dice': 2*tp/max(1, 2*tp+fp+fn),
            'pixel_precision': tp/max(1, tp+fp), 'false_positive_pixels': fp,
            'false_positive_components': sum(int(r['fp_components']) for r in subset),
            'normal_false_positive_pixels': sum(int(r['fp']) for r in normal),
            'normal_images_with_false_positives': sum(int(r['fp']) > 0 for r in normal),
        }
        if cls == 'Stone':
            tiny = [r for r in positives if int(r['truth_pixels']) < 20]
            result[cls]['small_stone_cases'] = len(tiny)
            result[cls]['small_stone_mean_dice'] = float(np.mean([num(r, 'dice') for r in tiny])) if tiny else None
    result['macro_positive_dice'] = float(np.mean([result[c]['mean_positive_dice'] for c in ('Cyst', 'Tumor', 'Stone')]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resamples', type=int, default=5000)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output exists; use a new destination')
    root = args.results
    arms = {name: read(root / f'{name}_per_image.csv') for name in ('e0', 'full_frame', 'stone_crop')}
    if not (arms['e0'].keys() == arms['full_frame'].keys() == arms['stone_crop'].keys()):
        parser.error('Per-image cases differ across arms')
    report = {'validation_only': True, 'sealed_test_used': False,
              'group_ids_are_verified_patient_ids': False,
              'models': {name: summary(rows) for name, rows in arms.items() if name != 'e0'},
              'E0': summary(arms['e0']), 'paired_group_bootstrap_95pct_delta_vs_E0': {},
              'per_image_change_counts': {}}
    for name in ('full_frame', 'stone_crop'):
        report['paired_group_bootstrap_95pct_delta_vs_E0'][name] = bootstrap(arms['e0'], arms[name], args.resamples)
        counts = {}
        for cls in ('Cyst', 'Tumor', 'Stone'):
            keys = [key for key, r in arms['e0'].items() if r['image_class'] == cls and r['lesion'] == cls]
            deltas = [num(arms[name][k], 'dice') - num(arms['e0'][k], 'dice') for k in keys]
            counts[cls] = {'positive_images': len(keys), 'improved': sum(d > 1e-9 for d in deltas),
                           'worse': sum(d < -1e-9 for d in deltas), 'unchanged': sum(abs(d) <= 1e-9 for d in deltas),
                           'mean_delta': float(np.mean(deltas))}
        report['per_image_change_counts'][name] = counts
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (args.out.parent / 'paired_deltas.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = ['model', 'source', 'group_id', 'image_class', 'lesion', 'e0_dice', 'candidate_dice', 'delta_dice',
                  'e0_fp', 'candidate_fp', 'candidate_fp_components']
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for name in ('full_frame', 'stone_crop'):
            for key, left in arms['e0'].items():
                right = arms[name][key]
                writer.writerow({'model': name, 'source': left['source'], 'group_id': left['group_id'],
                                 'image_class': left['image_class'], 'lesion': left['lesion'],
                                 'e0_dice': left['dice'], 'candidate_dice': right['dice'],
                                 'delta_dice': num(right, 'dice') - num(left, 'dice'),
                                 'e0_fp': left['fp'], 'candidate_fp': right['fp'],
                                 'candidate_fp_components': right['fp_components']})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
