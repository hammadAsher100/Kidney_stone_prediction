# Generalization checks and repository preservation

**Keep E0.** The earlier 79-image development replay remains mean Dice 0.30565 and IoU 0.25591, with Stone Dice 0.40943 and 14/22 overlap detections. All scores measure agreement with automated references. The study has no independent medical ground truth, patient identifiers or sealed-test evaluation.

## Cyst component suppression

Of the 9,783 false pixels on the 19 validation Cyst frames in the [earlier study](LOCALIZATION_STUDY.md), 9,713 were disconnected from the reference. To avoid selecting against those examples again, this phase used only the 200 training Cysts for decoding decisions. Frozen groups and near-duplicate links were merged transitively. The original cohort has 108 images in 72 groups connected to round one. The transfer cohort has 92 images in 92 other groups. The original cohort may include E0 training images. Transfer groups are separate from that pool, but previous research has used them. Neither cohort is an untouched test set.

A component uses eight-connected pixels. Strict keeps a complete E0 component only if it touches the inverse-mapped horizontal reflection prediction. Remote suppresses unsupported components only if a supported component exists and the distance to supported pixels exceeds one eighth of the shorter image dimension. Neither assumes the largest component is valid. Neither uses the kidney prompt. The gate required no losses of detection, precision or Dice and fewer false pixels **and** components in each cohort.

| Cohort | Rule | Detections | Dice | Pixel precision | False pixels | False components |
|---|---|---:|---:|---:|---:|---:|
| Original | E0 | 44/108 | .22361 | .37446 | 28,292 | 132 |
| Original | Strict | 36/108 | .20902 | .44542 | 20,236 | 61 |
| Original | Remote | 43/108 | .22375 | .38792 | 26,390 | 104 |
| Original | Shift veto | 44/108 | .22361 | .37446 | 28,292 | 132 |
| Transfer | E0 | 16/92 | .03673 | .10536 | 56,325 | 240 |
| Transfer | Strict | 13/92 | .03358 | .10398 | 47,462 | 136 |
| Transfer | Remote | 14/92 | .03537 | .10084 | 53,614 | 200 |
| Transfer | Shift veto | 16/92 | .03673 | .10539 | 56,307 | 239 |

On transfer groups, Remote reduced false pixels by 29.47 per image on average. Its paired bootstrap 95% interval was −47.55 to −14.93 pixels, versus −.00576 to +.00161 for the change in Dice (10,000 group draws, seed 42). The lost detections included a .744 Dice case in the original cohort. The follow-up shift veto therefore protected whole components touching either inverse-aligned prediction from an additional 16-pixel horizontal or vertical translation. It checked 15 original and 27 transfer images where Remote proposed a deletion. Preserving all detections left essentially no reduction in false positives. **None qualified for validation.**

## Why Tumor rescue failed to transfer

The analysis held A epoch six, classifier routing, original E0 offsets and preprocessing fixed. The comparison includes only fallback triggers for the pixel counts. Validation had 9 triggers in 8 groups among 23 images. Transfer had 4 triggers in 4 groups among 18 moderate-tier slices outside the original and A segmentation training groups. These groups may have contributed to classifier training.

| Fallback stage | Trigger hits | Overlap pixels | False pixels |
|---|---:|---:|---:|
| Validation, A | 4/9 | 16,989 | 9,928 |
| Validation, reflection-filtered A | 4/9 | 16,989 | 6,882 |
| Transfer, A | 1/4 | 1,019 | 10,446 |
| Transfer, reflection-filtered A | 0/4 | 0 | 612 |

- **Spatial inconsistency.** Reflection eliminated the only transfer hit, tumor_02276 (raw Dice .65488). It preserved false foreground in tumor_02258. Unfiltered transfer precision was only .08888, so removing the filter alone is a poor solution.
- **Localization versus score.** As an oracle diagnostic, rank pixels by the Tumor logit minus background with fixed offsets and take the reference-sized top area. Ties receive fractional credit. No reference size is available to inference. A ranked zero reference pixels in this area on 02217 and 02258, even though its peak margin outside the reference was positive. On 00972, 69% of the top area overlapped, but the peak reference margin was −.856. That case is consistent with an overly conservative score. A global monotonic calibration cannot fix incorrect spatial ranking. Four triggers cannot establish a reliable calibration curve.
- **Preprocessing and sources.** All 41 mask round trips through 512-pixel letterboxing had Dice above .986. Median triggered reference areas were 2,183 and 2,015.5 pixels. Both sets used BiomedParse-family targets. Transfer masks were selected by a different moderate-confidence recovery process, with identical M1/M2 masks counting as one source. Neither target correctness nor source shift can be isolated from sampling. Small geometric errors do not explain the observed failures on their own.
- **Selection uncertainty.** The filtered fallback retained gains over E0 in four of eight triggered validation groups and zero of four transfer groups. Reflection itself added no detections. A descriptive two-sided Fisher exact comparison gives p=.208. These few events and prior inspection of the validation results preclude attributing the gap to model overfitting alone. The 0.34202 development mean is insufficient evidence to deploy.

A higher-value next experiment would independently verify lesion locations across annotation sources before training a localizer. Measure candidate recall before suppression, with a fixed false-region budget and a previously unused patient-level cohort.

## Reproduction and preservation

Use the private assets described in the localization study and the existing Python environment. No GPU is needed. Run from the project root.

```powershell
python scripts/spatial_views.py
python scripts/spatial_decode.py
python scripts/spatial_guard.py
python scripts/tumor_drift.py
python -m pytest -q
```

[Local evidence](outputs/spatial_study) includes per-case CSVs and aggregate JSON for the original comparison, shift veto and Tumor mechanism analysis. The transfer cohorts remain in the training partition. No new reference masks were generated.

The starting branch contained nine commits after proposals_branch at d31b9be. Of 48 modified paths, only PROGRESS.md and app/ui/examples.py overlapped those commits. The original workspace had 47 modified paths and an untracked progress file. The private snapshot in outputs/preservation/57f8b7c contains 146 non-data files and a separate pre-change status inventory. It excludes project_data, model weights, outputs and environment caches. The research branch still depends on preexisting local work and private data.

New ignore rules cover 510 untracked annotations, 510 masks, 510 overlays, 507 proposals and two ZIP files. Existing tracked files remain tracked. No data were deleted or untracked. Use git status --ignored for local visibility. All changes for this phase were committed locally using explicit file lists.
