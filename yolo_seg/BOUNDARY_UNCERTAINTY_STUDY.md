# Boundary uncertainty experiment

## Why this experiment

Published work supports representing uncertain segmentation boundaries explicitly when annotations are noisy. Yeung et al. describe a boundary-uncertainty band for biomedical segmentation; a 2024 survey also documents how imperfect medical labels can limit model performance. nnU-Net Revisited emphasizes rigorous comparisons and strong baselines over assuming a newer architecture will win. These results motivate a narrow loss ablation here; they do not imply the same gain on this dataset.

- [Incorporating Boundary Uncertainty into loss functions for biomedical image segmentation](https://arxiv.org/abs/2111.00533)
- [A survey of label-noise deep learning for medical image analysis](https://doi.org/10.1016/j.media.2024.103166)
- [nnU-Net Revisited (MICCAI 2024)](https://papers.miccai.org/miccai-2024/paper/2847_paper.pdf)

## Method

The previous three specialists used confidence-weighted cross-entropy and Dice. This ablation keeps the E0 U-Net initialization, frozen classifier, cohort, 512-pixel preprocessing, sampling, augmentations, 600 updates per class, optimizer, learning rates, scheduler, and validation procedure fixed. It applies a 3x3 morphological boundary band to the binary pseudo-mask and gives those pixels half the loss weight. Mask interiors and non-boundary pixels keep full weight. Set `--boundary-weight 1.0` to reproduce the original loss.

The intended hypothesis is limited: reducing dependence on uncertain mask edges may help fit the existing reference masks. It cannot recover a missing lesion or move a mislabeled lesion to its true location. It is an ablation of the loss, not an implementation of the full method in the cited paper.

Training used a Colab Tesla T4, AdamW (body LR 1e-5, head LR 3e-5, weight decay 1e-4), cosine decay, batch size 4, and seed 42. The classifier was frozen. The cohort had 600 training images per class and 15 Normal, 19 Cyst, 22 Tumor, and 22 Stone validation images. Train/validation groups were disjoint in the manifest. The sealed test partition was not bundled or evaluated. Manifest group IDs are not verified patient IDs.

## Frozen validation results

Dice and IoU are means over positive images for the relevant class. Precision is pooled pixel precision. Sensitivity is the fraction of positive images with at least one overlapping predicted pixel.

| Class | Boundary Dice | E0 Dice | Delta | Boundary sensitivity | E0 sensitivity | Boundary precision | E0 precision | Boundary FP pixels | E0 FP pixels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cyst | 0.1378 | 0.1263 | +0.0115 | 0.2105 | 0.2632 | 0.1749 | 0.0692 | 3,533 | 9,918 |
| Tumor | 0.2464 | 0.3738 | -0.1274 | 0.3636 | 0.4545 | 0.8432 | 0.6835 | 12,794 | 41,745 |
| Stone | 0.4007 | 0.4094 | -0.0087 | 0.5909 | 0.6364 | 0.5777 | 0.5869 | 454 | 454 |

The boundary-weighted Cyst branch improved positive-case Dice on 3/19 images, regressed on 3/19, and tied on 13. Tumor improved on 3/22, regressed on 7/22, and tied on 12. Stone improved on 6/22, regressed on 7/22, and tied on 9. Group-bootstrap 95% intervals for mean Dice delta were Cyst [-0.0109, 0.0408], Tumor [-0.2953, 0.0038], and Stone [-0.0739, 0.0489]. Each interval includes zero. The intervals resample manifest groups, whose patient-level identity is unknown.

For the nine Stone references with fewer than 20 foreground pixels, Dice was 0.3615 for the boundary specialist and 0.3515 for E0. The full Stone cohort did not improve.

## Decision and limitations

This loss change did not establish a dependable gain and did not move any class near 0.70 Dice. The Cyst mean increase came with lower detection sensitivity. Tumor and full-cohort Stone Dice regressed. E0 remains deployed; the three experimental branches are not integrated into the app.

All measurements are agreement with source-derived or automatically generated masks, not independent medical ground truth. Better Dice against these references would not by itself establish better lesion accuracy. Reaching a substantially higher and scientifically meaningful score likely requires accurate, independently reviewed development masks, patient-level split identifiers, and evaluation on groups not used for tuning. No new architecture sweep is justified by this experiment.

Machine-readable metrics and per-image rows are retained locally under `yolo_seg/target_600/specialist_training/boundary_v1/`. The sealed test partition was excluded.
