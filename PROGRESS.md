# KSSD experiment progress

## Repository setup

- Experiment branch: `hammad_branch/experiment`, created from local `main` commit `d23fef7` in a sibling worktree.
- The original dirty worktree was preserved as `hammad_branch/preserved`; no stash, reset, clean, or deletion was used. No push, merge, or change to `main` was made.
- Initial local `main` frozen split SHA-256: `3456f402e0330871063d6004ad0d8390bacd4495d47f11e3859606da8be6d63a`.
- The pre-experiment `Architecture_Plan.md` backup is local at `.local_archive/Architecture_Plan.pre_experiment.md`; it is not a dataset or model artifact and is kept out of the commit.

## Phase 0 — protocol recorded

Committed `de7ced6 docs: define KSSD stone experiment phases`. `Architecture_Plan.md` retains older sections as superseded context and adds the current four phases, their inputs, outputs, acceptance conditions, risks, split/test rules, and audit discrepancy notes.

## Phase 1 — KSSD raster audit and rescoring

**Code:** `yolo_seg/kssd_phase1.py` (versioned audit, raster export, E0/specialist scoring, saved two-stage scoring, and group bootstrap). **Regression tests:** `tests/test_kssd_phase1.py`.

**Integrity checks and audit results**

- Frozen split SHA-256 matched the known value. The KSSD archive SHA-256 is `f9a672840d1a93e3dd3583c129e2ed9ac17e054460a58ce6c9596b0aa8417fb6`, matching `audit_v1`.
- Fresh `audit_v2`: 838 KSSD image rows; 564 unique exact-match training rows; 131 validation rows; 129 test-image hash matches with zero KSSD mask reads; 14 ambiguous rows. The 564/566/568 figures count unambiguous unique training rows, distinct project training sources, and older matching KSSD rows differently; see the audit explanation in `Architecture_Plan.md`.
- 131 validation raster references were exported using grayscale `>127`. No polygon conversion or polygon fidelity gate was applied.
- Train and validation matches cover 103 and 75 frozen filename-derived groups, with zero overlap. This does not prove patient independence because patient IDs are unavailable.
- Test images were decoded only for exact pixel hashes. No project test mask, KSSD test mask, test prediction, or test inference was accessed. The old `sealed_test_match_mask_not_read` producer was found in `yolo_seg/stone_two_stage.py`; its test action was hash-only and is allowed by the current policy.
- No per-image legacy KSSD rejection log was found in local `outputs/` or `yolo_seg/`. Therefore the historical 55 polygon/geometry-rejected matches cannot be individually recovered or reclassified. Existing reject records were not erased.

**Validation metrics**

These are mean per-image agreement scores against KSSD raster annotations, not medical ground truth. Decoder settings were frozen. The two-stage model is the saved YOLO11n detector plus the saved E0-initialized crop U-Net, run with its recorded detector/crop thresholds.

Detection sensitivity is the fraction of positive references with at least one overlapping predicted foreground pixel; an unrelated false-positive region does not count as a detection.

| Model/reference | Images | Dice | IoU | Precision | Sensitivity | Detection sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| E0 / KSSD validation | 131 | 0.4163 | 0.3387 | 0.6188 | 0.3965 | 0.6947 |
| YOLO11n + crop U-Net / KSSD validation | 131 | 0.9231 | 0.8636 | 0.8858 | 0.9753 | 1.0000 |
| E0 / KSSD-only, no old mask | 116 | 0.3934 | 0.3185 | 0.6020 | 0.3797 | 0.7069 |
| YOLO11n + crop U-Net / KSSD-only, no old mask | 116 | 0.9244 | 0.8658 | 0.8880 | 0.9753 | 1.0000 |
| E0 / KSSD, GT area <=20 px | 24 | 0.6295 | 0.5310 | 0.6014 | 0.7374 | 0.8333 |
| YOLO11n + crop U-Net / KSSD, GT area <=20 px | 24 | 0.9143 | 0.8509 | 0.8693 | 0.9802 | 1.0000 |

On the 15 images with both reference sources, E0 scored Dice 0.4749 against old masks and 0.5934 against KSSD; the two references overlap at Dice 0.5531. The saved two-stage model scored 0.5677 against old masks and 0.9132 against KSSD on those same images. For E0, the 116 KSSD-only images scored Dice 0.3934. On 15 available Normal validation images, forced Stone-branch E0 produced 21 false-positive pixels in one image and three components; the two-stage model produced zero. This measures the forced Stone branch and does not include classifier routing.

A paired bootstrap over the 131 images grouped by 75 frozen duplicate groups (2,000 resamples, seed 42) gives a two-stage-minus-E0 mean Dice delta of `+0.5069`, 95% CI `[+0.4099, +0.6085]` against KSSD masks. This is not an independent test and may reflect KSSD annotation-style agreement; it is not a deployment decision.

Three saved two-channel CPU Stone specialists scored 0.2050, 0.2587, and 0.2449 Dice against KSSD on the same 131 validation references and did not exceed E0. The saved crop U-Net without its YOLO detector had zero overlap under direct full-frame decoding and is not considered a valid evaluation of the two-stage method. The detector-plus-crop pipeline was scored separately using its actual inference path.

**Local artifacts:** generated audit, PNG masks, manifests, predictions, and per-image CSVs are under ignored `outputs/kssd_phase1_v1/`; none are staged. **Tests:** `python -m pytest -q tests/test_kssd_phase1.py` — 4 passed; `py_compile` passed.

**Status:** Phase 1 is complete. E0 remains deployed. Phase 2 has not started. Before Phase 2, check GPU and free space; do not reuse these KSSD validation masks for training or selection beyond the stated validation comparison.
