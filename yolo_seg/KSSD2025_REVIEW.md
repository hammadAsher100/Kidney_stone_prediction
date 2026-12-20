# KSSD2025 reference review

## Purpose and limits

This is an automated technical review and exact-image import. It is not a medical review, and it does not claim that any lesion boundary was independently verified here. KSSD2025 is relevant because its paper describes 838 axial CT slices selected from the same source dataset family, computer-vision prefiltering, and manual refinement with urology/radiology specialist collaboration. The paper reports those steps; this project has not verified the authors' reviewer credentials or each mask.

## What was checked

1. Each public KSSD image was decoded to RGB and hashed with its dimensions. Only exact pixel-hash matches to images already eligible in the frozen Stone training split were considered. Non-exact similarities were not promoted.
2. The raw KSSD label masks are grayscale and anti-aliased. An initial `>0` foreground rule included faint edge values. We use a documented local midpoint binarization `mask > 127`; this is our import rule and is not attributed to KSSD authors.
3. Matching source groups were checked for conflicting binary masks. Two source images had duplicate KSSD rows, but their `>127` masks were identical. No conflicting binary masks remained.
4. Image/mask dimensions, nonempty foreground, polygon validity, and polygon-to-mask raster Dice were checked. Invalid or unrepresentable contours were excluded. A 0.90 minimum raster Dice was used only to check export fidelity; it is not a medical quality threshold.
5. All selected source images were rechecked against the frozen manifest, training class, duplicate exclusion and image hashes. Validation files were copied unchanged. No test image, mask, prediction or annotation was opened.

## Results

- 838 image/mask pairs in the downloaded KSSD archive.
- 568 exact-match rows across 566 distinct eligible project training images.
- 511 distinct matches passed the technical checks: 299 replaced existing Stone pseudo-labels and 212 were eligible matches outside the base cohort.
- 70 of the 212 outside-cohort matches were selected using deterministic round-robin ordering across the manifest's filename-derived groups.
- The new cohort has 600 Stone training images and retains the existing 600 Normal, 600 Cyst and 600 Tumor training images.
- The copied validation set remains 15 Normal, 19 Cyst, 22 Tumor and 22 Stone images. All 2,478 manifest entries have unique decoded pixel hashes.
- Every imported/replaced mask was exported to indexed PNG, LabelMe polygon JSON, YOLO polygon text and a visible overlay. All 369 passed post-write mask/polygon consistency checks.
- The 55 remaining distinct exact matches failed polygon/geometry checks. The 142 validated outside-cohort matches not selected remain unused.

The count of 600 Stone training images is a cohort count, not a claim that all 600 masks are expert-verified. Existing pseudo-labels remain for 231 Stone training images. The 369 KSSD-derived references are external annotations with unverified provenance in this project.

## Reproduction

Keep the archive in an ignored local folder. The Kaggle metadata currently reports its license as `Unknown`; the KSSD paper says the original dataset authors permitted use/modification/redistribution with attribution. Do not publish the archive or derived masks until the applicable license is confirmed.

```powershell
.\.venv\Scripts\python.exe yolo_seg/kssd2025_audit.py --archive .local_archive/kssd2025_kidney_stone_segmentation.zip --project-data project_data --out yolo_seg/target_600/stone_study/kssd_audit
.\.venv\Scripts\python.exe yolo_seg/kssd2025_import.py --archive .local_archive/kssd2025_kidney_stone_segmentation.zip --project-data project_data --base yolo_seg/target_600/stone_study/local/cohort --audit yolo_seg/target_600/stone_study/kssd_audit/kssd2025_exact_matches.csv --out yolo_seg/target_600/stone_study/kssd2025_v1/cohort_verified
```

The import script refuses to overwrite existing output and preserves the base cohort. `summary.json` stores the frozen split, base-manifest and archive hashes. `kssd_import_decisions.csv` stores source matches, selected status, raw mask hashes, thresholded area and polygon raster Dice. This dataset is a candidate for a controlled training experiment; no model was trained or selected from it in this review, and E0 remains deployed.

## Sources

- Bouzon et al., “KSSD2025: A New Annotated Dataset for Automatic Kidney Stone Segmentation and Evaluation With Modified U-Net Based Deep Learning Models,” *IEEE Access*, 2025, [DOI 10.1109/ACCESS.2025.3610027](https://doi.org/10.1109/ACCESS.2025.3610027).
- [KSSD2025 Kaggle dataset](https://www.kaggle.com/datasets/murillobouzon/kssd2025-kidney-stone-segmentation-dataset) (license metadata: Unknown).
- [KSSD2025 dataset code and data-format notes](https://github.com/p-art-dheev/kidney-stone-segmentation).
