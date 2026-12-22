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

## E0 fine-tuning experiment on Colab T4

To test whether the new references help, two fixed-budget fine-tunes started from the deployed E0 checkpoint (`34f4fb35079776ec03c23a4be42d8b5a98594a01e352ecd2a26745ed153146a0`). Each arm used 600 optimizer updates, batch size 4, AdamW at `1e-5`, weight decay `1e-4`, and the same confidence-tier weights. The full-frame arm used 512-pixel inputs. The crop arm used 256-pixel lesion-centered crops, with Stone crops taken at native image resolution to preserve tiny masks. Frozen classifier predictions and the existing class-conditioned decoder offsets were held fixed. The model was not selected by validation performance.

| Model | Cyst Dice | Tumor Dice | Stone Dice | Macro Dice | Stone sensitivity | Stone precision | Small Stone Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 0.1263 | 0.3738 | 0.4094 | 0.3032 | 0.636 | 0.587 | 0.3515 |
| E0 + full-frame | 0.1629 | 0.3725 | 0.3893 | 0.3082 | 0.636 | 0.475 | 0.3329 |
| E0 + lesion crops | 0.1282 | 0.3725 | 0.3796 | 0.2934 | 0.682 | 0.318 | 0.3242 |

These are mean Dice values on 19 Cyst, 22 Tumor and 22 Stone positive validation cases, against the frozen automatic validation masks. The full-frame arm added 353 Stone false-positive pixels and 33 false-positive components compared with E0; the crop arm added 1,162 false-positive pixels and 38 components. Neither produced Stone false-positive pixels on the 15 Normal validation cases. Crop training raised Stone detection sensitivity by one validation case but lowered pixel precision and mean Dice. Small Stone Dice also fell in both arms.

The full-frame macro Dice change was +0.0050, with a 95% paired group-bootstrap interval of -0.0094 to +0.0222. The crop arm changed macro Dice by -0.0097, interval -0.0281 to +0.0084. Both intervals include zero. Cyst Dice rose in the full-frame arm, but the Cyst cohort has only 19 validation cases and these references have been reused in previous project experiments. Manifest group IDs are not verified patient IDs. The results do not support replacing E0 or claiming improved generalization.

The held-out final test set remained sealed. E0 remains deployed. Colab output, checkpoints, per-image CSVs and the paired bootstrap summary are local under `target_600/stone_study/kssd_e0_experiment/`; they were not added to GitHub. The external masks and metrics still measure agreement with reference annotations, not independent medical ground truth.

## Reproduction

Keep the archive in an ignored local folder. The Kaggle metadata currently reports its license as `Unknown`; the KSSD paper says the original dataset authors permitted use/modification/redistribution with attribution. Do not publish the archive or derived masks until the applicable license is confirmed.

```powershell
.\.venv\Scripts\python.exe yolo_seg/kssd2025_audit.py --archive .local_archive/kssd2025_kidney_stone_segmentation.zip --project-data project_data --out yolo_seg/target_600/stone_study/kssd_audit
.\.venv\Scripts\python.exe yolo_seg/kssd2025_import.py --archive .local_archive/kssd2025_kidney_stone_segmentation.zip --project-data project_data --base yolo_seg/target_600/stone_study/local/cohort --audit yolo_seg/target_600/stone_study/kssd_audit/kssd2025_exact_matches.csv --out yolo_seg/target_600/stone_study/kssd2025_v1/cohort_verified
```

The import script refuses to overwrite existing output and preserves the base cohort. `summary.json` stores the frozen split, base-manifest and archive hashes. `kssd_import_decisions.csv` stores source matches, selected status, raw mask hashes, thresholded area and polygon raster Dice.

## Follow-up: two-stage Stone specialist

The later two-stage Stone run supersedes the earlier sentence that no model was trained. It trained a YOLO11n detector and an E0-initialized ResNet-18 U-Net on KSSD-matched training masks, then compared the candidate with E0 on KSSD-matched validation images only. Its evaluation is summarized in the root `README.md` and stored at runtime in `app/assets/runtime/stone/model_card.json`.

On 131 matched validation positives, the candidate mean Dice was 0.92313 versus 0.41627 for E0; IoU was 0.86365 versus 0.33866, pixel precision was 0.91394, and Stone sensitivity was 1.0. Normal false-positive pixels were 0. The candidate created 876 false-positive components versus 275 for E0. The group-bootstrap 95% interval for mean Dice improvement was [0.40612, 0.60420] over 75 filename-derived groups. These groups are not verified patients. No sealed project test images or masks were used. The external KSSD masks remain unverified by this project and are not independent medical ground truth.

The final deployed route uses this candidate only when the classifier predicts Stone. E0 remains the Cyst/Tumor segmenter. No KSSD dataset files or masks are included in the repository; the model weights, code, hashes and summary evidence are included.

## Sources

- Bouzon et al., “KSSD2025: A New Annotated Dataset for Automatic Kidney Stone Segmentation and Evaluation With Modified U-Net Based Deep Learning Models,” *IEEE Access*, 2025, [DOI 10.1109/ACCESS.2025.3610027](https://doi.org/10.1109/ACCESS.2025.3610027).
- [KSSD2025 Kaggle dataset](https://www.kaggle.com/datasets/murillobouzon/kssd2025-kidney-stone-segmentation-dataset) (license metadata: Unknown).
- [KSSD2025 dataset code and data-format notes](https://github.com/p-art-dheev/kidney-stone-segmentation).
