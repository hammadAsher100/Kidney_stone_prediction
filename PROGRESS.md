# Project Progress

Updated: 2026-12-22

## Current milestone

Branch: `hammad_branch`

The reviewed architecture proposal is in [Architecture_Plan.md](Architecture_Plan.md). Work is on `hammad_branch`. No app checkpoint has been replaced.

## Recovered 700-image cohort attempt

After the prior CPU run, I reconciled the queue with current masks, the preserved balanced-500 and balanced-700 training releases, old accepted proposals, the exact-match KSSD mask archive, the 42-case blinded review packet, and new E0 recovery proposals. Every selected item was checked against the frozen train row and group. The 48 groups in the blind review packet and all validation/test rows were excluded. Labels were written under local ignored `outputs/recovered_700_v2/`.

| Class | Selected distinct training images | Remaining to 700 | Main sources |
|---|---:|---:|---|
| Normal | 700 | 0 | Class-derived empty masks |
| Cyst | 540 | 160 | 114 prior E0 masks, 225 new full-frame E0 proposals, 26 body-crop proposals, and 175 existing/recovery masks |
| Tumor | 700 | 0 | 561 prior E0 masks, 39 archived BiomedParse proposals, and 100 existing/recovery masks |
| Stone | 700 | 0 | 527 exact-match KSSD masks, 47 E0 proposals, and 126 existing/recovery masks |
| **Total** | **2,640** | **160** | |

The raw full-frame Cyst pass yielded 237 proposals from 1,275 unused eligible training images. The release contains 225 of these after image/mask and polygon checks. The crop pass wrote 28 proposals from 525 rejected queue cases, of which 26 survived checks. Cyst remains short after exhausting the local trained E0 variants and the locally available annotation records. Rejected masks were retained as rejection records and excluded from the selected manifest.

The assembler generated LabelMe polygons, indexed masks and overlays. A final scan checked all 2,640 rows. There were zero repeated source paths, file hashes or decoded-pixel hashes. All rows matched frozen training class and group metadata. All image/mask dimensions matched, all three artifacts existed per row, every Normal mask was empty, and every abnormal polygon rasterized to at least 0.90 Dice against its selected mask. This is an export integrity check only. The Cyst, Tumor, Stone and reused source masks remain automatic or otherwise unverified references. The KSSD dataset license is unknown, so its 527 exact-match Stone masks are not suitable for public redistribution without terms review.

The 700-image training target is met for Normal, Tumor and Stone. It is **not met for Cyst**, and no mask was fabricated to fill the last 160 slots. `outputs/recovered_700_v2/summary.json`, `manifest.csv`, `eligible.csv` and `decisions.csv` contain the local counts and per-image provenance. The final manifests and masks are ignored local artifacts and were not committed.

## Online 2,000-view training schedule

Updated the plan for 2,000 positive presentations per class-specific specialist epoch, plus 2,000 Normal negative presentations. The 540 selected Cyst sources therefore require 1,460 repeat draws. Tumor and Stone each require 1,300. Normal needs 1,300. Repeated views are generated during data loading and are not stored as invented annotations.

Implemented `yolo_seg/online_2000_sampler.py`. Its balanced epoch sampler emits 4,000 indices for a specialist, interleaves exactly 2,000 positives with 2,000 Normal rows, includes every selected source at least once, rotates repeated draws by epoch seed, and pairs image transforms with nearest-neighbor mask transforms. It avoids arbitrary-angle rotation for Stone masks with 64 pixels or fewer. The loader checks mask dimensions, cohort source count, frozen training group and blinded review group exclusion.

The source/epoch schedule records the prescribed bases from Architecture_Plan.md. Cyst uses YOLO11s-seg, Tumor uses ResNet34 U-Net++, and Stone uses the ResNet18 U-Net with localization head. The sampler and loader pass compilation and small real-image loading checks for all three classes. No model has been trained with this sampler yet. The three architecture-specific trainers still need wiring to these batches, especially the YOLO11s-seg trainer. Augmented presentations do not add unique masks, and the Cyst annotation shortfall remains 160.

## Dataset facts

- Frozen duplicate-aware split: 11,929 eligible images, with 517 exclusions.
- Train/validation/test counts: 8,351 / 1,790 / 1,788.
- Training counts: Normal 3,502, Cyst 2,299, Tumor 1,598, Stone 952.
- Current training mask artifacts by class: Normal 412, Cyst 204, Tumor 309, Stone 359. The annotation logs show no annotator, checker or corrector identities. Existing nonempty masks include automated and heuristic sources.
- KSSD is a Stone-only supplementary source. License metadata is unknown. Its two-stage YOLO11n and crop U-Net experiment is not equivalent to the primary dataset task.

## Completed in this milestone

1. Created a deterministic 700-image-per-class annotation task queue using training images only.
2. Added a balanced 3,000-draw-per-class classification manifest. The sampler uses all available class sources before replacement. Unique source counts, repeat flags and augmentation requirements are recorded.
3. Re-ran manifest checks. Queue size is 2,800 distinct training paths. The classification manifest is 12,000 training draws. Class counts are 3,000 per class.
4. Wrote the architecture and execution proposal. It recommends a ResNet18 router and Cyst, Tumor and Stone specialists. It records that Dice improvements are hypotheses to test.
5. Kept generated datasets under ignored local project data. Existing user modifications are not staged.
6. On `hammad_branch`, corrected the fixed classification draw list so all unique sources in each class appear before replacement draws. This avoids omitting a large fraction of the Normal and Cyst sources within an epoch.
7. Confirmed local PyTorch, Ultralytics, SAM, LabelMe and OpenCV availability. BiomedParse and segmentation-models-pytorch are not installed in the local environment. Colab CLI is installed in WSL and the T4 session is created. Remote package availability is being probed.
8. Updated the architecture plan to match the corrected source-first balanced sampler. The plan calls for a changing seed between epochs to rotate the omitted Normal sources.
9. Created a 617 MB training-only Colab bundle with 2,800 queued images and existing artifacts where available. Bundle SHA-256 is `3b7808ba885eb063e3e40e2a2cc5cc81b50b1a05728f8ce97ce79a1992b2dcf0`. It excludes validation and test payloads.
10. Verified a Colab T4 and installed Ultralytics, SAM, segmentation-models-pytorch and LabelMe. The bundle transfer was interrupted. After the user requested CPU execution, further GPU transfer was stopped.
11. Ran 30 CPU fine-tuning updates for each E0-initialized binary branch at 256 pixels. Training used the existing mask artifacts and sampled Normal empty masks. The positive training counts were Cyst 204, Tumor 309 and Stone 359.
12. Replayed the candidates and E0 on the same frozen validation cases at 256 pixels. Dice was averaged on 19 Cyst, 23 Tumor and 22 Stone positive cases. Normal false-positive pixels were counted on the same 15 sorted Normal validation images per branch.
13. Added a resumable CPU pseudo-label generator that writes indexed PNG masks, LabelMe polygons, overlays and per-image source/pixel hashes. It checks frozen training membership, class and mask integrity, and excludes low-score or inconsistent predictions from accepted tiers.
14. Generated a complete 700-task pseudo-label cohort per class on CPU. Normal produced 700 empty-mask records. The E0 Cyst method accepted 131/700, compared with 2/23 from the separate binary candidate. Tumor E0 accepted 598/700. Stone accepted 477/700: 370 YOLO11n/crop-U-Net outputs and 107 reused mask artifacts. Rejections remain recorded. Accepted outputs include indexed PNG, LabelMe JSON, overlay, hashes and provenance.
15. Trained E0-initialized Cyst, Tumor and Stone binary specialists for 80 CPU optimizer updates each at 256 pixels, batch 4. Training used only accepted training-split pseudo-labels, a 1:1 positive-to-Normal batch, light paired geometric augmentation, AdamW at 1e-5, foreground-weighted cross-entropy plus Dice loss, and high/moderate tier sampling weights of 1.0/0.5. This is a bounded self-training experiment, not independent annotation validation.
16. Compared each candidate with deployed E0 decoding on the same frozen validation subset. The comparison used 19 Cyst, 23 Tumor and 22 Stone positive images plus 15 fixed Normal images per branch. A 2,000-resample group bootstrap was used for paired per-image Dice changes. Results are listed below and saved with per-image records in the ignored local output directory.

### CPU specialist comparison

| Branch | E0 mean image Dice | Candidate mean image Dice | Candidate IoU | Candidate pixel precision | Candidate sensitivity | Normal false-positive pixels, E0 to candidate |
|---|---:|---:|---:|---:|---:|---:|
| Cyst | 0.0475 | 0.0833 | 0.0642 | 0.2853 | 0.0791 | 0 to 0 |
| Tumor | 0.1454 | 0.1215 | 0.1069 | 0.8629 | 0.3109 | 4,073 to 516 |
| Stone | 0.0034 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 17 to 21 |

### CPU pseudo-label self-training comparison

| Branch | Accepted train pseudo-labels | E0 mean Dice | Candidate mean Dice | Paired change | Group bootstrap 95% CI | Normal FP pixels, E0 to candidate | Normal FP components, E0 to candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cyst | 131 (70 high proxy, 61 moderate proxy) | 0.0447 | 0.1470 | +0.1023 | [0.0000, 0.2259] | 0 to 0 | 0 to 0 |
| Tumor | 598 (549 high proxy, 49 moderate proxy) | 0.1453 | 0.1510 | +0.0057 | [-0.0018, 0.0214] | 4,073 to 4,049 | 3 to 4 |
| Stone | 477 (all moderate proxy) | 0.0034 | 0.0000 | -0.0034 | [-0.0101, 0.0000] | 17 to 15 | 1 to 1 |

The Cyst candidate has a promising point estimate, but the interval is broad and touches zero. The comparison has only 19 positive images and all references are automated. The current run uses a 256-pixel paired binary protocol, so its absolute Cyst Dice is not directly comparable with the historical full-resolution deployed metric of 0.13764. Tumor's interval includes zero. Stone still misses the positive validation references. None meets a defensible release criterion. E0 remains deployed. These results do not establish medical accuracy.

Cyst improved over E0 on this paired subset, but its Dice remains low. Tumor and Stone regressed. The reference masks are automated, the cohorts are small, and training was limited to 30 updates. These measurements do not establish medical accuracy or generalization. E0 remains deployed.

## Current execution limits

- The annotation queue has 700 tasks per class. Accepted abnormal counts are Cyst 131, Tumor 598 and Stone 477, below the requested 700 each. Rejected and uncertain proposals are not counted as annotations.
- Prior scores refer to small development cohorts and automatic references. The KSSD Stone score uses a separate reference source and protocol. It cannot be reported as expected performance on the primary dataset.
- The sealed test is not used to tune or select models.
- The architecture is not wired into the live inference path yet. The current app remains on the existing classifier and E0 U-Net.

## Next milestones

1. Keep the accepted pseudo-label cohort separate from the verified-source inventory. Do not describe it as medically reviewed.
2. Investigate a genuinely different Cyst localization method and Stone candidate recall before spending on longer training.
3. Keep the new specialist checkpoints experimental. Do not route the application to them based on this small automatic-reference comparison.
4. Add BiomedParse or SAM only after obtaining and verifying their weights and dependencies; neither ran in the completed CPU batch.

## Verification performed

- Export command completed successfully.
- Python bytecode compilation passed for the exporter.
- Verified all 2,800 annotation task paths are unique training images with 700 per class.
- Verified 12,000 classification draws with 3,000 per class and replacement used only after each class's source list is covered.
- Verified unique source coverage per balanced classification manifest. Counts are Normal 3,000, Cyst 2,299, Tumor 1,598 and Stone 952, with 701, 1,402 and 2,048 replacement draws for Cyst, Tumor and Stone.
- Verified the 700-per-class annotation queue contains 2,800 distinct training paths and does not expose test-mask paths.
- The user authenticated and confirmed the new Colab environment probe succeeded on a Tesla T4.
- The Colab bundle upload failure was diagnosed as malformed shell quoting during chunk upload. No remote bundle hash verification completed. GPU transfer is not part of the active CPU run.
- `cpu_specialist_finetune.py` and `cpu_specialist_compare.py` completed. Checkpoints and paired JSON results are local under ignored `outputs/cpu_specialists_v1/`.
- `generate_cpu_pseudo_cohort.py` passed initial Normal, Cyst, Tumor and Stone execution. Generated files remain local under ignored `outputs/auto_cpu_pseudo_v1/` and `outputs/auto_cpu_cyst_e0_probe/`.
- Completed all 700 Cyst E0, Tumor E0 and Stone YOLO11n/crop-U-Net queue tasks. Per-class accepted counts and provenance are in the two local manifests and summary JSON files. The confidence tiers are technical proxies, not reviewer ratings.
- `train_pseudo_specialists.py` and `compare_pseudo_specialists.py` passed bytecode compilation and completed. Training outputs, checkpoints and per-image comparisons are local and ignored under `outputs/cpu_pseudo_specialists_v2/`.
- The group-aware paired comparison returned Cyst +0.1023 Dice (95% CI 0.0000 to 0.2259), Tumor +0.0057 (-0.0018 to 0.0214), and Stone -0.0034 (-0.0101 to 0.0000), on the stated small validation subsets. No candidate was deployed.
- Recovered cohort validation checked 2,640 selected rows, all expected artifacts, exact and decoded-pixel uniqueness, frozen training membership, native mask geometry and polygon raster fidelity. Counts are 700 Normal, 540 Cyst, 700 Tumor and 700 Stone. The 160 Cyst shortfall is documented above.
