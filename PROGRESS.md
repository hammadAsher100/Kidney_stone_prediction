# Project Progress

Updated: 2026-12-22

## Current milestone

Branch: `hammad_branch`

The reviewed architecture proposal is in [Architecture_Plan.md](Architecture_Plan.md). Work is on `hammad_branch`. No app checkpoint has been replaced.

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
14. Generated 700 Normal empty-mask records. Initial abnormal batches accepted 22/25 Tumor proposals using E0, 15/25 Stone proposals using the KSSD YOLO11n/crop U-Net, and 2/23 Cyst proposals using the binary Cyst candidate. A separate E0 Cyst probe accepted 6/25. E0 Cyst generation is currently processing the remaining queue with resumable per-image records.

### CPU specialist comparison

| Branch | E0 mean image Dice | Candidate mean image Dice | Candidate IoU | Candidate pixel precision | Candidate sensitivity | Normal false-positive pixels, E0 to candidate |
|---|---:|---:|---:|---:|---:|---:|
| Cyst | 0.0475 | 0.0833 | 0.0642 | 0.2853 | 0.0791 | 0 to 0 |
| Tumor | 0.1454 | 0.1215 | 0.1069 | 0.8629 | 0.3109 | 4,073 to 516 |
| Stone | 0.0034 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 17 to 21 |

Cyst improved over E0 on this paired subset, but its Dice remains low. Tumor and Stone regressed. The reference masks are automated, the cohorts are small, and training was limited to 30 updates. These measurements do not establish medical accuracy or generalization. E0 remains deployed.

## Current execution limits

- The annotation queue contains 700 tasks per class. Automatic generation has started, but accepted abnormal masks remain far below 700 for each class.
- Prior scores refer to small development cohorts and automatic references. The KSSD Stone score uses a separate reference source and protocol. It cannot be reported as expected performance on the primary dataset.
- The sealed test is not used to tune or select models.
- The architecture is not wired into the live inference path yet. The current app remains on the existing classifier and E0 U-Net.

## Next milestones

1. Complete E0 Cyst proposal generation and report accepted counts and quality tiers.
2. Continue Tumor and Stone proposal generation in resumable CPU batches while the yield remains useful.
3. Build training manifests from accepted annotations and train a bounded CPU run using paired mask augmentations.
4. Compare against E0 on fixed development cases. Keep E0 unless candidates meet Architecture_Plan.md's acceptance rules.
5. Add BiomedParse and SAM only after obtaining the required weights and dependencies without replacing accepted source artifacts.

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
