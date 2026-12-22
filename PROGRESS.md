# Project Progress

Updated: 2026-06-08

## Current milestone

Branch: `hammad_branch`

The reviewed architecture proposal is in [Architecture_Plan.md](Architecture_Plan.md). This milestone prepares balanced source lists and records implementation status. No new model has been trained and no app checkpoint has been replaced.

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

## Current execution limits

- The 700 annotation rows are tasks. They do not contain 700 accepted masks per class. No new masks were generated in this step.
- Prior scores refer to small development cohorts and automatic references. The KSSD Stone score uses a separate reference source and protocol. It cannot be reported as expected performance on the primary dataset.
- The sealed test is not used to tune or select models.
- The architecture is not wired into the live inference path yet. The current app remains on the existing classifier and E0 U-Net.

## Next milestones

1. Add resumable automatic proposal generation on training-only images. Reuse eligible existing masks first and write source hashes, checkpoint hashes, quality tiers, reasons and per-class counts. Keep BiomedParse and SAM as proposal/refinement tools.
2. Implement specialist training adapters and a validated three-way inference router. Use lossless mask label IDs and original-resolution restoration.
3. Run data and tiny-subset checks, then Colab training using fixed update budgets and saved resume state.
4. Compare against the deployed models on the same development cases. Report class Dice/IoU, detection sensitivity, precision and Normal false positives.
5. Freeze any candidate before one final test evaluation. Do not deploy unless the evidence clears the acceptance rules in Architecture_Plan.md.

## Verification performed

- Export command completed successfully.
- Python bytecode compilation passed for the exporter.
- Verified all 2,800 annotation task paths are unique training images with 700 per class.
- Verified 12,000 classification draws with 3,000 per class and replacement used only after each class's source list is covered.
- Verified unique source coverage per balanced classification manifest. Counts are Normal 3,000, Cyst 2,299, Tumor 1,598 and Stone 952, with 701, 1,402 and 2,048 replacement draws for Cyst, Tumor and Stone.
- Verified the 700-per-class annotation queue contains 2,800 distinct training paths and does not expose test-mask paths.
- The user completed a fresh sign-in. The CLI created `kidney-ct-final`, and a terminal screenshot confirmed Hardware T4, Standard shape, GPU variant, IDLE.
- Added `yolo_seg/colab_environment_probe.py` to report remote CUDA and package versions before data transfer. The authenticated probe command is open. The encrypted keyring prompts for its password per CLI process, so remote code execution awaits unlocking it in that terminal.
- The previous startup failure came from an incorrect encrypted-keyring password and a stale/reused OAuth code. The old encrypted keyring was preserved as a private WSL backup before starting a fresh authorization flow.
