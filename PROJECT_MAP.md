# Kidney CT project map

Inventory snapshot on 2026-12-09 (Asia/Karachi). Paths are relative to the repository root. File bytes are logical lengths. On-disk bytes are Windows file data allocations, summed over regular files. Directory metadata and Git internals are excluded. Parent and child rows overlap. **FINAL** marks the active project and submission artifacts. **TRIAL/ARCHIVE** marks experiments, historical records, and intermediate copies.

## Images

| Status | Path | Files | File bytes | On disk (bytes) | What it contains |
|---|---|---:|---:|---:|---|
| FINAL | [Dataset/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone](./Dataset/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone) | 12,446 | 1,661,580,918 | 1,687,134,208 | Protected original Kaggle image tree. |
| FINAL | [project_data/images](./project_data/images) | 12,446 | 1,661,580,918 | 1,687,134,208 | Byte-identical working copies with deterministic filenames. |
| FINAL | [project_data/images/Normal](./project_data/images/Normal) | 5,077 | 659,960,460 | 670,228,480 | Normal working CT images. |
| FINAL | [project_data/images/Cyst](./project_data/images/Cyst) | 3,709 | 480,295,742 | 487,800,832 | Cyst working CT images. |
| FINAL | [project_data/images/Tumor](./project_data/images/Tumor) | 2,283 | 301,155,521 | 305,852,416 | Tumor working CT images. |
| FINAL | [project_data/images/Stone](./project_data/images/Stone) | 1,377 | 220,169,195 | 223,252,480 | Stone working CT images. |

## Active annotations and masks

| Status | Path | Files | File bytes | On disk (bytes) | What it contains |
|---|---|---:|---:|---:|---|
| FINAL | [project_data/annotations](./project_data/annotations) | 436 | 438,568 | 1,224,368 | Active LabelMe polygon JSON used to validate and rebuild lesion masks. |
| FINAL | `project_data/annotations/Normal/` | 0 | 0 | 0 | Intentionally absent under the Normal-mask protocol. |
| FINAL | [project_data/annotations/Cyst](./project_data/annotations/Cyst) | 130 | 96,556 | 359,944 | Cyst LabelMe polygons. |
| FINAL | [project_data/annotations/Tumor](./project_data/annotations/Tumor) | 154 | 227,888 | 602,880 | Tumor LabelMe polygons. |
| FINAL | [project_data/annotations/Stone](./project_data/annotations/Stone) | 152 | 114,124 | 261,544 | Stone LabelMe polygons. |
| FINAL | [project_data/masks](./project_data/masks) | 536 | 366,410 | 893,408 | Authoritative label-encoded grayscale PNG masks. |
| FINAL | [project_data/masks/Normal](./project_data/masks/Normal) | 100 | 42,767 | 43,064 | All-background masks with pixel value 0. |
| FINAL | [project_data/masks/Cyst](./project_data/masks/Cyst) | 130 | 77,422 | 150,152 | Cyst masks with values 0 and 1. |
| FINAL | [project_data/masks/Tumor](./project_data/masks/Tumor) | 154 | 160,950 | 531,840 | Tumor masks with values 0 and 2. |
| FINAL | [project_data/masks/Stone](./project_data/masks/Stone) | 152 | 85,271 | 168,352 | Stone masks with values 0 and 3. |
| FINAL | [project_data/overlays](./project_data/overlays) | 436 | 83,990,495 | 84,873,216 | Colored previews for visual QC. |
| FINAL | `project_data/overlays/Normal/` | 0 | 0 | 0 | Intentionally absent under the Normal-mask protocol. |
| FINAL | [project_data/overlays/Cyst](./project_data/overlays/Cyst) | 130 | 23,640,439 | 23,912,448 | Cyst CTs with annotation overlays. |
| FINAL | [project_data/overlays/Tumor](./project_data/overlays/Tumor) | 154 | 27,292,658 | 27,602,944 | Tumor CTs with annotation overlays. |
| FINAL | [project_data/overlays/Stone](./project_data/overlays/Stone) | 152 | 33,057,398 | 33,357,824 | Stone CTs with annotation overlays. |
| FINAL | [project_data/ai_proposals](./project_data/ai_proposals) | 436 | 438,568 | 1,224,368 | Immutable proposal JSON copies verified by the active AI-mask gate. |
| FINAL | [project_data/prompts](./project_data/prompts) | 0 | 0 | 0 | Empty LabelMe prompt workspace retained for the human-box workflow. |
| TRIAL/ARCHIVE | [project_data/reference_annotations](./project_data/reference_annotations) | 0 | 0 | 0 | Empty workspace for independent blinded LabelMe outlines. |
| TRIAL/ARCHIVE | [project_data/reference_masks](./project_data/reference_masks) | 0 | 0 | 0 | Empty workspace for independent blinded PNGs. |

Masks use pixel IDs **0 = Background, 1 = Cyst, 2 = Tumor, 3 = Stone**. Normal cases have all-background masks. Segmentation training reads the eligible PNGs under `project_data/masks/` for the frozen **train split and annotation round 1**. It verifies the active LabelMe polygons against their proposal snapshots and uses the same split table as classification. The 436 abnormal masks carry `ai_proposed` status and are eligible under the explicit AI-only policy. They are AI-generated and have not been human-reviewed. Archive masks and diagnostic flags do not define training eligibility.

## Metadata and annotation logs

| Status | Path | Files | File bytes | On disk (bytes) | What it contains |
|---|---|---:|---:|---:|---|
| FINAL | [project_data/metadata/image_mask_manifest.csv](./project_data/metadata/image_mask_manifest.csv) | 1 | 45,491 | 49,152 | Authoritative 536-row image-to-mask manifest, with lesion pixel counts and fractions. |
| FINAL | [project_data/metadata/splits.csv](./project_data/metadata/splits.csv) | 1 | 836,906 | 839,680 | Authoritative train, validation, and test assignments, including duplicate groups and exclusions. |
| FINAL | [project_data/metadata/annotation_log.csv](./project_data/metadata/annotation_log.csv) | 1 | 109,116 | 110,592 | Per-image annotation status, proposal provenance, and review fields. |
| FINAL | [project_data/metadata/annotation_set.csv](./project_data/metadata/annotation_set.csv) | 1 | 73,723 | 73,728 | Frozen cohort membership, split, dimensions, and round. |
| FINAL | [project_data/metadata/copy_manifest.csv](./project_data/metadata/copy_manifest.csv) | 1 | 1,765,233 | 1,765,376 | Original/working filename mapping, original dimensions and SHA-256 checksums. |
| FINAL | [project_data/metadata/cohort_freeze.json](./project_data/metadata/cohort_freeze.json) | 1 | 12,260 | 12,288 | Cohort provenance plus frozen test-mask hashes. |
| FINAL | [project_data/metadata/duplicates.csv](./project_data/metadata/duplicates.csv) | 1 | 50,715 | 53,248 | Duplicate audit behind the active split. |
| FINAL | [project_data/metadata/assignments.csv](./project_data/metadata/assignments.csv) | 1 | 35,862 | 36,864 | Annotation-work assignment ledger. |
| TRIAL/ARCHIVE | [project_data/metadata/reference_set.csv](./project_data/metadata/reference_set.csv) | 1 | 54 | 56 | Current blinded-reference list with zero selected references under the active protocol. |
| TRIAL/ARCHIVE | [project_data/metadata/reference_log.csv](./project_data/metadata/reference_log.csv) | 1 | 55 | 56 | Blinded-reference tracking ledger. |
| TRIAL/ARCHIVE | [project_data/metadata/retired_blinded_references](./project_data/metadata/retired_blinded_references) | 3 | 5,330 | 8,664 | Retired blinded-reference metadata and freeze snapshot. |
| TRIAL/ARCHIVE | [project_data/metadata/splits_h6_rejected.csv](./project_data/metadata/splits_h6_rejected.csv) | 1 | 695,334 | 696,320 | Superseded Hamming-6 split, retained as provenance. |
| TRIAL/ARCHIVE | [outputs/auto_local_cpu/batch_work/annotation_coverage.csv](./outputs/auto_local_cpu/batch_work/annotation_coverage.csv) | 1 | 48,671 | 49,152 | Initial AI batch coverage and proposal methods. |
| TRIAL/ARCHIVE | [outputs/ai_recovery/recovery_log.csv](./outputs/ai_recovery/recovery_log.csv) | 1 | 34,854 | 36,864 | Second-pass recovery methods, confidence and outcomes, including no_proposal. |

## Mask coverage by class and split

The table joins the annotation set, authoritative split table, annotation log, and image-mask manifest by relative path. Each final-mask row matches its class and PNG file. Every abnormal cohort member missing from the mask manifest has status `no_proposal`. In this table, **final mask** means the active mask in the manifest.

| Split | Class | Final mask | `no_proposal` | Abnormal cohort |
|---|---|---:|---:|---:|
| Train | Cyst | 88 | 17 | 105 |
| Train | Tumor | 103 | 2 | 105 |
| Train | Stone | 101 | 4 | 105 |
| Validation | Cyst | 19 | 4 | 23 |
| Validation | Tumor | 23 | 0 | 23 |
| Validation | Stone | 22 | 1 | 23 |
| Test | Cyst | 23 | 7 | 30 |
| Test | Tumor | 28 | 2 | 30 |
| Test | Stone | 29 | 1 | 30 |
| **Total** | **All abnormal** | **436** | **38** | **474** |

The abnormal totals match every abnormal row in `image_mask_manifest.csv`. Adding 100 Normal masks gives **536** manifest rows across 574 cohort members. Normal mask counts are 70 train, 15 validation, and 15 test.

## AI trial and recovery material

| Status | Path | Files | File bytes | On disk (bytes) | What it contains |
|---|---|---:|---:|---:|---|
| TRIAL/ARCHIVE | [outputs/ai_batches](./outputs/ai_batches) | 20 | 65,906,427 | 65,945,600 | Original per-batch ZIP exports and batch index. |
| TRIAL/ARCHIVE | [outputs/ai_batches.zip](./outputs/ai_batches.zip) | 1 | 60,648,655 | 60,649,472 | Convenience bundle of the original AI batches. |
| TRIAL/ARCHIVE | [outputs/auto_trial](./outputs/auto_trial) | 4 | 4,905,427 | 4,915,200 | Small trial-selection table and CPU/GPU handoff notebooks and image ZIP. |
| TRIAL/ARCHIVE | [outputs/auto_local_cpu/batch_work](./outputs/auto_local_cpu/batch_work) | 10,477 | 923,545,741 | 941,002,952 | Extracted batch inputs and intermediate proposals, masks, overlays, logs and reviews. |
| TRIAL/ARCHIVE | [outputs/ai_recovery](./outputs/ai_recovery) | 341 | 20,062,494 | 20,503,880 | Recovery workspace and provenance. Accepted imports also exist in the active data tree. |
| TRIAL/ARCHIVE | [outputs/ai_recovery/annotations](./outputs/ai_recovery/annotations) | 82 | 82,943 | 252,240 | Recovery-stage polygon copies. |
| TRIAL/ARCHIVE | [outputs/ai_recovery/masks](./outputs/ai_recovery/masks) | 82 | 46,854 | 107,000 | Recovery-stage PNG copies. |
| TRIAL/ARCHIVE | [outputs/ai_recovery/returned_batches](./outputs/ai_recovery/returned_batches) | 19 | 571,954 | 610,304 | Returned proposal archives kept for provenance. |
| TRIAL/ARCHIVE | [outputs/ai_recovery/stone_review](./outputs/ai_recovery/stone_review) | 142 | 17,292,191 | 17,432,904 | Manual visual-review materials for Stone recovery. |
| TRIAL/ARCHIVE | [outputs/ai_recovery/supplementary_views](./outputs/ai_recovery/supplementary_views) | 5 | 1,961,328 | 1,970,176 | Supplementary recovery visualizations. |
| TRIAL/ARCHIVE | [outputs/segmentation/diagnostics_v1/kidney_prompt_iou.csv](./outputs/segmentation/diagnostics_v1/kidney_prompt_iou.csv) | 1 | 5,176 | 8,192 | Quality audit with six possible whole-kidney masks flagged for review. |
| TRIAL/ARCHIVE | [outputs/annotation_checkpoints](./outputs/annotation_checkpoints) | 6 | 2,225,040,521 | 2,225,049,808 | Cached BiomedParse, SAM, and ResNet18 weights for annotation and encoder initialization. |

## Models and upload gate

| Status | Path | Files | File bytes | On disk (bytes) | What it contains |
|---|---|---:|---:|---:|---|
| FINAL | [outputs/models/20261206T175642488545+0500/best_checkpoint.pt](./outputs/models/20261206T175642488545+0500/best_checkpoint.pt) | 1 | 44,793,739 | 44,793,856 | Deployed ResNet18 classifier, 192-pixel crop input. |
| FINAL | [outputs/models/20261206T175642488545+0500/preprocessing.json](./outputs/models/20261206T175642488545+0500/preprocessing.json) | 1 | 696 | 696 | Deployed classifier preprocessing parameters. |
| FINAL | [outputs/models/20261206T175642488545+0500](./outputs/models/20261206T175642488545+0500) | 9 | 45,146,356 | 45,156,280 | Selected classifier run, checkpoint, training history and locked test metrics. |
| TRIAL/ARCHIVE | [outputs/models/20261206T151751180370+0500](./outputs/models/20261206T151751180370+0500) | 2 | 1,545 | 4,688 | Earlier ResNet18 run record without a saved best checkpoint. |
| TRIAL/ARCHIVE | [outputs/models/20261206T153325541151+0500](./outputs/models/20261206T153325541151+0500) | 12 | 45,151,857 | 45,168,784 | 128-pixel pretrained ResNet18 baseline and archived test results. |
| TRIAL/ARCHIVE | [outputs/models/20261206T163319089729+0500](./outputs/models/20261206T163319089729+0500) | 6 | 1,579,010 | 1,590,368 | 128-pixel from-scratch CNN baseline and archived test results. |
| TRIAL/ARCHIVE | [outputs/models/20261206T171230892169+0500](./outputs/models/20261206T171230892169+0500) | 4 | 44,796,216 | 44,798,912 | Additional ResNet18 run and checkpoint. |
| TRIAL/ARCHIVE | [outputs/models/20261206T184823161396+0500](./outputs/models/20261206T184823161396+0500) | 6 | 44,799,823 | 44,811,184 | 192-pixel letterbox ablation and saved checkpoint. |
| FINAL | [outputs/segmentation/20261208T073431022404/best_checkpoint.pt](./outputs/segmentation/20261208T073431022404/best_checkpoint.pt) | 1 | 57,629,019 | 57,630,720 | Selected U-Net checkpoint from E1, used by the E3 deployment. |
| FINAL | [outputs/segmentation/20261208T073431022404](./outputs/segmentation/20261208T073431022404) | 6 | 288,252,705 | 288,264,192 | E1 training history, preprocessing, best checkpoint, last checkpoint and runtime record. |
| FINAL | [outputs/segmentation/experiments_v2/deployment.json](./outputs/segmentation/experiments_v2/deployment.json) | 1 | 1,049 | 4,096 | Selected validation-only decoder settings and exact model digests. |
| FINAL | [outputs/segmentation/experiments_v2/final](./outputs/segmentation/experiments_v2/final) | 290 | 628,199 | 877,144 | Locked test metrics, per-image predictions, both decoding modes, original-resolution masks and figures. |
| FINAL | [outputs/segmentation/locks/final_locks](./outputs/segmentation/locks/final_locks) | 2 | 394 | 400 | Checkpoint-scoped test locks for both historical and selected runs. |
| TRIAL/ARCHIVE | [outputs/segmentation/20261208T005846430123](./outputs/segmentation/20261208T005846430123) | 6 | 288,192,683 | 288,206,848 | First segmentation checkpoint and training record. |
| TRIAL/ARCHIVE | [outputs/segmentation/test_metrics.json](./outputs/segmentation/test_metrics.json) | 1 | 2,610 | 4,096 | Original V1 locked test result kept in evaluation order. |
| TRIAL/ARCHIVE | [outputs/segmentation/diagnostics_v1](./outputs/segmentation/diagnostics_v1) | 9 | 1,898,852 | 1,917,416 | Validation contact sheet and V1 diagnostic reports. |
| FINAL | [outputs/input_validation/train_embeddings.npz](./outputs/input_validation/train_embeddings.npz) | 1 | 14,353,878 | 14,356,480 | Fixed classifier training-embedding bank with gate calibration metadata. |
| FINAL | [outputs/input_validation/input_validation_report.json](./outputs/input_validation/input_validation_report.json) | 1 | 1,845 | 4,096 | Saved gate thresholds, calibration provenance, and split-level audit results. |
| FINAL | [outputs/input_validation/input_validation_predictions.csv](./outputs/input_validation/input_validation_predictions.csv) | 1 | 236,752 | 237,568 | Per-image results from the fixed gate audit. |
| FINAL | [outputs/app_localization/validation_policy.json](./outputs/app_localization/validation_policy.json) | 1 | 1,498 | 4,096 | Validation-selected policy for the app's approximate empty-mask display. |
| TRIAL/ARCHIVE | [outputs/app_localization](./outputs/app_localization) | 4 | 6,214 | 12,480 | App-only validation audit and calibration outputs, including the active policy above. |
| FINAL | `project_data/ood_negatives/` | 0 | 0 | 0 | Reserved path for future non-CT negative calibration images. Absent at inspection. |

## Figures, reports, and app

| Status | Path | Files | File bytes | On disk (bytes) | What it contains |
|---|---|---:|---:|---:|---|
| FINAL | [outputs/figures/class_counts.png](./outputs/figures/class_counts.png) | 1 | 58,531 | 61,440 | Dataset class-count figure. |
| FINAL | [outputs/figures/20261206T175642488545+0500_loss_accuracy.png](./outputs/figures/20261206T175642488545+0500_loss_accuracy.png) | 1 | 126,857 | 126,976 | Selected classifier training and validation curves. |
| FINAL | [outputs/figures/20261206T175642488545+0500_confusion_matrix.png](./outputs/figures/20261206T175642488545+0500_confusion_matrix.png) | 1 | 57,704 | 61,440 | Selected classifier locked test confusion matrix. |
| FINAL | [outputs/segmentation/experiments_v2/final/test_examples.png](./outputs/segmentation/experiments_v2/final/test_examples.png) | 1 | 415,006 | 417,792 | Selected model's locked test example panels. |
| FINAL | [outputs/submission](./outputs/submission) | 7 | 836,259 | 844,776 | Deliverable checklist, retained split exports, settings, preprocessing, and classification metrics. |
| FINAL | [outputs/explanations.csv](./outputs/explanations.csv) | 1 | 594 | 600 | Factual fields for illustrated test predictions, with the Why column reserved for the student. |
| FINAL | [app/streamlit_app.py](./app/streamlit_app.py) | 1 | 1,625 | 4,096 | Streamlit dashboard entry point. |
| FINAL | [configs/config.yaml](./configs/config.yaml) | 1 | 5,280 | 8,192 | Active dataset, model, inference, upload and annotation configuration. |
| FINAL | [README.md](./README.md) | 1 | 35,890 | 36,864 | Setup, pipeline reproduction and dashboard instructions. |
| FINAL | [ANNOTATION_RUNBOOK.md](./ANNOTATION_RUNBOOK.md) | 1 | 10,677 | 12,288 | Prompting, proposal import, review and annotation workflow. |
| TRIAL/ARCHIVE | [outputs/figures](./outputs/figures) | 23 | 6,987,181 | 7,037,424 | Mixed figure collection with active figures listed above, plus historical and audit figures. |
| TRIAL/ARCHIVE | [outputs/reports](./outputs/reports) | 14 | 1,908,279 | 1,923,856 | Benchmarks, shortcut and annotation quality audits, and development reports. |
| TRIAL/ARCHIVE | [outputs/app_checks](./outputs/app_checks) | 15 | 817,908 | 851,968 | Browser smoke fixtures and screenshots. |
| TRIAL/ARCHIVE | [outputs/smoke](./outputs/smoke) | 437 | 5,137,126 | 5,533,032 | Synthetic segmentation runs and sanity-check outputs. |

Run the app from the repository root in PowerShell.

```powershell
.\.venv-annotate\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

## Largest folders

Largest repository-root directories in the inventory.

| Folder | Files | On disk (bytes) |
|---|---:|---:|
| [outputs/](./outputs/) | 12,493 | 9,819,079,448 |
| [project_data/](./project_data/) | 14,310 | 1,988,432,624 |
| [Dataset/](./Dataset/) | 12,447 | 1,688,641,536 |
| [.venv-annotate/](./.venv-annotate/) | 3,626 | 226,438,280 |
| [src/](./src/) | 97 | 1,565,576 |
| [tests/](./tests/) | 40 | 729,088 |

Largest subdirectories of `outputs/`.

| Folder | Files | On disk (bytes) |
|---|---:|---:|
| [outputs/local_cpu_wsl/](./outputs/local_cpu_wsl/) | 2 | 4,975,501,312 |
| [outputs/annotation_checkpoints/](./outputs/annotation_checkpoints/) | 6 | 2,225,049,808 |
| [outputs/auto_local_cpu/](./outputs/auto_local_cpu/) | 11,070 | 1,672,093,424 |
| [outputs/segmentation/](./outputs/segmentation/) | 424 | 579,605,704 |
| [outputs/models/](./outputs/models/) | 39 | 181,530,216 |
| [outputs/ai_batches/](./outputs/ai_batches/) | 20 | 65,945,600 |
| [outputs/ai_recovery/](./outputs/ai_recovery/) | 341 | 20,503,880 |
| [outputs/input_validation/](./outputs/input_validation/) | 5 | 14,606,336 |
| [outputs/figures/](./outputs/figures/) | 23 | 7,037,424 |

The [WSL virtual disk](./outputs/local_cpu_wsl/ext4.vhdx) and model checkpoints account for most of the storage. The WSL directory is protected because the local annotation environment depends on it.

### Archive candidates

| Status | Path | Files | File bytes | On disk (bytes) | What it contains |
|---|---|---:|---:|---:|---|
| TRIAL/ARCHIVE | [outputs/auto_local_cpu/batch_work](./outputs/auto_local_cpu/batch_work) | 10,477 | 923,545,741 | 941,002,952 | Candidates for offline storage after preserving the coverage log and confirming that the batches will not need reruns. |
| TRIAL/ARCHIVE | [outputs/auto_local_cpu/ubuntu-24.04.5-wsl-amd64.wsl](./outputs/auto_local_cpu/ubuntu-24.04.5-wsl-amd64.wsl) | 1 | 388,975,696 | 388,976,640 | Installer archive that can be stored separately from the active WSL virtual disk. |
| TRIAL/ARCHIVE | [outputs/ai_batches.zip](./outputs/ai_batches.zip) | 1 | 60,648,655 | 60,649,472 | Convenience bundle that can be stored with the original batch exports. |

Old browser screenshots and synthetic smoke runs are smaller archive candidates. Retain the active dataset, annotation snapshots, manifest and freeze records, selected checkpoints, gate bank, and locked metrics together.
