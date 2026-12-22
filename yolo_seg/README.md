# Kidney CT YOLO segmentation

## External Cyst/Tumor source: RCC-AID

The reproducible, patient-separated RCC-AID subset builder is documented in [RCC_AID_EXTERNAL_DATASET.md](RCC_AID_EXTERNAL_DATASET.md). It uses selected source volumes and voxel masks as a separate external cohort; it does not modify the project dataset or deployed model. The source includes Cyst and Tumor/Mass masks, but no Stone masks. This external data has not yet been shown to improve project validation performance.

## Balanced 500-image-per-class training cohort

`build_balanced_500_cohort.py` assembles a new, local-only cohort from source-attributed masks. It preserves original sources and writes indexed masks, LabelMe polygons, YOLO labels, overlays, hashes, and a per-image provenance manifest. To reproduce it with the RCC-AID and KSSD local inputs:

```powershell
.venv\Scripts\python.exe yolo_seg/build_balanced_500_cohort.py --out .local_archive/balanced_500_v1/curated_v3
```

The current build contains exactly 500 training images with an empty lesion mask for Normal, 500 Cyst-positive images, 500 Tumor-positive images, and 500 Stone-positive images. Cyst/Tumor masks come from 789 unique RCC-AID slices spanning 24 training patients; 211 slices contain both labels and count toward both class targets. Therefore the cohort has 1,789 unique training images, not 2,000. The Stone set uses 500 exact-pixel-match KSSD2025 masks. The frozen project validation set remains separate with 78 images.

The automated checks verified image/mask geometry, hashes, mask IDs, no duplicate decoded training images, and LabelMe polygon raster Dice of at least 0.90. These are technical consistency checks. They do not make the masks perfect or medically verified. RCC-AID uses source masks reported as model-initialized and human-corrected; KSSD2025's local license metadata is unknown. Keep both datasets and derived files out of Git and confirm KSSD terms before redistribution.

### Three E0-initialized specialists on the 500 cohort

On Colab T4, three independent binary U-Net branches were initialized from the deployed E0 and trained for 600 updates each (512-pixel input, batch 4, AdamW, cosine schedule, weighted CE + Dice, boundary-band weight 0.5). The ResNet-18 classifier remained frozen. All branches were evaluated using the same fixed classifier and offsets on the 78-image frozen validation split.

| Class | Positive validation images | E0 mean Dice | Specialist mean Dice | Delta | E0 sensitivity | Specialist sensitivity | E0 pixel precision | Specialist pixel precision | E0 FP pixels | Specialist FP pixels | Group bootstrap 95% CI for Dice delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cyst | 19 | 0.1263 | 0.0000 | -0.1263 | 0.263 | 0.000 | 0.069 | 0.000 | 9,918 | 459 | [-0.2594, -0.0100] |
| Tumor | 22 | 0.3738 | 0.3563 | -0.0176 | 0.455 | 0.500 | 0.683 | 0.509 | 41,745 | 77,129 | [-0.0614, 0.0152] |
| Stone | 22 | 0.4094 | 0.3926 | -0.0168 | 0.636 | 0.636 | 0.587 | 0.495 | 454 | 558 | [-0.0566, 0.0290] |

None of the specialists improved mean Dice, so E0 remains deployed. Cyst missed every positive validation case. Tumor detected one additional case but introduced 35,384 more false-positive pixels. Stone sensitivity was unchanged and precision fell. All three branches produced zero false-positive pixels on the 15 Normal validation images. The bootstrap resampled frozen manifest groups; those IDs are not confirmed patient IDs, so these intervals are descriptive uncertainty estimates, not patient-level generalization evidence. Validation masks are automatically generated references, not independent medical ground truth.

Training took about 126 seconds for Cyst, 113 seconds for Tumor, and 113 seconds for Stone, including validation replay. Checkpoints and per-image CSVs are preserved locally under `.local_archive/colab_bridge/three_specialist_results/artifacts/results/`; they are not deployed or committed. The reproducible trainer is `train_three_specialists_500.py`.

This standalone workflow converts LabelMe polygons, trains a nano Ultralytics instance segmenter, exports model proposals and checks annotations. It leaves the Streamlit app and original data unchanged.

## Install

From the project root, use the existing Python 3.13 environment on Windows.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "ultralytics==8.4.250" "opencv-python==4.12.0.88" "scikit-learn==1.8.0"
.\.venv\Scripts\python.exe -m pip check
```

The basic additional packages are `ultralytics opencv-python scikit-learn`. The pinned command also installs the app's CPU dependencies. On Colab, use the runtime's CUDA-enabled PyTorch and install the three packages without the CPU-only root requirements. Check `torch.cuda.is_available()` before choosing `--device 0`.

## Convert

The class IDs are **Normal 0, Cyst 1, Tumor 2, Stone 3**. Normal is background and has an empty label file. Only lesion instances have polygon rows. Images without a class folder require a class in the frozen manifest.

```powershell
.\.venv\Scripts\python.exe yolo_seg/convert_labelme_to_yolo.py --images project_data/images --annotations project_data/annotations --manifest project_data/metadata/splits.csv --out yolo_seg/dataset
```

The frozen manifest preserves train/validation membership and skips test and excluded entries before opening images or annotations. Normal images without JSON are included as background using their class label. Abnormal images without valid polygons are excluded. Unknown shape labels and clamped coordinates are logged. The output includes `data.yaml`, image/label folders, a source manifest, an exclusions CSV and a count summary.

For a new dataset without frozen splits, omit `--manifest`. The default is a deterministic approximately 80/20 stratified group split. Supply `--groups groups.csv` with `relative_path,group_id` to isolate patients or related slices. Without groups, only exact decoded-pixel duplicates can be kept together, so patient isolation is unknown. At least two groups per represented class are required. Conflicting duplicates are excluded.

Outputs must be new or empty and outside the input trees. Use a fresh `--out` for each run. Auto-generated annotations require explicit `--allow-pseudo-labels` and annotations marked `needs_review` are always excluded.

## Train and validate

```powershell
.\.venv\Scripts\python.exe yolo_seg/train_yolo_seg.py --data yolo_seg/dataset/data.yaml --model yolo11n-seg.pt --epochs 30 --imgsz 512 --batch 4 --device cpu
```

Use `--model yolo26n-seg.pt` for YOLO26 or a local segmentation checkpoint. Nano pretrained weights download on first use. Use `--device 0` on a CUDA GPU and increase `--batch` as memory permits. Add `--predict path/to/image.jpg` for a sample prediction after training. Runs save `best.pt`, validation metrics, a checkpoint hash and the recorded environment under `yolo_seg/runs/`.

Training disables vertical flips, hue/saturation shifts, mosaic and mixup. It uses small geometric and brightness changes. Validation uses only the validation split. The pretrained COCO weights require fine-tuning on kidney polygons before they can propose kidney lesions.

## Generate review proposals

```powershell
.\.venv\Scripts\python.exe yolo_seg/auto_annotate_to_labelme.py --model yolo_seg/runs/kidney-seg/weights/best.pt --images yolo_seg/unlabeled_train --manifest project_data/metadata/splits.csv --out yolo_seg/auto_labels --device cpu
```

Use a staging folder with paths matching the manifest, such as `Cyst/image.jpg`. With a manifest, only eligible training entries are processed. Without one, the input folder must contain only permitted unlabeled images. The checkpoint must have the exact four class IDs and names.

Proposals are written separately under `proposals/` or `needs_review/`, with a `review_queue.csv`. The default review threshold is 0.50, minimum contour area is 20 original pixels squared and simplification uses 0.002 of the perimeter. Low scores, tiny regions, missing detections and geometry problems are flagged. Change `--conf`, `--min-area` and `--epsilon` as needed. Small Stone regions can fall below the default area threshold. No detection does not establish absence.

All proposals remain unverified. Review them in LabelMe, preserve the original JSON, and place reviewed copies in a separate annotation tree. Clear `needs_review` only after resolving its reason. The `auto_generated` flag remains as provenance.

## Quality checks

```powershell
.\.venv\Scripts\python.exe yolo_seg/validate_annotations.py --dataset yolo_seg/dataset --out yolo_seg/qa
.\.venv\Scripts\python.exe yolo_seg/validate_annotations.py --images project_data/images --annotations project_data/annotations --manifest project_data/metadata/splits.csv --out yolo_seg/qa_labelme
.\.venv\Scripts\python.exe -m unittest discover -s yolo_seg -p "test_*.py" -v
```

QA checks coordinates, polygon geometry, image/label pairs, exact decoded duplicates, class IDs and imbalance. It writes `qa_summary.json`, `qa_records.csv` and side-by-side previews in `qa_previews/` within the output folder. LabelMe inputs without a manifest must exclude sealed test data. QA checks technical properties and cannot verify lesion boundaries.

The scripts keep source images and annotations unchanged. Review the split counts, grouping and QA warnings before training. For clinical use, independent expert review and patient-level evaluation are still needed.

## 600-per-class experiment

The target is 600 **training** images in each class, with the existing frozen validation set kept separate. Normal images have empty masks. Abnormal masks are unverified pseudo-labels. The seed uses the previous high-confidence tier after geometry and hash checks. The proposal pass requires the expected class, confidence, reasonable area and horizontal-flip consistency. These checks measure technical consistency and do not establish lesion correctness. All accepted YOLO labels receive uniform training weight. The original annotations and the deployed E0 model are preserved.

Prepare the seed from the preserved historical outputs directory, substituting its actual path if needed.

```powershell
.\.venv\Scripts\python.exe yolo_seg/target600_data.py --archive "D:\Projects\Website Projects\kidney-stone-outputs-backup-20261220-153414"
```

Train the seed and run the resumable proposal, assembly, expanded training and validation stages. Use a new output directory for a separate study. Existing incomplete training runs are preserved for inspection.

```powershell
.\.venv\Scripts\python.exe yolo_seg/train_yolo_seg.py --model yolo11n-seg.pt --data yolo_seg/target_600/seed/data.yaml --epochs 8 --imgsz 512 --batch 16 --device 0 --project yolo_seg/target_600/runs --name seed
.\.venv\Scripts\python.exe yolo_seg/target600_pipeline.py --device 0 --batch 16 --imgsz 512 --epochs 8
```

For CPU, use `--device cpu` and a smaller batch and resolution as appropriate. The local CPU study used a 512-pixel pilot followed by a 384-pixel seed refinement and expanded fine-tuning. Its commands and outcomes are recorded in `target_600` logs and manifests. The image and exported mask grids retain their original dimensions. Check `proposals/summary.json` and `expanded/summary.json` for actual counts and shortfalls. The pipeline stops on errors and preserves prior artifacts.

For Colab, create a portable bundle locally and place it in your own Google Drive only if you have permission to upload the images.

```powershell
.\.venv\Scripts\python.exe yolo_seg/target600_export.py --out yolo_seg/target_600/kidney_yolo_colab.zip
```

Open [the Colab notebook](target600_colab.ipynb), select a GPU runtime and run its cells. The bundle includes the frozen validation references and eligible training candidates, with no sealed test images or annotations. Download the resulting checkpoints and manifests before the runtime expires. The notebook skips E0 comparison because the deployed application checkpoints are local. Run `target600_evaluate.py` locally with `--compare-e0` on the returned checkpoint and cohort to compare both on the same validation references. These metrics measure agreement with automatic references and cannot establish clinical accuracy.

### Completed T4 study

The T4 run trained YOLO11n-seg for 20 seed epochs and 20 expanded-cohort epochs at 512 pixels, batch size 16. It used 1,271 seed training images and 78 frozen validation images. Proposals required confidence of 0.55 and horizontal-flip mask IoU of 0.60, with class-specific area checks. The resulting training counts are shown below. The target remains 600 per class.

| Class | Training | Shortfall | Validation |
| --- | ---: | ---: | ---: |
| Normal | 600 | 0 | 15 |
| Cyst | 415 | 185 | 19 |
| Tumor | 595 | 5 | 22 |
| Stone | 356 | 244 | 22 |

The 1,966 training images include 1,271 seed records, 100 additional background images, 15 existing technically checked Stone annotations and 580 YOLO-generated proposals. All abnormal references remain unverified. The proposal pass recorded 4,085 attempts. The original masks, source images and frozen partitions remain unchanged.

On the same 78 validation images, the following values are mean Dice over positive images for each class. Macro Dice is the unweighted mean of the three class values.

| Model | Cyst | Tumor | Stone | Macro Dice |
| --- | ---: | ---: | ---: | ---: |
| E0 application pipeline | 0.1263 | 0.3738 | 0.4094 | 0.3032 |
| YOLO11n-seg | 0.2341 | 0.4038 | 0.0910 | 0.2430 |

YOLO improved Cyst and Tumor agreement in this small validation set and substantially reduced Stone agreement. E0 remains deployed. YOLO uses instance predictions at confidence 0.25, while E0 uses its classifier-conditioned application decoder. The reference masks are automatic and the validation set has been used in prior research. These results do not establish clinical accuracy or independent generalization.

Local results are under `yolo_seg/target_600/colab_return/` and `colab_comparison/`. The returned archive is preserved with its SHA-256 in `import_verification.json`. A derived-coordinate export issue was corrected in the extracted LabelMe and YOLO files using the original seed coordinates or traced proposal masks. `geometry_repair.json` records the repair. The masks and model weights were unchanged. The import verifier checked image hashes, annotation geometry, checkpoint hashes and frozen group separation.

### Classification retraining

The separate ResNet-18 classifier was also fine-tuned on the 1,966 training images using ImageNet initialization, class-weighted cross-entropy, AdamW and 12 epochs. The checkpoint was selected by validation macro F1. On the 78-image validation set, both the candidate and deployed classifier achieved accuracy 0.9872 and macro F1 0.9878. The candidate provided no aggregate improvement, so the deployed classifier remains unchanged. Its checkpoint is under `colab_classifier/best.pt` and the comparison is under `classifier_comparison/`.

```powershell
.\.venv\Scripts\python.exe yolo_seg/target600_classify.py --data yolo_seg/target_600/colab_return/expanded --preprocessing yolo_seg/target_600/colab_classifier/preprocessing.json --out yolo_seg/target_600/classifier_new_run --device cpu --epochs 12
.\.venv\Scripts\python.exe yolo_seg/target600_classify.py --data yolo_seg/target_600/colab_return/expanded --preprocessing yolo_seg/target_600/colab_classifier/preprocessing.json --evaluate-checkpoint yolo_seg/target_600/colab_classifier/best.pt --compare-e0 --out yolo_seg/target_600/classifier_comparison_new
```

The segmentation and classifier experiments used validation for checkpoint selection. The small, previously used validation cohort and uncertain patient grouping limit the strength of these comparisons. The sealed test partition was not used.

### High-resolution Stone and expanded Cyst/Tumor study

The later T4 study extended the training cohort with 364 E0 teacher proposals. Each new proposal passed exact pixel-hash checks, the frozen training split, area and polygon-integrity checks, a mean foreground probability of at least 0.80, and horizontal-flip mask IoU of at least 0.60. Generated LabelMe polygons, indexed masks, overlays and YOLO labels are retained with teacher_proxy provenance. They are unverified automatic references.

The verified cohort contains 600 Normal, 600 Cyst, 600 Tumor and 530 Stone training images. The frozen validation set contains 15 Normal, 19 Cyst, 22 Tumor and 22 Stone images. Seventy Stone training images remain below target. The accepted additions were 185 Cyst, 5 Tumor and 174 Stone. Of 2,118 candidate decisions, 930 failed confidence or flip consistency, 814 failed area checks, 7 had invalid polygons, 2 had unsupported polygon topology and 1 failed polygon fidelity. No candidate was admitted by relaxing the checks.

Two scratch Stone U-Nets were trained for 1,200 optimizer updates each. One used 384-pixel full-frame inputs. The other used native-resolution 192-pixel lesion-centered patches with overlapping tiled inference. Both had zero overlap detections on all 22 validation Stone cases, including all 9 cases with reference area below 20 pixels. Their Stone Dice and detection sensitivity were both 0. The Stone models were rejected.

The previous YOLO11n-seg checkpoint was fine-tuned for six epochs at 512 pixels on the expanded cohort for Cyst and Tumor. Its fixed-threshold validation replay was combined with the deployed E0 Stone predictions. Results below use the same frozen 78 images and mean per-image Dice over the positive cases.

| Routed pipeline | Cyst | Tumor | Stone | Macro Dice |
| --- | ---: | ---: | ---: | ---: |
| Deployed E0 | 0.1263 | 0.3738 | 0.4094 | 0.3032 |
| Prior YOLO Cyst/Tumor with E0 Stone | 0.2341 | 0.4038 | 0.4094 | 0.3491 |
| Expanded-data YOLO Cyst/Tumor with E0 Stone | 0.1501 | 0.4783 | 0.4094 | 0.3460 |

The expanded-data Cyst/Tumor hybrid raised Tumor Dice and sensitivity, while Cyst Dice remained low and sensitivity fell to 0.2105. Cyst false-positive pixels rose from 9,918 with E0 to 51,610. Tumor false-positive pixels were 42,413 versus 41,745 with E0. Neither pipeline produced false-positive pixels on the 15 Normal validation images. The group bootstrap interval for the expanded-data hybrid's macro Dice change versus E0 was -0.0487 to 0.1555 across 58 manifest groups. The interval includes zero, and the groups are not confirmed patient identifiers. No experimental model was deployed.

Artifacts, per-image results, and the imported cohort are preserved under yolo_seg/target_600/stone_study/. stone600_import.py verifies the returned bundle, source image hashes, annotation geometry, overlay presence, frozen training membership and duplicate exclusion before it assembles the cohort. stone600_compare.py reproduces the routed comparison and group bootstrap. The private Colab authentication bridge and credentials are kept outside the repository.

For a local replay, use the imported cohort and the returned checkpoints. Set --device 0 for a CUDA GPU or cpu for a local CPU run. Use new output directories.

```powershell
.\.venv\Scripts\python.exe yolo_seg/stone600_train.py --data yolo_seg/target_600/stone_study/local/cohort --routing yolo_seg/target_600/stone_study/local/imported/routing.csv --out yolo_seg/target_600/stone_study/replay_stone --device cpu --updates 1200 --batch 2
.\.venv\Scripts\python.exe yolo_seg/ct600_train.py --data yolo_seg/target_600/stone_study/local/cohort --weights yolo_seg/target_600/colab_return/runs/expanded/weights/best.pt --out yolo_seg/target_600/stone_study/replay_ct --device cpu --epochs 6
.\.venv\Scripts\python.exe yolo_seg/stone600_compare.py --training yolo_seg/target_600/stone_study/local/imported/training --routing yolo_seg/target_600/stone_study/local/imported/routing.csv --e0 yolo_seg/target_600/colab_comparison/e0_per_image.csv --yolo yolo_seg/target_600/colab_comparison/yolo_per_image.csv --new-yolo yolo_seg/target_600/stone_study/ct_imported/per_image.csv --out yolo_seg/target_600/stone_study/comparison_expanded.json
```

The comparison JSON contains class Dice, IoU, sensitivity, pixel precision, false-positive pixels and components, plus 2,000 paired group bootstrap resamples. per_image_deltas.csv records the per-image Dice changes. The group IDs in the frozen manifest are not verified patient identifiers.

These Dice values measure agreement with automatically generated masks, not independent medical reference labels. The validation set has been used repeatedly and remains small. The sealed test partition was not opened. E0 remains the deployed model.

### KSSD2025 reference review and Stone cohort v1

The project compared the published KSSD2025 axial Stone masks with eligible training images using exact decoded RGB pixel hashes. No validation or test image was used as an import candidate. The initial visual audit exposed an important encoding detail: masks are grayscale/anti-aliased, so treating every nonzero value as foreground incorrectly includes faint artifacts. This import uses a local midpoint binarization rule (`mask > 127`); it is recorded as an import decision and is not attributed to the dataset authors. The raw archive mask SHA-256 is preserved in the decision log.

From 568 exact-match rows (566 distinct project source images), 511 source/mask pairs passed geometry and LabelMe polygon round-trip checks. This included 299 replacements of Stone labels in the 530-image training cohort and 212 other eligible matches. Seventy of those other matches were selected with deterministic round-robin ordering across the manifest's filename-derived groups. The resulting cohort has 600 Stone training images. Existing validation records were copied unchanged: 15 Normal, 19 Cyst, 22 Tumor and 22 Stone. All 2,478 decoded project images in the resulting manifest have unique pixel hashes, and every imported source was checked against the frozen training split.

The derived cohort is at `target_600/stone_study/kssd2025_v1/cohort_verified/` when produced locally. The base cohort was not modified. Each imported Stone reference has indexed PNG mask, LabelMe polygon JSON, YOLO polygon text and overlay. `kssd_import_decisions.csv` records selected and rejected matches and raw-mask hashes. `KSSD2025_PROVENANCE.md` records the external source and limitations. To reproduce, download the Kaggle archive into an ignored local directory, first run `kssd2025_audit.py`, then:

```powershell
.\.venv\Scripts\python.exe yolo_seg/kssd2025_import.py --archive .local_archive/kssd2025_kidney_stone_segmentation.zip --project-data project_data --base yolo_seg/target_600/stone_study/local/cohort --audit yolo_seg/target_600/stone_study/kssd_audit/kssd2025_exact_matches.csv --out yolo_seg/target_600/stone_study/kssd2025_v1/cohort_verified
```

KSSD2025 reports prefiltering with threshold/connected components followed by manual refinement in collaboration with radiology and urology specialists. This project has not independently checked reviewer credentials or the clinical correctness of individual polygons. The Kaggle license metadata is listed as Unknown, while the paper reports permission from the original image authors subject to attribution. Keep the raw archive and derived data local until the applicable use terms are confirmed. No Stone model was trained or selected from these references in this step; they are a separately versioned candidate supervision source, not a demonstrated Dice improvement. E0 remains deployed, and the sealed test partition remains untouched.

The follow-up Colab T4 experiment fine-tuned E0 for 600 updates in each of two arms: 512-pixel full frames and 256-pixel lesion-centered crops (native-resolution crops for Stone). Validation macro Dice was 0.3032 for E0, 0.3082 for full-frame fine-tuning, and 0.2934 for crop fine-tuning. The full-frame paired group-bootstrap interval for macro Dice change was -0.0094 to 0.0222; the crop interval was -0.0281 to 0.0084. Both include zero. Stone Dice and precision were lower in both arms, so E0 remains deployed. The detailed table, false-positive counts, training budget, and limitations are in [KSSD2025_REVIEW.md](KSSD2025_REVIEW.md). Checkpoints and per-image outputs remain local under `target_600/stone_study/kssd_e0_experiment/`.

### Three class-specific U-Net branches

A separate Colab T4 run fine-tuned binary Cyst, Tumor and Stone U-Nets from the deployed E0 weights. The classifier remained frozen and routed validation images to the matching branch. Each branch received 600 AdamW updates at 512 pixels, with confidence-tier sample weighting and cosine decay. The 2,400-image train split and 78-image frozen validation split were hash-checked; no sealed test images were included.

| Routed result | Cyst Dice | Tumor Dice | Stone Dice |
| --- | ---: | ---: | ---: |
| E0 | 0.1263 | 0.3738 | 0.4094 |
| Three-branch candidates | 0.1412 | 0.2485 | 0.4033 |

The Cyst branch had higher pixel precision (0.169 vs 0.069) and fewer false-positive pixels (3,769 vs 9,918), but lower detection sensitivity (0.211 vs 0.263). Tumor and Stone Dice were below E0. Group-bootstrap 95% intervals for class Dice change were Cyst [-0.0114, 0.0487], Tumor [-0.2942, 0.0039], and Stone [-0.0712, 0.0526]; all include zero. Manifest group IDs are not confirmed patient IDs. The small validation set uses source-derived and automatic masks, not independent medical reference annotations. These candidates are not deployed; E0 and the existing classifier remain active.

The trainer and verified local run artifacts are `specialist_train.py`, `specialist_export.py`, and `target_600/specialist_training/run_v1/`. Checkpoints and input bundles are excluded from Git.

### Boundary uncertainty loss ablation

Following work on uncertain medical-mask boundaries, `specialist_train.py` now supports a narrow 3x3 boundary band with configurable reduced loss weight. This is an ablation, not a reproduction of a full uncertainty-learning method. On the same 78-image frozen validation split, using weight 0.5 gave Cyst/Tumor/Stone Dice 0.1378/0.2464/0.4007 versus E0 0.1263/0.3738/0.4094. All group-bootstrap intervals included zero; Tumor and Stone regressed, and Cyst sensitivity fell. E0 remains deployed. Full method and limitations: [BOUNDARY_UNCERTAINTY_STUDY.md](BOUNDARY_UNCERTAINTY_STUDY.md).

### YOLO11n localization + E0-initialized crop U-Net

This experiment tested the proposed two-stage Stone pipeline on exact decoded-pixel matches to KSSD2025. The audit covered all 838 KSSD image pairs against the frozen project manifest. It found 564 unique exact training matches and 131 unique exact validation matches. Another 129 images mapped to the sealed test partition; their KSSD masks were not opened. Fourteen ambiguous exact matches were excluded. No test images, masks, or predictions entered training or selection.

The training set used the 564 matched Stone references plus 564 deterministic frozen Normal training negatives. Validation used all 131 matched Stone references and a deterministic 300-image sample from the frozen Normal validation partition. YOLO11n was initialized from COCO weights and trained for 40 epochs at 640 pixels with conservative grayscale-safe augmentation. The Stone crop U-Net reused the deployed E0 ResNet-18 U-Net weights and received 800 AdamW updates on 256-pixel lesion-centered crops. Tiny connected components were retained in detector boxes and crop targets. E0 was evaluated with its deployed class-conditioned decoding rule, `Stone logit + 2 > background logit`.

| Validation measure | E0 | YOLO11n + crop U-Net |
| --- | ---: | ---: |
| Stone-positive images | 131 | 131 |
| Mean per-image Stone Dice | 0.4163 | 0.9231 |
| Mean per-image Stone IoU | 0.3387 | 0.8636 |
| Stone sensitivity | 0.6947 | 1.0000 |
| Pooled pixel precision | 0.6025 | 0.9139 |
| False-positive pixels on 300 Normal images | 1,844 | 0 |
| Normal images with false positives | 69 | 0 |
| False-positive components, all validation images | 275 | 876 |

The candidate improved Dice on 128 of 131 Stone images, regressed on one, and was unchanged on two. Among the 24 cases with reference masks of at most 20 pixels, mean Dice was 0.9143 for the candidate and 0.6295 for E0. The detector localized 364 of 408 reference components at box IoU >= 0.10. A 2,000-resample group bootstrap estimated the mean Stone Dice change at +0.507, with a 95% interval of [+0.406, +0.604] across 75 manifest groups. These group IDs are not verified patient identifiers. The candidate produced more disconnected false-positive components on Stone-positive images, despite fewer total false-positive pixels and zero false-positive pixels on the sampled Normal cases.

The results measure agreement with KSSD2025 reference masks, not independent medical ground truth. KSSD2025 reports 838 manually annotated axial CT images; its paper reports 97.06% Dice for a modified U-Net under its own five-fold cross-validation protocol, which is not directly comparable to this frozen project split ([IEEE Access paper](https://doi.org/10.1109/ACCESS.2025.3610027)). The separate YOLOv11 + U-Net result of 0.93 Dice / 0.88 IoU cited in planning used SAM-generated masks and a different dataset/protocol ([MED 2025 record](https://eurekamag.com/research/096/101/096101268.php)); it was not used as an expected score or acceptance criterion here. Kaggle lists the KSSD download license as Unknown, so the data, derived cohort, and checkpoints remain local pending license review.

E0 remains deployed. The candidate has not been evaluated on the sealed test partition and should not replace E0 until it is assessed on separate, patient-identified external data. The run-specific metrics, per-image table, detector training history, checkpoint hashes, and eight validation overlays are in the ignored local directory `outputs/stone_two_stage/results/`. Reproduce the split-safe inventory and export with:

```powershell
.venv\Scripts\python.exe yolo_seg\stone_two_stage.py audit --archive outputs\stone_two_stage\kssd2025_v1.zip --project-data project_data --out outputs\stone_two_stage\audit_v1
.venv\Scripts\python.exe yolo_seg\stone_two_stage.py export --archive outputs\stone_two_stage\kssd2025_v1.zip --project-data project_data --audit-csv outputs\stone_two_stage\audit_v1\exact_match_audit.csv --out outputs\stone_two_stage\dataset_v2
```

The Colab T4 trainer is `stone_two_stage_train.py`. The recorded run used the verified E0 checkpoint, YOLO11n weights, 40 detector epochs, 800 U-Net updates, batch size 4, and device 0. No experimental checkpoint was copied into application assets.

### Four-class project compliance export

The Kaggle dataset inventory matches the brief: Normal 5,077, Cyst 3,709, Tumor 2,283, and Stone 1,377 (12,446 total). The repository already has a frozen duplicate-aware 70/15/15 split. It contains 11,929 eligible images after 517 duplicate exclusions:

| Class | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Normal | 3,502 | 750 | 750 |
| Cyst | 2,299 | 493 | 492 |
| Tumor | 1,598 | 343 | 342 |
| Stone | 952 | 204 | 204 |

Do not replace this split without a documented reason. Its group IDs capture duplicate/leakage grouping, not verified patient identity, because patient or scan identifiers are unavailable.

Run the reproducible exporter from the repository root:

```powershell
.\.venv\Scripts\python.exe yolo_seg\export_compliance_splits.py
```

It writes `split_train.csv`, `split_val.csv`, `split_test.csv`, `student_annotation_queue.csv`, and `dataset_audit.json` under the ignored local directory `project_data/compliance/`. The three split CSVs include image path, mask path, class, and split. Test mask paths are blank by default so they cannot be accidentally consumed during development. Only reveal existing test mask paths after model selection is frozen, with `--include-test-mask-paths`; the script does not read mask contents.

The queue deterministically selects 700 unique training images per class (2,800 total), preferring images without a stored mask artifact; Normal entries require empty lesion masks. A separate `classification_train_balanced_3000.csv` contains 3,000 training draws per class (12,000 draws total), sampled with replacement from each class's unique training images. The classifier must apply fresh stochastic augmentation to each draw. Repeated draws and augmented views are not additional unique scans or independent annotations. Annotator, checker, date, lesion presence, ambiguity, LabelMe path, and mask path fields remain blank until a real student completes the work. The current annotation metadata lists 1,458 mask artifacts, but its annotator/checker/corrector identity fields are blank for all 1,942 log rows. Logged mask methods include BiomedParse, SAM combinations, threshold/recovery methods, visual-inspection proposals, and zero masks. Those artifacts are not evidence of student-created masks and must not be described as such.

The deployed classifier is already a four-class pretrained ResNet18, not a Normal-only classifier. Its saved test report records accuracy 0.9922 and macro F1 0.9891 on 1,788 test images (Normal 750, Cyst 492, Tumor 342, Stone 204). Training used class-weighted cross-entropy and AdamW; the checkpoint metadata records four output classes. The application and classification pipeline are already implemented. The deployed segmentation architecture is a four-class U-Net, but the current mask set does not meet the directive's student-created reference requirement. Do not train a new segmentation model or call its current pseudo-mask metrics student-ground-truth results until actual annotations with real provenance are supplied.

The directive's missing acceptance item is actual annotation work: the student annotation queue is a prepared handoff, not completed annotations. A real annotator and checker must enter their names and dates, preserve original LabelMe files, and record boundary ambiguity. No external KSSD mask is to be substituted for these primary-dataset student masks. After valid training references exist, train only from the training split, select checkpoints on validation, freeze the model, then run the final test evaluation once and report per-class Dice/IoU and Normal false-positive pixels separately.
