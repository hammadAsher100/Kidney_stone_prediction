# Kidney CT Analyzer | Architecture and training plan

**Decision for review** — Use four live models. A four-class classifier routes each abnormal CT slice to one specialist. Run the larger annotation models offline during dataset preparation. Each segmentation specialist gets 2,000 online positive views per training epoch and 2,000 Normal negatives. Keep the existing application and checkpoints active until a candidate passes the comparisons below.

> **Superseded for this KSSD experiment:** The cohort counts, KSSD workflow, specialist architecture choices, execution order, acceptance checks, and validation protocol in Sections 1–10 below describe the earlier 600/700-source proposal. They remain as historical context and are not instructions for this branch where they conflict with the versioned phases below. This experiment starts from local `main` on `hammad_branch/experiment`; it does not change the deployed checkpoint or frozen split.

## Current KSSD experiment protocol (2026-12-23)

### Inputs and fixed rules

- Frozen split: `project_data/metadata/splits.csv`, expected SHA-256 `3456f402e0330871063d6004ad0d8390bacd4495d47f11e3859606da8be6d63a`.
- KSSD2025 v1 archive is local-only; the audit records its SHA-256 and never copies the archive or derived images/masks into Git.
- KSSD masks are raster references and are binarized as grayscale `>127`. Do not require a LabelMe polygon or reject a usable raster because of polygon round-trip fidelity.
- Record `mask_source` for every exported mask (`kssd2025`, `legacy_pseudo`, or `normal_empty`). KSSD labels are external, manually refined according to the source paper, but unverified in this project; never call them ground truth.
- Split by the frozen assignment. Train and validation matches can be inspected as specified per phase. Test images may only be decoded by the audit for pixel-hash matching. Never inspect test masks, run test inference, or use test matches in a modelling decision.
- Store every new artifact in a fresh, versioned ignored output directory. Do not overwrite an audit, cohort, mask set, checkpoint, or prediction. Patient identifiers are unavailable; filename-derived duplicate groups do not establish patient independence.

| Phase | Inputs | Outputs | Acceptance checks | Main risks |
|---|---|---|---|---|
| 1. Raster-reference audit and rescoring | Frozen split; KSSD archive; E0 and compatible saved Stone checkpoints; existing validation masks | `audit_v2` metadata; thresholded validation raster references; paired old/KSSD and KSSD-only validation metrics | Split hash matches; report row and distinct-image counts; inspect prior polygon-rejection evidence; fixed E0 decoder offsets; same image set for paired comparisons; no test masks or predictions read | Old reject logs may be unavailable; old references are pseudo-labels; exact pixel matching does not prove patient independence or clinical correctness |
| 2. Stone retraining | KSSD exact-match training masks and frozen Normal training negatives only; Phase 1 validation references | Tiny-set overfit record; full-frame and lesion-crop model runs; validation metrics and group-bootstrap intervals | First overfit 10 KSSD training images to Dice >=0.90; diagnose/fix any failure before full training; exclude legacy Stone pseudo-labels; compare both arms through full-image inference; select only on validation | KSSD supervision is unverified here; small, correlated validation groups; unavailable patient IDs; limited local GPU/disk |
| 3. Cyst/Tumor proposal generation | KiTS23 patient-level train data; project frozen training images; declared intensity/JPEG augmentation | Versioned model/pseudo-label provenance, rejection log, 50 overlays per class | License/data/resource checks before download; axial and coronal slices; soft-tissue window; accepted proposals match folder label, touch kidney, and pass flip-TTA consistency; export exactly 50 review overlays per class when feasible | Domain shift; KiTS23 may not provide cyst labels suitable for this use; pseudo-labels are not independent references; no retraining before user review |
| 4. Validation reference preparation | Frozen validation Cyst/Tumor images only; no test data; MedSAM prompting and qualified human review | Blind review package for about 50 cases per class; reviewer provenance schema and import-ready versioned annotations | No evaluated model predictions shown to annotators; preserve original masks; mark outputs unverified until actual qualified review is returned | Qualified reviewer may be unavailable; boundaries may be ambiguous; no patient-level grouping |

### Audit discrepancy already investigated

The existing `audit_v1` is tied to the same frozen split hash and the KSSD archive hash recorded above. It reports 564 unambiguous training KSSD rows, 131 validation rows, 129 test image-hash matches, and 14 ambiguous rows. The older `KSSD2025_REVIEW.md` count of 568 training exact-match rows includes four ambiguous KSSD rows that map to two already counted project training images; thus those 568 rows correspond to 566 distinct project sources, while the newer audit's 564 counts only unique/unambiguous eligible train rows. The old review's 369 imported masks and 55 polygon/geometry rejections describe a separate cohort/export gate, not the KSSD raw exact-match row count. Preserve both records and state the limits of any missing per-rejection log.

The script that produced `sealed_test_match_mask_not_read` decoded project test images only to compute exact pixel hashes. It did not read the paired KSSD mask, project test masks, predictions, or run inference. Under the current explicit rule, that scripted hash-only step is allowed and is not a test-set violation. No test match may enter a training or selection decision.

### Phase outputs and stop points

Phase 1 must finish and be reported before Phase 2. Phase 3 must stop after creating the review overlays. No cyst/tumor retraining may use those pseudo-labels until the user reviews the evidence and authorizes the next step. Keep E0 deployed throughout; any checkpoint replacement requires separate explicit approval.

### Phase 1 completed — raster audit and validation rescoring

**Audit output:** local ignored `outputs/kssd_phase1_v1/`. The code in `yolo_seg/kssd_phase1.py` verifies the frozen split hash before matching and writes each validation KSSD raster as a binary PNG using `>127`.

| Reference/model | Images | Mean Dice | Mean IoU | Pixel precision | Pixel sensitivity | Detection sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| E0 vs KSSD validation raster | 131 | 0.4163 | 0.3387 | 0.6188 | 0.3965 | 0.6947 |
| Saved YOLO11n + crop U-Net vs KSSD validation raster | 131 | 0.9231 | 0.8636 | 0.8858 | 0.9753 | 1.0000 |
| E0 vs KSSD-only cases (no old mask) | 116 | 0.3934 | 0.3185 | 0.6020 | 0.3797 | 0.7069 |
| YOLO11n + crop U-Net vs KSSD-only cases | 116 | 0.9244 | 0.8658 | 0.8880 | 0.9753 | 1.0000 |
| E0 vs KSSD, small Stone GT area <=20 px | 24 | 0.6295 | 0.5310 | 0.6014 | 0.7374 | 0.8333 |
| YOLO11n + crop U-Net vs KSSD, small Stone GT area <=20 px | 24 | 0.9143 | 0.8509 | 0.8693 | 0.9802 | 1.0000 |

Detection sensitivity counts a positive case only when at least one predicted foreground pixel overlaps the reference.

On the 15 validation images with both existing project masks and KSSD masks, E0 scored Dice 0.4749 against the old masks and 0.5934 against KSSD. The old and KSSD references overlap at mean Dice 0.5531. The saved YOLO/crop system scored 0.5677 against old masks and 0.9132 against KSSD on those same 15 images. The 116 KSSD validation images without an old project mask are reported separately. These changes show reference-source sensitivity; they do not independently validate boundaries.

The paired group bootstrap on the 131 KSSD validation cases (75 frozen duplicate groups, 2,000 resamples, seed 42) gives candidate-minus-E0 mean Dice +0.5069, 95% interval [+0.4099, +0.6085]. The saved model used the fixed detector confidence 0.25, NMS IoU 0.5, 640 detector input, 256 crop input, context scale 2, and foreground probability threshold 0.5 from its saved inference recipe. No test images were inferred or viewed; no test mask was read or used.

The KSSD audit reports 564 unique train rows, 131 validation rows, 129 test image-hash-only matches, and 14 ambiguous KSSD rows. The train and validation matched sets have 103 and 75 filename-derived groups respectively, with zero group overlap. Patient independence is still unknown. The archive hash and split hash match the historical `audit_v1` record. The old review's 55 polygon/geometry rejections have no per-image decision file in available local outputs, so those rejected rows could not be individually recovered or reclassified. The new audit did not apply that polygon gate.

Three saved binary Stone U-Nets were also run full-frame with their fixed two-class argmax decoder: mean Dice 0.2050, 0.2587, and 0.2449 respectively. They did not improve on E0. The crop U-Net alone scored zero under a full-frame decoder; that result is not used to judge its intended pipeline. The actual detector-plus-crop pipeline above was evaluated with the saved detector and crop checkpoint. The candidate is not selected for deployment: its strong score is agreement with KSSD-derived references on one validation cohort, with unresolved patient-level independence and no independent medical review.

The `KSSD2025` validation masks are external annotations and unverified in this project. None of these metrics is clinical accuracy or agreement with independent medical ground truth. E0 remains deployed.

### Phase 2 completed — KSSD Stone training and matched comparison

**Hardware:** The existing CLI reported no active Colab session. Local Python 3.13.5 had PyTorch `2.11.0+cpu`; no CUDA device was available. The local `D:` volume had about 38.5 GB free. Training therefore used a capped CPU budget.

**Overfit sanity check:** An initial 10-update throughput probe reached 0.7437 mean Dice on ten KSSD training images. At 100 updates, the same ten distinct frozen training groups reached **0.9343** original-resolution mean training Dice. This passed the >=0.90 gate. Mask decoding was binary `>127`; the binary head copied E0 background and Stone channels; image/mask dimensions were checked; loss was weighted two-class cross-entropy plus soft Dice; decoding was uncalibrated argmax. No validation or test data entered this check.

**Controlled CPU arms:** Each arm used 100 AdamW updates, batch 4, learning rate 1e-4, seed 2712, 1:1 KSSD-positive/Normal-negative minibatches, identical source pools, and E0 initialization. Each arm consumed 200 positive and 200 Normal presentations sampled with replacement from 564 KSSD-matched frozen training positives and 1,128 frozen Normal negatives; these short runs did not guarantee that every source was seen. The full-frame arm used a 512-pixel letterbox input. The crop arm used 256-pixel lesion-context crops. No legacy Stone pseudo-labels were in the training manifests. The crop arm used the already saved KSSD-trained YOLO11n detector at its frozen settings for full-image evaluation. This is a short CPU-budget experiment, not a fully converged model search.

| Model, evaluated on full images | Mean Dice | Mean IoU | Precision | Sensitivity | Detection sensitivity | Small Stone Dice (GT <=20 px) | Normal FP pixels/images |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.4163 | 0.3387 | 0.6188 | 0.3965 | 0.6947 | 0.6295 | 21 / 1 of 15 |
| New full-frame, 100 updates | 0.5536 | 0.4553 | 0.7850 | 0.5350 | 0.8931 | 0.5913 | 28 / 2 of 15 |
| New crop U-Net + saved detector, 100 updates | 0.8140 | 0.7406 | 0.9327 | 0.7777 | 0.9771 | 0.8757 | 0 / 0 of 15 |
| Earlier saved 800-update two-stage candidate | 0.9231 | 0.8636 | 0.8858 | 0.9753 | 1.0000 | 0.9143 | 0 / 0 of 15 |

The new full-frame arm's paired group-bootstrap Dice delta versus E0 is +0.1373 (95% CI +0.0816 to +0.1954). The new crop arm's delta versus E0 is +0.3977 (95% CI +0.3221 to +0.4799); versus the new full-frame arm it is +0.2604 (95% CI +0.1904 to +0.3411). Each uses 131 KSSD validation images, 75 frozen duplicate groups, 2,000 resamples and seed 42. These intervals quantify uncertainty over these groups only and do not establish patient-level generalization.

The saved earlier two-stage candidate has the highest KSSD agreement in this validation cohort, but it remains an experimental checkpoint, not a medical reference or deployment replacement. The new 100-update crop arm improves on E0 while remaining below that earlier candidate. Full-frame training lowers small-Stone Dice and raises Normal false positives. E0 stays deployed. All score values are agreements with KSSD masks or automatic old masks, not independent medical verification.

**Status** — The training-view sampler is implemented and source cohort counts are checked. The selected cohort contains 700 Normal, 540 Cyst, 700 Tumor and 700 Stone images. Cyst still needs 160 eligible masks to reach 700 unique sources. Online repeats create training views and do not increase unique annotation coverage. No specialist training run has started with this sampler. The intended training environment is Google Colab GPU.

## 1. What happens when a user uploads a slice

```mermaid
flowchart TD
    I[CT image] --> V{Input checks}
    V -->|Unsupported| X[Show reason and keep upload available]
    V -->|Accepted| R[ResNet18 classifier]
    R -->|Normal| N[Original and class score only]
    R -->|Cyst| A[A · YOLO11s-seg]
    R -->|Tumor| B[B · ResNet34 U-Net++]
    R -->|Stone| C[C · ResNet18 U-Net with localization head]
    A --> M[Restore predictions to original coordinates]
    B --> M
    C --> M
    M --> D{Accepted foreground?}
    D -->|Yes| O[Indexed mask, overlay, class key and downloads]
    D -->|No| E[Class score and no region localized]
```

The router passes the original resolution image to the selected specialist. Its own 192 × 192 input would lose fine detail. Preserve the existing upload checks, sample controls and navigation. Show the class score separately from segmentation confidence. A missed or incorrect route counts against the end-to-end result.

Each specialist produces foreground for its own class. Map it back to a single-channel, original-size PNG with background **0**, Cyst **1**, Tumor **2** and Stone **3**. Keep the indexed PNG separate from the display colors. Allow multiple disconnected regions. Offer magnified views of tiny regions with the true pixel area intact. If no region passes the frozen rule, leave the mask empty. Use the existing overlay color key and export model IDs, preprocessing, route and scores.

## 2. Model choices and reasons

| Live component | Starting weights | Proposed training and inference | Reason for this choice |
|---|---|---|---|
| Router | Current four-class ImageNet-initialized ResNet18 | Keep a frozen control. Fine-tune a copy on balanced draws with the saved 192 px preprocessing. | The saved classifier already performs well. Protect Stone recall when changing class priors. |
| A · Cyst | COCO-pretrained [YOLO11s-seg](https://docs.ultralytics.com/models/yolo11/) | Single Cyst class, 640 px letterbox. Train jointly on boxes derived from polygons and instance masks. Use the built-in detection and mask losses. | Cyst failures often begin at localization. Instance scores let us measure whether the correct candidate was proposed and ranked. Compare to the previous nano model and E0. |
| B · Tumor | [U-Net++ with an ImageNet ResNet34 encoder](https://smp.readthedocs.io/en/latest/models.html) | Train a binary output at 512 px with equal parts soft Dice and binary cross-entropy. Mix full slices and contextual crops. Use full slices for the first inference configuration. | Nested skip paths combine coarse context and fine edges. Test whether this reduces disconnected Tumor predictions relative to the prior YOLO result. |
| C · Stone | Project ResNet18 U-Net, initialized from the saved KSSD crop model in the transfer arm | Add a center heatmap head on shared features. Use one set of weights for a full-frame search and a second pass on padded 256 px crops. Combine mapped probabilities by pixelwise maximum. | Preserve the high-resolution crop strategy while testing whether one network can replace the separate detector. The new localization head starts untrained. |

**Stone model count matters.** The previous YOLO11n detector and crop U-Net are two distinct networks. Serving both alongside the router, A and B would require five networks. Keep that pair as an offline teacher and comparator. C reuses its own encoder and decoder for both passes. Four live models are possible if C passes validation. If it fails, retain the current Stone route and report the shortfall.

For C, initialize the binary mask logits from the background and Stone channels of the compatible four-channel checkpoint. Build localization targets from the centers of connected mask components, with a separate loss for center detection. Mix jittered reference crops, predicted crops and hard negatives during training. At validation and inference use predicted centers only, preserve multiple candidates and log missed centers. Never pass reference boxes at evaluation. Compare the same C architecture initialized from E0 versus KSSD, with identical training draws. Keep KSSD-derived weights and teacher labels in the supplementary arm only. Use the E0 initialization and project-only labels for the primary course comparison.

**Alternatives.** [2D nnU-Net](https://github.com/MIC-DKFZ/nnUNet) is a useful supervised benchmark if the reference pool improves. The original [Swin UNETR](https://arxiv.org/abs/2201.01266) was designed for volumes. These JPEGs lack verified slice order and spacing. Avoid constructing synthetic volumes. Defer Attention U-Net, U-Net3+ and other decoder variants until the localization and reference checks identify a boundary problem. No published ranking establishes the best model for this split.

## 3. Equal exposure with maximum source coverage

Keep the frozen [split exporter](yolo_seg/export_compliance_splits.py) assignments. The 12,446 original images gave 11,929 eligible rows after 517 exclusions. The split has 8,351 training, 1,790 validation and 1,788 test images. Group IDs help isolate related slices. They cannot establish patient independence because patient and scan IDs are unavailable.

| Class | Eligible training sources | Distinct sources per classification epoch | Extra augmented draws | Classification total | Unique selected segmentation sources | Positive segmentation views per epoch |
|---|---:|---:|---:|---:|---:|
| Normal | 3,502 | 3,000 | 0 | 3,000 | 700 | 2,000 negative views per branch |
| Cyst | 2,299 | 2,299 | 701 | 3,000 | 540 | 2,000 |
| Tumor | 1,598 | 1,598 | 1,402 | 3,000 | 700 | 2,000 |
| Stone | 952 | 952 | 2,048 | 3,000 | 700 | 2,000 |
| **Total** | **8,351** | **7,849** | **4,151** | **12,000** | **2,640** | **8,000 positive/negative views per epoch across branches** |

The exporter now shuffles every class's training sources and includes each available path once before adding replacement draws. Its verified manifest contains 3,000 Normal paths, 2,299 Cyst paths, 1,598 Tumor paths and 952 Stone paths. It then adds 701, 1,402 and 2,048 draws for Cyst, Tumor and Stone. The 502 omitted Normal sources should rotate between epochs by changing the per-epoch seed when the training sampler is implemented. Seed image transforms by epoch and draw. Use 375 batches of 32 with eight images per class. Start with ordinary cross-entropy to avoid compensating twice for class frequency. Preserve the natural class mix in validation and test.

**Segmentation has two counts.** The cohort target is 700 distinct eligible image-mask pairs per class. The current selected counts are 700 Normal, 540 Cyst, 700 Tumor and 700 Stone. Each specialist epoch draws 2,000 positive presentations from its selected sources. All available sources appear at least once before replacement draws are added. The sampler changes its seeded schedule each epoch. For Cyst, it draws all 540 unique sources and 1,460 repeat views. Tumor and Stone each draw all 700 unique sources and 1,300 repeat views. Normal contributes 2,000 negative views to each specialist. These repeats are transformed online and are not counted as new annotations. Keep unique source count, repeated views, class confidence tiers and actual augmentation draws in the run record.

Use the 700 Normal sources as a shared negative pool. Give A, B and C each 2,000 positive views and 2,000 Normal views per epoch. Each specialist is balanced 1:1. Across three jobs this makes 12,000 training presentations per epoch, with Normal views reused between jobs. Log that reuse separately. Keep automatic annotation tools frozen. Any learned proposal model follows the same training split and class budgets. There is no separate quota for training SAM or BiomedParse.

The new online sampler implements the source schedule and paired grayscale, geometry and intensity transforms. It preserves tiny Stone masks by avoiding arbitrary-angle rotation for masks with 64 pixels or fewer. It checks source counts, frozen training split, group IDs and review exclusions against the selected manifest. The model training loops still need to connect this dataset and sampler to the prescribed YOLO11s-seg, ResNet34 U-Net++ and ResNet18 localization-head trainers. Training must not be reported as complete until all three runs consume exactly these 2,000-positive plus 2,000-Normal schedules per epoch.

## 4. Automatic annotation and quality control

```mermaid
flowchart LR
    T[Frozen train rows] --> H[Check hashes, groups and provenance]
    H --> P[Reuse eligible existing pairs]
    H --> Q[Unlabeled training slices]
    Q --> N[Normal · empty indexed mask]
    Q --> L[Cyst or Tumor · BiomedParse and proposals]
    Q --> S[Stone · high-resolution candidates]
    L --> F[SAM with box and point prompts]
    S --> F
    P --> G{Quality checks}
    F --> G
    N --> G
    S --> G
    L --> G
    G -->|Pass| W[Versioned JSON, PNG, overlay and manifest]
    G -->|Ambiguous| U[Exclude and record reason]
    W --> Z[Paired training augmentations]
```

1. **Recover existing evidence first.** The current primary training manifest lists 412 Normal, 204 Cyst, 309 Tumor and 359 Stone mask artifacts. The 2,800-row student queue prefers unmasked images and overlaps only 107 of these, all Stone. Build a separate automatic cohort from the entire eligible training pool, giving priority to the best existing pairs. Reconcile other versioned cohorts by source hash and annotation origin. Keep the original files and the student queue intact.
2. **Protect partitions.** Match original paths, file SHA-256, decoded pixel hashes and frozen duplicate groups before reuse. Check related slices against the existing perceptual hash and normalized cross-correlation records. Exclude conflicts, reserved review groups and unknown memberships. Recompute coverage if additional exclusions reduce the table above. Keep all derived views with their parent. Use only training data to generate or refine training targets.
3. **Propose regions automatically.** Use the training folder label to choose the prompt. Use [BiomedParse v1](https://github.com/microsoft/BiomedParse) for single-slice Cyst and Tumor candidates. Reuse cached proposals where possible. Compare full slices and contextual crops when localization fails. Kidney prompts supply context without clipping predictions. For Stone, prioritize native resolution. Evaluate KSSD detector and crop predictions separately in the transfer arm. On Normal images create zero masks from the dataset class and record the assumption.
4. **Refine selectively.** Supply candidate boxes, interior points and nearby negative points to [SAM ViT-B](https://github.com/facebookresearch/segment-anything). Keep the original contour if refinement drifts, merges regions or deletes tiny foreground. SAM prompted from another prediction shares that prediction's localization error. Treat agreement as supporting evidence only. For new project-trained teachers use group-disjoint out-of-fold predictions. A teacher that already trained on a slice cannot generate independent evidence for that slice.
5. **Filter with class-specific evidence.** Check image dimensions, valid class IDs, polygon topology, mask round-trip fidelity, plausible location, stability under reversible transforms, area and contrast. For Cyst track wrong-location and disconnected regions. For Tumor track truncation and boundary drift. For Stone check each component at original resolution and preserve small regions without a blanket area cutoff. Learn any cutoffs on training groups and freeze them before comparison. Use high confidence at weight 1, moderate at 0.5 in a separate sensitivity run and exclude low confidence. For YOLO use high confidence only until the implementation supports weighting all loss terms consistently. If no reliable proposal survives, record the reason and continue to another source.
6. **Export without manual steps.** Write [LabelMe](https://github.com/wkentaro/labelme) polygon JSON, indexed PNG, color preview, overlay and one provenance row per source. Include parent hash, group, split, class, generator and checkpoint hashes, prompt, quality measurements, confidence tier and rejection reason. Keep exact raster masks when a tiny component cannot be represented faithfully by a polygon. Flag these cases and exclude them from polygon-dependent training. Never enlarge a target to pass validation.
7. **Augment after acceptance.** Pair geometric transforms for image and mask, using nearest-neighbor mask interpolation. Start with horizontal flips, rotation up to 7 degrees, scale 0.95–1.05 and mild intensity changes on images only. Use lossless flips and translations for very small Stone masks. Reject transforms that erase a component. Disable vertical flips, mosaic, mixup and hue shifts. These JPEG values have no calibrated Hounsfield scale.

The fully automated path produces **unverified pseudo-labels**. No algorithm can certify perfect boundaries here. The existing annotation log has no named annotator or checker. If the course requires student-created masks, this automated experiment remains separate from that deliverable. No human approval is needed to run the proposed research pipeline.

## 5. Colab execution order after plan approval

| Stage | Proposed GPU work | Evidence saved before moving on |
|---|---|---|
| 1. Freeze inputs | Record code revision, dependency versions, hashes, split membership and seeds. Export train and validation only. Verify available GPU and resume storage. | Manifest, source counts, baseline predictions and resource log |
| 2. Router | Fine-tune a classifier copy for up to four epochs, AdamW at 0.00003, batch 32. Keep the current classifier as control. | Loss, accuracy, macro F1, per-class recall, confusion matrix and calibration |
| 3. Reference preparation | Process cached and new proposals in resumable batches. Run BiomedParse and SAM sequentially to fit GPU memory. | Per-class coverage, unique counts, rejection logs, quality tiers and previews |
| 4. Specialists | Check alignment and tiny-subset overfitting first. Start A from pretrained weights with AdamW at 0.0003. Start B and C at 0.0001. Use up to 20 epochs, effective batch 8, mixed precision where stable and gradient accumulation as needed. | Per-epoch curves, best development checkpoint, optimizer state, timing and failure examples |
| 5. Transfer comparison | Evaluate C initialized from E0 versus KSSD weights with the same labels, seeds and update count. Add KSSD teacher proposals only in a separately identified comparison if allowed by the source terms. | Separate effects of weight transfer and additional labels |
| 6. Routing and release | Freeze each candidate and run both true-class routing for diagnosis and predicted-class routing for the application. Evaluate CPU inference and memory before packaging. | Paired comparisons, rollback hashes and deployment decision |

Use a T4 if available. Reduce physical batch size first if memory is tight. Preserve effective batch size and resolution. Save optimizer, scheduler, random states, sampler position and latest checkpoint to persistent private storage. Resume from the last completed batch or epoch. Keep credentials and data out of Git. No previous Colab session is assumed active.

## 6. What counts as an improvement

| Recorded evidence | Result | How to use it |
|---|---|---|
| [Deployed classifier](app/assets/runtime/classifier/test_metrics.json) | 99.22% accuracy and 98.91% macro F1 on 1,788 prior test images | Historical context only. Compare router candidates on validation. |
| [E0 with deployed decoding](app/assets/runtime/segmentation_metrics.json) | Cyst 0.1200, Tumor 0.3876, Stone 0.4094, mean Dice 0.3057 on 79 validation images | Automatic reference agreement. Replay on identical images with identical scoring for every comparison. |
| [Previous specialist and YOLO studies](yolo_seg/README.md) | On a different 78-image comparison, the three binary U-Nets achieved 0.1412, 0.2485 and 0.4033. The best reported YOLO variants reached 0.2341 Cyst and 0.4783 Tumor in separate runs. | Class specialization alone did not reliably improve results. Compare against each available prior checkpoint. |
| [KSSD Stone experiment](yolo_seg/stone_two_stage_train.py) | Dice 0.9231 and IoU 0.8636 on 131 matched Stone validation images. Zero foreground pixels on 300 sampled Normal images. False-positive components rose from 275 to 876 overall. | Supplementary reference comparison. The images overlap the project dataset. Neither the score nor the absence of Normal errors transfers automatically to C. |

**Selection protocol**

- Freeze group-disjoint development folds within training before fitting new teachers or models. Keep related slices together. Use a clean initialization for fold comparisons if an existing checkpoint saw held-out groups. Log prior exposure and skip any claim of independence for those comparisons. Use the previously inspected validation split as a fixed comparison, with no repeated threshold search. Keep the reserved review cases and sealed segmentation test data outside development.
- Score original-resolution predictions. For each lesion class average per-image Dice and IoU over images with reference or prediction foreground. Omit empty-empty pairs and score one-sided empty pairs as zero. Report the unweighted mean across the three classes, positive-only Dice, pixel precision and recall, detection sensitivity, false components and Normal false-positive images and pixels. Count Normal errors before display suppression, both for each branch run directly and for the routed system. Report Stone cases of 20 pixels or fewer separately.
- Measure Cyst candidate recall and first-choice localization, Tumor boundary errors and Stone center recall. Compare correct routing to predicted routing. Record false negatives caused by a Normal classification. A higher overlap score on successfully localized cases alone does not justify deployment.
- Compare on the same cases using 2,000 paired bootstrap resamples of duplicate groups. Report counts and 95% intervals. Proposed release rule requires improved routed mean Dice with a lower confidence bound above zero for the change, no drop in per-class Dice or sensitivity, no rise in Normal false positives or false components, and no reduction in classifier macro F1 or Stone recall. If evidence is too weak, keep the current deployment. A 0.70 Dice target per lesion class is aspirational.
- Evaluate final test performance only after configuration freeze and with independent reference provenance stated. If only automatic references exist, label scores as agreement with those references. Never score a teacher against its own outputs as evidence of generalization. Keep the [KSSD study](https://doi.org/10.1109/ACCESS.2025.3610027) separate, document the overlap and confirm applicable terms before distributing derived weights.
- Before release verify supported and rejected uploads, Normal suppression, three abnormal routes, overlay alignment, tiny-region zoom, downloads, existing samples and navigation. Preserve rollback to the deployed classifier and E0.

## 7. First decision after approval

Start the balanced router comparison independently of segmentation. In parallel, count usable source pairs by class and freeze the first automatic cohort. Prioritize the Cyst localization comparison and the Stone transfer comparison. Provide a per-class results table with distinct sources, augmented views, Dice, IoU, precision, sensitivity, false positives and uncertainty before changing the live application.

## 8. First CPU implementation result

The initial CPU specialist run is recorded in [PROGRESS.md](PROGRESS.md). It used 30 updates per binary branch at 256 pixels and the existing training mask artifacts. Cyst Dice improved over E0 on the paired development subset but remained low. Tumor and Stone branches underperformed E0. These short runs do not validate the proposed architecture or justify application routing changes. Continue from the saved candidate checkpoints with a new, prespecified run only after the annotation preparation strategy is implemented and checked.

## 9. CPU pseudo-label execution result

The automatic queue was run on the frozen training split with the currently available methods. It produced 700 Normal empty masks, 131 accepted Cyst pseudo-labels, 598 Tumor pseudo-labels, and 477 Stone records. The Cyst E0 method accepted 131/700; the binary Cyst candidate accepted 2/23 in its separate probe. Tumor used E0 class-conditioned proposals. Stone used a KSSD YOLO11n detector and crop U-Net; 370 entries came from this method and 107 reused existing mask artifacts. The KSSD source license remains unconfirmed. None of these masks has independent medical review.

E0-initialized binary specialists were trained for 80 CPU optimizer updates at 256 pixels. Sampling was balanced between positive proposals and Normal cases. High and moderate tiers were sampled at relative weights 1.0 and 0.5. The fixed validation comparison used deployed E0 logit offsets, the same validation image subsets and 2,000 duplicate-group bootstrap resamples. On 19 Cyst, 23 Tumor and 22 Stone positive cases, candidate-minus-E0 mean Dice was +0.1023 (95% group-bootstrap interval 0.0000–0.2259), +0.0057 (-0.0018–0.0214), and -0.0034 (-0.0101–0.0000), respectively. Normal false-positive pixels were 0 to 0 for Cyst, 4,073 to 4,049 for Tumor, and 17 to 15 for Stone on 15 sampled Normal images per class. These are agreements with existing automated validation masks. Cyst evidence is small and uncertain, Tumor's interval includes no improvement, and Stone still failed to overlap positive validation references. The checkpoints remain experiments and E0 remains deployed.

The outputs and exact per-image results are in local ignored paths documented in [PROGRESS.md](PROGRESS.md). Re-running the comparison requires those local generated files. This completed CPU experiment does not establish a 700-per-class eligible annotation cohort, medical truth, or improvement on the sealed test set.

## 10. Recovered cohort and shortfall

The final local release assembler checked source hashes and the frozen training class/group, excluded the blinded review groups, reused eligible existing masks and prior releases, imported exact-match KSSD training masks for Stone, retried rejected Cyst cases with a body crop, and ran a final full-frame E0 Cyst sweep on unused training images. It produced 700 Normal, 540 Cyst, 700 Tumor and 700 Stone entries. Every selected entry has a LabelMe JSON, indexed mask, overlay and provenance row. All selected hashes and pixel hashes are unique, and all polygons pass a 0.90 mask round-trip requirement. This does not establish boundary correctness.

The Cyst pipeline used its available source records and three E0 proposal routes, including a full sweep over 1,275 unused train images. It yielded 540 technically exportable entries and a shortfall of 160. The method did not produce enough credible regions to fill those slots. The generated artifacts stay in ignored local storage. E0 remains the deployed model, and the recovered cohort has not been used for further training. Full per-image decisions and limitations are recorded in [PROGRESS.md](PROGRESS.md).

## 11. KSSD experiment Phase 3 — KiTS23 preflight (superseded)

**Status:** stopped before downloading data or training. This is a resource stop, not a negative result about KiTS23.

KiTS23 is relevant to the proposed Cyst/Tumor transfer experiment: its official description lists kidney, suspected malignant renal tumor, and radiologically/pathologically identified renal cyst semantic classes across 489 released training cases. It is contrast-enhanced volumetric CT, rather than the project's 2D JPEG domain. The official data terms are CC BY-NC-SA 4.0, so any later use must preserve attribution and share-alike obligations and must not imply that these labels are independent references for the Kaggle images. See the [official challenge description](https://kits-challenge.org/kits23/) and [official repository license notes](https://github.com/neheller/kits23#license-and-attribution).

Preflight found approximately 38.4 GB free on D:, while a dataset catalogue estimates the 489 imaging volumes alone at approximately 42 GB. That estimate already exceeds available disk before allowing for extraction/cache, annotations, derived axial/coronal slices, overlays, checkpoints, and resumable work. The local Colab CLI also reported no active session; the available local PyTorch build is CPU-only. Therefore the experiment's requested data and compute prerequisites are not met. No KiTS23 files were downloaded, no KiTS data were inspected, no pseudo-labels or overlays were produced, and no training was run. The independent size estimate is documented at [PyHealth's KiTS23 dataset page](https://pyhealth.readthedocs.io/en/latest/api/datasets/pyhealth.datasets.KiTS23Dataset.html); it is a third-party catalogue estimate, not an official size guarantee.

**Phase 3 acceptance checks:** not reached. The planned 50 Cyst and 50 Tumor overlays do not exist. There is no checkpoint change. Do not continue Phase 3 until the user provides sufficient approved storage and a working GPU session, or approves a smaller, explicitly scoped subset with its limitations. Because Phase 3 stopped at its resource gate, Phase 4 validation annotation preparation is also not started. It requires a qualified CT reader for the intended manual correction and cannot be represented as complete without that reviewer.

**Supersession:** The project owner later dropped the KiTS23 workstream. Do not download KiTS23 or resume its overlay/review phases as part of the current experiment. The rationale and preflight record above remain historical evidence.

## 12. Cyst/Tumor retraining from the recovered cohort (current experiment)

### Inputs and frozen partitions

Use only the accepted rows in `outputs/recovered_700_v2/manifest.csv` whose source split is `train`. Read source JPGs from the existing local `project_data/images` tree and masks from that immutable recovered cohort. The cohort manifest SHA-256 observed at experiment setup is `5987db12b3f54109a1bbb024c24ba623d8a1f2b5a292463e5eac60893840c926`. Never alter that release or overwrite its artifacts. Do not use any row from the pre-existing frozen validation or sealed test partitions.

Create a new, versioned experiment manifest by deterministically assigning complete filename-derived duplicate groups within each class. Among exact-count allocations, maximize the number of groups in each 25-row holdout so it is not needlessly concentrated in a few groups:

| Class | Cohort rows | Train | Validation | Experiment test |
|---|---:|---:|---:|---:|
| Cyst | 540 | 490 | 25 | 25 |
| Tumor | 700 | 650 | 25 | 25 |

Use a fixed recorded seed and exact group-level subset selection so all three partitions have the stated counts and no group crosses a partition. If the source fails integrity checks or exact group allocation cannot be established, stop and report the actual counts. Patient IDs are unavailable; these are duplicate-group-disjoint, not proven patient-disjoint splits. The 25-image experiment test subset is carved from the recovered training cohort and is not the old sealed test set.

### Training and evaluation

- Train two independent binary U-Nets using the E0 U-Net architecture and E0 initialization. Initialize each specialist from the E0 background channel and its corresponding Cyst or Tumor channel. Keep the Stone model and deployed E0 untouched.
- For each specialist, form exactly 2,000 training presentations per epoch from its unique training rows: each source appears at least once, and remaining draws are sampled with replacement. Generate a fresh paired image/mask augmentation for each repeated draw. These are augmented views, not additional unique annotated images.
- Execute serially on the requested Colab T4: train Cyst, download and hash-check its selected checkpoint/results, remove only the remote Cyst dataset files, then upload/train Tumor. Keep the shared E0 checkpoint and trainer code. The T4 run configuration is 512 px, batch 4, five epochs, mixed precision, AdamW at `1e-4`; if the GPU or session is unavailable, stop and record the actual error rather than silently falling back to CPU. The earlier local 512 px CPU attempt was stopped before an epoch and is not a model result.
- Use conservative paired geometry (horizontal reflection and small rotations/scales), bilinear image interpolation, nearest-neighbor mask interpolation, plus mild image brightness/contrast changes. Never alter annotations in place. Log seed, source/mask hashes, transform settings, optimizer, update count, dependency versions, and checkpoint hash.
- Freeze decoding to binary argmax. Select the epoch/checkpoint on the 25-image validation subset only, using mean per-image Dice; report IoU, pixel precision, sensitivity, and counts alongside it. Evaluate the experiment test subset once after checkpoint selection. Do not tune thresholds or select architecture from experiment-test results.
- Report metrics explicitly as agreement with the recovered automatic/legacy annotation sources. This experiment can test whether a different cohort split raises agreement; it cannot establish that the old holdouts were medically wrong or demonstrate medical accuracy. Report training-vs-validation-vs-test gap and class-wise source provenance.
- Save all manifests, logs, predictions, per-image CSVs, and checkpoints to a new ignored versioned directory. Commit only scripts and documentation. Do not replace the deployed checkpoint without separate approval.

### Acceptance checks and risks

Accept the split only if counts are exact, duplicate groups are disjoint, every referenced image/mask exists, source and mask hashes match the cohort manifest, and every source is confirmed in the original frozen training split. Training starts only after that. A numerical improvement on this pseudo-reference holdout is not independent evidence; correlated annotation style and related slices can inflate scores. No patient-independence claim is allowed. If the required T4 session is unavailable, pause rather than switch to an unplanned CPU run. Any reduced update count is recorded rather than hidden.
