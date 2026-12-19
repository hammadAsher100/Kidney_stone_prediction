# Kidney_stone_prediction

## Original Phase 1

The dataset has four image-level labels and no patient IDs. Use Python 3.13 from
the repository root. Phase 1 was tested on Windows with the pinned dependencies
in requirements.txt. The dependency installation command is needed only for a
fresh environment.

From PowerShell, create the shared environment once, then activate it before
running the commands below. Git is required for Segment Anything.

    if (!(Test-Path .venv)) { python -m venv .venv }
    .\.venv\Scripts\Activate.ps1
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    python -m src.kidney_ct phase1 --config configs/config.yaml
    python -m pytest

The config points to the discovered source directory and defines the working
paths, expected counts, seed, split proportions, and Hamming thresholds. The
CLI checks available space, copies each image with its original file extension,
verifies SHA-256, and checks that the copy decodes. On interruption, run the
same command to resume. Verified destinations are kept in place. A destination
with different bytes is reported as a failure and must be resolved before the
split is generated. The working volume needs hard-link support for publishing
staged copies without overwriting an existing file. Windows paths use extended
path syntax when operating on files.

### Reversing source file protection on Windows

Phase 1 sets the read-only attribute on each successfully verified source file.
To reverse that change, run the following from the repository root in PowerShell.

    $raw = python -c "import sys; from pathlib import Path; from src.kidney_ct.config import Settings; sys.stdout.write(str(Settings.load(Path('configs/config.yaml')).raw))"
    Get-ChildItem -LiteralPath $raw -Recurse -File | ForEach-Object { $_.IsReadOnly = $false }

### Duplicate and split rules

- The removal tier requires matching SHA-256 hashes of either the file bytes or
  the decoded pixel buffer, including its dimensions and mode. The lowest new
  index is the representative, with the new path as the tie breaker.
  A re-encoding qualifies for removal when it preserves the decoded pixels.
- Perceptual hashes use a 32 × 32 grayscale image, a low-frequency 8 × 8 DCT
  block, and a median threshold. The removal Hamming setting is a candidate
  bound and still requires hash-confirmed identity. Perceptual equality alone
  belongs to the grouping tier.
- The grouping threshold links all qualifying pairs into connected components.
  Retained members of a single-label component share a split. A component
  containing multiple labels is excluded in full, with an empty split and its
  conflict recorded in the duplicate log.
- Use only rows with is_duplicate_excluded set to false as model data. Both
  tasks use the same split table. Stratification is by the retained image counts
  in each class, with whole groups as assignment units. The split audit verifies
  duplicate-group isolation. Patient-level separation cannot be verified.

### Phase 1 output

| Path | Contents |
|---|---|
| project_data/metadata/copy_manifest.csv | Source-to-working paths, SHA-256, sizes, dimensions, and channels |
| project_data/metadata/duplicates_h6_rejected.csv | Archived Hamming-6 duplicate groups, removal representatives, and exclusion evidence |
| project_data/metadata/splits_h6_rejected.csv | Archived Hamming-6 split, including excluded images |
| project_data/metadata/dedup_sensitivity.csv | Cumulative pair and group statistics and exclusions by class at each tested threshold |
| outputs/figures/class_counts.png | Raw, after-removal, and retained class counts |
| outputs/figures/dup_samples.png | Seeded, side-by-side pairs in each Hamming band |
| outputs/runs/ | Timestamped config, pip freeze, Git provenance, run log, and summary |

The sensitivity table counts each unordered pair once, including removal-tier
copies, and counts connected components of at least two images as groups
formed. The reported largest size includes singleton components. The class
exclusion counts combine removal-tier copies and the remaining members of
mixed-label groups, so no image is counted twice.

## Phase 1b

Phase 1b uses the verified working images and copy manifest. Run it from the
repository root. The original Hamming-6 artifacts are retained under their
archived filenames. Use the refreshed splits.csv for any subsequent work.

    python -m src.kidney_ct phase1b --config configs/config.yaml
    python -m pytest

The evidence-only mode estimates the pixel similarities and writes its results
inside a timestamped run directory. The prepare-commit mode publishes the
metadata needed to commit a threshold decision before the final gzip export.

    python -m src.kidney_ct phase1b --config configs/config.yaml --evidence-only
    python -m src.kidney_ct phase1b --config configs/config.yaml --prepare-commit

### Similarity

Each CT is decoded to grayscale. The descriptor crops the bounding box of the
largest 4-connected component above the configured intensity threshold. It
falls back to the full image if the box spans less than the configured
fraction on either axis. The crop is Lanczos-resized and letterboxed with
black padding. The centered float32 vector is divided by its L2 norm, which is
equivalent to a z-score divided by the square root of the pixel count. Its dot
product with another normalized vector is Pearson NCC.

The evidence pHash is computed independently on the full grayscale image.
It Lanczos-resizes to 32 × 32, applies an orthonormal DCT, and compares the top
left 8 × 8 coefficients, including DC, with their median using a strict
greater-than comparison. The resulting 64 bits define the Hamming evidence
bands. All unordered pairs are compared for NCC, independent of pHash.

The same-label NCC histogram has a broad shoulder from about 0.95 to 0.98 and
rises again close to 1.0. The shallow dips do not identify a clear separating
valley. The run therefore uses provisional NCC 0.98 for grouping and 0.995 for
mixed-label conflicts. The exhaustive scan found zero mixed-label pairs at
NCC 0.98 or above. The thresholds are recorded in the YAML configuration for
review alongside the sampled pairs and the split audit.

### Clusters and exclusions

Byte-identical copies keep their original removal decisions. A mixed-label
pair is flagged only at or above the configured conflict threshold. Both
endpoints are excluded, and the duplicate log records a row for each endpoint.
The split table gives label_conflict precedence when a byte-identical copy
also belongs to a qualifying mixed-label pair.

Connected components use same-label pairs at or above the configured NCC
group threshold. Oversized components are cut into size-bounded clusters
using an average-linkage dendrogram over precomputed 1 − NCC distances.
Clusters connected by a direct threshold edge share a split assignment.
This keeps every such edge within a split even when the dendrogram cuts it
between smaller clusters. The exhaustive post-split audit checks both the
same-label grouping threshold and the any-label conflict threshold.

| Phase 1b artifact | Contents |
|---|---|
| project_data/metadata/splits.csv | Shared split assignments, group sizes, and exclusions |
| project_data/metadata/duplicates.csv | Byte-identity removals and pairwise conflict evidence |
| project_data/metadata/ncc_by_hamming.csv | Exact NCC quantiles, counts, and dimension agreement for each evidence band |
| project_data/metadata/nearest_train_ncc.csv | Maximum NCC to training for each validation and test image |
| project_data/metadata/pair_similarity.csv.gz | Pairs at or above the effective export floor, with pHash and label and dimension agreement |
| project_data/metadata/descriptor_cache.npy | Cache keyed by the manifest, working-file metadata, descriptor configuration, and dependencies |
| outputs/figures/ | NCC histograms, seeded samples, mixed-label pairs, and nearest training pairs |
| outputs/runs/ | Run config snapshot, pip freeze, Git provenance, runtime, thresholds, and audit checksums |

## Annotation method

The instructor permitted model-generated kidney masks for this project. The
masks have not been reviewed by a medical expert. Lesion labels follow the
dataset classes. Normal images receive all-background masks.

- **BiomedParse v1** by Zhao, Gu, Yang and colleagues at Microsoft Research
  supplies kidney and lesion prompt regions. The pinned `biomedparse_v1.pt`
  SHA-256 is `66716517a59e5b8060dc87732a4d65fea1f699ecec3f6a8440749f3ea2b917dc`.
  The [weights](https://huggingface.co/microsoft/BiomedParse) use
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  and require attribution. Cite Zhao et al., *A foundation model for joint
  segmentation, detection and recognition of biomedical objects across nine
  modalities*, Nature Methods 22, 166–176 (2025),
  [DOI 10.1038/s41592-024-02499-w](https://doi.org/10.1038/s41592-024-02499-w).
- **SAM ViT-B** by Kirillov and colleagues at Meta AI Research refines Cyst
  and Tumor candidate boxes. The pinned `sam_vit_b_01ec64.pth` SHA-256 is
  `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`.
  The [repository and checkpoint](https://github.com/facebookresearch/segment-anything)
  use Apache-2.0. Stone candidates use the kidney region and local thresholding.

The single active command is `annotate_batch`. Prepare the deterministic
train-only cohort from the repository root. Run the model stage in the
offline `KidneyCT-Ubuntu` environment with the local checkpoint and tokenizer.

```powershell
.venv/Scripts/python.exe -m src.kidney_ct annotate_batch --config configs/config.yaml --prepare
wsl.exe -d KidneyCT-Ubuntu -u root --cd (Get-Location).Path --exec /usr/bin/env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /opt/kidney-ct-biomedparse/venv/bin/python -B -m src.kidney_ct annotate_batch --config configs/config.yaml
```

Use `--batch` to process an individual recorded batch. Use `--deadline` with an
ISO timestamp and timezone offset to pause between images. The run uses the same
checkpointed image order on restart. The second round draws from train only,
using seeded duplicate-group passes and lowest maximum NCC within a group.
The batch index and per-image records live under `outputs/batches/round2/`.

The active images, LabelMe polygons, original proposal snapshots, masks, and
QC overlays live under `project_data/images/`, `annotations/`, `proposals/`,
`masks/`, and `overlays/`. The mask IDs are 0 background, 1 cyst, 2 tumor,
and 3 stone. The annotation ledger records `annotated` and `no_mask`, method,
and evidence. Automated abstentions stay pending until a visual decision.
Use `annotate_batch --visual-decisions <json>` with explicit per-stem evidence.

The QC ledger flags area above 40% or the class-specific limit (5% Stone,
15% Cyst, 20% Tumor), more than three components, kidney IoU above 0.9, and
polygons smaller than the configured minimum. Its digest binds the training
exclusions to the exact mask bytes. Validation and test membership stay frozen.

## Phase 3: classification

Run classification from the repository root:

    python -m src.kidney_ct classification --config configs/config.yaml --final

The current baseline is a four-class ResNet-18 with class-weighted
cross-entropy. Training-only random crop, horizontal flip, and small rotation
are applied in memory. Validation and test preprocessing is deterministic.
Class weights are calculated only from the training split. The best checkpoint
is selected by validation macro-F1 with early stopping; the frozen test split
is evaluated once after training finishes. CUDA mixed precision is enabled only
when CUDA is available.

`classification.pretrained` controls ImageNet weights. With `true`, torchvision
loads `ResNet18_Weights.IMAGENET1K_V1`; with `false`, no weights are downloaded
and the configured ResNet or small CNN starts from scratch. `--final` acquires a
checkpoint-SHA-scoped test-evaluation lock. Repeating that final evaluation
requires `--force` and is recorded in the lock log. The run writes its history,
configuration, best model, preprocessing, test metrics, and plots to
`outputs/runs/`, `outputs/models/`, and `outputs/figures/`. Every run also
records the shared split hash, image-mask manifest hash, and annotation rounds
used (`[]` for image-only classification).

The saved ResNet checkpoint uses a 160-pixel shortest-side resize followed by
a 128-pixel center crop, RGB conversion, and ImageNet normalization. It does
not use letterboxing. `preprocessing.json` and the checkpoint both store these
actual transform parameters; the torchvision weight reference transform is
recorded separately. Weights provenance includes the resolved enum, source
URL, byte size, and SHA-256.

When final test metrics exist but per-image probabilities were not saved, run
inference against that exact checkpoint with `--final --force`; this command
only writes per-image predictions and a forced-inference record, without
retraining or recalculating metrics:

    python -m src.kidney_ct saved_predictions --config configs/config.yaml --checkpoint outputs/models/<run_id>/best_checkpoint.pt --final --force

Bootstrap confidence intervals consume only the saved prediction CSV. The
shortcut audit reads TRAIN and VAL only; the EfficientNet command is a timing
benchmark with random weights and no model download. The U-Net timing command
uses synthetic tensors and random weights for planning only:

    python -m src.kidney_ct bootstrap_predictions --predictions outputs/models/<run_id>/test_predictions.csv --output-dir outputs/models/<run_id> --samples 2000 --seed 42
    python -m src.kidney_ct shortcut_audit --config configs/config.yaml --model-dir outputs/models/<run_id>
    python -m src.kidney_ct efficientnet_benchmark --config configs/config.yaml --model-dir outputs/models/<run_id>
    python -m src.kidney_ct unet_cpu_timing --config configs/config.yaml --images 385 --validation-images 84 --steps 3

The from-scratch comparison uses `configs/config_scratch.yaml` with the same
split, seed, 128-pixel input, ImageNet normalization, and class-weighted loss:

    python -m src.kidney_ct classification --config configs/config_scratch.yaml --final

## Default classifier for the app

Use the checkpoint specified under `app` in `configs/config.yaml`. Its SHA-256 is
`7d16fc68ffcb3e7d356db5a05e046487fc422c041d953867786ce90d16c72ad1`.
Read the embedded preprocessing before inference. It corrects EXIF orientation,
converts to RGB, resizes the shorter side to 224 with bilinear interpolation,
takes a 192 × 192 center crop, and normalizes with mean [0.485, 0.456, 0.406]
and standard deviation [0.229, 0.224, 0.225]. Use `load_app_checkpoint` and
`app_tensor` in `kidney_ct.preprocessing` to verify the checkpoint hash and
apply the same deterministic preprocessing as the training pipeline.

The proposed full-frame classifier settings are in
`configs/config_letterbox_192.yaml`. Letterboxing uses a square side that must
be a multiple of 32, configurable intensity padding, and bilinear image
resizing. Class masks use nearest-neighbor resizing and background padding.
Invert a predicted mask with `Letterbox.inverse_mask` using the original
orientation-corrected image dimensions. This restores the original pixel grid.
Downsampling can lose small features, so the inverse cannot recover discarded detail.

## Phase 3 follow-up audits

Run from the repository root. The second command reads existing test
predictions and split metadata. Contact sheet predictions for retained train
and validation neighbors come from the 128 px checkpoint. Test labels on that
sheet come from the saved prediction table.

```powershell
python -m src.kidney_ct.validation_audit --config configs/config.yaml --checkpoint outputs/models/20261206T153325541151+0500/best_checkpoint.pt outputs/models/20261206T175642488545+0500/best_checkpoint.pt
python -m src.kidney_ct.saved_prediction_audit --config configs/config.yaml --checkpoint outputs/models/20261206T153325541151+0500/best_checkpoint.pt --other-checkpoint outputs/models/20261206T175642488545+0500/best_checkpoint.pt
```

## Streamlit dashboard

From the repository root, start the local dashboard with:

```powershell
streamlit run app/streamlit_app.py
```

The app uses the checkpoint hash and preprocessing stored under `app` in
`configs/config.yaml`. Uploads accept JPEG (JPG, JPEG, or JFIF) and PNG
file encodings, including files saved with another supported suffix. They are
decoded in memory and limited by
`app.upload`. If you raise the byte limit, raise Streamlit's transport ceiling in
`.streamlit/config.toml` as well. The sample selector reads retained test rows from the fixed
split. Performance and Test Examples read archived artifacts.

The upload gate reports its score and cutoff on every attempt. It rejects invalid
files, images with strong coloring or almost no dark pixels at the border, and
images beyond its hard embedding-distance cutoff. Images between the
validation-derived distance threshold and a separately calibrated hard cutoff
receive a warning and still run inference. With no non-CT negatives available,
the hard cutoff equals the existing threshold and the warning band is inactive.

Uploads preserve the orientation-corrected image grid for display. Grayscale,
RGB, RGBA and palette images use Pillow's channel conversion, with alpha
discarded. Unsigned 16-bit PNG intensities first map from 0–65,535 to 0–255
using a fixed scale. Both models use the shared checkpoint evaluation transform
and float32 NCHW input. The classifier converts to three RGB channels, bilinearly
resizes the shorter edge to 224 while preserving aspect ratio, and center-crops
to 192×192. It divides by 255 and uses ImageNet mean (0.485, 0.456, 0.406)
and standard deviation (0.229, 0.224, 0.225). The segmenter converts to one
grayscale channel, bilinearly fits the whole image inside 512×512, and pads
with zeros. It divides by 255 and uses mean 0.5 and standard deviation 0.5.
The embedding distance uses the same normalized classifier input as inference.
The file, color and dark-border checks inspect native-size pixels.

The segmentation adapter loads the configured U-Net checkpoint and verifies
its SHA-256. The optional deployment JSON binds its validation-selected logit
offsets and decoding mode to the segmenter and classifier hashes. Letterbox
inversion removes the padding and restores mask labels to the original image
grid with nearest-neighbor interpolation. The Test Examples
page reads the archived segmentation figure and factual explanations.

For an abnormal classification with an empty decoded mask, the upload view may
display a dashed, approximate localization based on the strongest region in the
segmenter's lesion probability map. If the region fails the app's validation-tuned
checks, the app displays a text explanation. The fallback skips Normal results and
leaves non-empty decoder masks intact. Results from tuning and measuring the fallback
on the same 79 validation slices are in `outputs/app_localization/`. These show
low overlap with AI-generated references. The locked test reports use the original
decoder without the app fallback.

The four-epoch 192 px letterbox ablation peaked at validation macro-F1
0.97825148 (epoch 2), below the predeclared 0.98398 adoption threshold.
It was kept as an ablation. The 192 px crop checkpoint remains the default.

## Phase 4 segmentation

## Experiment protocol

The source decision protocol was preregistered in commit
`c9feede34bfab3ac5bee53fcc279d9416b76c848`; the V1 follow-up amendment is
commit `a4aa3a802f3d32ac83cbecfea054626911d0014a`. Every segmentation run
records both the committed protocol revision and the original preregistration
hash. The exact protocol text is kept below so the run check can verify that
the version used for a run is committed.

<!-- BEGIN PHASE4 RULES -->
Use validation data to detect plateaus, trigger follow-up experiments, and
select a run. Reserve the test set for the locked final evaluation.

A run is plateaued after five consecutive completed epochs without a strict
improvement in validation mean Dice over Cyst, Tumor, and Stone. A tie does
not reset the count. Use the best validation checkpoint as the candidate for
run selection. At the plateau, use the Stone detection rate from the epoch
that triggered the plateau to decide whether to try another run.

Stone detection rate is the fraction of validation images with Stone pixels
in the ground-truth mask on which the model predicts at least one Stone
pixel after inverse letterboxing. Overlap is not required for this metric.
Report the numerator and denominator, Stone Dice under the standard
missing-class rule, Stone Dice on the subset with at least 20 px² of
ground-truth Stone, and the total number of predicted Stone pixels on Normal
validation images. Compute all four metrics at original resolution.

If the run plateaus and Stone detection is below 0.5, try the following in
order. Keep the same seed and change only one item per follow-up:

1. Loosen the class weight clip bounds.
2. Set the lesion-centred crop probability to 0.9.
3. Add a Stone Tversky or focal loss term.
4. Increase the full-frame validation resolution.

Allow at most two extra runs for the same baseline and cohort. If Stone
detection remains below 0.5 after that budget, report it as a limitation.
Record each change before running it. Select among completed runs using
validation mean Dice. In a tie, prefer the earlier run. A missing detection
denominator is unavailable evidence and cannot trigger a follow-up.

## Amendment for the V1 follow-up

This amendment replaces the earlier follow-up sequence for the V1 comparison.
Use the frozen split and seed 42. Keep each experiment in its own run folder.

- **E1** runs up to 80 epochs with patience 15 and lesion crop probability 0.9.
- **E2** grid-searches additive background, Cyst, Tumor, and Stone logit offsets
  on validation to maximize mean lesion Dice. Apply it to whichever of V1 and
  E1 has higher validation mean Dice. Background fixes the relative offset origin.
- **E3** compares the classifier's predicted class channel with background only.
  Report validation results using the classifier prediction and the reference
  class as an oracle. The oracle result is diagnostic only.

Select the model and deployed decoding by validation mean lesion Dice alone.
Keep the earlier candidate on a tie. Freeze the selected policy before opening
the locked final test. The V1 test result remains the first result in the record.
<!-- END PHASE4 RULES -->

```powershell
.venv/Scripts/python.exe -m src.kidney_ct train_segmentation --config configs/config.yaml
.venv/Scripts/python.exe -m src.kidney_ct evaluate_segmentation --config configs/config.yaml --checkpoint <best_checkpoint.pt> --final
```

Training uses eligible masks from the selected annotation rounds and all-zero
Normal masks. The active config explicitly permits unreviewed AI proposals and
records that policy with each run. It uses the existing split and limits Normal images
per optimization batch to `annotation.normal_max_fraction`. Validation and test
retain every eligible Normal. Training crops can miss lesions during random
sampling, augmentation, or downsampling. The history records the overall empty
crop fraction and the fraction among abnormal images. Validation and test use
full letterboxed frames. Mask resizing and inverse resizing use nearest-neighbour.
The run folder records pixel weights from uncropped letterboxed training masks,
including per-class pixel fractions, raw and clipped weights, and clip bounds.
It also records the training settings and hashes, learning curves, and the best checkpoint by
original-resolution validation mean Dice.

The active segmentation config uses the local ImageNet ResNet18 encoder
weights and verifies their SHA-256 before training. The scratch option
remains available when `segmentation.pretrained_encoder` is false.

Final evaluation verifies the frozen cohort and eligible test mask hashes.
The active AI-only cohort has a retired blinded reference set. The V1 test
record and its checkpoint-scoped lock are kept alongside later experiments. Scores
are calculated at original resolution. Dice and IoU skip an image for a class
absent from both masks and assign zero when it is present on just one side.
The average weights each lesion class equally. Stone scores also cover the
subset whose ground-truth Stone area per image reaches the predeclared 20 px²
threshold. Numeric proposal confidence in the ledger is grouped into low
(below 0.5), medium (0.5 to below 0.8), and high (0.8 and above). Confidence is
an annotation provenance field, and it is not a validated measure of difficulty.
Scores are also reported for images with unavailable confidence.

Evaluation saves PNG masks and per-image scores, including false abnormal
pixels on Normal images and disagreements with the classifier. The example
figure and `outputs/explanations.csv` are generated from the held-out run.
The `Why` field is reserved for the student's visual review.

The V1 diagnostic command accepts `mapping`, `scan`, and `kidneys` as stages.
Use the V1 checkpoint explicitly for `mapping` and `scan` after deploying a
successor. The kidney-prompt stage runs in the existing offline BiomedParse
WSL environment. E1 uses `outputs/segmentation/e1_config.yaml`. Then use the
saved E1 checkpoint and the historical V1 checkpoint for validation selection.

```powershell
.venv/Scripts/python.exe -m src.kidney_ct train_segmentation --config outputs/segmentation/e1_config.yaml
.venv/Scripts/python.exe -m src.kidney_ct.segmentation_experiments select --config configs/config.yaml --v1 <v1-checkpoint> --e1 <e1-checkpoint>
.venv/Scripts/python.exe -m src.kidney_ct.segmentation_experiments test --config configs/config.yaml --final
.venv/Scripts/python.exe -m src.kidney_ct.segmentation_submission --config configs/config.yaml
```

Selection records the validation grid, classifier-conditioned and reference
oracle results, and deployment fingerprint. The locked test command scores
both decoding modes from a single pass over the test images. Its report uses
the same offsets for both modes. Place real upload negatives in folders such
as `project_data/ood_negatives/photos/` or `project_data/ood_negatives/xray/`
to get rates by negative type when rerunning the input-gate audit.

To exercise the workflow on generated phantoms, pass `--synthetic` to both
commands and use the resulting `SYNTHETIC_best_checkpoint.pt` in
`outputs/smoke/`. The run uses CPU and an image intensity classifier fixture.
Synthetic files and reports stay in that directory. Estimate CPU epoch time
using random tensors with `segmentation_cpu_timing --config configs/config.yaml`.

For an isolated learnability check, run:

```powershell
.venv/Scripts/python.exe -m src.kidney_ct segmentation_overfit --config configs/config.yaml --synthetic
```

This fits one fixed batch of eight generated phantoms with augmentation disabled
and asserts mean Dice of at least 0.90 within 300 steps. It records curves and
3 to 6 px Stone detections at 256, 384, and 512 in `outputs/smoke/`. Its extreme
class imbalance uses a separate inverse-frequency weighting for this sanity check.
Exact inverse IoU is asserted for these non-square fixtures at these sizes.
Downsampling arbitrary masks can lose pixels before the inverse is applied.

`segmentation_ablation --config configs/config.yaml --synthetic` compares the
configured U-Net width against twice that width. Both use the same fixed
phantom batch and cross-entropy plus Dice loss. Each width is tested with
production and inverse-frequency weights. Weights are calculated from the
512 px masks. The model sees a fixed training crop containing each complete
lesion. The command stores per-arm curves and metrics in `outputs/smoke/`.

For development, `train_segmentation --partial` requires at least
`segmentation.partial_min_train` (20) valid approved masks per lesion class in
train and `segmentation.partial_min_val` (8) per lesion class in validation.
It logs test counts from metadata alone.
Artifacts are marked `PARTIAL` under `outputs/dev_runs/`. Final evaluation,
the app, and the report loader reject these artifacts. The full training gate
still applies when producing the final model.

Resume with the same config and run mode using
`train_segmentation --config configs/config.yaml --resume <path-to-last.ckpt>`.
Use the same `--partial` or `--synthetic` switch if the original run used it.
The last checkpoint is replaced atomically after every completed epoch. It
stores optimizer, scheduler, scaler, sampler position, random states, history,
and the best validation weights. Use the original epoch budget so the cosine
schedule stays the same. CPU equality is verified with the same PyTorch version,
device and thread count. Per-epoch wall times appear in the logs and are
excluded from the deterministic history CSV. Exact equality across different
hardware or software versions is not asserted.
