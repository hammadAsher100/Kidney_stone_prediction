# Kidney_stone_prediction

## Original Phase 1

The dataset has four image-level labels and no patient IDs. Use Python 3.13 from
the repository root. Phase 1 was tested on Windows with the pinned dependencies
in requirements.txt. The dependency installation command is needed only for a
fresh environment.

    python -m pip install -r requirements.txt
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

## Phase 2: AI-assisted annotation

The phase 1b `splits.csv` is frozen and is shared by classification and
segmentation. The frozen round-one annotation cohort contains 574 images: 100
Normal and 158 per abnormal class. Each abnormal class has 105 train, 23
validation, and 30 test images; this original cohort remains unchanged. The
current `blinded_reference_per_class: 10` selects a subset of 10 test images per
abnormal class for from-scratch references. The Normal cohort contains 70 train,
15 validation, and 15 test images. There are no patient IDs, so
patient-level separation cannot be verified. These counts identify selected
images; they are not completed annotations or model results.

### Proposer and environment

The independent proposal tool is Meta Segment Anything (SAM 1) ViT-B,
`sam_vit_b_01ec64.pth`, from the official
[Segment Anything repository](https://github.com/facebookresearch/segment-anything).
Its official checkpoint URL is
<https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth>;
the configured file is 375,042,383 bytes with SHA-256
`ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`.
The repository and checkpoint use Apache-2.0. The prompt API receives the
decoded RGB image and one XYXY box at original image resolution. The code checks
the exact file size and hash before loading it and has no downloader. Proposals
are independent of the future U-Net.

The separate `.venv-annotate` environment pins LabelMe 5.8.1, its compatible
OSAM 0.2.3 integration, and SAM's source revision in
`requirements-annotate.txt`. Its verified CLI includes `--output`, `--nodata`,
`--labels`, and `--validatelabel exact`. The launcher imports ONNX Runtime
before Qt to avoid the observed Windows DLL load-order failure. Create or
refresh the environment with:

    python -m venv --system-site-packages .venv-annotate
    .venv-annotate\Scripts\python.exe -m pip install -r requirements-annotate.txt
    .venv-annotate\Scripts\python.exe -m src.kidney_ct.labelme_launcher --help

Open only images listed in `project_data/metadata/annotation_set.csv`, one at a
time. This avoids annotating the entire image directory by accident. For each
selected abnormal image, draw exactly one rectangle per visible lesion and
label each rectangle with the image-level class in lowercase. Save the prompt
JSON to the matching path under `project_data/prompts/<Class>/`. For example,
the commands below use the cohort's renamed image path and matching prompt path;
replace the filename with a row from `annotation_set.csv` in that class.

    .venv-annotate\Scripts\python.exe -m src.kidney_ct.labelme_launcher project_data/images/Cyst/cyst_00524.jpg --output project_data/prompts/Cyst/cyst_00524.json --nodata --labels cyst,tumor,stone --validatelabel exact
    .venv-annotate\Scripts\python.exe -m src.kidney_ct.labelme_launcher project_data/images/Tumor/tumor_00524.jpg --output project_data/prompts/Tumor/tumor_00524.json --nodata --labels cyst,tumor,stone --validatelabel exact
    .venv-annotate\Scripts\python.exe -m src.kidney_ct.labelme_launcher project_data/images/Stone/stone_00524.jpg --output project_data/prompts/Stone/stone_00524.json --nodata --labels cyst,tumor,stone --validatelabel exact

The filenames above illustrate the command shape only; use the exact image
rows from the cohort CSV. The output JSON is a prompt and never a training
mask. After saving a rectangle file, register it and run SAM:

    python -m src.kidney_ct review_annotation prompted --config configs/config.yaml --image images/Cyst/cyst_00524.jpg --actor "prompting person's name"
    .venv-annotate\Scripts\python.exe -m src.kidney_ct propose_masks --config configs/config.yaml --image images/Cyst/cyst_00524.jpg

Open the resulting `project_data/annotations/<Class>/<stem>.json` in LabelMe,
correct the polygon against the CT, and save. Then register the correction;
the checker must be another person and must inspect the overlay in
`project_data/overlays/<Class>/` before approval:

    python -m src.kidney_ct review_annotation human_corrected --config configs/config.yaml --image images/Cyst/cyst_00524.jpg --actor "corrector's name" --outcome edit
    python -m src.kidney_ct review_annotation approved --config configs/config.yaml --image images/Cyst/cyst_00524.jpg --actor "different checker's name"

Use outcome `accept` only when the final raster is unchanged, `edit` when the
polygon was modified, or `redraw` when the mask was drawn from scratch. A
`redo` decision returns the image for correction. `annotation_report` measures
per-class edit Dice and outcome shares only for approved current annotations;
it does not fabricate values for pending work.

For the blinded human-reference check, use only the 30 paths per abnormal class
in `reference_set.csv`. A different annotator draws polygons from scratch in
`project_data/reference_annotations/<Class>/` without viewing any prompt,
proposal, corrected annotation, or overlay. Record the attestation after saving:

    python -m src.kidney_ct record_reference --config configs/config.yaml --image images/Cyst/cyst_00524.jpg --actor "independent annotator's name" --blinded

Run the paired-mask agreement command only after all 30 references are
finalized. The final test gate also requires every test cohort mask to be
approved by a different person from its corrector, as well as a complete
blinded reference subset. The training gate reports approved counts by split
and class and requires approved train and validation masks; Normal masks are
deterministic all-zero PNGs.

### AI-assisted annotation disclosure

- Tool and checkpoint: Meta Segment Anything ViT-B,
  `sam_vit_b_01ec64.pth`, Apache-2.0; see the proposer details above.
- Prompt protocol: a human draws one rectangle per lesion; SAM proposes a
  polygon; a human corrects or redraws it; another person checks the overlay
  and approves or requests redo. The prompt JSON is never used as a mask.
- Prompted by: **[fill in names]**.
- Corrected by: **[fill in names]**.
- Approved by: **[fill in names]**.
- Instructor permission date and exact wording: **[student to fill in]**.
- Current AI-only cohort limitation: no human annotators available. The
  original blinded reference set was retired without changing the image splits.
  AI-generated masks have no human review. Boundaries can be inaccurate,
  and agreement with these masks does not establish lesion segmentation accuracy.

With `annotation.use_ai_masks_without_review: true`, segmentation uses
hash-verified AI proposals and background-only Normal masks. Explicit
`no_proposal` cases stay in classification and are excluded from segmentation
only. The unchanged test cohort and the exact eligible test masks are frozen
before the locked evaluation. Reported Dice and IoU measure agreement with
AI-generated reference masks on the eligible subset.

The app checks the encoded file and compares its color and classifier features
with the training data. The color threshold comes from the training RGB
differences. Validation fixes the fifth-nearest cosine-distance threshold so
at least 98% of retained validation slices pass the combined checks. The
embedding bank records the classifier and split SHA-256 hashes. Run
`python -m src.kidney_ct.fit_input_validation --config configs/config.yaml`
to reproduce the bank or score additional files placed in
`project_data/ood_negatives/` with the same thresholds. The check measures
similarity to the training data. A non-kidney CT may still pass.

Phase 2 artifacts are in `project_data/metadata/annotation_set.csv`,
`reference_set.csv`, `annotation_log.csv`, `reference_log.csv`, and
`image_mask_manifest.csv`. Reviewed mode permits independent human approvals.
AI-only mode also permits imported, hash-verified proposals. Round assignments
and the round-one/test evaluation freeze
are stored in `assignments.csv` and `cohort_freeze.json`. `export_annotation`
writes a submission archive only after the training and final test gates both
pass.

    python -m src.kidney_ct phase2 --config configs/config.yaml
    python -m src.kidney_ct build_masks --config configs/config.yaml --available
    python -m src.kidney_ct annotation_gate --config configs/config.yaml --mode train
    python -m src.kidney_ct annotation_gate --config configs/config.yaml --mode test
    python -m src.kidney_ct agreement --config configs/config.yaml --first project_data/reference_masks --second project_data/masks --reference-set
    python -m src.kidney_ct annotation_report --config configs/config.yaml
    python -m src.kidney_ct export_annotation --config configs/config.yaml

Run workflow tests in the annotation environment so the pinned LabelMe parser
is available:

    .venv-annotate\Scripts\python.exe -m pytest -q

## Round 2 cohort extension

`annotation_set.csv` and `annotation_log.csv` include `cohort_round`; existing
images are recorded as round 1. The round-2 seed is `annotation.round2_seed`
in the config and must differ from the original seed. The configured
`assignment_people` are stable named IDs. Map these IDs to the real participants
in your project records; do not change the round-1 assignments. `assignments.csv`
balances annotator, corrector, and checker loads; every assigned checker
differs from the corrector. Existing round-1 assignment rows are retained as-is.

Provide the per-class counts when requesting an extension. The default allowed
split is train. The seeded sampler selects unused images with at most
`annotation.max_per_group` (default 1) item per duplicate group. Groups may be
partly annotated because all members remain in the same split. When eligible
groups are insufficient, it adds what is available and logs the per-class
shortfall. Normal round-2 images receive all-zero masks. Repeating the same
request with the configured seed adds nothing; changing an existing round-2
request is refused.

    python -m src.kidney_ct extend_cohort --config configs/config.yaml --abnormal-count <N> --normal-count <M>

Validation/test additions are refused unless explicitly allowed. This changes
the evaluation cohort and must be followed by `freeze_cohort` before any final
test evaluation:

    python -m src.kidney_ct extend_cohort --config configs/config.yaml --abnormal-count <N> --normal-count <M> --allowed-splits val test --allow-eval-splits
    python -m src.kidney_ct freeze_cohort --config configs/config.yaml

The freeze records the Git commit, timestamp, canonical round-1 cohort hash,
round-1 test hash, and current test-row hash in
`project_data/metadata/cohort_freeze.json`. The test gate refuses missing or
changed frozen rows. Once all test masks and blinded references are approved,
`freeze_masks` stores each approved test-mask SHA-256 and an aggregate hash.
Final evaluation requires this record and names files whose hashes drift.
Re-freezing is an explicit acknowledgement after a permitted evaluation-cohort
change.

    python -m src.kidney_ct progress --config configs/config.yaml

`annotation.train_rounds` currently defaults to `[1]`, since round 2 has not
been annotated or approved. Once all required round-2 train and validation
masks are approved, set it to `[1, 2]` for the combined experiment. The
training annotation gate returns only approved train and validation masks from
the configured rounds and logs the selected round numbers. Run provenance
captures the config value used for that experiment.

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
`configs/config.yaml`. Uploads are decoded in memory and limited by
`app.upload`. If you raise the byte limit, raise Streamlit's transport ceiling in
`.streamlit/config.toml` as well. The sample selector reads retained test rows from the fixed
split. Performance and Test Examples read archived artifacts.

The segmentation adapter loads the configured U-Net checkpoint and verifies
its SHA-256. The optional deployment JSON binds its validation-selected logit
offsets and decoding mode to the segmenter and classifier hashes. Letterbox
inversion restores mask pixels to the original image grid. The Test Examples
page reads the archived segmentation figure and factual explanations.

The four-epoch 192 px letterbox ablation peaked at validation macro-F1
0.97825148 (epoch 2), below the predeclared 0.98398 adoption threshold.
It was kept as an ablation. The 192 px crop checkpoint remains the default.

## Phase 4 segmentation

```powershell
.venv-annotate/Scripts/python.exe -m src.kidney_ct train_segmentation --config configs/config.yaml
.venv-annotate/Scripts/python.exe -m src.kidney_ct evaluate_segmentation --config configs/config.yaml --checkpoint <best_checkpoint.pt> --final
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
.venv-annotate/Scripts/python.exe -m src.kidney_ct train_segmentation --config outputs/segmentation/e1_config.yaml
.venv-annotate/Scripts/python.exe -m src.kidney_ct.segmentation_experiments select --config configs/config.yaml --v1 <v1-checkpoint> --e1 <e1-checkpoint>
.venv-annotate/Scripts/python.exe -m src.kidney_ct.segmentation_experiments test --config configs/config.yaml --final
.venv-annotate/Scripts/python.exe -m src.kidney_ct.segmentation_submission --config configs/config.yaml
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
.venv-annotate/Scripts/python.exe -m src.kidney_ct segmentation_overfit --config configs/config.yaml --synthetic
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

## Third-party licences

- **BiomedParse v1 weights** by Zhao, Gu, Yang and colleagues, Microsoft Research.
  The [model weights](https://huggingface.co/microsoft/BiomedParse) are licensed
  under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  and distributed behind Microsoft’s research and development terms.
  The [source repository](https://github.com/microsoft/BiomedParse/tree/db5c10782dab2377db4f68bbc03f71c54572e51b)
  uses Apache-2.0. Cite Zhao et al., *A foundation model for joint segmentation,
  detection and recognition of biomedical objects across nine modalities*,
  Nature Methods 22, 166–176 (2025), [doi:10.1038/s41592-024-02499-w](https://doi.org/10.1038/s41592-024-02499-w).
  This trial adapts inference to local assets and records the source commit,
  model checksum, and weights licence. See [the GPU handoff guide](AUTO_TRIAL_GPU.md).
- **SAM ViT-B** by Kirillov and colleagues, Meta AI Research, is distributed
  under Apache-2.0. [Repository and checkpoint documentation](https://github.com/facebookresearch/segment-anything).
