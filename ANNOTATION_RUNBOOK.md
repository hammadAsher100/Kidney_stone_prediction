# Annotation runbook

## Cohort and roles

Run all commands from the repository root. The frozen phase-1b split is shared
by both tasks. `annotation_set.csv` contains 574 round-1 images. It includes 30
test images per abnormal class, while `blinded_reference_per_class: 10` selects
10 of those per class for independent from-scratch reference masks. Normal
images have automatic all-zero masks and no LabelMe annotation.

`assignments.csv` contains stable person IDs for prompt/annotation, correction,
and checking. Map each ID to a project participant outside the repository.
Assignments balance workload; the checker differs from the corrector. Do not
edit round-1 assignments or cohort rows. The progress command reports cohort
round, class, split, status, and assigned person:

    python -m src.kidney_ct progress --config configs/config.yaml

## Human box prompts and proposals

Use only images listed in `project_data/metadata/annotation_set.csv`. For each
abnormal image, draw one rectangle per lesion in LabelMe and save it under
`project_data/prompts/<Class>/<stem>.json`, with the exact lower-case class
label. Register the prompt before proposing:

    python -m src.kidney_ct review_annotation prompted --config configs/config.yaml --image images/Cyst/cyst_00524.jpg --actor annotator_1
    .venv-annotate\Scripts\python.exe -m src.kidney_ct propose_masks --config configs/config.yaml --image images/Cyst/cyst_00524.jpg

The example image is illustrative; substitute a row from the cohort CSV. SAM
timing logs report device, hardware, seconds per image, and mean seconds per
image for each proposal command.

Open the generated polygon at
`project_data/annotations/<Class>/<stem>.json` in LabelMe. Correct or redraw it,
save it, and register the correction with `accept`, `edit`, or `redraw`. A
different person must inspect the overlay before recording approval:

    python -m src.kidney_ct review_annotation human_corrected --config configs/config.yaml --image images/Cyst/cyst_00524.jpg --actor annotator_1 --outcome edit
    python -m src.kidney_ct review_annotation approved --config configs/config.yaml --image images/Cyst/cyst_00524.jpg --actor checker_1

`accept` is only for an unchanged raster. Run `build_masks --available` to
validate current annotations and refresh the approved mask manifest. Unapproved
abnormal polygons are excluded from model training.

## Blinded references

The blinded subset has 10 test images per abnormal class, 30 total. Select each
image from `reference_set.csv`; a person who has not seen its prompt, SAM
proposal, corrected annotation, or overlay draws a polygon from scratch in
`project_data/reference_annotations/<Class>/`. After saving, record the
attestation:

    python -m src.kidney_ct record_reference --config configs/config.yaml --image images/Cyst/cyst_00524.jpg --actor checker_2 --blinded

The annotator must also be independent of that image's corrector and checker.
The final test gate requires all 90 abnormal test cohort masks to be approved
and all 30 blinded references to be complete. It reports the remaining test
mask and reference counts separately. It also requires the frozen test cohort.
After every test mask and reference is complete, freeze their exact PNG hashes;
final evaluation checks these hashes and names any changed files.

    python -m src.kidney_ct freeze_cohort --config configs/config.yaml
    python -m src.kidney_ct freeze_masks --config configs/config.yaml
    python -m src.kidney_ct annotation_gate --config configs/config.yaml --mode test
    python -m src.kidney_ct agreement --config configs/config.yaml --first project_data/reference_masks --second project_data/masks --reference-set

Do not run final test metrics unless the gate passes. If a permitted change
alters test cohort membership, inspect it and explicitly freeze that cohort
before continuing.

## Round 2 and segmentation experiments

Round-2 sampling defaults to train only. Specify the number per abnormal class
and the Normal count. The seeded sampler draws randomly from unused retained
images, capped at `annotation.max_per_group` (default 1) per duplicate group.
Groups can be partly annotated because all their images are already in one
split. If there are too few eligible groups, it adds all available items and
logs each class shortfall. It never reuses a round-1 image. Evaluation-split additions require
`--allow-eval-splits` and change the evaluation set:

    python -m src.kidney_ct extend_cohort --config configs/config.yaml --abnormal-count 20 --normal-count 10

Use the actual approved study counts in place of the example numbers. The
current `annotation.train_rounds: [1]` selects the round-1 experiment. After
round-2 train and validation masks are approved, set it to `[1, 2]` for the
combined experiment. Each training run must record the manifest hash and the
rounds used in its run directory.

## Disclosure

The proposals use Meta Segment Anything ViT-B and are model-assisted, not
ground truth. Human correction and separate human approval are required. Record
the real participant mapping and instructor permission in the disclosure
section of `README.md`. Boundaries can remain inaccurate where lesion edges
were difficult to see.

### Prepare AI annotation batches

```powershell
.venv-annotate/Scripts/python.exe -m src.kidney_ct make_ai_batches --config configs/config.yaml
```

The command writes local ZIPs and `batches_index.csv` to
`outputs/ai_batches/`. It skips Normal, blinded-reference stems, and images
with human corrections or approved masks. The seeded pilot contains 10
test images. Other batches contain one class and split each, ordered test,
validation, then train. The batch size and decimal MB ceiling come from
`annotation.ai_batch_size` and `annotation.ai_zip_max_mb`. ZIPs preserve the
image bytes, and the command verifies every archived image against
`copy_manifest.csv`. Reruns verify and retain existing ZIPs. The included
LabelMe schema is a format example. Its image path is a placeholder.

### Import returned external proposals

Check a returned ZIP without changing project data:

```powershell
.venv-annotate/Scripts/python.exe -m src.kidney_ct import_external_proposals --config configs/config.yaml --archive returned.zip --batch batch_01_test_cyst --proposal-tool-override "Proposer Name" --dry-run
```

After review, omit `--dry-run` to import the top LabelMe polygon for each
proposal-log row. List-valued per-lesion measurements are stored as JSON arrays
in `annotation_log.csv`. Alternate entries from an optional `candidates.csv`
are copied into `metadata/proposal_candidates.csv` for provenance only. They
do not replace the top polygon. When a model name is unavailable, provide
`--proposal-tool-override` to record the proposer name. External proposals
remain `ai_proposed` until a human corrects them and a different person
approves them.

### Automatic annotation trial

```powershell
.venv-annotate/Scripts/python.exe -m src.kidney_ct prepare_auto_trial --config configs/config.yaml
```

The trial samples ten TRAIN cohort rows per abnormal class with the project seed.
It sweeps identical prompts and candidate logic over every image. The class
labels stratify sampling and summarize matching-target proposal yield after
inference. They are never passed to either model. Under `outputs/auto_trial/`,
LabelMe polygons and masks are isolated from the main approval ledger.
The exterior brightness threshold is an overlap flag for displayed intensities.
It does not identify bone in the source CT.

The `auto_trial` command requires the pinned CUDA BiomedParse v1 checkout
(`--biomedparse-source`), verified `--checkpoint`, and local `--clip-tokenizer`.
M1 uses the published kidney cyst and kidney tumor prompts. Stone uses M2
and M3. The box refiner uses the existing pinned SAM ViT-B checkpoint.
See [the GPU handoff guide](AUTO_TRIAL_GPU.md) for dependencies and private access.

Use `review_sheet --config configs/config.yaml --method M1 --target Cyst --stems ...`
to select any stems in the completed trial for the given method and target.
Fill in the generated `sheet_review.csv` with `ok`, `redo`, or `not_lesion`, a
reviewer name, an optional note, and the ISO date. Import it using
`record_trial_reviews --config configs/config.yaml --sheet <sheet_review.csv>`.
The resulting records in `outputs/auto_trial/visual_reviews.csv` carry
`visually_reviewed` and the note `non-expert visual review`.

The importer refuses blinded-reference images and stems outside
`annotation_set.csv`, and it validates imported polygons with `build_masks`.
It never marks a proposal approved or replaces a human correction or approved
mask. Compare eligible proposals with recorded human masks using:

```powershell
.venv-annotate/Scripts/python.exe -m src.kidney_ct compare_proposals --config configs/config.yaml
```

This writes `outputs/reports/proposal_quality.csv`. The small-lesion report is
generated by `annotation_report` and after each approval once a class has at
least 20 approved masks. It records original mask areas and nearest-neighbour
letterbox areas at 256, 384, and 512 pixels. Stone scoring uses the fixed
`stone_scoring.stone_min_area_px2_for_subset` threshold from config.

### Run the indexed batches on the local CPU

From the repository in PowerShell, use the dedicated `KidneyCT-Ubuntu` WSL
environment. `scripts/setup_biomedparse_wsl_cpu.sh` provisions the environment
using the pinned source and the local, verified model weights.

```powershell
$batchArgs = @(
    '--config', 'configs/config.yaml',
    '--model-root', 'outputs/auto_local_cpu',
    '--work-dir', 'outputs/auto_local_cpu/batch_work',
    '--batch-dir', 'outputs/ai_batches',
    '--all-indexed', '--reference-set', 'project_data/metadata/reference_set.csv',
    '--device', 'cpu'
)
wsl.exe -d KidneyCT-Ubuntu -u root --cd (Get-Location).Path --exec /usr/bin/env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /opt/kidney-ct-biomedparse/venv/bin/python -B -m src.kidney_ct.colab_ai_batch @batchArgs
```

The command checks the ZIP index and excludes blinded references before
running either model. Run one copy of the command at a time. If interrupted,
rerun it to continue from the last saved image in each batch. Each batch has
an `outputs/auto_trial/` folder with binary PNG masks, LabelMe polygons,
overlays, COCO JSON, and review sheets. `annotation_coverage.csv` in `batch_work/`
records whether each image received a proposal for its cohort class. A missing
or implausible detection is logged for review. The exports remain AI proposals
and are kept outside the approved-mask ledger.
