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
