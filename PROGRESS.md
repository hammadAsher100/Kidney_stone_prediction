# KSSD experiment progress

## Repository setup

- Experiment branch: `hammad_branch/experiment`, created from local `main` commit `d23fef7` in a sibling worktree.
- The original dirty worktree was preserved as `hammad_branch/preserved`; no stash, reset, clean, or deletion was used. No push, merge, or change to `main` was made.
- Initial local `main` frozen split SHA-256: `3456f402e0330871063d6004ad0d8390bacd4495d47f11e3859606da8be6d63a`.
- The pre-experiment `Architecture_Plan.md` backup is local at `.local_archive/Architecture_Plan.pre_experiment.md`; it is not a dataset or model artifact and is kept out of the commit.

## Phase 0 — protocol recorded

Committed `de7ced6 docs: define KSSD stone experiment phases`. `Architecture_Plan.md` retains older sections as superseded context and adds the current four phases, their inputs, outputs, acceptance conditions, risks, split/test rules, and audit discrepancy notes.

## Phase 1 — KSSD raster audit and rescoring

**Code:** `yolo_seg/kssd_phase1.py` (versioned audit, raster export, E0/specialist scoring, saved two-stage scoring, and group bootstrap). **Regression tests:** `tests/test_kssd_phase1.py`.

**Integrity checks and audit results**

- Frozen split SHA-256 matched the known value. The KSSD archive SHA-256 is `f9a672840d1a93e3dd3583c129e2ed9ac17e054460a58ce6c9596b0aa8417fb6`, matching `audit_v1`.
- Fresh `audit_v2`: 838 KSSD image rows; 564 unique exact-match training rows; 131 validation rows; 129 test-image hash matches with zero KSSD mask reads; 14 ambiguous rows. The 564/566/568 figures count unambiguous unique training rows, distinct project training sources, and older matching KSSD rows differently; see the audit explanation in `Architecture_Plan.md`.
- 131 validation raster references were exported using grayscale `>127`. No polygon conversion or polygon fidelity gate was applied.
- Train and validation matches cover 103 and 75 frozen filename-derived groups, with zero overlap. This does not prove patient independence because patient IDs are unavailable.
- Test images were decoded only for exact pixel hashes. No project test mask, KSSD test mask, test prediction, or test inference was accessed. The old `sealed_test_match_mask_not_read` producer was found in `yolo_seg/stone_two_stage.py`; its test action was hash-only and is allowed by the current policy.
- No per-image legacy KSSD rejection log was found in local `outputs/` or `yolo_seg/`. Therefore the historical 55 polygon/geometry-rejected matches cannot be individually recovered or reclassified. Existing reject records were not erased.

**Validation metrics**

These are mean per-image agreement scores against KSSD raster annotations, not medical ground truth. Decoder settings were frozen. The two-stage model is the saved YOLO11n detector plus the saved E0-initialized crop U-Net, run with its recorded detector/crop thresholds.

Detection sensitivity is the fraction of positive references with at least one overlapping predicted foreground pixel; an unrelated false-positive region does not count as a detection.

| Model/reference | Images | Dice | IoU | Precision | Sensitivity | Detection sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| E0 / KSSD validation | 131 | 0.4163 | 0.3387 | 0.6188 | 0.3965 | 0.6947 |
| YOLO11n + crop U-Net / KSSD validation | 131 | 0.9231 | 0.8636 | 0.8858 | 0.9753 | 1.0000 |
| E0 / KSSD-only, no old mask | 116 | 0.3934 | 0.3185 | 0.6020 | 0.3797 | 0.7069 |
| YOLO11n + crop U-Net / KSSD-only, no old mask | 116 | 0.9244 | 0.8658 | 0.8880 | 0.9753 | 1.0000 |
| E0 / KSSD, GT area <=20 px | 24 | 0.6295 | 0.5310 | 0.6014 | 0.7374 | 0.8333 |
| YOLO11n + crop U-Net / KSSD, GT area <=20 px | 24 | 0.9143 | 0.8509 | 0.8693 | 0.9802 | 1.0000 |

On the 15 images with both reference sources, E0 scored Dice 0.4749 against old masks and 0.5934 against KSSD; the two references overlap at Dice 0.5531. The saved two-stage model scored 0.5677 against old masks and 0.9132 against KSSD on those same images. For E0, the 116 KSSD-only images scored Dice 0.3934. On 15 available Normal validation images, forced Stone-branch E0 produced 21 false-positive pixels in one image and three components; the two-stage model produced zero. This measures the forced Stone branch and does not include classifier routing.

A paired bootstrap over the 131 images grouped by 75 frozen duplicate groups (2,000 resamples, seed 42) gives a two-stage-minus-E0 mean Dice delta of `+0.5069`, 95% CI `[+0.4099, +0.6085]` against KSSD masks. This is not an independent test and may reflect KSSD annotation-style agreement; it is not a deployment decision.

Three saved two-channel CPU Stone specialists scored 0.2050, 0.2587, and 0.2449 Dice against KSSD on the same 131 validation references and did not exceed E0. The saved crop U-Net without its YOLO detector had zero overlap under direct full-frame decoding and is not considered a valid evaluation of the two-stage method. The detector-plus-crop pipeline was scored separately using its actual inference path.

**Local artifacts:** generated audit, PNG masks, manifests, predictions, and per-image CSVs are under ignored `outputs/kssd_phase1_v1/`; none are staged. **Tests:** `python -m pytest -q tests/test_kssd_phase1.py` — 4 passed; `py_compile` passed.

**Status at Phase 1 close:** Phase 1 is complete and E0 remains deployed. Phase 2 results are recorded below. The Phase 1 KSSD validation masks were used only for the stated validation comparisons, not training.

## Phase 2 — Stone training sanity check and CPU arms

**Code:** `yolo_seg/kssd_phase2_train.py`; the scoring implementation in `yolo_seg/kssd_phase1.py` now supports the saved two-stage path and binary specialist heads. **Tests:** `tests/test_kssd_phase2_train.py` plus Phase 1 tests — 8 passed.

- Colab CLI had no active session. Local Python was 3.13.5 with PyTorch `2.11.0+cpu`; no CUDA. About 38.5 GB was free on D:.
- Ten distinct KSSD training groups overfit at 100 updates to mean original-resolution train Dice `0.9343` (gate >=0.90 passed). A 10-update speed probe was 0.7437 and was not treated as a failed pipeline gate.
- New full-frame and crop arms each used 100 AdamW updates, batch 4, lr `1e-4`, seed 2712, equal positive/Normal presentations, and E0 initialization. Each arm sampled 200 Stone and 200 Normal presentations with replacement from 564 KSSD-matched Stone train sources and 1,128 frozen Normal train negatives. Not every unique source was guaranteed to be seen at this short CPU budget. No legacy Stone pseudo-labels were sampled.
- Full-frame input was 512 px; lesion-context crop input was 256 px. Validation used the exact 131 KSSD images and frozen offsets/thresholds. The crop arm reused the saved YOLO11n detector at confidence 0.25, IoU 0.5, 640 px; its crop probability threshold stayed 0.5.
- Frozen input hashes: split `3456f402e0330871063d6004ad0d8390bacd4495d47f11e3859606da8be6d63a`; dataset-v3 manifest `1a011024fd483c6a56b88e60ce2c5f680417212865df07905fb3e1bfae834bbe`; E0 `34f4fb35079776ec03c23a4be42d8b5a98594a01e352ecd2a26745ed153146a0`. New full-frame checkpoint SHA-256 `f7e8c7599e673512ebed284f65e89968164b30a67d6e382733cc74e13c165761`; new crop U-Net checkpoint SHA-256 `b36e17957045cbd768a820f244a348603e2ac064c02b9e84c1c3c79260c0884a`.

| Model | Dice | IoU | Precision | Sensitivity | Overlap detection sensitivity | Small Stone Dice <=20 px | Normal FP pixels / images |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.4163 | 0.3387 | 0.6188 | 0.3965 | 0.6947 | 0.6295 | 21 / 1 of 15 |
| New full-frame, 100 updates | 0.5536 | 0.4553 | 0.7850 | 0.5350 | 0.8931 | 0.5913 | 28 / 2 of 15 |
| New crop U-Net + saved detector, 100 updates | 0.8140 | 0.7406 | 0.9327 | 0.7777 | 0.9771 | 0.8757 | 0 / 0 of 15 |
| Earlier saved two-stage candidate | 0.9231 | 0.8636 | 0.8858 | 0.9753 | 1.0000 | 0.9143 | 0 / 0 of 15 |

Paired group-bootstrap deltas on 131 KSSD validation images / 75 duplicate groups / 2,000 resamples (seed 42): new full-frame vs E0 `+0.1373` (95% CI `[+0.0816, +0.1954]`); new crop vs E0 `+0.3977` (`[+0.3221, +0.4799]`); new crop vs new full-frame `+0.2604` (`[+0.1904, +0.3411]`). These are confidence intervals over frozen filename-derived groups, not verified patients.

The earlier saved two-stage model remains the strongest KSSD agreement result, but no candidate is deployed. The new full-frame arm regressed on small Stone Dice and Normal false positives; the new crop arm was better than E0 but below the earlier 800-update candidate. These labels are KSSD/automatic references, not independent medical ground truth. Local checkpoints, run configs, manifests, and per-image scores are ignored under `outputs/kssd_phase2_v1/` and were not staged.

**Status:** Phase 2 technical run completed under a limited CPU budget. E0 remains deployed. Phase 3 has not downloaded any data.

## Phase 3 — KiTS23 resource and suitability preflight

The official KiTS23 description confirms 489 released training cases with kidney, tumor, and cyst semantic annotations. The data is contrast-enhanced volumetric CT, unlike our JPEG slice domain, so it would require a documented domain-transfer experiment. The official terms are CC BY-NC-SA 4.0; attribution and share-alike conditions must be reviewed before deriving or sharing artifacts.

**Stopped before download:** D: had 38,388,797,440 bytes free (about 38.4 GB). A third-party KiTS23 dataset catalogue estimates the 489 CT image volumes alone at about 42 GB. That is larger than available space before cache/extraction, labels, derived 2D slices, previews, checkpoints, and resumability. The local Colab CLI had no active session and local PyTorch was CPU-only. No KiTS data was downloaded/read, no labels or pseudo-labels were generated, no overlays were created, and no training occurred. This is a resource gate, not a dataset-quality finding.

The evidence sources are the [official KiTS23 dataset description and license](https://kits-challenge.org/kits23/), the [official repository license notes](https://github.com/neheller/kits23#license-and-attribution), and the [third-party size estimate](https://pyhealth.readthedocs.io/en/latest/api/datasets/pyhealth.datasets.KiTS23Dataset.html). The size figure is an estimate, not an official download-size guarantee.

**Phase 3 outcome:** not started beyond preflight; 50 Cyst and 50 Tumor review overlays do not exist. **Phase 4 outcome:** not started, pending the Phase 3 resource gate and availability of a qualified CT reader for manual correction. No deployed checkpoint was changed. No Phase 3/4 data artifacts were created or staged.

## New Cyst/Tumor experiment — protocol and cohort preflight

The owner dropped the KiTS23 plan. Its planned download, pseudo-labeling, and review phases are superseded; the historical preflight above remains for provenance.

- Created and pushed branch `hammadasher`, tracking `origin/hammadasher`. No changes were made to `main`.
- Source cohort is the accepted `outputs/recovered_700_v2/manifest.csv` from the preserved local checkout. Observed SHA-256: `5987db12b3f54109a1bbb024c24ba623d8a1f2b5a292463e5eac60893840c926`.
- Cyst: 540 eligible training rows across 204 duplicate groups. Tumor: 700 eligible training rows across 84 groups. Both cohorts have zero group IDs in common. All referenced image/mask paths exist. These are pseudo/legacy annotations with the source provenance preserved; none is being relabeled as medical ground truth.
- Frozen intended group-disjoint experiment split: Cyst 490 train / 25 validation / 25 experiment test; Tumor 650 / 25 / 25. The experiment test rows will come only from the recovered training cohort; old frozen validation/test data will not be touched. Patient independence cannot be established.
- Planned architecture: separate binary U-Nets initialized from E0's background and corresponding lesion channels; 2,000 presentations per training epoch, with every unique training source presented at least once and extra draws augmented online. Stone weights and deployed E0 are held unchanged.
- Training and evaluation have not started yet. No candidate checkpoint exists from this new experiment. Architecture and selection constraints were recorded in `Architecture_Plan.md` before code work.

The new split implementation is `yolo_seg/cyst_tumor_retrain.py`. Split v1 was retained locally but superseded because its exact-count holdouts were unnecessarily concentrated (Cyst 2/10 groups; Tumor 3/2 groups). Split v2 maximizes group count while preserving exact row counts: Cyst train/val/test = 490/25/25 across 154/25/25 groups; Tumor = 650/25/25 across 57/20/7 groups. Manifest SHA-256: `71399de84c260d22e4ba7baa7346447568d79dae80111bd47730e881425f36f9`. The split command checked only metadata and path existence; it did not hash, decode, view, or score the experiment-test images or masks. It rejects any future train rows not matching the recorded image/mask hashes when those rows are consumed.

`py_compile` and split generation succeeded. Training has not yet started. All generated split files are ignored under `outputs/cyst_tumor_retrain_v1/` and `outputs/cyst_tumor_retrain_v2/`; no data artifacts are staged.

### CPU budget adjustment

A first Cyst run at 512 px, batch 4, five epochs was stopped during epoch 1 because CPU throughput was too low for a useful end-to-end two-model run. It had only consumed Cyst training rows; it had not completed an epoch, written a checkpoint, or read validation or experiment-test pairs. Its run config is retained under ignored `outputs/cyst_tumor_retrain_v2/runs/Cyst/`. The experiment will use 384 px, batch 8, three epochs per model. Every epoch still includes exactly 2,000 online-augmented presentations and every unique training source. This is an explicitly recorded compute-budget adjustment; results will be compared only at this configured resolution and update budget.

The local 384 px attempt was also stopped when switching to the requested Colab T4. It produced no epoch metrics or checkpoint and did not reach validation/test. Both local attempts are resource probes only, not model results. The T4 plan supersedes the temporary 384 px CPU setting and uses the prespecified 512 px, batch 4, five-epoch schedule.

### Colab T4 setup and Cyst upload

- OAuth authorization completed in the visible PowerShell terminal; a fresh `kidney-ct-cyst-v1` T4 session reached READY. GPU probe returned Python 3.13.18, PyTorch 2.14.1+cu130, CUDA available, Tesla T4, 16,637,085,696 bytes GPU memory, and torchvision 0.29.1+cu130.
- Added `yolo_seg/colab_specialist_train.py` (standalone project ResNet18 U-Net/binary trainer with AMP) and `yolo_seg/package_colab_specialist.py` (one-class-at-a-time, hash-checked packaging). Local shape smoke check loaded the preserved E0 state into the standalone model and produced the expected four-channel output.
- Shared bundle (trainer + E0) SHA-256: `2afa82a4f1a68401546bd3fd62fa5ed8dba4fda58911e5568d0edce0d71cbb01`. Remote verification reproduced E0 SHA-256 `34f4fb35079776ec03c23a4be42d8b5a98594a01e352ecd2a26745ed153146a0` and trainer SHA-256 `8c38db68ade24222e9dfa58bdd833f6801c19f62a4bfe3d71ef5a223a63e73dd`.
- Uploaded only the Cyst dataset archive so far: 58,035,288 bytes, SHA-256 `ce7f0cf78058dbcc77814a1954ba414067484a63ef62204eec7a9521de46140c`. Remote inspection confirmed Cyst counts 490 train / 25 validation / 25 experiment-test and all expected file paths exist. No Cyst model training has started yet. The experiment-test subset is included for the requested final evaluation but the training script does not read it until after validation checkpoint selection.
- Tumor data is not packaged or uploaded. After the Cyst checkpoint and result bundle are downloaded and hash-verified, remove the remote Cyst dataset directory, then package and upload Tumor alone. The old frozen test partition remains unused.

### Trainer fix before successful Cyst run

Two Cyst T4 attempts each completed the first epoch's 2,000 training presentations, then stopped before validation because `verify_rows` was called without its dataset-root argument. Both left only run configuration files; neither wrote a checkpoint, evaluated the 25-image validation subset, or read the experiment-test subset. The defect is fixed to pass `args.dataset` for validation and final experiment-test hash checks. The failure is in code plumbing, not a model metric. A new output directory will be used for the corrected run; prior partial remote run directories are preserved until the remote Cyst data cleanup step.

### Cyst T4 result

The corrected run completed five epochs, 2,000 augmented presentations per epoch (500 optimizer updates/epoch, 2,500 total), at 512 px, batch 4, with CUDA mixed precision. Runtime was 491.9 seconds. Training loss fell from 0.4674 to 0.3415, but validation Dice peaked at **0.2050 at epoch 1** and fell to 0.1443 by epoch 5. At the selected epoch, validation IoU was 0.1663, precision 0.2708, sensitivity 0.2024 (25 images). The untrained E0-initialized Cyst-vs-background binary control scored validation Dice **0.2459**, IoU 0.2321, precision 0.2422, sensitivity 0.2514 in a 25-image smoke evaluation. The trained checkpoint is therefore worse on validation than its E0-derived starting control.

The validation-selected epoch-1 checkpoint was evaluated once on the new 25-image experiment-test subset: Dice **0.3057**, IoU 0.2611, precision 0.3622, sensitivity 0.2894. Two thousand bootstrap resamples over the 25 distinct filename-derived groups gave 95% mean-Dice intervals `[0.0850, 0.3444]` on validation and `[0.1567, 0.4545]` on experiment test. This is not evidence of success: the small test set is from automatic/legacy masks, the test metric is higher than validation, and the source mix differs (validation has 10 BiomedParse+SAM and 4 E0-full-flip masks; experiment test has 6 BiomedParse+SAM, 5 E0-full-flip, and 5 visual-inspection-source masks). The sources are not medically verified and patient IDs are unavailable. No baseline test comparison was run, so the experiment-test result was not used for model selection.

The checkpoint downloaded and hash-verified locally at `outputs/cyst_tumor_retrain_v3/cyst_results/best_checkpoint.pt`, SHA-256 `7c44276ad61aa144351946f3416205c4f11b24d9acce71b6afe22038ea2bcece`. The full result bundle SHA-256 is `ffee62bfe6dcd760a3e9fd6b648f1df64c5c33348661bcfb10940a732324cb83`. These artifacts are ignored and not committed. E0 remains deployed; Stone is unchanged. Cyst cohort data will be removed from the remote runtime after the local verification, before Tumor upload.

The remote `/content/cyst_dataset/` and `/content/cyst_dataset.zip` were removed after download verification; the remote Cyst run/checkpoint remains for now. Tumor-only archive SHA-256 is `a07d4234b9892635edcf1eede45d8af62717dbd5813cedd26a0e4489c75f1f18` (87,873,470 bytes). It was uploaded and extracted only after confirming the Cyst dataset path was absent. Remote inspection verified exactly 650 train / 25 validation / 25 experiment-test Tumor rows and all corresponding files. Tumor training has not yet started.

The first Tumor run failed on a training PNG encoded as class IDs `{0, 2}`. No full epoch completed and no validation or experiment-test row was read. The trainer now accepts only explicit binary encodings: `{0, class_id}`, `{0, 1}` binary, or `{0, 255}` grayscale; foreground is selected by the known class ID for indexed masks. A local regression probe on the failing Tumor training mask confirmed 7,898 foreground pixels survive decoding. `py_compile` passed. The remote trainer will be updated before retrying in a new output directory.

### Tumor T4 result

The corrected Tumor run completed five epochs, with 2,000 presentations/epoch (500 updates/epoch, 2,500 total), 512 px, batch 4, and AMP in 531.1 seconds. Loss decreased from 0.1944 to 0.1483. Validation Dice peaked at **0.3800 at epoch 1** (IoU 0.3429, precision 0.4041, sensitivity 0.4210; 25 images). The untrained E0-initialized Tumor-vs-background control scored **0.4320** validation Dice (IoU 0.4163, precision 0.4643, sensitivity 0.4729), so the trained candidate is lower by about 0.052 Dice on validation.

The epoch-1 validation-selected candidate was scored once on the new experiment-test set: Dice **0.7474**, IoU 0.6877, precision 0.7196, sensitivity 0.8007 (25 images). Group bootstrap (2,000 draws, seed 271828) gives 95% mean-Dice intervals `[0.1824, 0.5788]` across 20 validation groups and `[0.5234, 0.9195]` across only 7 experiment-test groups. The experiment-test source mix is heavily E0-derived (17/25 `E0_prior`) while validation contains only 8/25 `E0_prior` and 10/25 BiomedParse+SAM. Thus the unusually high test agreement is strongly confounded by pseudo-reference source mix; it does not establish generalization or refute the lower validation result. No E0 test score was run, and no model or threshold was selected using test metrics.

The checkpoint downloaded and hash-verified locally at `outputs/cyst_tumor_retrain_v3/tumor_results/best_checkpoint.pt`, SHA-256 `27633a073d27606e76ba792f77ad8aad5141cb91eaa6f1969728545a007f82b6`. The result bundle SHA-256 is `8be6c37ad9261347fe3cf53620257d259941e3ca674efd55fc38cbdf3205ecf9`. These remain ignored local artifacts. The new Cyst and Tumor models are experimental; both scored below their E0-derived controls on validation. E0 remains deployed, and the KSSD Stone model is unchanged.

Paired validation-only E0 controls were recomputed locally from the preserved E0 weights on the same new validation rows (no experiment-test rows used): Cyst E0 binary control Dice 0.2459 vs trained 0.2050, paired duplicate-group bootstrap delta `-0.0409`, 95% CI `[-0.1449, +0.0438]` (25 groups); Tumor E0 control 0.4320 vs trained 0.3800, delta `-0.0255`, 95% CI `[-0.1348, +0.0664]` (20 groups). Neither candidate demonstrates validation improvement. The high Tumor experiment-test agreement must not be used to override this, especially with only 7 filename-derived groups and 17/25 E0-prior references.

After both result bundles were downloaded and verified, remote Cyst and Tumor dataset folders/archives were removed. The Colab T4 session was stopped and confirmed stopped. Local checkpoints and evidence bundles remain ignored under `outputs/cyst_tumor_retrain_v3/`; none are staged. No candidate was installed into the application or deployed.
