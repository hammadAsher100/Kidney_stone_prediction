# Predicted-region research protocol

Starting revision 4d9d611 on codex/segmentation-localization. All references are automated and unverified. No test data. No deployment changes during development.

1. **Cyst localization first.** Earlier E0 misses are predominantly disjoint. A spatially normalized heatmap trained on component centers and box sizes should spend its capacity on location before boundary detail. Use frozen ImageNet ResNet18 features and a small trainable detection head on CPU. Predict one box per routed image and also measure top-three recall. Train an independent native-grid pixel classifier on jittered training boxes. Compare the same classifier on predicted and diagnostic reference boxes. Poor top-three recall with good oracle overlap indicates a proposal bottleneck. Low oracle Dice indicates the second stage or targets also limit performance.
2. **Stone detection at original resolution.** Tiny targets suffered at increased model input scale. Rank native intensity candidates using box supervision, then segment locally. Evaluate on linked training folds. Failure includes missed small references or additional false positives without a corresponding gain in overlap.
3. **Source drift.** Earlier Cyst performance varied strongly by annotation source. Compare size, shape, contrast, coordinates and localization by source and group. These differences are descriptive. Without medical labels they cannot establish label correctness.

Use only high-tier cases of each class. Merge frozen and near-duplicate links before splitting. Evaluate model predictions out of fold, with separate training-only early stopping for neural models. Compare E0 on the same images, distinguishing groups connected to its original training cohort. Its measurements on those groups may be optimistic. Use seed 42. Target modest CPU runs on cached features and small native patches. GPU escalation requires evidence of promising localization limited by training capacity. BiomedParse contributed pseudo labels and the kidney prompt often conflicts with them. Reusing its outputs as localization supervision would risk circularity. Do not assume volumetric models accept rendered 2D inputs.

**Selection policy before fitting.** Use one frozen validation pass per primary specialist with all other classifier routes unchanged. Include failed arms as diagnostics. Do not select thresholds, architectures or retrain from these outcomes. Require positive development Dice change across groups including previously unseen groups, no loss of detections or precision, and no increase in false regions or Normal foreground. Validation must support the direction with a positive paired 95% interval for mean Dice change. Never use a reference box or reference class for an operational prediction. Retain E0 if these requirements fail. If proposals fail, test an independent localization hypothesis on training data only before considering further compute.

## Training-group evidence

We tested both primary hypotheses on CPU. The transfer subset excludes linked groups represented in round one of the original training annotations. It is still development data. The comparison fixes the specialist route in development, including the cached Stone baseline. Only the separate validation replay evaluates routing errors. Groups combine split and near-duplicate links. They cannot establish patient independence. Each interval resamples paired groups 10,000 times with seed 42, retaining image weighting. This describes variation among observed groups, excluding uncertainty from retraining or reference errors.

| Training subset | Images / groups | E0 Dice | Proposed Dice | Paired change 95% interval | Diagnostic Dice | Groups better / worse |
|---|---:|---:|---:|---:|---:|---:|
| Cyst | 200 / 164 | .13764 | .09584 | −.08333 to +.00012 | .80916 | 31 / 41 |
| Cyst transfer | 92 / 92 | .03673 | .08752 | +.01518 to +.09135 | .81883 | 21 / 8 |
| Stone | 322 / 128 | .28082 | .33838 | +.00903 to +.11230 | .48795 | 63 / 25 |
| Stone transfer | 117 / 78 | .16114 | .30695 | +.07675 to +.22691 | .43840 | 38 / 8 |

### Cyst

The 32 × 32 center density head regresses offsets and log box dimensions from frozen ResNet18 layers 2 and 3. AdamW used a cosine schedule from .002, batches of eight, group sampling and horizontal feature flips. Across four outer folds, inner monitor losses were lowest at epochs 10, 5, 6 and 3. Nine more epochs per fold reduced training loss while monitor loss rose in every fold. Total training took 780 updates and 126 seconds including feature extraction. Only fold 0 improved overall Dice. More updates alone appear unlikely to help. The candidate uses a 48-tree pixel classifier trained on jittered boxes. Giving it exact component boxes at scoring time strongly constrains both size and position, so the diagnostic score overstates how well the classifier can recover boundaries unaided.

The top prediction matched at least one box at IoU ≥ .1 in 43/200 images and at .5 in 8/200. Three proposals covered 68/200 at .1. Only one of the 43 loose matches produced no foreground overlap after refinement. Detection fell from 60 to 50 images. Pixel precision increased from .218 to .293 while false pixels rose from 84,617 to 129,327. Disconnected false components fell from 372 to 350.

| Annotation source | Images / groups | Median pixels | Gray contrast | Boundary fraction | Median center x,y | Top 1 / 3 hits at .1 | E0 / predicted / diagnostic Dice |
|---|---:|---:|---:|---:|---|---|---|
| BiomedParse | 62 / 54 | 342 | +13.75 | .176 | .478,.518 | 22 / 32 | .387 / .164 / .834 |
| BiomedParse + SAM | 90 / 81 | 75.5 | −6 | .404 | .338,.475 | 9 / 18 | .030 / .041 / .787 |
| Recovery | 6 / 6 | 22.5 | +15 | .690 | .346,.617 | 0 / 0 | 0 / 0 / .753 |
| Legacy visual-inspection | 42 / 42 | 5,387.5 | +2.25 | .044 | .712,.547 | 12 / 18 | .019 / .127 / .828 |

The 203 regions use eight-connectivity. Contrast subtracts the surrounding five-pixel ring median from the foreground median in rendered gray levels. Boundary fraction measures the share lost to a one-pixel erosion for analysis only. Group counts overlap across sources. Source, scale, contrast, location and E0 exposure vary together. The experiment identifies a localization problem and source dependence but cannot isolate annotation error, representation mismatch or sample scarcity as the cause.

### Stone

A 64-tree ranker scores up to 96 bright native components by predicted box IoU. A 48-tree classifier labels pixels in a five-pixel padded patch and retains regions touching the seed. No resizing or erosion. Five-fold training and final fit took 237 seconds. At box IoU .1 / .5, top-one hits were 140 / 113, top-five 178 / 150 and all candidates 203 / 167. The diagnostic arm selects the best available seed using the reference, including poor seeds when all fail. All 140 loose matches retained overlap. Proposal coverage and ranking both limit performance.

Dice improved in four of five folds and small-mask Dice rose from .11220 to .19002 on 41 images with fewer than 20 foreground pixels. Detections fell from 149 to 145, pixel precision fell from .439 to .273 and false pixels increased from 15,582 to 21,374 despite false components falling from 203 to 199. Even on transfer groups, 50 versus 39 detections cost 8,340 versus 2,686 false pixels. The ranker must pick a proposal whenever one exists, even when all are poor.

## Independent training-only localization check

If similar anatomy provides a stronger location cue than the heatmap, transferring regions from other folds should recover additional boxes. We ranked training donors by whole-frame normalized correlation at 256 × 256, used distinct groups and aligned the largest donor box with local template matching. This uses donor labels only. At IoU .1 / .5, nearest-donor hits increased from 64 / 40 before alignment to 65 / 44 after alignment. Three donors reached 91 / 59. Using the same fold-trained pixel stage with the first aligned box gave Dice .21470, 69 detections, precision .426 and 146,968 false pixels. Excluding donors with correlation ≥ .90 reduced Dice to .14082 and detections to 54.

| Maximum out-of-fold correlation | Images | E0 Dice | Heatmap Dice | Retrieval Dice |
|---|---:|---:|---:|---:|
| ≥ .90 | 71 | .14551 | .16156 | .43425 |
| < .90 | 129 | .13331 | .05967 | .09387 |
| ≥ .90, transfer only | 43 | .07444 | .17200 | .48708 |
| < .90, transfer only | 49 | .00364 | .01339 | .06751 |

This exploratory split measures image similarity, which can reflect framing or background as well as anatomy. It does not establish shared patients. On less similar images, the heatmap change interval was −.12691 to −.02341 overall and −.00180 to +.02795 for transfer. Retrieval also regressed overall on those 129 images and produced 20 detections versus 29 for E0. No retrieval variant went to validation.

## Frozen classifier-routed comparison

The classifier and E0 replay matched all archived predictions across 79 images in 73 groups. One Stone routed to Cyst. Each arm changed one predicted route only. The Cyst arm averaged four heads and used an all-training pixel model. Stone used the final all-training ranker and pixel model. This differs from the single-fold development fits. Joint absence is skipped per class. Latency includes classification and inference on a shared CPU under concurrent load, excluding model loading and file I/O. These timings are descriptive.

| Arm | Mean Dice / IoU | Paired mean Dice change 95% interval | Cyst / Tumor / Stone Dice | Small Stone Dice (9) | Normal FP pixels | Mean ms |
|---|---|---|---|---:|---:|---:|
| E0 | .30565 / .25591 | reference | .11996 / .38758 / .40943 | .35146 | 0 | 1391 |
| Cyst | .33653 / .28116 | +.00293 to +.06843 | .21258 / .38758 / .40943 | .35146 | 0 | 899 |
| Stone | .29351 / .24956 | −.05828 to +.02699 | .11996 / .38758 / .37299 | .37661 | 0 | 1161 |

| Channel | IoU | Pixel precision | Images detected | False components / pixels |
|---|---:|---:|---:|---:|
| Cyst baseline | .09668 | .06917 | 5/19 | 51 / 9,918 |
| Cyst specialist | .17244 | .13576 | 8/19 | 22 / 9,816 |
| Tumor unchanged | .34056 | .67553 | 11/23 | 11 / 45,152 |
| Stone baseline | .33048 | .58690 | 14/22 | 9 / 454 |
| Stone specialist | .31143 | .19184 | 11/22 | 10 / 990 |

At IoU .1 / .5, Cyst matched 7 / 3 of 19 lesions from 20 top boxes, precision .35 / .15, false boxes per image .165 / .215. Top three covered 8 / 4 images. Stone matched 11 of 23 lesions at either threshold from 21 top boxes, precision .524 and .127 false boxes per image. Five proposals covered 14 images. Every loose top match retained some mask overlap. Stone improved seven images and worsened seven.

**Decision — retain E0.** Cyst improved six images and worsened three. The largest gain supplied 48.3% of net improvement and the strongest three groups supplied 92.4%. As an influence diagnostic, removing the largest raised concern because the paired interval then spanned −.00050 to +.03892. Removing three gave −.00450 to +.01050. These post hoc exclusions are sensitivity checks only. The original positive interval does not cover historical model selection, training variability or missing patient identifiers. Development regressions independently fail the frozen policy. All scores measure agreement with unverified automated references. No clinical accuracy follows.

## Reproduction and checkpoint selection

Run the following in order using the existing private artifacts and project environment. Use only trusted local joblib files. Fold checkpoints resume automatically with a matching signature. The validation script verifies model hashes before inference. Keep its output for analysis without repeating selection.

```powershell
python scripts/cyst_regions.py
python scripts/cyst_heatmap.py
python scripts/cyst_masks.py
python scripts/stone_proposals.py
python scripts/region_development.py
python scripts/cyst_retrieval.py
python scripts/region_validation.py
python scripts/region_sensitivity.py
python -m pytest -q
# With the app on port 8594
python scripts/browser_research_smoke.py
python scripts/check_gallery.py
```

Local outputs live under `outputs/cyst_regions` and `outputs/stone_proposals` (fold histories, case metrics, paired summaries, model files and SHA256 records) and `outputs/region_validation` (native predictions, boxes.csv, paired.csv, validation.json and sensitivity.json). Production remains `outputs/segmentation/20261208T073431022404/best_checkpoint.pt`, SHA256 `34f4fb35079776ec03c23a4be42d8b5a98594a01e352ecd2a26745ed153146a0`.

No Colab resources were provisioned. Frozen 2D features used about 150 MiB of half-precision cache with full-precision head training. The training curves and similarity dependence argue against spending more compute on the same representation. [MedSAM](https://github.com/bowang-lab/MedSAM) supports box-prompted 2D segmentation, which still requires reliable proposals and a separate checkpoint and license review. [BiomedParse](https://huggingface.co/microsoft/BiomedParse) has noncommercial share-alike terms and already contributed many labels. Reuse could favor agreement with its own masks. Neither was benchmarked as a new encoder. Prioritize independent patient-linked evaluation, more varied Cyst localization supervision and a Stone ranker trained to reject frames with no suitable seed before another GPU run.
