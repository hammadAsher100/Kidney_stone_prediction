# Cyst candidate search

Starting at 98b7ea4. Development only. Retain E0 and leave validation closed unless a new method improves top-one localization and Dice over the heatmap on both the full and less-similar subsets, improves Dice over E0 with a positive paired group interval, and preserves sensitivity, precision and false components. The less-similar subset uses the prior whole-frame training correlation cutoff of .90. No tuning on validation.

**Hypothesis.** The heatmap regresses one size per center on a coarse grid. The differently sized and opposite-contrast source masks suggest that connected regions stable across intensity thresholds could give better box coverage. Generate both polarities independently of the heatmap. Learn a group-weighted overlap ranker using texture, context, geometry and negative regions, including Normal controls. Test whether better coverage survives top-one ranking. Use the same jitter-trained fold pixel model. As a diagnostic, union the top three predicted masks to measure the cost of extra coverage. No quota changes or automatic corrections.

**Measurement.** Compare the first 1, 3 and 5 proposals, all available candidates and equal false-proposal budgets. Use IoU .1 for coarse localization and .5 for accurate boxes. Match greedily in rank order without counting a reference twice. Count failure modes per positive image, separately flag reference concerns. Include 64 training Normal controls from distinct groups outside all Cyst groups, 16 per fold. Use actual classifier routing for pipeline comparisons. Evaluate diagnostic forced proposals separately. Fixed four folds, no new GPU training. Stop if the new ranker fails the development checks.

## Detector diagnosis

The old model takes a 256-square view, predicts a normalized density on a 32-square grid and regresses local offsets and log dimensions. It receives positive images only. The soft target spreads mass around each center, giving small regions little spatial support. Multiple sizes compete for the same prediction at one location. The frozen features, rendered contrast, square resizing, regression objective and sample count are confounded. The earlier loss curves in [the two-stage study](TWO_STAGE.md) show worsening inner-group loss after epochs 3–10 despite continuing training improvement. These observations support testing a different representation and explicit negative supervision. They cannot establish that more capacity or a different loss would fix the problem.

Replaying all eight-neighborhood local maxima exactly reproduced all 200 archived top-three lists and top-one mask scores. At IoU ≥ .1, top 1 / 3 / 5 / all peaks covered **43 / 68 / 78 / 83 images**. At .5 they covered **8 / 11 / 12 / 12**. Among the 117 images with no loose match, only nine had any decoded box center inside a reference box and four had their first center inside. Fixing the size prediction alone would leave most centers misplaced. Perfect ranking at fixed boxes could rescue at most four additional images at .5.

| Annotation method | Images | No peak at .1 | Median reference area (pixels) |
|---|---:|---:|---:|
| BiomedParse | 62 | 25 | 342 |
| BiomedParse + SAM | 90 | 69 | 75.5 |
| Recovery | 6 | 6 | 22.5 |
| Legacy visual-inspection | 42 | 17 | 5,387.5 |

Source differences persist before the decoder. A missing peak is especially common with the small, darker BiomedParse + SAM targets. Both size and appearance vary by source. The experiment cannot identify a systematic medical labeling error.

### Reference reliability and review

The [review sheet](outputs/cyst_review/pairs.png) displays paired training frames, original masks and predicted boxes. Of 44 within-group pairs in 29 multi-image groups, 17 from 17 groups passed image similarity checks (NCC ≥ .90). A small image-only translation was accepted for one pair. Nine pairs had zero overlap and 11 had Dice below .1, including six of seven cross-source pairs and five of ten same-source pairs. The remaining 27 pairs lacked sufficient image similarity for this comparison. In 03457 and 03458 the rendered frames correlate at .982, yet the two reference centroids are 265 pixels apart. Distinct slices can legitimately differ.

Reference uncertainty overlaps the four detector outcomes. Flag the 22 images in low-overlap pairs separately to avoid attributing an unknown number of misses to label errors. Keep all rows in the primary analysis. The [ranked queue](outputs/cyst_review/queue.csv) also marks weak contrast, tiny regions and joint misses. These signals prioritize review and confer no medical status.

The smallest useful follow-up for resolving these disagreements is an independent blinded indication of lesion presence, laterality and a point per visible lesion on the 11 discordant pairs, with an uncertain option. Include an approximate extent or box to evaluate IoU. Begin with 00463/00465 and 03457/03458. Review the original frames before revealing proposals. Record decisions separately with provenance. Estimating generalization additionally requires an independent sample of unfamiliar cases and negatives with patient or study links, including examples from each source. A selected disagreement queue alone cannot estimate accuracy.

## Alternative detector

Maximally stable extremal regions (MSER) search the native grayscale image for stable dark and bright regions. Each distinct box receives features describing position, dimensions, intensity, local variation, neighboring patches and multiscale contrast. A 48-tree ExtraTrees regressor learns the best continuous training-box IoU with per-group weighting, enriched overlap examples and sampled background. Nonmaximum suppression removes overlaps ≥ .4 after each choice. No reference coordinates enter proposal generation, ranking or pixel inference. The training-only labels supervise ranking and the unchanged jittered pixel classifier. Across 264 frames the method generated 238,073 raw candidates, making raw coverage alone a poor performance measure.

## Results and decision

**Retain E0.** The new representation improved raw coverage, especially at strict IoU. Ranking lost most of that gain. The primary top-one detector and end-to-end results failed the development gates. No new validation selection, sealed-set evaluation, Colab allocation, application change or label modification followed.

### Failure attribution

The categories are mutually exclusive in table order. A successful image requires both a top box at IoU ≥ .5 and mask Dice ≥ .5. All outcomes measure agreement with automatic references. A correct box is rare enough that zero failures after accurate localization does not establish decoder reliability.

| Outcome on 200 images | Heatmap | MSER |
|---|---:|---:|
| No candidate reaches .1, including before suppression | 117 | 103 |
| Candidate reaches .1 but first choice misses | 40 | 71 |
| First choice reaches .1 but falls below .5 | 35 | 17 |
| First choice reaches .5 but mask Dice falls below .5 | 0 | 0 |
| Meets both criteria | 8 | 9 |

MSER produced at least one accurate box in 31 images versus 12 for the heatmap. Only 9 and 8 respectively ranked first. Of the 22 images flagged for linked disagreement, each detector had three loose top-one matches. In the other 178 images the heatmap achieved 40 and MSER 23. The observed disagreements alone cannot explain the gap.

### Ranked proposal quality

Coverage below counts one-to-one matches to 203 reference components across 200 positive images. Precision divides matches by proposals emitted. Reciprocal rank uses zero for misses through rank five. Top-one mean IoU includes misses.

| Detector and IoU | Recall at 1 / 3 / 5 (%) | Precision at 1 / 3 / 5 (%) | False proposals per image at 1 / 3 / 5 | Mean reciprocal rank |
|---|---|---|---|---:|
| Heatmap .1 | 21.2 / 33.5 / 38.4 | 21.5 / 11.3 / 7.8 | .785 / 2.660 / 4.610 | .283 |
| MSER .1 | 12.8 / 22.2 / 25.6 | 13.0 / 7.5 / 5.2 | .870 / 2.775 / 4.740 | .182 |
| Heatmap .5 | 3.9 / 5.4 / 5.9 | 4.0 / 1.8 / 1.2 | .960 / 2.945 / 4.940 | .048 |
| MSER .5 | 4.4 / 6.4 / 6.4 | 4.5 / 2.2 / 1.3 | .955 / 2.935 / 4.935 | .055 |

Mean top-one IoU fell from .0780 to .0586. Across all 264 frames including forced Normal controls, at budgets of 0.5 / 1 / 2 false proposals per image, loose recall was 11.3 / 14.8 / 25.1% for heatmaps and 11.3 / 16.3 / 20.7% for MSER. Strict recall was 1.5 / 3.0 / 3.4% and 4.4 / 5.4 / 5.9% respectively. These are descriptive pooled top-five score sweeps with ties kept together. Scores may vary by fold. No threshold was selected.

### Generalization

| Cyst images | n | E0 Dice | Heatmap Dice | MSER Dice | Heatmap / MSER first hits at .1 |
|---|---:|---:|---:|---:|---:|
| All | 200 | .1376 | .0958 | .0668 | 43 / 26 |
| Less similar | 129 | .1333 | .0597 | .0509 | 18 / 10 |
| Outside round-one linked groups | 92 | .0367 | .0875 | .0757 | 19 / 16 |
| BiomedParse | 62 | .3866 | .1641 | .0863 | 22 / 8 |
| BiomedParse + SAM | 90 | .0304 | .0405 | .0440 | 9 / 6 |
| Recovery | 6 | 0 | 0 | 0 | 0 / 0 |
| Legacy visual-inspection | 42 | .0195 | .1273 | .0964 | 12 / 12 |

MSER lost Dice to the heatmap in three of four folds. Paired 95% intervals from 10,000 linked-group bootstrap samples (seed 42, image weighting) were −.0652 to +.0071 for Dice change against the heatmap and −.1531 to −.0201 for change in loose top-one image hit rate. Against E0, 27 of 164 groups improved and 44 worsened, with Dice change interval −.1162 to −.0257. On the 108 less-similar groups, 11 improved and 22 worsened, interval −.1369 to −.0317. E0 and the classifier can have prior exposure to development images. These are conditional comparisons using fixed models and imperfect group links, without patient IDs.

### Full pipeline on development controls

The actual classifier routed all 200 Cysts correctly and one of 64 Normal controls to Cyst. The other 63 bypassed segmentation. With forced detection each detector returned five proposals per Normal image and top-one masks totaled 18,617 heatmap and 55,104 MSER pixels. The table uses actual routing. Cyst channel scoring skips joint absence, so a false mask on the misrouted image adds a zero Dice observation. Component and pixel counts include Normal errors.

| Route | Cyst channel Dice | Detected / 200 | Pixel precision | False components | False pixels | Normal FP pixels | Macro Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | .13764 | 60 | .218 | 372 | 84,617 | 0 | .35519 |
| Heatmap first | .09537 | 50 | .293 | 351 | 129,679 | 352 | .34110 |
| Heatmap union of three | .09177 | 81 | .196 | 860 | 350,442 | 2,295 | .33990 |
| MSER first | .06648 | 37 | .042 | 1,411 | 1,083,301 | 830 | .33147 |
| MSER union of three | .06041 | 72 | .041 | 3,822 | 2,961,354 | 28,097 | .32945 |

Macro Dice averages these Cyst scores with unchanged Tumor (.67913) and Stone (.24881) scores from 16 separate high-tier training controls per class, all routed correctly. This small development comparison cannot be compared directly with E0's .30565 frozen validation result. On 16 matched Cysts, mean classification plus inference time was 1,355 ms for E0, 649 ms for the heatmap and 490 ms for MSER. Timings combine recorded stages under varying concurrent CPU load and exclude disk access and model loading.

**Conclusion.** Candidate scarcity dominates the original detector. Native intensity regions modestly improve accurate-box availability but introduce distractors and greatly increase foreground errors. Combining regions without stronger selection is unsafe for this objective. No tested alternative established reliable generalization. This result cannot rule out a better detector on the same data. Before spending more compute, establish whether the disputed target locations are observable and reproducible across unfamiliar cases.

## Reproduction

Use the existing project environment and private training artifacts from [TWO_STAGE.md](TWO_STAGE.md). Run in this order from the repository root.

```powershell
python scripts/cyst_review.py
python scripts/cyst_peak_replay.py
python scripts/cyst_search.py
python scripts/cyst_controls.py
python scripts/cyst_search_report.py
python -m pytest -q
# Running application on port 8594
python scripts/browser_research_smoke.py
python scripts/check_gallery.py
```

The [local report](outputs/cyst_search/report.json) includes per-source, fold, transfer and false-budget tables. In the same directory, peaks.json stores proposal lists, controls.json stores routed control results, and fold0–3 JSON files contain per-image results and verified hashes for the four private ranker and pixel checkpoints. Only load trusted local joblib files. Fold 1 resumed from its saved fit after the unexpected Normal routing exposed a baseline assumption. The corrected evaluator explicitly replays E0 in that case. The complete suite passed 187 tests. Browser checks covered an actual training upload, classification, segmentation, PNG and JSON exports, charts, all pages, mobile navigation and eight examples in three modes.
