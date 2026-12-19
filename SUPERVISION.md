# Cyst supervision intervention

Starting commit 7dfabcd2e7c3b69db04e2b24eae75dfa8517f2f0. Only linked training folds are used. No validation tuning. Preserve E0, all source labels and the sealed partition.

**Primary contrast.** If inconsistent localization supervision materially harms generalization, reducing the loss contribution of the 22 discordant examples to one quarter should outperform both the original heatmap and a matched placebo. In each outer fold use only fitting groups to choose placebo groups by annotation method and log mask area. Keep every image, sampling sequence, flip, dropout seed, inner split, architecture, optimizer and original best epoch fixed. Replay unweighted first and require matching model outputs. No extra epochs. Evaluate on all held-out images including discordant cases and separately on less-similar images. This tests a specific quality signal, without inferring that either side of a discordant pair is wrong.

**Spatial context contrast.** For MSER candidates already scored by the native ranker, test whether the independent held-out heatmap can demote convincing structures in unlikely locations. Multiply native scores by a fixed spatial support factor from the original heatmap. Also test a generator combining the two existing candidate pools with round-robin selection and overlap suppression, heatmap first. This isolates complementary coverage without fitting on evaluation predictions. Compare first, three and five proposals, one-to-one recall at IoU .1 and .5 and fixed empirical false-proposal budgets. Do not select operating thresholds.

Use the same predicted classifier routes and held-out pixel models as the previous study. The primary end point is paired Cyst Dice. Require better held-out localization, improvement across groups including less-similar cases and positive Dice intervals against E0 without losing sensitivity, precision or increasing false regions or Normal foreground before further evaluation. Use seed 42. Stop if these requirements fail.

## What the disagreements show

[Paired frames](outputs/cyst_reference_pack/locations.png) show the existing contours in teal and enlarged location boxes in amber. The 11 low-overlap pairs have matching within-pair image dimensions. Image-only phase correlation accepted a one-pixel translation for 03323/03328 and no shift elsewhere. Every direct NCC exceeded the best horizontal, vertical or combined flip (maximum flipped NCC .76). This weakens a simple orientation or translation explanation. No DICOM slice position, patient linkage or acquisition geometry was established. Global similarity can reflect framing. Local normalized correlations below compare the two rendered images around each mask centroid in up to 81 × 81 pixels after registration. They cannot determine what is a lesion.

| Training pair | Local NCC at A / B | Center gap, px | Observed disagreement and review question |
|---|---|---:|---|
| 03592 / 03593 | .97 / .92 | 372 | Same pipeline, 9 and 20 pixels. An abdominal mark moves to the lower frame near the leg. Check whether either point belongs to the intended structure. |
| 03457 / 03458 | .96 / .67 | 265 | Different sources pick a small upper-left region and a large rounded region on the opposite side. Check target identity and whether both are visible in each slice. |
| 01683 / 01684 | .90 / .92 | 107 | BiomedParse picks two vertically separated locations despite similar local views. Check competing structures. |
| 00490 / 00492 | .96 / .94 | 25 | The two sources select nearby small and elongated regions. Check boundary extent and center separately. |
| 02355 / 02359 | .93 / .88 | 81 | Same source changes from a small central structure to a much larger lateral one. Check which target was intended. |
| 02761 / 02764 | .84 / .70 | 74 | Different sources, nearly fortyfold area ratio and appreciable local image change. Slice variation remains plausible. |
| 01558 / 01580 | .93 / .93 | 4 | Tiny 14 and 53 pixel masks. Severe Dice loss despite nearby centers is weak evidence of a localization error. |
| 02841 / 02844 | .96 / .96 | 113 | Lateral speck versus central rounded structure. Local image similarity at both positions makes target switching plausible. |
| 03323 / 03328 | .80 / .87 | 225 | Two small marks near different image edges remain disjoint after the shift. Confirm visibility and whether either is truncated. |
| 01261 / 01262 | .97 / .93 | 185 | Two large contours versus one peripheral mark. A pooled centroid can fall between components. Verify lesion count separately. |
| 00463 / 00465 | .77 / .94 | 125 | Same method, 7 and 11 pixel marks, appreciable change near the first point. Check visibility before attributing a center error. |

Six pairs cross methods. The same-method disagreements show that method identity alone cannot identify trustworthy cases. [Measurements](outputs/cyst_reference_pack/locations.json) retain both sources, locations, dimensions, pixel counts and local differences.

## Independent review packet

[Blind archive](outputs/cyst_reference_pack/blind_review.zip) contains 42 native training JPEGs under neutral IDs, instructions and a CSV template. No qualified independent reviews were supplied. All records remain unreviewed. Only the archive is for a first read. The private [key](outputs/cyst_reference_pack/key.json) maps IDs to hashes, groups, reasons and sources. Nine [comparison sheets](outputs/cyst_reference_pack/comparison1.png) show the 34 historical cases after a blind read, with original, teal reference contour, heatmap and native proposals (cyan first, orange alternatives). These include the 22 discordant images, four loose misses, four native ranking failures and four Normal controls including the classifier error. Sampling prioritizes low similarity.

Eight further Cyst-class frames are reserved solely for future reviewed evaluation. Selection excludes balanced-cohort links and original round-one groups, plus direct audited cross-partition or development matches. These cases never entered the interventions. They are still training-partition images, with unknown prior exposure to other workflows and no guarantee of patient independence. This small positive-class reserve cannot estimate specificity. The Normal controls remain development cases. A reliable independent comparison would need unseen negatives and patient-linked sampling.

A qualified reviewer can record presence, uncertainty, one point per visible target and extent notes. Save supplied responses separately and run `python scripts/cyst_release.py responses.csv v1`. It checks case hashes, dimensions, attribution, dates and point bounds, preserving historical and reserve responses in separate files under a new version directory. It cannot verify credentials. These point records never overwrite masks or automatically enter training. Reliable box or boundary evaluation would also require independent extents or contours.

## Controlled results

**Retain E0.** Loss reweighting did not demonstrate a specific benefit from flagging discordant references. The effect is consistent with ordinary sensitivity to which groups receive less weight. This finding cannot establish that labels are sound, or rule out an effect of correcting verified errors. No GPU, validation refitting or sealed test access was needed.

All four original heads reproduced exactly (maximum absolute parameter error 0). Folds stopped at the original best epochs 10, 5, 6 and 3 with 13 updates per epoch. Each arm used the same frozen features, group draws and native pixel decoder, including the same decoder training labels. Only the detector loss changed. The affected training counts were 14/12/14/14 images versus 16/10/15/15 placebo images. Matching was by fitting group with approximate source and size matching. Different numbers of members and the one-sample-per-group draw limit exact balance. No disputed targets were removed from evaluation.

| Method | Positive Cyst Dice | Less similar (129) | Transfer (92) | Cyst detections / 200 | Routed macro Dice | Cyst pixel precision | False components | Normal FP pixels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | .13764 | .13331 | .03673 | 60 | .35519 | .218 | 372 | 0 |
| Original heatmap | .09584 | .05967 | .08752 | 50 | .34110 | .293 | 351 | 352 |
| Native MSER | .06681 | .05085 | .07566 | 37 | .33147 | .042 | 1,411 | 830 |
| Interleaved proposals | .09584 | .05967 | .08752 | 50 | .34110 | .293 | 351 | 352 |
| Context ranker | .07191 | .05147 | .07045 | 45 | .33316 | .061 | 1,197 | 7,070 |
| Discordant weight .25 | .10151 | .05874 | .09172 | 54 | .34298 | .268 | 376 | 328 |
| Matched placebo .25 | .10415 | .05611 | .09942 | 54 | .34386 | .356 | 240 | 713 |

These are training-development measurements. Macro Dice includes the same 16 Tumor and 16 Stone controls and 64 Normal controls as [CYST_SEARCH.md](CYST_SEARCH.md). Replay used actual cached classifier predictions, with one Normal frame routed to Cyst. Positive-only Cyst Dice excludes that extra false mask. Only predicted regions were segmented. The frozen validation mean for E0 remains .30565. Training results can include E0 exposure and should not be compared directly with validation.

Paired 95% percentile intervals resample linked groups 10,000 times with image weighting. Discordant weighting versus placebo improved 27 groups and worsened 29 of 164. The mean Dice difference was −.00264 (−.01971 to +.01388). Against original heatmaps, the mean change was +.00567 (−.00777 to +.01932). On 108 less-similar groups the difference versus E0 was −.07457 (−.12747 to −.02499). The less-similar cutoff is a maximum cross-fold correlation below .90. The transfer subset excludes original round-one links. These conditional intervals omit retraining variability, uncertain patient links and reference error.

### Coverage and ranking

The following are one-to-one matches among 203 automatic components. Columns give hits at ranks 1 / 3 / 5. The last two columns give strict recall after sweeping scores over all 264 forced frames, holding tied scores together. These sweeps describe coverage without tuning a deployment threshold.

| Generator | IoU ≥ .1 | IoU ≥ .5 | Strict false proposals per frame at rank 1 | Strict recall at 1 / 2 false proposals per frame |
|---|---|---|---:|---:|
| Heatmap | 43 / 68 / 78 | 8 / 11 / 12 | .970 | 3.0% / 3.4% |
| Native | 26 / 45 / 52 | 9 / 13 / 13 | .966 | 5.4% / 5.9% |
| Interleaved | 43 / 71 / 81 | 8 / 18 / 21 | .970 | 3.9% / 7.4% |
| Context | 28 / 44 / 53 | 9 / 14 / 15 | .966 | 5.9% / 6.4% |
| Discordant | 47 / 68 / 81 | 10 / 13 / 14 | .962 | 3.4% / 4.9% |
| Placebo | 44 / 70 / 77 | 13 / 15 / 15 | .951 | 4.4% / 5.4% |

Interleaving suppresses boxes at IoU ≥ .4 and scores by reciprocal rank. Its ties make low-budget comparisons coarse. It always retains the first heatmap box, so its extra coverage has no effect on first-choice segmentation. A five-box list covers only 21 of 203 components at .5 and is unsuitable for automatic acceptance.

For the 31 frames with a native box reaching .5 IoU, the highest-scored matching candidate beat the highest-scored distractor (IoU below .1) on just 10. Median native scores were .057 versus .152. The matching boxes were smaller (550 versus 1,378 pixels), with similar mean brightness (48.4 versus 52.8 gray levels) and lower intensity spread (32.9 versus 40.0). In the [largest ranking errors](outputs/cyst_supervision/rank_errors.png), competing regions include midline structures near the spine in 02841 and 01278. The contrast is with automatic labels, so an unmatched structure cannot be assumed medically negative.

The context multiplier uses the maximum relative likelihood of the first five heatmap peaks times Gaussian proximity, with half-box scales floored at one grid cell and a .1 minimum multiplier. Median support favored matching boxes (.170 versus .106) but pairwise wins stayed at 10/31. Relative to native ranking, Dice change was +.00510 (−.01088 to +.01995) with a large Normal regression. No further training was justified. Better ranking must discriminate between competing locations on unfamiliar frames. A genuinely independent point at each disputed target would resolve more ambiguity than another threshold sweep.

## Reproduction and verification

Use the existing private [candidate search](CYST_SEARCH.md) outputs and project environment. Run from the repository root.

```powershell
python scripts/cyst_supervision.py
python scripts/cyst_intervention.py
python scripts/cyst_supervision_report.py
python scripts/cyst_reference_pack.py
python scripts/cyst_pair_evidence.py
python scripts/cyst_rank_sheet.py
python -m pytest -q
# With Streamlit running locally on port 8594
python scripts/browser_research_smoke.py
python scripts/check_gallery.py
```

[Results](outputs/cyst_supervision/report.json) include both overlap thresholds, score budgets, fold summaries and comparisons. Eight intervention checkpoints, hashes, training histories, per-image predictions and evaluation records remain local in outputs/cyst_supervision. All 42 archived review image hashes matched. All 191 tests passed. Browser verification passed an actual training upload, classification, overlays, JSON and PNG exports, dashboard, all pages, mobile navigation and exactly eight examples in three views. No model or UI was changed. Results quantify agreement with automatic masks and do not demonstrate clinical accuracy.
