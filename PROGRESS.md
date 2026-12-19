## Localization research follow-up

Branch codex/segmentation-localization began at d31b9beac83c3ed8b4f768d0c69e464063044ce8. The earlier workspace history remains local. The Examples gallery passed desktop and mobile checks for eight validation images, two distinct groups per class, with original, predicted and reference views.

The diagnostic separates pixels on overlapping components from disconnected false regions. It marks empty kidney prompts as unknown. The replay verifies frozen validation membership and hashes against the archive before opening images. Two synthetic tests passed for connectivity, misses and unknown regions. Diagnostic kidney prompts never determine model outputs.

### Frozen CPU ablations

A 192-tree component filter trained on 200 Cysts across 164 linked training groups reduced Dice in all five held-out folds. On validation it increased channel Dice to 0.13313 while reducing overlap from 5/19 to 3/19. Reject it. Changing the E0 input alone to 768 pixels lost all Cyst detections and reduced Stone Dice to 0.30257. Reject both changes.

A different hypothesis was to preserve every nonempty E0 Tumor mask and rescue only empty cases with A epoch 6. This raised mean Dice to 0.34202 versus 0.30565 with four gains and no Dice declines. Requiring component support in a horizontal reflection reduced the additional false pixels from 9,928 to 6,882 with unchanged overlap. This is exploratory. The 79-slice paired replay, timing data and intervals are in outputs/localization_study. Four new tests passed. No deployed settings changed.

### Transfer check for the selective Tumor fallback

The fixed rule was replayed on 18 moderate-tier training slices in 13 connected groups, excluding the high-tier A segmentation pool and original round-one training groups. All routed to Tumor. Four triggered rescue, none gained overlap and one added 612 false pixels. Both methods scored Tumor Dice 0.44621 and detected 10/18. The classifier may have seen these training images. This check is neither a patient-independent holdout nor a substitute for external validation. Keep E0. The check verified unique paths and reconciled false-pixel changes against the totals in outputs/localization_study/transfer.json.

### Sampling grid ablation

The 768 results motivated a fixed-scale test. Average E0 logits after inverse alignment of four translations spaced 16 pixels apart, with no wraparound. Cyst Dice rose to 0.13361 and detection to 6/19. Stone Dice fell to 0.39715 and small Stone Dice to 0.34536. The joint mean was 0.30611 with a paired 95% change interval from -0.00944 to +0.00833. No deployment. Original-view predictions matched E0. Two synthetic alignment tests and seven related tests passed. See outputs/localization_study/phase.json and phase.csv.

### Cyst alignment transfer check

Fixed-scale four-view alignment improved 14 and worsened 3 of 92 training Cysts outside the original round-one connected groups. All 92 had distinct group IDs. E0 Dice was 0.03673 versus 0.04025, with 16 versus 17 detections, 56325 versus 56502 false pixels and 240 versus 227 false components. The paired 95% change interval was +0.00061 to +0.00739 using 10,000 group draws and seed 42. Every native-view mask matched the saved E0 prediction. This supports a small alignment effect but leaves 75 of 92 references undetected. No change to deployment.

### Localization diagnostics and verification

The pinned BiomedParse CPU kidney prompt ran on all 64 abnormal validation images. On Cyst frames 9713 of 9783 false foreground pixels were disconnected from the reference. On Stone frames 400 of 454 were disconnected. No abnormal mask vanished during 512-grid resizing. Hard intersection with this uncertain proxy would retain only 1/5 Cyst and 7/14 Stone detections. The figure and per-case diagnostic records are under outputs/localization_study. See LOCALIZATION_STUDY.md for methods and limitations. No labels were rewritten.

All 170 tests passed. Browser checks passed for upload, inference, overlays, JSON and PNG downloads, validation metrics download, all pages, eight examples, three gallery views and mobile layout. All model comparisons used CPU. No push or change to E0, classifier, GPU checkpoints or test partition.

### Spatial component experiments and repository protection

Reconciled against proposals_branch d31b9be and the nine commits through 57f8b7c. The private pre-change source snapshot under outputs/preservation/57f8b7c was verified byte for byte. Narrow ignore rules cover new case artifacts without changing tracked data.

Two fixed reflection rules were evaluated first on 108 Cysts connected to round-one groups and 92 outside those groups. Strict reflection lost 8 and 3 detections respectively. The remote-only rule kept unsupported regions near a supported one and abstained without any anchor. It reduced false regions from 132 to 104 and 240 to 200 but lost one and two detections. Neither passed the training gate. No validation Cysts were scored for these two rules. Two regression tests passed.

### Tumor transfer mechanisms

On the frozen fallback triggers, A covered 16,989 reference pixels before and after reflection on validation. In the four transfer triggers A had only 1,019 overlapping pixels and 10,446 false pixels. Reflection removed the only overlap (tumor_02276, raw Dice 0.65488) and kept 612 false pixels. Two transfer cases ranked no reference pixels in the top reference-sized area, one ranked 69% but remained below the decision boundary. Mask resize round-trip Dice exceeded 0.986 in both cohorts. The checks reproduced earlier fallback FP totals. The small number of triggered groups and shared automated sources do not establish overfitting or independent reference quality. See outputs/spatial_study/tumor.csv.

### Shift veto on Cyst component removal

The remote-only rule removed a high-overlap prediction (Dice 0.744). A follow-up veto preserved an entire candidate if either of two additional shifted views supported it. This preserved every existing detection, but removed only 18 pixels from one false component on 92 transfer cases and none in the original group cohort. No rule met the gate in both training cohorts, so the validation Cyst set was not used for further decisions. Three unit tests passed. Reproduction and quantitative limits are recorded in GENERALIZATION.md.

### Generalization verification

Retained E0 (SHA256 34f4fb35079776ec03c23a4be42d8b5a98594a01e352ecd2a26745ed153146a0). The full suite passed 173 tests. Browser verification passed CT upload, classification, overlays, JSON and PNG exports, all pages, responsive navigation and eight validation examples in three views. No new Cyst candidate qualified for validation. The sealed partition was not used. See [Generalization checks](GENERALIZATION.md).

### Predicted-region segmentation research

Trained Cyst heatmap and native Stone proposal specialists. On the fixed 79-image classifier-routed replay, mean Dice was 0.30565 for E0, 0.33653 for the Cyst arm and 0.29351 for the Stone arm. Cyst detections rose from 5 to 8 of 19, but three groups accounted for 92.4% of the gain. Both Cyst localization strategies underperformed E0 on less similar development images. Stone precision regressed. Retained E0 with no deployment changes. Metrics use unverified automatic masks. No sealed test data or new GPU resources were used.

All 180 tests passed. After an initial upload timeout, browser verification passed inference, overlays, JSON and PNG downloads, charts, all pages, mobile navigation and eight examples in three modes. See [two-stage experiments](TWO_STAGE.md) for the protocol, results, sensitivity checks and reproduction commands.

### Cyst localization and candidate ranking

All saved heatmap peaks failed to reach box IoU 0.1 on 117 of 200 training Cysts. Four group-held-out MSER rankers increased images with any accurate box from 12 to 31 at IoU 0.5, but only nine ranked first. Cyst Dice on 129 less-similar frames was 0.0509 versus 0.0597 for the heatmap and 0.1333 for E0. Combining three regions increased false positives. Eleven of 17 comparable linked pairs had reference Dice below 0.1. Saved a review queue without changing labels.

Retained deployed E0 and kept validation and sealed test data out of candidate selection. All 187 tests and both browser checks passed. See [Cyst search](CYST_SEARCH.md) for failure attribution, matched proposal budgets, controls, uncertainty and reproduction.

### Cyst supervision and ranking intervention

Reproduced four original heads exactly. Downweighting discordant training examples yielded positive-frame Dice 0.10151 versus 0.10415 for a group-matched placebo, with a paired difference interval spanning zero. Interleaving proposals covered 21 of 203 reference components through rank five at IoU 0.5 but retained only eight first hits. Context ranking increased Normal foreground. Retained E0 and kept the sealed test partition closed.

Prepared a 42-frame blind review archive with eight separately reserved cases. No independent responses were available and no labels changed. All 191 tests and browser checks passed. See [Cyst supervision](SUPERVISION.md) for case-level evidence, controls, limitations and reproduction.

### Independent reference review handoff

All 42 frames remain pending. The offline reader supports centers, boxes, optional boundaries, uncertainty flags and reviewer provenance. Versioned submissions separate the 34 historical and eight reserve records. Historical comparison requires a matching external confirmation record. No medical reviews, corrected labels or new model scores were produced. Retained E0 and did not train or access the sealed test partition.

All 205 tests passed, along with synthetic browser review and deployed application checks. See [review handoff](REVIEW_HANDOFF.md) for the private reviewer package, coordinator protocol, scoring and limitations.

### Independent acquisition and external feasibility

The [v2 handoff](REVIEW_HANDOFF.md) is ready for private delivery. All 42 cases are still pending. No qualified submissions or confirmed corrections exist. The 34 historical cases remain separate from the eight reserved cases. The sealed test partition stayed closed.

- b858866 checks source and blind bytes, original mask provenance, pending identities, duplicate JSON keys and geometry.
- e7c8cea packages the offline reader and return checklist. All 42 original frames rendered offline. Only synthetic fixtures exercised editing and submission.
- d7e2e8d checked five public KiTS23 training masks and corresponding scan headers. One case supplied 71 cyst-positive slices. See [external assessment and conditional transfer protocol](EXTERNAL_REFERENCES.md).
- 1105a31 separates first-choice errors from missing top-three candidates for confirmed historical positives with complete extents.

All 216 automated tests passed. Browser checks passed for the reader, upload, inference, overlays, downloads, charts, mobile navigation and eight examples. No new training or deployment. E0 remains at historical mean Dice 0.30565 against automatic masks. This measures reference agreement without independent medical validation.
