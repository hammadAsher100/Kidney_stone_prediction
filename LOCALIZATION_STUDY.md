# Kidney CT segmentation | Localization experiments

**Decision — keep E0.** The best development result came from a selective Tumor fallback. Four masks drove the improvement. On separate training groups the same rule added a false region without recovering any overlap. There was no consistent advantage across sources.

All scores measure agreement with unverified automated reference masks. Neither the masks nor the diagnostic kidney prompts provide medical ground truth. The study used frozen training and validation data. No new test cases were opened. No GPU assignment or new foundation model training was required.

## Design

The starting point was the archived ResNet18 classifier and E0 U-Net with a ResNet18 encoder. The four-channel head works at half input resolution, then upsamples. E0 uses a 512-pixel full-frame letterbox, grayscale normalization, fixed class offsets and inverse nearest-neighbor mask mapping. Earlier training used lesion-centered crops, weighted cross entropy and overlap losses. Higher-capacity explanations are difficult to isolate from source differences. The previous T4 runs peaked at epoch one and remained below E0. A previous resize audit lost no Cyst references.

The new experiments tested three specific questions on the same 79 validation slices.

- **Can a second model fill gaps without enlarging already successful predictions?** EmptyA consults the final A model only on classifier-routed Tumor images with no E0 foreground. StableA additionally requires each A component to intersect the prediction from the horizontally reflected image after reversing the reflection. This retains original boundaries. The earlier unconditional Tumor route had 19 false components.
- **Does spatial sampling limit localization?** Cyst768 and Stone768 separately replace 512 with 768 for the named classifier route, leaving decoding unchanged. This changes effective scale without recovering lost acquisition detail. Aligned instead averages raw E0 logits over four 512-pixel views offset by 0 or 16 pixels on each axis, half the encoder stride. It undoes each shift, excludes unsupported edges, and uses the original offsets on both Cyst and Stone routes.
- **Can image and shape features suppress misplaced Cyst components?** CystTrees trains 192 randomized trees using location, shape, intensity and surrounding contrast. The target is any overlap of an E0 component with a training reference. Component weights balance images and linked groups, with balanced class weights. The fixed vote cutoff is 0.5. This method cannot recover a missing component. Five grouped folds split the filter training data, while the upstream E0 was already fitted on part of the pool. The folds measure filter behavior only.

## Matched validation results

| Rule | Mean Dice | Mean IoU | Cyst Dice | Tumor Dice | Stone Dice | Tiny Stone Dice | Gains / losses | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | .30565 | .25591 | .11996 | .38758 | .40943 | .35146 | — | 727 |
| EmptyA | .34202 | .28672 | .11996 | .49667 | .40943 | .35146 | 4 / 0 | 823 |
| StableA | .34202 | .28672 | .11996 | .49667 | .40943 | .35146 | 4 / 0 | 920 |
| CystTrees | .31005 | .26293 | .13313 | .38758 | .40943 | .35146 | 2 / 2 | 741 |
| Cyst768 | .26567 | .22368 | .00000 | .38758 | .40943 | .35146 | 0 / 5 | 933 |
| Stone768 | .27004 | .22479 | .11996 | .38758 | .30257 | .17046 | 6 / 8 | 966 |
| Aligned | .30611 | .25664 | .13361 | .38758 | .39715 | .34536 | 8 / 7 | 1,896 |

See [all 21 channel results](localization_metrics.csv) for class IoU, precision, sensitivity, false pixels and components, paired intervals and latency. All runs yielded zero foreground on 15 Normal slices under classifier gating. Mean CPU time estimates sum measured segmentation stages where applicable, excluding the classifier, file loading and model initialization. Other processes ran concurrently. Latency is indicative, especially across separate runs. Tiny Stone means the nine images with fewer than 20 reference pixels.

Dice and IoU skip joint absence and score one-sided presence zero. Gains and losses count changes per slice and channel with joint absence treated as zero for the difference only. The classifier routed one Stone case to Cyst. Removing a false Cyst prediction there can change the denominator. Each 95% percentile interval resamples the same frozen groups for both arms with replacement 10,000 times using seed 42 and recomputes the denominators. Frozen groups are imperfect patient proxies. These exploratory intervals do not correct for multiple comparisons or prior development on the same data.

### Tumor

StableA detected 15/23 versus 11/23. Pixel precision rose from .67553 to .68082. False Tumor pixels rose from 45,152 to 52,034 and false components from 11 to 13. EmptyA produced 55,080 false pixels and 16 false components. The paired mean Dice change interval was +.00145 to +.08493 for both fallbacks. This is conditional on the observed classifier routing. On a Tumor image with empty E0 output the Dice score already equals zero, so the rule cannot lower that score even if it adds false foreground. A positive lower endpoint alone is weak evidence here.

Only 00338, 01254, 02249 and 02275 gained overlap. Three contributed 96.2% of the summed gains. Image 02201 gained 1,942 false pixels despite unchanged Dice. In a separate check of 18 moderate training slices from 13 linked groups outside A's segmentation pool and the original round-one training groups, four triggered rescue. Neither model exceeded 10/18 detections or .44621 Tumor Dice. StableA added 612 false pixels and one component. These data may have been seen by the classifier or other research arms. They are a transfer check, not independent evaluation.

### Cyst and Stone

CystTrees reduced Cyst false regions from 51 to 7, but detection fell from 5/19 to 3/19. It lost Dice in every training fold, averaging .10125 versus .13764. This is evidence against simple suppression. The 768 input removed every validation Cyst overlap. For Stone it lost three detections, dropping to 11/22, and nearly halved tiny-region Dice. This implicates scale sensitivity. It does not prove that retraining at higher resolution would fail.

At fixed scale Aligned gained one Cyst overlap and improved five Cyst scores while reducing one. Cyst precision rose from .06917 to .08066, but false pixels rose from 9,918 to 10,270. Stone detection remained 14/22 while Dice decreased. The overall change interval was −.00944 to +.00833. The model is sensitive to alignment, but this intervention did not establish general improvement.

For a transfer check, exclude all connected groups represented in the original round-one training cohort. The 92 remaining Cysts in 92 groups comprised 52 BiomedParse + SAM masks, 36 legacy visual-inspection masks and four recovery masks. With the same aligned rule, Dice rose from .03673 to .04025. Fourteen improved, three declined and 75 remained unchanged. The 95% interval for paired change was +.00061 to +.00739, sampling 92 group deltas with replacement 10,000 times using NumPy default_rng(42). Overlap rose from 16 to 17 cases, false pixels from 56,325 to 56,502, and false components fell from 240 to 227. The signal is small compared with the loss of performance across annotation sources. This is a development check on technically verified training masks. The data are not patient-independent and may have contributed to the classifier and prior experiments.

## Diagnostic anatomy and error types

Regenerated BiomedParse kidney prompts are noisy anatomical proxies. They share a model family with many references, and no prompt is used for model selection as a surrogate ground truth. Excess on a component touching the reference includes possible boundary overgrowth. A detached false component has no overlap and may represent a localization error or an incomplete reference. Neither definition identifies a tissue type.

On 19 Cysts, five E0 outputs were empty, nine missed, two overlapped below .5 Dice and three reached at least .5. Six of the nine disjoint outputs lay entirely outside the kidney proxy. Three touched it without touching the reference. Of 9,783 false Cyst pixels on those 19 images, 9,713 belonged to detached regions. Only 70 were on components with some correct overlap. Nine references had no intersection with the proxy, and hard clipping would retain only one of five E0 detections. This rules against both boundary-only correction and hard kidney gating as primary remedies.

For unconditional Tumor routing, attached excess rose from 14,072 to 30,629 pixels, while detached errors rose from 31,080 to 45,820. False pixels outside the proxy rose from 29,479 to 51,143. These counts overlap the attached and detached categories. The archived GPU combination therefore both expanded overlapping masks and introduced disconnected regions. It would be unsafe to call every proxy disagreement anatomically wrong.

StableA limited attached Tumor excess to 15,185 pixels and detached errors to 36,849. Of its 6,882 extra false pixels versus E0, 5,769 were disconnected. The [visual study](outputs/localization_study/examples.png) juxtaposes the two Cyst disagreements, a rescued Tumor overlap, a false rescue and a lost small Stone. Cases were selected after scoring to explain behavior.

For Stone, seven images had no Stone output, including a classifier misroute. One more had a disjoint prediction. Of 454 false Stone pixels, 400 were detached. All 22 reference masks retained foreground on the 512 grid. A hard prompt intersection would retain only 7/14 detections. The problem cannot be explained by target disappearance alone.

**Research direction.** Establish a patient-grouped, independently delineated reference panel covering different annotation sources and views before accepting a new routing rule. Evaluate a location proposal model separately from its boundary decoder, tracking recall at a fixed number of proposed regions per image. The current results do not justify retraining with the same references or using this prompt as an anatomical constraint.

## Reproduction

Use the private workspace containing the existing application, verified configuration, local training manifest, precomputed E0 and A masks under `outputs/final_research`, original Colab package and recovered checkpoints. Those assets and earlier uncommitted dependencies are not bundled with this research branch. Run from the repository root using the project Python environment.

```powershell
python scripts/localization_predict.py
python scripts/localization_filter.py
python scripts/localization_score.py
python scripts/localization_transfer.py
python scripts/localization_phase.py
python scripts/localization_cyst_transfer.py
python scripts/localization_summary.py
```

The diagnostic prompt pass separately requires the existing pinned BiomedParse v1 CPU environment and assets. From that environment run `python scripts/localization_kidneys.py`. Run `python scripts/localization_errors.py` and `python scripts/localization_figure.py` with the local project environment. Keep private data and images local. The kidney prompts never feed the prediction rules.

Local evidence is under [outputs/localization_study](outputs/localization_study). Files include per-image paired.csv and phase.csv, filter.json with fold metrics, numerical tree state, transfer.json, cyst_transfer.json, errors.csv and the example figure. The neural experiments are inference-only, and tree fitting is non-iterative in epochs. The original GPU learning curves remain under outputs/gpu/colab in each arm's history.csv. No new neural training curves were inferred.
