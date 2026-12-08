# Phase 4 validation decision rules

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
