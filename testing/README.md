# Validation and internal holdout evaluation

The scripts in this folder do not evaluate the original frozen final test partition.

## Classifier train and validation matrices

```powershell
python -m testing.evaluate_classifier --data-root D:\data\ct-kidney --manifest training/metadata/classifier_train_val.csv --split train --checkpoint model/classifier_model.pt --out outputs/evaluation/classifier_train.json
python -m testing.evaluate_classifier --data-root D:\data\ct-kidney --manifest training/metadata/classifier_train_val.csv --split val --checkpoint model/classifier_model.pt --out outputs/evaluation/classifier_val.json
```

Supply the train/validation manifest produced above. The evaluator selects only the requested split and rejects any manifest containing test rows. It reports accuracy, macro precision/recall/F1, per-class metrics, confusion matrix, and one-vs-rest ROC/AUC from saved class probabilities. Train and validation are scored with deterministic, unaugmented preprocessing.

## Specialist internal holdout

The 25 per-class `split=test` rows in `my_project_data/model_splits_250_25_25.csv` have `source_split=train`. They are an internal holdout from the older training partition, not the sealed final test set.

```powershell
python -m testing.evaluate_specialists --data-root my_project_data --manifest my_project_data/model_splits_250_25_25.csv --out outputs/evaluation/specialists_internal_holdout.json
```

This reports per-image Dice, IoU, precision, sensitivity, false-positive pixels, and small-mask Dice. It checks each mask SHA256 against the cohort manifest before scoring. This abnormal-only holdout cannot measure false positives on Normal images. Its reference masks are automatic/source-derived, not independent medical ground truth. The results are agreement measures, not clinical accuracy.

## Build a concise report

Provide either or both metric files; the builder refuses classifier reports from anything other than validation and requires a specialist report to state that the frozen test was not read.

```powershell
python -m evaluation.build_report --classifier outputs/evaluation/classifier_val.json --specialists outputs/evaluation/specialists_internal_holdout.json --out outputs/evaluation/summary.md
```
