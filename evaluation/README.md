# Evaluation report builder

`build_report.py` converts saved classifier validation and specialist internal-holdout metric JSON into a Markdown summary. It does not run inference, load image data, select thresholds, or access the final test set.

```powershell
python -m evaluation.build_report --classifier outputs/evaluation/classifier_val.json --specialists outputs/evaluation/specialists_internal_holdout.json --out outputs/evaluation/summary.md
```
