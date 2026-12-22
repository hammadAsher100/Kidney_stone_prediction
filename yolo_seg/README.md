# Segmentation and training source

The deployed application uses three trained components: a four-class ResNet-18 classifier, E0 for Cyst and Tumor, and a YOLO11n detector plus crop U-Net for Stone. The final inference route is implemented in `src/kidney_ct/` and described in the root [README](../README.md).

## Reproducible entry points

- `target600_classify.py` trains/evaluates the classifier with 3,000 online draws per class per epoch. It requires an externally prepared, duplicate-checked image manifest and the preprocessing JSON bundled with the classifier.
- `stone_two_stage_train.py` trains the YOLO11n detector and crop U-Net and evaluates their full-image inference path. It requires KSSD2025-derived data, an E0 initialization checkpoint and a new output path.
- `kssd2025_audit.py` matches the external KSSD archive to project images without changing the frozen project split.
- `kssd2025_import.py` creates a new versioned cohort and preserves source mask provenance.
- `convert_labelme_to_yolo.py` converts LabelMe polygons to YOLO text labels for supported workflows.

All generated datasets, masks and training outputs stay outside Git. Each run should use a new output directory. The final Stone metrics are agreement with KSSD external validation masks, which have not been independently verified by this project.

The KSSD Kaggle license metadata was reported as `Unknown` in the project audit. Its publication reports authorization from the original CT dataset authors for use, modification and redistribution with attribution. Review the dataset source and applicable terms before reusing or redistributing any downloaded data.
