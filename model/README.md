# Active model checkpoints

The Streamlit app keeps the existing classifier and routes abnormal predictions to a class-specific segmentation model. `app/config.yaml` is the runtime source of checkpoint paths, SHA-256 values and thresholds. `model_manifest.json` records architectures, training cohort and measured results.

- `classifier_model.pt` is a byte-for-byte copy of the existing ResNet18 classifier.
- `cyst_model.pt` is the trained COCO-initialized YOLO11s-seg specialist.
- `tumor_model_deploy_fp16.pt` is the deployment copy of the trained ResNet34 U-Net++ model. `tumor_model.pt` retains the full-precision training checkpoint locally.
- `stone_model.pt` is the trained ImageNet-initialized project ResNet18 U-Net specialist.

All specialist segmentation metrics are agreement with existing automatic or source-derived masks, not independent medical verification. The internal holdout was sampled from the prior training partition, has 25 abnormal images per class, and has no Normal negatives. It is not the original frozen test set.
