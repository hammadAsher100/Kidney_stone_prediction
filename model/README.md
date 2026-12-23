# Active model checkpoints

These are the four checkpoints loaded by the Streamlit application. Their paths, hashes and inference settings are checked against `app/config.yaml` and `model_manifest.json`.

- `classifier_model.pt`: existing ResNet18 four-class classifier, retained unchanged.
- `cyst_model.pt`: COCO-initialized YOLO11s-seg Cyst specialist.
- `tumor_model.pt`: deployed FP16 U-Net++ specialist with an ImageNet-pretrained ResNet34 encoder.
- `stone_model.pt`: project ResNet18 U-Net Stone specialist with an ImageNet-pretrained encoder.

Segmentation scores measure agreement with existing automatic or source-derived masks. They are not independent medical verification. The 25-image-per-class internal holdout was sampled from the prior training partition and is not the original frozen test set.
