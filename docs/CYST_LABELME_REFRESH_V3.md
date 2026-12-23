# Cyst LabelMe refresh v3

## Data preparation

The refreshed Cyst LabelMe JSON files were rasterized directly into binary PNG masks. The same polygons were also converted to YOLO segmentation label files, and green overlays were generated from the original JPEGs. Original images and JSON files were treated as read-only inputs. The local versioned output is `my_project_data/bundles/cyst_labelme_refresh_v3/` and its manifest records image and annotation hashes, source split, group ID, polygon count, mask area, and review-CSV status.

## Split and eligibility

The source selection stays at 250 train, 25 validation, and 25 internal holdout images. Group IDs have zero overlap across those source partitions. Of 300 JSONs, 238 contain polygons and 51 empty JSONs have an explicit `cysts_marked=0` entry in the supplied review CSV. Those 289 rows are eligible. Eleven empty JSONs have no corresponding review-CSV entry: ten train and one validation. They are kept with their source artifacts but excluded from training and validation; absence of a polygon alone is not treated as proof that a cyst is absent. The usable split is therefore 240 train, 24 validation, and 25 internal holdout images.

The CSV and JSONs have zero contradictions: no explicit no-cyst row has a polygon, and no explicit positive row has an empty JSON. Positive and blank examples were spot-checked against `cyst2_previews/prev/`. Those previews do not provide a lesion boundary for every empty JSON. No lesion region was invented from a blank preview.

## Model recipe

The controlled retraining used the existing Cyst architecture, YOLO11s-seg initialized from COCO-pretrained `yolo11s-seg.pt`; 100 configured epochs with patience 20; batch 8; image size 640; AdamW with initial learning rate 0.001 and weight decay 0.0005; seed 260214; CUDA AMP; no vertical flip; and the same conservative geometric, brightness, and mosaic settings as the prior Cyst recipe. The best checkpoint was selected on validation only. The 25-image internal holdout was withheld from the training archive and scored after validation comparison.

## Interpretation

These are user-supplied LabelMe annotations and explicit empty/background examples. They have not been independently medically verified. Dice and related scores describe agreement with these references, not clinical accuracy. The annotation review CSV includes 51 explicit no-cyst entries, which are retained as background examples rather than replaced with fabricated positive masks. The 11 unreviewed empty cases remain outside the training/validation pool until a defensible reference is available.

## Training and evaluation results

The YOLO11s-seg run completed on a Tesla T4 after 33 epochs, stopping under the configured early-stopping rule. The saved best checkpoint was selected by Ultralytics validation fitness (best mask mAP50-95 epoch 20). Its SHA256 is `c1f80687607c3211a7821f091bf0ad0e2db93a9abefe29be478c3948bfad2a35`. The exact decoder settings used for both checkpoints were confidence 0.25, NMS IoU 0.70, image size 640, and original-resolution mask restoration.

| Refreshed reference cohort | Checkpoint | n | Dice | IoU | Precision | Sensitivity | False-positive pixels |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | Previous deployed | 24 | 0.1046 | 0.0868 | 0.1220 | 0.0821 | 15,148 |
| Validation | Refreshed candidate | 24 | 0.7449 | 0.6719 | 0.7057 | 0.7935 | 19,170 |
| Internal holdout | Previous deployed | 25 | 0.0663 | 0.0465 | 0.0900 | 0.0647 | 13,939 |
| Internal holdout | Refreshed candidate | 25 | 0.6266 | 0.5473 | 0.5889 | 0.6990 | 18,504 |

The validation paired group-bootstrap Dice difference (candidate minus previous) was 0.6403, with a 95% interval of 0.4374–0.8159 across 12 groups and 2,000 resamples. The internal holdout difference was 0.5603, with a 95% interval of 0.4121–0.6862 across 13 groups and 2,000 resamples. The candidate produced no false-positive pixels on the two empty validation references or the one empty internal-holdout reference. It did produce more false-positive pixels overall than the previous checkpoint on the positive-heavy cohorts; precision and specificity remain relevant limitations.

This evidence supports using the candidate for the project application because the gain appears on both the validation and separate internal holdout cohorts. It does not establish medical accuracy: all scores are agreement with supplied LabelMe annotations that have not been independently medically verified. The original frozen final test partition was not opened or used.
