# Cyst LabelMe refresh v3

## Data preparation

The refreshed Cyst LabelMe JSON files were rasterized directly into binary PNG masks. The same polygons were also converted to YOLO segmentation label files, and green overlays were generated from the original JPEGs. Original images and JSON files were treated as read-only inputs. The local versioned output is `my_project_data/bundles/cyst_labelme_refresh_v3/` and its manifest records image and annotation hashes, source split, group ID, polygon count, mask area, and review-CSV status.

## Split and eligibility

The source selection stays at 250 train, 25 validation, and 25 internal holdout images. Group IDs have zero overlap across those source partitions. Of 300 JSONs, 238 contain polygons and 51 empty JSONs have an explicit `cysts_marked=0` entry in the supplied review CSV. Those 289 rows are eligible. Eleven empty JSONs have no corresponding review-CSV entry: ten train and one validation. They are kept with their source artifacts but excluded from training and validation; absence of a polygon alone is not treated as proof that a cyst is absent. The usable split is therefore 240 train, 24 validation, and 25 internal holdout images.

The CSV and JSONs have zero contradictions: no explicit no-cyst row has a polygon, and no explicit positive row has an empty JSON. Positive and blank examples were spot-checked against `cyst2_previews/prev/`. Those previews do not provide a lesion boundary for every empty JSON. No lesion region was invented from a blank preview.

## Model recipe

The planned controlled retraining uses the existing Cyst architecture, YOLO11s-seg initialized from COCO-pretrained `yolo11s-seg.pt`; 100 configured epochs with patience 20; batch 8; image size 640; AdamW with initial learning rate 0.001 and weight decay 0.0005; seed 260214; CUDA AMP; no vertical flip; and the same conservative geometric, brightness, and mosaic settings as the prior Cyst recipe. The best checkpoint is selected on validation only. The 25-image internal holdout is withheld from the training archive and is reserved for final reporting after validation comparison.

## Interpretation

These are user-supplied LabelMe annotations and explicit empty/background examples. They have not been independently medically verified. Dice and related scores describe agreement with these references, not clinical accuracy. The annotation review CSV includes 51 explicit no-cyst entries, which are retained as background examples rather than replaced with fabricated positive masks. The 11 unreviewed empty cases remain outside the training/validation pool until a defensible reference is available.

## Training and evaluation status

Training and paired validation comparison are in progress. The deployed Cyst checkpoint remains unchanged until the candidate has been compared against it on the same refreshed validation references. The original frozen final test partition is not used.
