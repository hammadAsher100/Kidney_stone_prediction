# Training reproduction

These scripts document and reproduce the current training recipes on CPU. They do not promise identical weights or metrics across hardware, library builds, or data versions. They never overwrite an existing output directory.

## Inputs

- Full source classification images in `images/Normal`, `images/Cyst`, `images/Tumor`, and `images/Stone`.
- Frozen classifier split CSVs for train and validation, with `image_path` (or `image`), `class`, `split`, and `group_id` columns. Do not include the sealed final test split.
- For specialists, the local `my_project_data/` image, mask and LabelMe files plus `model_splits_250_25_25.csv`. This dataset is not stored in Git.
- Internet access on the first run may be needed to obtain ImageNet/COCO initialization weights.

Install the project dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

## Classifier

Create a train/validation-only hashed manifest. `--image-root` must be the parent of the paths stored in the split CSVs:

```powershell
python -m training.prepare_classifier_manifest --image-root D:\data\ct-kidney --train-split D:\data\split_train.csv --val-split D:\data\split_val.csv --out training/metadata/classifier_train_val.csv
```

Train the ImageNet-initialized ResNet18 with balanced online sampling and the saved preprocessing contract:

```powershell
python -m training.train_classifier --data-root D:\data\ct-kidney --manifest training/metadata/classifier_train_val.csv --out outputs/reproduction/classifier --device cpu
```

The script uses 3,000 draws per class per epoch, 3 epochs, batch size 32, AdamW, cosine learning-rate decay, seed 42, and chooses the saved checkpoint by validation macro-F1.

## Cyst, Tumor, and Stone specialists

Prepare one class at a time. Each export contains 250 source training images and 25 validation images; the 25-image internal holdout is not copied into the training export.

```powershell
python -m training.prepare_specialist_data --data-root my_project_data --manifest my_project_data/model_splits_250_25_25.csv --class-name Cyst --out outputs/reproduction/data/cyst
python -m training.train_specialist --class-name Cyst --data outputs/reproduction/data/cyst --out outputs/reproduction/cyst --device cpu
```

Use the same two commands with `Tumor` or `Stone` to prepare and train those specialists. Training runs are long on CPU. Cyst uses COCO-pretrained YOLO11s-seg. Tumor uses U-Net++ with an ImageNet ResNet34 encoder. Stone uses the project ResNet18 U-Net with an ImageNet encoder. Binary specialists use 512-pixel inputs, AdamW, and equal BCE-with-logits and soft-Dice loss; Cyst uses 640-pixel YOLO training. The scripts save histories and select checkpoints using validation only.

The specialist labels are automatic/source-derived and unverified, except where source provenance says otherwise. Augmentation increases views per source image; it does not create new independently annotated patients or images.

### Refreshed Cyst LabelMe run

The latest Cyst checkpoint was retrained with the supplied versioned LabelMe JSONs. Raster masks, YOLO labels, overlays and a provenance manifest were created with:

```powershell
python -m training.prepare_cyst_labelme_bundle --data-root D:\data\my_project_data --split-csv D:\data\my_project_data\model_splits_250_25_25.csv --annotation-dir D:\data\my_project_data\annotations\Cyst --out D:\data\my_project_data\bundles\cyst_labelme_refresh_v3
```

The source split is still 250/25/25. Empty JSONs are included as negatives only when the review CSV explicitly says `cysts_marked=0`. This leaves 240 training examples (192 polygon positives, 48 explicit negatives), 24 validation examples (22 polygon positives, two explicit negatives) and 25 internal holdout images. Ten train and one validation unreviewed empty JSONs are excluded. The training-only Colab package omitted the internal holdout. To reproduce a run locally with the same recipe, point `train_specialist.py` at the refreshed bundle; use a new output folder:

```powershell
python -m training.train_specialist --class-name Cyst --data D:\data\my_project_data\bundles\cyst_labelme_refresh_v3 --out outputs/reproduction/cyst-labelme-v3 --device cpu --epochs 100 --batch 8 --imgsz 640 --seed 260214
```

The recorded T4 run completed 33 epochs. Its deployment checkpoint and comparison evidence are recorded in `model/model_manifest.json` and `docs/CYST_LABELME_REFRESH_V3.md`. Metrics measure agreement with supplied, unverified polygons, not independent medical accuracy.
