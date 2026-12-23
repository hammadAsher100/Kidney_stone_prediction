# Kidney CT Analyzer

A Streamlit application that classifies kidney CT slices and routes Cyst, Tumor and Stone predictions to separate segmentation models. The app displays the original image, indexed mask, colored overlay and downloadable analysis results.

[Open the application](https://kidneystoneprediction.streamlit.app/) · [GitHub repository](https://github.com/hammadAsher100/Kidney_stone_prediction)

![Pipeline animation](docs/assets/pipeline.gif)

## Current system

```mermaid
flowchart LR
    A[Upload or bundled sample] --> B[Decode and input checks]
    B -->|Pass or caution| C[Existing ResNet18 classifier]
    B -->|Rejected| R[Explain upload problem]
    C --> D{Predicted class}
    D -->|Normal| N[Show class scores; skip segmentation]
    D -->|Cyst| CY[YOLO11s-seg specialist]
    D -->|Tumor| TU[U-Net++ / ResNet34 specialist]
    D -->|Stone| ST[Project ResNet18 U-Net specialist]
    CY --> M[Restore indexed mask to source size]
    TU --> M
    ST --> M
    M --> V[Mask, overlay, zoom and downloads]
```

The classifier is the existing four-class ResNet-18 model and was not retrained in this specialist run. It uses the established 192 × 192 ImageNet-normalized RGB preprocessing. A Normal prediction skips segmentation. An abnormal prediction routes to that class’s binary specialist; each specialist writes its class ID into the output mask (Cyst 1, Tumor 2, Stone 3; background 0). Both accepted input tiers run prediction. If an input is in the similarity caution band and its specialist mask is empty, the app can display a separately marked Grad-CAM activation candidate. This is classifier evidence, not a segmented or verified lesion boundary. A passed similarity check does not use this fallback and keeps an empty specialist result empty.

| Predicted class | Segmentation architecture | Initialization | Inference setting |
| --- | --- | --- | --- |
| Cyst | YOLO11s-seg | COCO `yolo11s-seg.pt` | 640 px; confidence 0.25; NMS IoU 0.70 |
| Tumor | U-Net++ | ImageNet-pretrained ResNet34 encoder | 512 × 512; sigmoid threshold 0.50 |
| Stone | Project ResNet18 U-Net | ImageNet-pretrained ResNet18 encoder | 512 × 512; sigmoid threshold 0.50 |

All four active application checkpoints are under `model/`. The deployed Tumor checkpoint is stored in FP16 to remain below GitHub’s 100 MB per-file limit. Its predictions were compared with the full-precision weights on the 25-image internal holdout: mean per-image Dice was 0.892826 vs 0.892823, with maximum absolute per-image Dice difference 0.000181.

### Explainability

The Analyze page automatically shows the classifier's highest score and its gap from the next class, the selected segmentation route, and the predicted mask's area and bounding box when available. It also generates a Grad-CAM view for each new prediction. Grad-CAM shows image regions that influenced the classifier score; it is not a lesion mask. Explanations use local model outputs only; no external LLM or API key is needed. They are not medical reasoning or independent verification.

## Dataset preparation and annotation

The specialist experiment selected 300 distinct images per abnormal class from rows assigned to training by the prior frozen split. A duplicate-group-aware split created 250 train, 25 validation and 25 internal holdout images per class with seed 260214. The training loader produced 1,000 stochastic augmented views per class per epoch from the 250 unique training sources. Augmentations included horizontal flips, small rotations, brightness and contrast variation, and mild blur for the Tumor and Stone branches. The original frozen validation and test partitions were not used to train the specialists.

The training mask artifacts come from the project’s existing annotation collection and source-derived labels. For the refreshed Cyst run, the new supplied LabelMe polygons were rasterized directly into masks and overlays. The source split stayed at 250/25/25, with 240 eligible training examples (192 polygon masks and 48 explicitly reviewed no-Cyst backgrounds), 24 eligible validation examples (22 polygon masks and two explicitly reviewed no-Cyst backgrounds), and 25 internal holdout examples. Ten train and one validation empty JSONs lacked an explicit no-Cyst review entry; they were excluded instead of being treated as negatives. The internal holdout was not in the training archive and was evaluated only after validation selection. See [Cyst refresh details](docs/CYST_LABELME_REFRESH_V3.md).

The supplied Cyst polygons and automatic/source-derived annotations are not independent medical ground truth. Agreement scores do not establish clinical accuracy. The Stone specialist in this run was trained from the project ResNet18 U-Net initialization; it did not use the KSSD checkpoint.

## Results

### Existing classifier

These remain the classifier’s recorded evaluation results; specialist training did not change the classifier.

| Metric | Result |
| --- | ---: |
| Test accuracy | 99.50% |
| Test macro F1 | 99.21% |

### Segmentation specialists

Metrics are mean per-image agreement against the project’s existing automatic or source-derived masks. The internal holdout is 25 images per abnormal class sampled from the prior frozen training split. It is not the original frozen test partition. Thresholds were selected on the specialist validation split before evaluating this holdout.

| Class | Validation Dice | Validation IoU | Holdout Dice | Holdout IoU | Holdout precision | Holdout sensitivity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cyst · refreshed supplied LabelMe | 0.7449 | 0.6719 | 0.6266 | 0.5473 | 0.5889 | 0.6990 |
| Tumor | 0.7337 | 0.6397 | 0.8928 | 0.8590 | 0.9002 | 0.9086 |
| Stone | 0.7756 | 0.6731 | 0.6690 | 0.5594 | 0.7564 | 0.6919 |

The refreshed Cyst comparison used the same 24 validation images for both the previous and candidate checkpoint at confidence 0.25 and NMS IoU 0.70. The previous checkpoint scored Dice 0.1046; the candidate scored 0.7449. A 2,000-resample group bootstrap for the paired difference was 0.6403 (95% interval 0.4374–0.8159). The internal 25-image holdout was evaluated once after selection: previous checkpoint Dice 0.0663, candidate 0.6266; paired group-bootstrap difference 0.5603 (95% interval 0.4121–0.6862). These are small internal cohorts scored against supplied, unverified LabelMe polygons, not medical ground truth.

All 25 Stone holdout references are at most 500 pixels; their mean Dice is therefore 0.6690. The abnormal-only holdouts contain no Normal images, so Normal false positives were not measured in these specialist comparisons. Patient identifiers are unavailable; patient-level independence and protection against neighboring slices across older splits cannot be shown.

## Local setup

Use Python 3.13 and Git. The CPU dependency pins are in `requirements.txt` and mirrored in `app/requirements.txt` for Streamlit Community Cloud.

### Windows PowerShell

```powershell
git clone https://github.com/hammadAsher100/Kidney_stone_prediction.git
cd Kidney_stone_prediction
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

### Linux

```bash
git clone https://github.com/hammadAsher100/Kidney_stone_prediction.git
cd Kidney_stone_prediction
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Open `http://localhost:8501`. The app supports CPU inference. First startup loads the classifier and three specialist checkpoints.

### Streamlit Community Cloud

Set the repository to the `main` branch, entry point to `app/streamlit_app.py`, and Python to 3.13. Ensure the four active checkpoint files in `model/` are present in the deployed commit. Streamlit Community Cloud must install both `ultralytics` and `segmentation-models-pytorch` from the app requirements file.

The optional input similarity bank is private and is not included in Git. If it is unavailable, the app uses its appearance-only input checks. A private HTTPS bank URL can be supplied as `INPUT_VALIDATION_BANK_URL` in Streamlit secrets.

## Repository map

```text
app/
  streamlit_app.py             Streamlit entry point and page navigation
  config.yaml                  Checkpoint paths, hashes, and inference thresholds
  requirements.txt             Streamlit Cloud dependencies
  ui/                          Analyze, Performance, Dataset and Method pages
  assets/runtime/              Classifier metrics and dataset summary used by pages
model/
  classifier_model.pt          Existing classifier checkpoint
  cyst_model.pt                Cyst YOLO11s-seg checkpoint
  tumor_model.pt               Deployed FP16 U-Net++ checkpoint
  stone_model.pt               Stone ResNet18 U-Net checkpoint
  model_manifest.json          Architectures, hashes, cohort and metric provenance
src/kidney_ct/
  inference.py                 Classifier and routed specialist inference
  specialists.py               Specialist architectures, loading and mask output
  preprocessing.py             Classifier transforms and mask geometry utilities
```

## Instructor reproducibility files

The `training/`, `testing/`, and `evaluation/` directories contain the CPU-capable training, data preparation, validation, and report-building scripts with documented commands and hyperparameters. They do not include private datasets, checkpoints, environment secrets, or the sealed final test split. The specialist scripts use the local `my_project_data/` cohort manifest and write each run to a new output path. The evaluator only scores classifier validation and the specialist internal holdout carved from the older training split. See [training instructions](training/README.md), [testing instructions](testing/README.md), and [evaluation report builder](evaluation/README.md).

## Accepted input and caution display

The user interface groups Tier 2 and Tier 3 under the same Accepted state. If the private similarity bank is configured, the status still reports whether similarity passed or landed in the caution band. Without the bank, the status says the similarity check is unavailable. When an input is in the caution band and the class specialist returns an empty mask, the app may render a class activation candidate in the mask and overlay panels. It is labeled exploratory and recorded as `exploratory_classifier_activation` in the downloadable JSON. It does not establish a lesion boundary.

## Data attribution and use

The source CT images are from [CT KIDNEY DATASET: Normal-Cyst-Tumor and Stone](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone), by Muhammad Nazmul Islam, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). YOLO11s-seg is provided by [Ultralytics](https://github.com/ultralytics/ultralytics); its AGPL-3.0 terms and attribution apply. Check each upstream model and library license before redistribution.

This application is a model demonstration and research project. Its class scores and masks are not clinical diagnoses.
