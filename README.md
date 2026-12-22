# Kidney CT Analyzer

A Streamlit application for classifying kidney CT slices and visualizing model-generated lesion masks. The app combines a four-class ResNet-18 classifier with a class-conditioned U-Net segmenter.

**[Open the live application](https://kidneystoneprediction.streamlit.app/)** · [Project source](https://github.com/hammadAsher100/Kidney_stone_prediction)

![Animated pipeline showing upload, verification, classification, segmentation and visualization](docs/assets/pipeline.gif)

## Features

- Upload a JPG or PNG CT slice, or select one of eight bundled examples, two per class.
- View Normal, Cyst, Tumor and Stone scores from the classifier.
- Inspect the original slice, predicted mask, colored overlay and a zoomed view.
- Download analysis JSON and available mask and overlay images.
- Explore recorded classification and segmentation metrics on the Performance page.
- View dataset and preprocessing information on the Dataset and Method page.
- See small regions enlarged for display. Downloaded mask pixels retain their original values.

## System architecture

```mermaid
flowchart LR
    A["Upload or sample"] --> B["Decode and validate"]
    B -->|"Rejected"| X["Show input error"]
    B -->|"Accepted or caution"| C["ResNet-18 classifier"]
    C --> D{"Predicted class"}
    D -->|"Normal"| E["Scores and original image"]
    D -->|"Cyst or Tumor"| F["E0 class-conditioned U-Net"]
    D -->|"Stone"| J["YOLO11n + crop U-Net"]
    F --> G["Restore original geometry"]
    J --> G
    G --> H["Mask, overlay and downloads"]
    E --> I["Streamlit results"]
    H --> I
```

### Classification and segmentation

```mermaid
flowchart TB
    A["CT slice"] --> B["RGB conversion and ImageNet normalization"]
    B --> C["ResNet-18"]
    C --> D["Four-class softmax"]
    D --> E{"Predicted class"}
    E -->|Cyst or Tumor| F["E0 ResNet-18 U-Net"]
    F --> G["Class-conditioned mask decoding"]
    E -->|Stone| H["YOLO11n stone detector"]
    H --> I["256 x 256 candidate crops"]
    I --> J["ResNet-18 U-Net crop segmenter"]
    G --> K["Restore mask to original dimensions"]
    J --> K
```

The classifier is an ImageNet-pretrained ResNet-18 with four outputs. It uses a 192 x 192 input and was trained with 3,000 balanced online draws per class per epoch. Normal predictions skip segmentation. Cyst and Tumor use the retained E0 ResNet-18 U-Net. Stone routes to a YOLO11n detector followed by an E0-initialized ResNet-18 U-Net operating on 256 x 256 crops. The Stone route uses detector confidence 0.25 and crop probability 0.5. If no box is detected, the app reports no localized region; it does not synthesize a fallback mask.

Tiny non-empty masks can be enlarged for display only. Downloaded mask pixels remain the model output.

### Annotation workflow

```mermaid
flowchart LR
    A["CT images and class labels"] --> B["BiomedParse proposals"]
    B --> C["SAM refinement or recovery"]
    A --> D["Normal: empty mask"]
    A --> E["Stone: local threshold candidates"]
    C --> F["Polygon and mask artifacts"]
    E --> F
    D --> F
    F --> G["Geometry, hash and split checks"]
    G --> H["Training pseudo-labels"]
```

BiomedParse v1 proposed regions, SAM ViT-B refined selected proposals, and recovery or kidney-region thresholding supplied additional candidates. Normal images received background masks. Where available, polygons were saved as LabelMe JSON and rasterized to indexed PNG masks. Overlays support visual inspection. Technical checks do not establish medical correctness.

## Dataset and results

### Classification

| Class | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Normal | 3,502 | 750 | 750 |
| Cyst | 2,299 | 493 | 492 |
| Tumor | 1,598 | 343 | 342 |
| Stone | 952 | 204 | 204 |
| **Total** | **8,351** | **1,790** | **1,788** |

The current classifier's frozen test accuracy is **99.50%**, macro precision **99.55%**, macro recall **98.90%**, and macro F1 **99.21%** (1,788 images, 596 filename-derived groups). Checkpoint selection used validation macro F1; the final test report was generated once. Patient-level independence could not be established, so these image-level scores may be optimistic.

### Segmentation

| Class | Deployed model train | Validation | Test masks recorded | Expanded train |
| --- | ---: | ---: | ---: | ---: |
| Normal | 70 | 15 | 15 | 500 |
| Cyst | 88 | 19 | 23 | 200 |
| Tumor | 103 | 23 | 28 | 320 |
| Stone | 101 | 22 | 29 | 344 |
| **Total** | **362** | **79** | **95** | **1,364** |

The original E0 remains deployed for Cyst and Tumor. The Stone specialist was scored on 131 KSSD-matched validation positives and is separate from the project's frozen final test split. KSSD references were published as threshold-assisted annotation followed by manual refinement, but were not independently reviewed by this project. They are not treated as medical ground truth.

| Validation metric | Dice |
| --- | ---: |
| Cyst | 0.11996 |
| Tumor | 0.38758 |
| Stone | 0.40943 |
| **Mean lesion Dice** | **0.30565** |

Segmentation metrics measure agreement with mostly automatically generated reference masks. Independent medical verification and patient-level linkage were unavailable. The application is a research visualization tool and has no established clinical accuracy.

#### Stone specialist validation

| Model | Mean positive Dice | Mean IoU | Pixel precision | Stone sensitivity | Normal false-positive pixels | False-positive components |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 0.4163 | 0.3387 | 0.6025 | 0.6947 | 1,844 | 275 |
| YOLO11n + crop U-Net | 0.9231 | 0.8636 | 0.9139 | 1.0000 | 0 | 876 |

The group-bootstrap 95% interval for the mean Dice difference was [0.4061, 0.6042] over 75 filename-derived groups (not patient IDs). The specialist produced more disconnected false-positive components than E0, so the overlap score does not imply uniformly cleaner masks. The final test partition was not used.

## Local setup

### Requirements

- Python **3.13** on Windows or Linux x86-64
- Git
- Internet access to install the pinned CPU PyTorch packages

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

Open **http://localhost:8501**. The application loads the bundled checkpoints on first use. CPU inference may take a few seconds.

### Reproducing model runs

The classifier training entry point is `yolo_seg/target600_classify.py`. It expects a prepared, deduplicated `manifest.csv` and image files that are not included in this repository. Use the checkpoint's preprocessing contract and a new output directory:

```powershell
python yolo_seg/target600_classify.py `
  --data path/to/prepared_classifier_data `
  --preprocessing app/assets/runtime/classifier/preprocessing.json `
  --out outputs/classifier_reproduction `
  --epochs 3 --batch 32 --device cpu
```

The Stone detector and crop segmenter training/evaluation implementation is `yolo_seg/stone_two_stage_train.py`; it requires the separately obtained KSSD2025 data and the E0 initialization checkpoint. This repository contains neither dataset images nor generated masks. New runs must use new output directories and preserve the source manifest and model hashes with the results.

## Streamlit Community Cloud

1. Create an app from this GitHub repository and select the `main` branch.
2. Set the entry point to `app/streamlit_app.py`.
3. Select Python 3.13 in the deployment settings.
4. Deploy. The root and app folders contain matching dependency files.

### Optional private similarity bank

The app works with appearance-only checks when the private embedding bank is absent. Full similarity checks require `outputs/input_validation/train_embeddings.npz`. Host that file privately over HTTPS and set the following in Streamlit secrets.

```toml
INPUT_VALIDATION_BANK_URL = "https://your-private-host/path-to-bank"
```

For local use, place the bank at the configured path or set the same environment variable. The app verifies the configured SHA-256 before loading it. Keep the bank and URL private.

| Tier | Behavior |
| --- | --- |
| 1 · Rejected | Blocks invalid files or failed appearance or configured similarity checks. |
| 2 · Caution | Allows prediction with limited appearance-only verification or a similarity warning. |
| 3 · Accepted | Allows prediction after appearance and training-data similarity checks pass. |

The upload limit is 10 MiB, with a minimum size of 128 x 128 pixels and a maximum of 16,777,216 pixels. Input tiers assess suitability for the pipeline and cannot establish a diagnosis.

## Project structure

```text
.
├── app/
│   ├── streamlit_app.py       # Application entry point
│   ├── config.yaml            # Runtime configuration
│   ├── requirements.txt       # Cloud dependency file
│   ├── ui/                    # Analyze, Performance and Method pages
│   └── assets/
│       ├── runtime/           # Checkpoints and recorded metrics
│       ├── samples/           # Eight attributed CT examples
│       └── lucide/            # Interface icons and license
├── src/kidney_ct/
│   ├── networks.py            # ResNet and U-Net model definitions
│   ├── inference.py           # Model loading and prediction
│   ├── stone_inference.py      # YOLO11n + crop U-Net Stone route
│   ├── preprocessing.py       # Image transforms and mask restoration
│   └── input_validation.py    # Input verification
├── docs/
│   ├── assets/pipeline.gif    # Animated overview
│   └── generate_pipeline.py   # Animation generator
└── requirements.txt           # Local dependencies
```

## Data and attribution

This repository is licensed under **GNU AGPL-3.0**; see [`LICENSE`](LICENSE). The Stone detector uses the Ultralytics YOLO11 implementation and its trained model under AGPL-3.0. See [Ultralytics licensing](https://www.ultralytics.com/license) and the [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11) for component terms and attribution.

The bundled demonstration slices come from [CT KIDNEY DATASET: Normal-Cyst-Tumor and Stone](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone) by Muhammad Nazmul Islam, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images are unchanged apart from their filenames.

The Stone specialist was trained using KSSD2025-derived raster references. The [KSSD2025 publication](https://doi.org/10.1109/ACCESS.2025.3610027) describes threshold-assisted preselection followed by manual refinement and reports permission from the original CT dataset authors to use, modify and redistribute the dataset with attribution. The [Kaggle dataset page](https://www.kaggle.com/datasets/murillobouzon/kssd2025-kidney-stone-segmentation-dataset) is the source used for this experiment. The masks are external references and have not been independently verified by this project. No KSSD image or mask is included in this repository; only the trained model weights and summarized metrics are included.

The earlier annotation workflow used [BiomedParse](https://huggingface.co/microsoft/BiomedParse) and [Segment Anything](https://github.com/facebookresearch/segment-anything). Their respective upstream licenses and attribution requirements apply. Lucide icons are distributed with their license in `app/assets/lucide/LICENSE`.
