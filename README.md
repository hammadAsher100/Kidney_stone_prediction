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
    D -->|"Cyst, Tumor or Stone"| F["Class-conditioned U-Net"]
    F --> G["Restore original geometry"]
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
    A --> E["Grayscale letterbox to 512 x 512"]
    E --> F["ResNet-18 encoder"]
    F --> G["U-Net decoder with skip connections"]
    G --> H["Four pixel logits"]
    D --> I["Select lesion class"]
    H --> J["Compare selected class with background"]
    I --> J
    J --> K["Restore mask to original dimensions"]
```

The classifier uses ImageNet-pretrained weights and a four-class head. Its model input is 192 x 192. The segmenter uses an ImageNet-initialized ResNet-18 encoder and a U-Net decoder. It predicts background, Cyst, Tumor and Stone pixel labels. Normal classifications skip segmentation. The deployed decoding record applies fixed class offsets and binds them to the selected checkpoints.

When the decoded mask is empty, the app may show an approximate or exploratory region from model evidence. These regions are unverified. Display enlargement improves visibility without changing downloaded mask pixels.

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

The recorded classification test accuracy is **99.22%** and macro F1 is **98.91%**. These are image-level results. Patient-level independence could not be established.

### Segmentation

| Class | Deployed model train | Validation | Test masks recorded | Expanded train |
| --- | ---: | ---: | ---: | ---: |
| Normal | 70 | 15 | 15 | 500 |
| Cyst | 88 | 19 | 23 | 200 |
| Tumor | 103 | 23 | 28 | 320 |
| Stone | 101 | 22 | 29 | 344 |
| **Total** | **362** | **79** | **95** | **1,364** |

The expanded cohort adds training images for experiments. The deployed checkpoint retains its original training cohort. Segmentation test masks were recorded in the inventory and kept sealed for model selection.

| Validation metric | Dice |
| --- | ---: |
| Cyst | 0.11996 |
| Tumor | 0.38758 |
| Stone | 0.40943 |
| **Mean lesion Dice** | **0.30565** |

Segmentation metrics measure agreement with mostly automatically generated reference masks. Independent medical verification and patient-level linkage were unavailable. The application is a research visualization tool and has no established clinical accuracy.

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
│   ├── preprocessing.py       # Image transforms and mask restoration
│   ├── input_validation.py    # Input verification
│   └── app_localization.py    # Approximate localization policy
├── docs/
│   ├── assets/pipeline.gif    # Animated overview
│   └── generate_pipeline.py   # Animation generator
└── requirements.txt           # Local dependencies
```

## Data and attribution

The bundled demonstration slices come from [CT KIDNEY DATASET: Normal-Cyst-Tumor and Stone](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone) by Muhammad Nazmul Islam, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images are unchanged apart from their filenames.

The annotation workflow uses [BiomedParse](https://huggingface.co/microsoft/BiomedParse) and [Segment Anything](https://github.com/facebookresearch/segment-anything). Their respective upstream licenses and attribution requirements apply. Lucide icons are distributed with their license in `app/assets/lucide/LICENSE`.
