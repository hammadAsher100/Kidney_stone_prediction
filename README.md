# Kidney CT Analyzer

Streamlit application for CT classification and segmentation visualization.

## Run locally

Use Python 3.13 and install the deployment dependencies.

```powershell
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The local default is http://127.0.0.1:8501.

## Streamlit Community Cloud

Select Python 3.13 and `app/streamlit_app.py` as the entry point. The application reads
`app/requirements.txt` and the bundled model checkpoints.

The app includes eight attributed public demonstration slices, two per class.
They come from [CT KIDNEY DATASET by Muhammad Nazmul Islam](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone),
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The images are distributed unchanged with shortened filenames.

The private embedding bank is optional. Without it the app runs appearance-only
checks and marks predictions Tier 2 with a warning. For the full similarity check,
host `outputs/input_validation/train_embeddings.npz` privately over HTTPS and set
`INPUT_VALIDATION_BANK_URL` in Streamlit secrets. The app checks its SHA-256.
Never commit the URL or the bank.

## Model outputs

Classification scores and segmentation visualizations are research outputs.
Exploratory candidates are unverified and may be incorrect. Recorded segmentation
metrics measure overlap with AI-generated reference masks.
