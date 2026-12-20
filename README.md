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

The input validator also requires its private embedding bank. Keep
`outputs/input_validation/train_embeddings.npz` private. Host it at an
access-controlled HTTPS URL and set `INPUT_VALIDATION_BANK_URL` in the app's
Streamlit secrets. The application verifies the file's configured SHA-256 before
using it. A time-limited URL must be refreshed before expiry. Never commit the
URL or the bank. Prediction requires the bank.

The local project data directory enables the curated sample buttons. Raw CT
images are excluded from this public repository. Cloud users can upload a slice.

## Model outputs

Classification scores and segmentation visualizations are research outputs.
Exploratory candidates are unverified and may be incorrect. Recorded segmentation
metrics measure overlap with AI-generated reference masks.
