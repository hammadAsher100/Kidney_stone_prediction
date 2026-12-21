# RCC-AID external Cyst and Tumor data

## Why this source

RCC-AID provides 3D kidney CT volumes and voxel masks for kidney, renal mass/tumor, and cyst. Its contrast-enhanced CT and NIfTI format differ substantially from this project's mixed-orientation 2D JPEG data, so this is a separately versioned external research cohort. It is not mixed into `project_data`, used to change the deployed checkpoint, or used to access the sealed project test split.

The source is the [RCC-AID Zenodo record](https://zenodo.org/records/20719257), DOI [10.5281/zenodo.20719257](https://doi.org/10.5281/zenodo.20719257). The publication describes 129 scans from 91 patients. Its annotation protocol uses model-initialized masks corrected by trained annotators, with uncertain cases reviewed by a radiologist. This does not establish that every boundary was independently drawn or verified by a radiologist. The record lists CC BY 4.0 for annotations and CC BY 3.0 for TCGA source images; preserve attribution and confirm the source record's terms before redistribution.

## Reproducible subset

`rcc_aid_external.py` retrieves only image volumes paired with cyst-positive patients and the additional scans belonging to those same patients. It downloads selected members from the source image ZIP by HTTP byte ranges, checks ZIP CRC and per-volume SHA-256, copies source masks, and verifies NIfTI shape and affine agreement. It keeps all selected scans for a patient in one partition.

The current local build selected 30 patients and 44 scans: 24 patients / 37 scans for training, and 6 patients / 7 scans for external validation. Of the selected scans, 35 contain a cyst and 9 are other scans from those same patients. In this NIfTI release inventory, 35 selected scans were cyst-positive; a separate later DICOM conversion reports a different cyst-positive count, so these release inventories should not be conflated.

The axial export uses canonical RAS orientation and a fixed linear HU window of [-200, 300]. Source class 3 (cyst) maps to project mask ID 1, and source class 2 (mass) maps to ID 2. Kidney pixels are not exported as a lesion class. Stone labels are unavailable. The generated slice totals are:

| Split | Slices | Cyst-positive slices | Tumor-positive slices | Cyst pixels | Tumor pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 2,025 | 548 | 898 | 993,084 | 4,462,714 |
| External validation | 299 | 67 | 122 | 75,357 | 1,953,517 |

These are slices, not independent patients. The external validation set has only six patient groups, and all selected patients were selected because at least one scan contained a cyst. It is therefore not a representative estimate of general performance, especially for cyst-negative populations.

## Project overlap screen

The script compares exported external slices only with eligible frozen project train/validation images. It computes exact decoded grayscale-pixel hashes, perceptual hashes, and normalized pixel-descriptor correlations, and writes `cross_source_similarity_candidates.csv`. In the current local run, 2,324 RCC-AID slices were compared with 10,141 eligible project train/validation images; there were zero exact matches and zero strong similarity candidates. Project test paths were removed from the candidate list before any image was opened. Near matches are review candidates, not proof of shared patients or duplicate scans. The project JPEG dataset has no confirmed patient identifiers, so image similarity cannot rule out patient-level overlap.

The CSV, source NIfTI volumes, masks, slice images, and local provenance output live under the ignored `.local_archive/rcc_aid/` directory. Do not commit the data. `provenance.json` records hashes and counts for the local build.

## Next justified use

This source is a promising source of additional Cyst/Tumor supervision, not evidence that Dice will improve. Before mixing it into a training run, use a controlled experiment with patient-level source splits, fixed preprocessing, and the current E0 baseline. Report Cyst and Tumor separately and retain the six-patient external validation set as a small external check. Do not use it to train Stone, and do not select or deploy a model based on this subset alone.

## Reproduction

The script requires `requests`, `pandas`, `numpy`, `nibabel`, and Pillow, plus the project's configuration and split manifest. Source archives and output remain local and ignored.

```powershell
python yolo_seg/rcc_aid_external.py --out .local_archive/rcc_aid/cohort_v1
```

Run `python yolo_seg/rcc_aid_external.py --help` for local metadata, label archive, seed, and worker overrides. A clean run needs the official `metadata.csv` and `labels.zip` in `.local_archive/rcc_aid/`; the image ZIP itself is accessed remotely by byte range, so the full 4.1 GB archive is not downloaded.
