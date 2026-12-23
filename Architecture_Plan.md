# Final deployed architecture

This file describes the currently integrated inference path. Earlier plans for four independent segmentation models, KSSD-derived Cyst/Tumor training and larger automatically generated cohorts were superseded because the experiments did not establish better validation performance.

## Runtime flow

```mermaid
flowchart LR
    A[CT slice] --> B[Input checks]
    B --> C[ImageNet-pretrained ResNet-18 classifier]
    C -->|Normal| N[No segmentation]
    C -->|Cyst or Tumor| E[E0 ResNet-18 U-Net]
    C -->|Stone| Y[YOLO11n detector]
    Y --> R[256 px padded crops]
    R --> U[ResNet-18 U-Net crop segmenter]
    E --> M[Original-size indexed mask]
    U --> M
    M --> V[Overlay and downloads]
```

## Classifier

The four-class classifier uses an ImageNet-pretrained ResNet-18 and a 192 px input. Training used 3,000 online draws per class per epoch for three CPU epochs (12,000 draws per epoch). Selection used validation macro-F1. Its checkpoint is in `app/assets/runtime/classifier/` and its hash plus split metrics are recorded beside it.

## Cyst and Tumor segmentation

E0 remains deployed for both classes. A Cyst specialist and a Tumor specialist were each trained and compared with an E0-derived control on their frozen experiment validation partitions; neither improved validation Dice. Their checkpoints are not deployed. E0's existing class-conditioned decoding offsets remain fixed.

## Stone segmentation

After the classifier predicts Stone, YOLO11n proposes boxes at confidence 0.25, IoU 0.5 and image size 640. Each valid box is expanded to a square crop at scale 2.0, padded at image edges and resized to 256 px. An E0-initialized ResNet-18 U-Net predicts four logits; the Stone probability is compared against background at 0.5. Crop masks are mapped and unioned on the original image grid. No detected boxes produce an empty mask.

Stone weights and their SHA-256 values are stored under `app/assets/runtime/stone/`. Validation results are recorded in `model_card.json` and shown separately from E0 results.

## Evidence limits

The classifier test report was produced once after validation-based selection. Patient IDs are unavailable, so filename-derived groups cannot prove patient independence. Stone Dice and IoU use external KSSD2025 masks matched to the project's validation images. KSSD2025 describes a threshold-assisted annotation workflow with manual refinement, but the references have not been independently checked by this project. These results are agreement measurements, not medical validation. The sealed final test partition was not used for model selection or Stone evaluation.

## Current deployed routing (supersedes earlier active-model sections)

The production classifier from `main` is retained unchanged. It routes Cyst to COCO-pretrained YOLO11s-seg, Tumor to U-Net++ with an ImageNet-pretrained ResNet34 encoder and Stone to the project ResNet18 U-Net with ImageNet encoder initialization. Normal skips segmentation. Specialist training used 250 unique train images, 25 validation images and 25 internal holdout images per abnormal class, group-separated from the prior frozen training partition. The train sampler presents 1,000 stochastic online augmented views per class per epoch.

| Class | Validation Dice | Internal holdout Dice |
|---|---:|---:|
| Cyst | 0.51317 | 0.54130 |
| Tumor | 0.73365 | 0.89283 |
| Stone | 0.77555 | 0.66904 |

Dice/IoU/precision/sensitivity measure agreement with automatic/source-derived references rather than independent medical verification. The 25-image holdout is not the original frozen test partition; it has no Normal negatives, and all Stone references are <=500 pixels. Patient IDs are unavailable. The app uses Cyst confidence 0.25 and NMS IoU 0.70; Tumor/Stone probability 0.50. Tumor weights are deployed in FP16 after confirming a maximum per-image Dice difference of 0.0001811 from full precision on the same internal holdout. Checkpoint hashes and details are in `model/model_manifest.json` and `app/config.yaml`.
