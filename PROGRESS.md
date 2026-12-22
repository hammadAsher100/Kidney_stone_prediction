# Project progress

## Final model integration — 2026-12-22

Implemented on `main` from the current `origin/main` baseline. The runtime now uses a four-class ResNet-18 classifier, keeps E0 for Cyst and Tumor, and routes classifier-predicted Stone cases through a YOLO11n detector followed by a ResNet-18 U-Net crop segmenter. Normal predictions skip segmentation. A Stone image with no detector boxes returns an empty mask; no synthetic region is drawn.

### Classifier checkpoint

- Architecture: ImageNet-pretrained ResNet-18, four classes.
- Training: CPU, 3 epochs, 12,000 online draws per epoch (3,000 per class), AdamW; checkpoint selected by validation macro F1.
- Unique split counts: 8,351 train, 1,790 validation, 1,788 test.
- Validation: accuracy 98.88%, macro F1 98.55%.
- Final frozen test (one report after validation selection): accuracy 99.50%, macro precision 99.55%, macro recall 98.90%, macro F1 99.21%.
- Checkpoint SHA-256: `389622b02e93c4d2d359b207b3f915d8d367425714745b611040e3d8f5bf618f`.
- Test images are not patient-independent: only filename-derived groups are available. Treat image-level scores as potentially optimistic.

### Stone specialist

- Architecture: YOLO11n detector (`imgsz=640`, confidence `0.25`, IoU `0.5`) plus an E0-initialized ResNet-18 U-Net on 256-pixel padded crops (scale `2.0`, foreground probability `0.5`).
- Evaluation: 131 KSSD-matched validation positive images; no sealed project test images or masks were read or scored.
- Mean positive Dice `0.92313`, IoU `0.86365`, pixel precision `0.91394`, sensitivity `1.0`.
- Normal false-positive pixels: `0`.
- False-positive components: `876` for the specialist vs `275` for E0. This is a real quality tradeoff and remains visible in the Performance page.
- Group-bootstrap 95% interval for mean Dice difference: `[0.40612, 0.60420]` over 75 filename-derived groups, not patient IDs.
- KSSD external references are unverified by this project and are not independent medical ground truth. Patient independence cannot be established.
- Detector SHA-256: `f38ed38c971f654a9aeeaab7477da9c6dd4653be19e9efa7596b0b7e1b0dd950`.
- Crop U-Net SHA-256: `a62ac9fbce1ac0d47eafbe9486ee47a37a4e2c4d72649a89abe8d851c2b885ac`.

### Cyst and Tumor

No new Cyst or Tumor specialist is deployed. The recent CPU Cyst candidate scored 0.2050 validation Dice against an E0-derived control at 0.2459. The Tumor candidate scored 0.3800 against its E0-derived control at 0.4320. Both candidates underperformed on validation; the final test masks had a different proportion of E0-prior pseudo-labels and were not used to select either model. E0 remains routed for both classes.

### Verification and remaining deployment checks

- Model loading and a CPU inference smoke test succeeded with the new classifier, E0, YOLO detector and crop U-Net.
- Routing regression tests: 3 passed; compilation passed.
- The local Streamlit process and public Streamlit deployment still need a post-push browser check.
- No model metrics are clinical accuracy claims.
