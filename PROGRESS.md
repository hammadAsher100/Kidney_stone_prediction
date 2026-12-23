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

## Current class-routed specialist deployment

This entry supersedes earlier statements above that E0 and the YOLO+crop Stone route are currently active. The current app keeps the production ResNet18 classifier from `main` unchanged (checkpoint SHA-256 `389622b02e93c4d2d359b207b3f915d8d367425714745b611040e3d8f5bf618f`) and routes Cyst, Tumor and Stone outputs to their respective new binary specialists. Normal skips segmentation.

| Specialist | Architecture / initialization | Validation Dice, IoU, precision, sensitivity | Internal holdout Dice, IoU, precision, sensitivity |
|---|---|---|---|
| Cyst | COCO YOLO11s-seg | 0.51317, 0.42117, 0.49894, 0.64277 | 0.54130, 0.44286, 0.48748, 0.67371 |
| Tumor | U-Net++ with ImageNet ResNet34 | 0.73365, 0.63968, 0.70295, 0.83929 | 0.89283, 0.85898, 0.90021, 0.90860 |
| Stone | Project ResNet18 U-Net with ImageNet encoder | 0.77555, 0.67315, 0.76755, 0.82373 | 0.66904, 0.55937, 0.75638, 0.69185 |

Each specialist used 250 unique training images, 25 validation images and 25 internal holdout images sampled by filename-derived duplicate group from the prior frozen training partition (seed 260214). The loader presents 1,000 stochastic online-augmented views per class per epoch. The holdout is not the original frozen test partition. The 25 Stone holdout masks are all <=500 pixels. No Normal negatives were included, so Normal false positives were not measured. References are existing automatic or source-derived masks, not independent medical ground truth. Patient-level independence cannot be established.

The deployed Tumor weights are FP16 to satisfy GitHub’s per-file size limit. The full-precision local checkpoint had mean holdout Dice 0.89282595; the FP16 copy had 0.89282254, maximum per-image absolute difference 0.0001811. The original full-precision model is preserved in the research checkout. The app routes using confidence 0.25 / NMS IoU 0.70 for Cyst and probability threshold 0.50 for Tumor and Stone. Checkpoint hashes, exact model names and cohort data are in `app/config.yaml` and `model/model_manifest.json`.

Verification in the deployment checkout: all eight bundled examples loaded and ran through the production classifier-to-specialist path without exceptions; focused regression suite **41 passed**; source compilation, JSON parsing and `git diff --check` passed. Some abnormal predictions returned empty masks; the UI reports no region localized and does not create fallback labels.

## Streamlit Cloud OpenCV import fix

The live prediction traceback failed while Ultralytics imported `cv2`, before model inference. Streamlit redacted the underlying native-loader exception, so its exact cause is unavailable. Added matching `opencv-python==4.12.0.88` and `opencv-python-headless==4.12.0.88` pins after Ultralytics in both dependency files; the headless wheel is last so its server-safe native module is the imported `cv2`. Python 3.13 local checks imported the pinned headless `cv2` and Ultralytics `YOLO` successfully. `pip install --dry-run --ignore-installed -r app/requirements.txt` resolved successfully with NumPy 2.2.6 and both OpenCV distributions. This dependency fix is ready to trigger a fresh Streamlit rebuild; the redacted Cloud traceback did not expose the exact lower-level exception.
