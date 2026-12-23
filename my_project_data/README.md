# Local annotation workspace

The full `my_project_data` working set is kept locally and is not stored in this Git repository. It contains source images, masks, overlays, annotation JSON, training bundles, checkpoints and experiment results. The current local copy is approximately 1.55 GiB across 14,035 files; its largest bundle is about 106 MiB.

This pointer file is tracked so the project documents where the annotation workspace belongs. The data itself is excluded to keep the application repository within GitHub file and repository limits and to avoid publishing image data or derived annotations without a separate license and release review.

The Streamlit application does not need this folder at runtime. Active deployable checkpoints and the method/metrics summary are under `model/` and `app/assets/runtime/`.
