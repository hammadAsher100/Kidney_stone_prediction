"""Report GPU and package availability on the active Colab runtime."""

from __future__ import annotations

import importlib.util
import json
import platform

import torch


def main() -> None:
    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "packages": {
            name: importlib.util.find_spec(name) is not None
            for name in ("ultralytics", "segment_anything", "segmentation_models_pytorch", "labelme")
        },
    }
    if torch.cuda.is_available():
        report["gpu_name"] = torch.cuda.get_device_name(0)
        report["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        report["cudnn"] = torch.backends.cudnn.version()
    print(json.dumps(report, indent=2), flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("The requested runtime has no CUDA GPU.")


if __name__ == "__main__":
    main()
