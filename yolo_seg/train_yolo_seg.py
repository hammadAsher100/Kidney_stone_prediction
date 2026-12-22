"""Train and validate a lightweight Ultralytics instance segmentation model."""

from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path

from common import CLASSES, file_sha256, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n-seg.pt", help="Nano pretrained weights or a local checkpoint")
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "dataset/data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="cpu or CUDA index, e.g. 0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=Path(__file__).parent / "runs")
    parser.add_argument("--name", default="kidney-seg")
    parser.add_argument("--predict", type=Path, help="Optional image or folder to predict after validation")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32 or args.imgsz % 32:
        parser.error("epochs and batch must be positive; imgsz must be a positive multiple of 32")
    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}")
    if Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("--name must be a single directory name")
    import yaml
    data = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    dataset = Path(data["path"]).resolve()
    names = data.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if names != dict(enumerate(CLASSES)):
        parser.error("Dataset names must match the four required class IDs")
    if not all(isinstance(data.get(s), str) for s in ("train", "val")):
        parser.error("Dataset must define train and val directories")
    train_dir, val_dir = ((dataset / data[s]).resolve() for s in ("train", "val"))
    if train_dir == val_dir or not all(p.is_relative_to(dataset) and p.is_dir() for p in (train_dir, val_dir)):
        parser.error("Train and val must be distinct existing directories inside the dataset")
    project = args.project.resolve()
    if project == dataset or project.is_relative_to(dataset) or dataset.is_relative_to(project):
        parser.error("Training output must be separate from the dataset")
    if "test" in data:
        parser.error("Use a train/val-only YAML for this workflow")
    from ultralytics import YOLO
    model_name = args.model
    if model_name in ("yolo11n-seg.pt", "yolo26n-seg.pt"):
        weights = Path(__file__).parent / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        model_name = str(weights / model_name)
    model = YOLO(model_name, task="segment")
    if model.task != "segment":
        parser.error("The checkpoint must be an instance segmentation model")
    initial_path = Path(model_name)
    initial_hash = file_sha256(initial_path) if initial_path.is_file() else None
    model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, workers=0, seed=args.seed,
                deterministic=True, project=str(project), name=args.name, exist_ok=False,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.05, flipud=0.0, fliplr=0.5,
                degrees=3.0, translate=0.02, scale=0.05, shear=0.0, perspective=0.0,
                mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0)
    run = Path(model.trainer.save_dir)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError(f"Training did not produce a best checkpoint: {best}")
    selected = YOLO(str(best), task="segment")
    metrics = selected.val(data=str(args.data.resolve()), split="val", imgsz=args.imgsz,
                           batch=args.batch, device=args.device, workers=0,
                           project=str(run), name="validation", exist_ok=False)
    write_json(run / "run_summary.json", {
        "model": args.model, "initial_weights_sha256": initial_hash,
        "best_checkpoint": str(best), "best_sha256": file_sha256(best),
        "data_yaml_sha256": file_sha256(args.data),
        "manifest_sha256": file_sha256(dataset / "manifest.csv") if (dataset / "manifest.csv").is_file() else None,
        "seed": args.seed,
        "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch, "device": args.device,
        "ultralytics": importlib.metadata.version("ultralytics"),
        "torch": importlib.metadata.version("torch"),
        "validation_mask_map50": float(metrics.seg.map50),
        "validation_mask_map50_95": float(metrics.seg.map),
        "validation_box_map50_95": float(metrics.box.map),
    })
    if args.predict:
        selected.predict(source=str(args.predict), imgsz=args.imgsz, device=args.device,
                         retina_masks=True, save=True, project=str(run), name="predictions",
                         exist_ok=False)
    print(f"Run saved to {run}")


if __name__ == "__main__":
    main()
