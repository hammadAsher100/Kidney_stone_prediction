"""Evaluate a frozen classifier checkpoint once on a supplied split manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from training.common import ManifestImages, classifier_model, classifier_transform, evaluate_classifier, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="A single split CSV with image/image_path,class,split,group_id.")
    parser.add_argument("--checkpoint", type=Path, default=Path("model/classifier_model.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite metrics: {args.out}")
    all_rows = read_manifest(args.manifest)
    splits = {row["split"] for row in all_rows}
    if not splits <= {"train", "val"}:
        raise ValueError("This evaluator refuses test rows; the final test stays sealed.")
    rows = [row for row in all_rows if row["split"] == "val"]
    if not rows:
        raise ValueError("The manifest contains no validation rows.")
    split = "val"
    config = yaml.safe_load(Path("app/config.yaml").read_text(encoding="utf-8"))
    preprocessing = config["app"]["preprocessing"]
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if payload.get("classes") != ["Normal", "Cyst", "Tumor", "Stone"]:
        raise ValueError("Checkpoint class order differs from the app contract.")
    if payload.get("preprocessing") != preprocessing:
        raise ValueError("Checkpoint preprocessing differs from the app contract.")
    model = classifier_model(pretrained=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    device = torch.device(args.device)
    model.to(device)
    if device.type == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    dataset = ManifestImages(args.data_root.resolve(), rows, classifier_transform(preprocessing, training=False))
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    metrics = evaluate_classifier(model, loader, device)
    metrics.update({"split": split, "n_images": len(rows), "model_selection_used_test": False,
                    "checkpoint": str(args.checkpoint),
                    "interpretation": "classification agreement with the supplied folder labels"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
