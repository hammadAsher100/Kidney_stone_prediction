"""Paired E0 comparison for CPU pseudo-label specialists on frozen validation.

Validation references are existing automatic masks. This script reports
agreement proxies, not independently verified segmentation quality.
"""
from __future__ import annotations
import json, random, sys
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "yolo_seg"))
sys.path.insert(0, str(ROOT))
from cpu_specialist_finetune import load_pair, read_rows
from src.kidney_ct.networks import UNet

CLASSES = {"Cyst": 1, "Tumor": 2, "Stone": 3}

def metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    p, t = pred.astype(bool), truth.astype(bool)
    inter = int((p & t).sum())
    return {"dice": 1.0 if not (p.sum() + t.sum()) else 2 * inter / (p.sum() + t.sum()),
            "iou": 1.0 if not (p | t).any() else inter / int((p | t).sum()),
            "intersection": inter, "pred_pixels": int(p.sum()), "truth_pixels": int(t.sum())}

def group_bootstrap(values: list[dict], n: int = 2000, seed: int = 3301) -> list[float] | None:
    groups: dict[str, list[float]] = {}
    for row in values:
        groups.setdefault(str(row["group_id"]), []).append(row["delta_dice"])
    keys = sorted(groups)
    if len(keys) < 3:
        return None
    rng = random.Random(seed)
    estimates = []
    for _ in range(n):
        sampled = [rng.choice(keys) for _ in keys]
        scores = [v for key in sampled for v in groups[key]]
        estimates.append(float(np.mean(scores)))
    return [float(np.quantile(estimates, .025)), float(np.quantile(estimates, .975))]

def main() -> None:
    torch.set_num_threads(4)
    data = ROOT / "project_data"
    val = read_rows(data / "compliance/split_val.csv")
    masks = {r["image_path"]: r["mask_path"] for r in read_rows(data / "metadata/image_mask_manifest.csv")}
    payload = torch.load(ROOT / "app/assets/runtime/segmenter/best_checkpoint.pt", map_location="cpu", weights_only=True)
    results = {"reference": "frozen validation automatic masks; not independent ground truth",
               "split": "validation only", "resolution": 256, "normal_sample_per_class": 15, "classes": {}}
    for name, cid in CLASSES.items():
        e0 = UNet(payload["base_channels"], payload["encoder"])
        e0.load_state_dict(payload["state_dict"]); e0.eval()
        cp = torch.load(ROOT / f"outputs/cpu_pseudo_specialists_v2/{name.lower()}_candidate.pt",
                        map_location="cpu", weights_only=True)
        candidate = UNet(cp["base_channels"], cp["encoder"])
        candidate.head = nn.Conv2d(candidate.head.in_channels, 2, 1)
        candidate.load_state_dict(cp["state_dict"]); candidate.eval()
        positives = [r for r in val if r["class"] == name and r["image_path"] in masks]
        normals = sorted([r for r in val if r["class"] == "Normal"], key=lambda r: r["image_path"])[:15]
        positive_records, normal_records = [], []
        with torch.inference_mode():
            for row in positives + normals:
                item = {**row, "mask_path": masks.get(row["image_path"], "")}
                x, y = load_pair(item, data, cid, 256, False, random.Random(0))
                e0_logits = e0(x[None])[0]
                # Match E0's deployed class-specific logit offsets used by the
                # frozen inference policy, while specialist decoding is binary.
                offsets = torch.tensor([0., 2., -2., 2.])[:, None, None]
                ep = (e0_logits + offsets).argmax(0).numpy() == cid
                cpred = candidate(x[None])[0].argmax(0).numpy() == 1
                truth = y.numpy().astype(bool)
                if row["class"] == name:
                    em, cm = metrics(ep, truth), metrics(cpred, truth)
                    positive_records.append({"image": row["image_path"], "group_id": row["group_id"],
                                             "e0_dice": em["dice"], "candidate_dice": cm["dice"],
                                             "delta_dice": cm["dice"] - em["dice"],
                                             "e0_iou": em["iou"], "candidate_iou": cm["iou"]})
                else:
                    e_num, _ = cv2.connectedComponents(ep.astype(np.uint8), 8)
                    c_num, _ = cv2.connectedComponents(cpred.astype(np.uint8), 8)
                    normal_records.append({"image": row["image_path"], "group_id": row["group_id"],
                                           "e0_fp_pixels": int(ep.sum()), "candidate_fp_pixels": int(cpred.sum()),
                                           "e0_components": max(0, e_num - 1), "candidate_components": max(0, c_num - 1)})
        inter = sum(r["intersection"] for r in [])
        vals = [r["delta_dice"] for r in positive_records]
        results["classes"][name] = {
            "positive_cases": len(positive_records),
            "groups": len({r["group_id"] for r in positive_records}),
            "e0_mean_dice": float(np.mean([r["e0_dice"] for r in positive_records])) if vals else 0.,
            "candidate_mean_dice": float(np.mean([r["candidate_dice"] for r in positive_records])) if vals else 0.,
            "mean_delta_dice": float(np.mean(vals)) if vals else 0.,
            "group_bootstrap_95pct_ci_delta_dice": group_bootstrap(positive_records),
            "normal_cases": len(normal_records),
            "normal_fp_pixels_e0": sum(r["e0_fp_pixels"] for r in normal_records),
            "normal_fp_pixels_candidate": sum(r["candidate_fp_pixels"] for r in normal_records),
            "normal_fp_components_e0": sum(r["e0_components"] for r in normal_records),
            "normal_fp_components_candidate": sum(r["candidate_components"] for r in normal_records),
            "per_image": positive_records,
        }
    out = ROOT / "outputs/cpu_pseudo_specialists_v2/paired_validation_comparison.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {q: v[q] for q in ("positive_cases", "e0_mean_dice", "candidate_mean_dice",
          "mean_delta_dice", "group_bootstrap_95pct_ci_delta_dice", "normal_fp_pixels_e0",
          "normal_fp_pixels_candidate", "normal_fp_components_e0", "normal_fp_components_candidate")}
          for k, v in results["classes"].items()}, indent=2))

if __name__ == "__main__":
    main()
