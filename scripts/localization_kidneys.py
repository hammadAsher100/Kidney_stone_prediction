"""Diagnostic prompts only. Never pass these regions to the deployed model."""
import numpy as np
import sys
import torch
from PIL import Image
from localization_cases import ROOT, OUT, validation

sys.path.insert(0,str(ROOT))
from src.kidney_ct.biomedparse_v1 import load_text_predictor

if __name__ == "__main__":
    torch.set_num_threads(4)
    assets = ROOT/"outputs/auto_local_cpu"
    predictor = load_text_predictor(assets/"BiomedParse",
        ROOT/"outputs/annotation_checkpoints/biomedparse_v1.pt", assets/"clip_tokenizer", device="cpu")
    folder = OUT/"kidney_proxy"
    folder.mkdir(parents=True, exist_ok=True)
    for r, im, *_ in validation():
        if r["category"]=="Normal":
            continue
        path = folder/(r["file"].split("/")[-1].replace(".npz",".png"))
        if not path.exists():
            region = np.asarray(predictor(np.asarray(im),"kidney")) > .5
            if region.shape!=im.size[::-1]:
                raise ValueError(r["image"])
            Image.fromarray(region).save(path)
            print(path.name, int(region.sum()),flush=True)
