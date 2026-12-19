"""Frozen-weight inference ablations. Save predictions before comparing scores."""
from dataclasses import replace
from time import perf_counter
import sys
from pathlib import Path

import numpy as np
from PIL import ImageOps
import torch
import yaml

from localization_cases import ROOT, OUT, NAMES, read, check, validation

sys.path.insert(0,str(ROOT))
from src.kidney_ct.inference import load_segmenter, load_unet, predict_mask


def main():
    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    seg = cfg["segmentation"]
    trial = read(ROOT/"outputs/gpu/colab/validation.json")
    if seg["checkpoint_sha256"]!=trial["checkpoint"]:
        raise ValueError("E0 required")
    model = load_segmenter(ROOT,seg,classifier_sha256=cfg["app"]["checkpoint_sha256"])
    path = ROOT/"outputs/gpu/colab/A/last.ckpt"
    check(path, trial["tumor_routing"]["A"]["sha256"])
    state = torch.load(path,map_location="cpu",weights_only=True)
    other = load_unet(ROOT/seg["checkpoint"])
    other.model.load_state_dict(state["model"])
    specialist = replace(model,model=other.model.eval())
    large = replace(model,preprocessing={**model.preprocessing,"image_size":768})
    folder = OUT/"predictions"
    folder.mkdir(parents=True,exist_ok=True)
    for row,image,_,old,new in validation():
        label = row["label"]
        path = folder/(Path(row["image"]).stem+".npz")
        def infer(net, flip=False):
            start = perf_counter()
            mask = np.asarray(predict_mask(ImageOps.mirror(image) if flip else image,net,category=label))
            return (mask[:,::-1] if flip else mask), (perf_counter()-start)*1000
        a,t0 = infer(model)
        if not np.array_equal(a,old):
            raise ValueError(row["image"])
        extras = {}
        if label=="Tumor" and not a.any():
            b,t1 = infer(specialist)
            if not np.array_equal(b,new):
                raise ValueError("A replay mismatch")
            mirror,t2 = infer(specialist,True)
            extras.update(rescue=b,mirror=mirror,t1=t1,t2=t2)
        elif label in ("Stone","Cyst"):
            large_mask,ms = infer(large)
            extras.update(large=large_mask,ms=ms)
        np.savez_compressed(path,old=a,t0=t0,**extras)
        print(path.name,round(t0),flush=True)


if __name__=="__main__":
    main()
