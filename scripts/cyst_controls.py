"""Training controls for unchanged routes and matched latency replay."""
import json
from time import perf_counter
import numpy as np
import torch
import yaml
from PIL import Image
from cyst_regions import ROOT,read,check,rows,grouped
from cyst_peak_replay import OUT,load_classifier,predict
from localization_score import summarize,counts
from src.kidney_ct.inference import load_segmenter,predict_mask


def main():
    torch.set_num_threads(2)
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    classifier = load_classifier(ROOT,cfg["app"])
    segmenter = load_segmenter(ROOT,cfg["segmentation"],classifier_sha256=cfg["app"]["checkpoint_sha256"])
    records = rows(ROOT/"outputs/balanced_500/balanced_500_manifest.csv")
    frozen = {r["relative_path"]:r for r in rows(ROOT/"project_data/metadata/splits.csv")
              if r["split"]=="train" and r["is_duplicate_excluded"]=="false"}
    linked = grouped(records)
    seen = {r["group"] for r in read(OUT/"peaks.json")}
    output = {}
    rng = np.random.default_rng(42)
    rng.shuffle(records)
    for label,k in (("Tumor",2),("Stone",3),("Cyst",1)):
        controls = []
        for r in records:
            if r["class"]!=label or r["confidence_tier"]!="high" or r["split"]!="train":
                continue
            name = r["image"]
            if linked[name] in seen and k!=1:
                continue
            if frozen[name]["class"]!=label or frozen[name]["group_id"]!=r["group_id"]:
                raise ValueError(name)
            seen.add(linked[name])
            path = ROOT/"project_data"/name
            check(path,r["image_sha256"])
            check(ROOT/r["mask_path"],r["mask_sha256"])
            with Image.open(path) as im, Image.open(ROOT/r["mask_path"]) as ref:
                image = im.convert("RGB")
                y = np.asarray(ref)==k
            start = perf_counter()
            route = predict(image,classifier).category
            mask = np.asarray(predict_mask(image,segmenter,category=route))
            ms = 1000*(perf_counter()-start)
            controls.append(dict(image=name,route=route,ms=ms,**counts(y,mask==k)))
            if len(controls)==16:
                break
        print(label,summarize(controls),[r["route"] for r in controls if r["route"]!=label],flush=True)
        output[label] = controls
    (OUT/"controls.json").write_text(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
