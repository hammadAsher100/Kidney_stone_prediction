"""Compare CPU branch checkpoints to E0 on identical frozen validation cases."""
from __future__ import annotations
import csv,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.kidney_ct.networks import UNet
from cpu_specialist_finetune import CLASSES,load_pair,read_rows

ROOT=Path(__file__).resolve().parents[1]

def score(pred,truth):
    p=pred.astype(bool); t=truth.astype(bool); inter=int((p&t).sum())
    denominator=int(p.sum())+int(t.sum()); union=int((p|t).sum())
    return {"dice":float(1.0 if denominator==0 else 2*inter/denominator),
            "iou":float(1.0 if union==0 else inter/union),"intersection":inter,
            "pred_pixels":int(p.sum()),"truth_pixels":int(t.sum())}

def summarize(records):
    if not records: return {"images":0}
    return {"images":len(records),"mean_image_dice":float(np.mean([r["dice"] for r in records])),
            "mean_image_iou":float(np.mean([r["iou"] for r in records])),
            "pixel_precision":sum(r["intersection"] for r in records)/max(1,sum(r["pred_pixels"] for r in records)),
            "pixel_sensitivity":sum(r["intersection"] for r in records)/max(1,sum(r["truth_pixels"] for r in records))}

def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    data=ROOT/"project_data"; out=ROOT/"outputs/cpu_specialists_v1"
    val=read_rows(data/"compliance/split_val.csv")
    normal_sample=set(sorted(r["image_path"] for r in val if r["class"]=="Normal")[:15])
    masks={r["image_path"]:r["mask_path"] for r in read_rows(data/"metadata/image_mask_manifest.csv")}
    payload=torch.load(ROOT/"app/assets/runtime/segmenter/best_checkpoint.pt",map_location="cpu",weights_only=True)
    e0=UNet(payload["base_channels"],payload["encoder"]);e0.load_state_dict(payload["state_dict"]);e0.eval()
    offsets=torch.tensor([0.,2.,-2.,2.])[:,None,None]
    report={"reference":"existing automatic validation masks","split":"frozen validation only","normal_false_positive_sample_per_branch":15,"classes":{}}
    for name,cid in CLASSES.items():
        branch_payload=torch.load(out/f"{name.lower()}_cpu_candidate.pt",map_location="cpu",weights_only=True)
        branch=UNet(payload["base_channels"],payload["encoder"]);branch.head=nn.Conv2d(branch.head.in_channels,2,1)
        branch.load_state_dict(branch_payload["state_dict"]);branch.eval()
        positives=[]; normal=[]
        for row in val:
            if row["class"]=="Normal" and row["image_path"] not in normal_sample: continue
            if row["class"] not in (name,"Normal"): continue
            item={**row,"mask_path":masks.get(row["image_path"],"")}
            x,y=load_pair(item,data,cid,256,False,__import__("random").Random(0))
            truth=y.numpy().astype(bool)
            with torch.inference_mode():
                lo=e0(x[None])[0]
                e0_pred=(lo[cid]+offsets[cid,0,0] > lo[0]+offsets[0,0,0]).numpy()
                branch_pred=(branch(x[None])[0].argmax(0).numpy()==1)
            if row["class"]==name and truth.any():
                a=score(e0_pred,truth); b=score(branch_pred,truth)
                positives.append({"image":row["image_path"],"e0":a,"candidate":b})
            elif row["class"]=="Normal":
                normal.append({"image":row["image_path"],"e0_pixels":int(e0_pred.sum()),"candidate_pixels":int(branch_pred.sum())})
        report["classes"][name]={"e0":summarize([r["e0"] for r in positives]),
             "candidate":summarize([r["candidate"] for r in positives]),
             "normal_cases":len(normal),"normal_false_positive_pixels":{"e0":sum(x["e0_pixels"] for x in normal),"candidate":sum(x["candidate_pixels"] for x in normal)},
             "per_image":positives}
    (out/"paired_validation_comparison.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:{"e0":v["e0"],"candidate":v["candidate"],"normal_false_positive_pixels":v["normal_false_positive_pixels"]} for k,v in report["classes"].items()},indent=2))
if __name__=="__main__":main()
