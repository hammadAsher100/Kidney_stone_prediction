"""Resumably generate LabelMe and indexed-mask pseudo labels on CPU.

The source images must be selected from the frozen training split. Generated
outputs are proposals with provenance and confidence proxies, never verified
medical references. Existing mask files are copied without modification.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,random,sys,os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CLASSES=("Normal","Cyst","Tumor","Stone")
COLORS={1:(0,160,230),2:(235,100,30),3:(245,215,40)}

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def sha(path):return hashlib.file_digest(path.open("rb"),"sha256").hexdigest()
def pixel_sha(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert("RGB")); h=hashlib.sha256(f"{a.shape[1]}x{a.shape[0]}:RGB:".encode());h.update(a.tobytes());return h.hexdigest()
def write_csv(path,items):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(key for item in items for key in item)) if items else ["image_path","status"]
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items)
def mask_to_shapes(mask,label,epsilon=.001):
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    shapes=[]
    for c in contours:
        if len(c)>=3 and cv2.contourArea(c)>0:
            peri=cv2.arcLength(c,True); p=cv2.approxPolyDP(c,max(.25,epsilon*peri),True).reshape(-1,2)
            if len(p)>=3:
                shapes.append({"label":label,"points":[[float(x),float(y)] for x,y in p],
                  "group_id":None,"shape_type":"polygon","flags":{},"description":"automatic pseudo-label; boundary unverified"})
    return shapes
def save_item(out,source,row,mask,method,tier,score,flip_iou,reason,*,shapes=None):
    rel=row["image_path"]; cls=row["class"]; image=ROOT/"project_data"/rel
    dest=out/"items"/cls/image.stem
    dest.mkdir(parents=True,exist_ok=True)
    h,w=mask.shape
    Image.fromarray(mask.astype(np.uint8)).save(dest/"mask.png")
    if shapes is None:
        shapes=mask_to_shapes(mask,cls) if cls!="Normal" else []
    payload={"version":"5.0.1","flags":{"auto_generated":True,"unverified_pseudo_label":True,
              "confidence_tier":tier},"shapes":shapes,"imagePath":os.path.relpath(image.resolve(),dest.resolve()).replace("\\","/"),
              "imageData":None,"imageHeight":h,"imageWidth":w}
    (dest/"annotation.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    with Image.open(image) as im: overlay=np.asarray(im.convert("RGB")).copy()
    for i,color in COLORS.items():
        pix=mask==i; overlay[pix]=np.rint(.5*overlay[pix]+.5*np.array(color)).astype(np.uint8)
    Image.fromarray(overlay).save(dest/"overlay.png")
    return {"image_path":rel,"class":cls,"split":"train","group_id":row["group_id"],
        "source_image_sha256":sha(image),"decoded_pixel_sha256":pixel_sha(image),
        "mask_path":str((dest/"mask.png").relative_to(out)).replace("\\","/"),
        "labelme_path":str((dest/"annotation.json").relative_to(out)).replace("\\","/"),
        "overlay_path":str((dest/"overlay.png").relative_to(out)).replace("\\","/"),
        "annotation_source":method,"confidence_tier":tier,"model_score":score,
        "flip_consistency_iou":flip_iou,"status":"accepted_pseudo_label","quality_note":reason}

def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=ROOT/"outputs/auto_cpu_pseudo_v1")
    ap.add_argument("--limit",type=int,default=0,help="Maximum new rows for this invocation, 0 processes the full queue")
    ap.add_argument("--class",dest="class_name",choices=CLASSES)
    ap.add_argument("--cyst-method",choices=("binary_candidate","e0"),default="binary_candidate")
    ap.add_argument("--side",type=int,default=256)
    ap.add_argument("--seed",type=int,default=411)
    args=ap.parse_args()
    if args.limit<0 or args.side%32:ap.error("Invalid limit or side")
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    data=ROOT/"project_data"; queue=rows(data/"compliance/student_annotation_queue.csv")
    from recover_train_masks import training
    split=training()
    mask_manifest={r["image_path"]:r["mask_path"] for r in rows(data/"metadata/image_mask_manifest.csv")}
    annlog={r["image"]:r for r in rows(data/"metadata/annotation_log.csv")}
    state=out/"manifest.csv"; done={r["image_path"]:r for r in rows(state)} if state.exists() else {}
    queue=[r for r in queue if r["image_path"] not in done and r["image_path"] in split]
    if args.class_name:queue=[r for r in queue if r["class"]==args.class_name]
    if args.limit:queue=queue[:args.limit]
    torch.set_num_threads(4)
    from src.kidney_ct.networks import UNet
    from src.kidney_ct.inference import load_unet,segmenter_tensor
    from src.kidney_ct.preprocessing import Letterbox
    e0path=ROOT/"app/assets/runtime/segmenter/best_checkpoint.pt"
    e0payload=torch.load(e0path,map_location="cpu",weights_only=True)
    e0=load_unet(e0path);e0.model.eval()
    cystpayload=torch.load(ROOT/"outputs/cyst_target_proxy/cyst_binary_candidate.pt",map_location="cpu",weights_only=True)
    cyst=UNet(e0payload["base_channels"],e0payload["encoder"]);cyst.head=nn.Conv2d(cyst.head.in_channels,2,1)
    cyst.load_state_dict(cystpayload["state_dict"]);cyst.eval()
    # Load the previously trained KSSD detector + crop model for Stone proposals.
    from stone_two_stage_train import UNet as StoneUNet,predict_two_stage
    from ultralytics import YOLO
    detector=YOLO(str(ROOT/"outputs/stone_two_stage/results/yolo11n_stone_detector_best.pt"))
    stone=StoneUNet();stone.load_state_dict(torch.load(ROOT/"outputs/stone_two_stage/results/stone_crop_unet_e0init.pt",map_location="cpu",weights_only=True)["state_dict"]);stone.eval()
    side=int(e0.preprocessing["image_size"]); prep=e0.preprocessing
    for row in queue:
        rel=row["image_path"]; frozen=split.get(rel)
        if not frozen or frozen["split"]!="train" or frozen["class"]!=row["class"]:
            raise ValueError(f"Not a frozen training source: {rel}")
        source=data/rel
        if row["class"]=="Normal":
            with Image.open(source) as im: width,height=im.size
            mask=np.zeros((height,width),np.uint8)
            record=save_item(out,source,frozen,mask,"dataset_class_zero_mask","high",1.,1.,"Normal class row")
        elif rel in mask_manifest:
            with Image.open(data/mask_manifest[rel]) as m: raw=np.asarray(m.convert("L")).copy()
            if raw.ndim!=2 or not set(np.unique(raw).tolist()).issubset({0,1,2,3}):raise ValueError(f"Invalid existing indexed mask: {rel}")
            mask=np.zeros_like(raw,dtype=np.uint8); mask[raw==CLASSES.index(row["class"])]=CLASSES.index(row["class"])
            if not mask.any():raise ValueError(f"Existing abnormal mask is empty: {rel}")
            record=save_item(out,source,frozen,mask,"reused_existing_mask_artifact","moderate",None,None,"existing automatic source preserved")
        else:
            with Image.open(source) as im: image=im.convert("L"); rgb=np.asarray(image)
            x=segmenter_tensor(image,e0.preprocessing)
            cid=CLASSES.index(row["class"])
            if row["class"]=="Cyst":
                model=cyst if args.cyst_method=="binary_candidate" else e0.model
                method="cyst_binary_e0_finetune" if args.cyst_method=="binary_candidate" else "e0_class_conditioned_cyst"
                with torch.inference_mode():
                    if args.cyst_method=="binary_candidate":
                        probs=model(x[None]).softmax(1)[0,1].numpy()
                        flipped=model(torch.flip(x,[2])[None]).softmax(1)[0,1].flip(1).numpy()
                    else:
                        logits=model(x[None])[0]; probs=torch.stack([logits[0],logits[cid]]).softmax(0)[1].numpy()
                        fl=torch.flip(model(torch.flip(x,[2])[None])[0],[2])
                        flipped=torch.stack([fl[0],fl[cid]]).softmax(0)[1].numpy()
            elif row["class"]=="Stone":
                method="kssd_yolo11n_plus_crop_unet"
                pred,_=predict_two_stage(detector,stone,rgb,"cpu")
                binary=pred.astype(bool); flipped=None
            else:
                model=e0.model;method="e0_class_conditioned"
                with torch.inference_mode():
                    logits=model(x[None])[0]
                    pair=torch.stack([logits[0],logits[cid]])
                    probs=pair.softmax(0)[1].numpy()
                    flipped=torch.flip(model(torch.flip(x,[2])[None])[0], [2])
                    flipped=torch.stack([flipped[0],flipped[cid]]).softmax(0)[1].numpy()
            if row["class"]=="Stone":
                score=None; consistency=None
            else:
                binary=probs>.5;score=float(probs[binary].mean()) if binary.any() else 0.
                fb=flipped>.5
                consistency=float((binary&fb).sum()/max(1,(binary|fb).sum()))
            if row["class"]=="Stone":
                mask=(binary.astype(np.uint8)*cid)
            else:
                # nearest-neighbor restore to the source size, preserving small pixels.
                with Image.open(source) as im: size=im.size
                restored=Letterbox(side, prep["padding_value"]).inverse_mask(
                    Image.fromarray(binary.astype(np.uint8)*cid), size)
                mask=np.asarray(restored,dtype=np.uint8).copy()
            frac=float(np.count_nonzero(mask)/mask.size)
            if score is not None and score>=.80 and consistency is not None and consistency>=.70 and 0<frac<=.20:tier="high"
            elif ((score is not None and score>=.65 and consistency is not None and consistency>=.50 and 0<frac<=.20)
                  or (row["class"]=="Stone" and 0<frac<=.20)):tier="moderate"
            else:
                record={"image_path":rel,"class":row["class"],"split":"train","group_id":frozen["group_id"],
                    "source_image_sha256":sha(source),"decoded_pixel_sha256":pixel_sha(source),
                    "annotation_source":method,"confidence_tier":"low","model_score":score,
                    "flip_consistency_iou":consistency,"status":"rejected_pseudo_label",
                    "quality_note":"failed frozen score, consistency, or area gate"}
                done[rel]=record;write_csv(state,list(done.values()));continue
            mask[mask>0]=cid
            record=save_item(out,source,frozen,mask,method,tier,score,consistency,"automatic model proposal; unverified")
            record["geometry"]="native" if row["class"]=="Stone" else "inverse_letterbox"
        done[rel]=record
        write_csv(state,list(done.values()))
        if len(done)%25==0:print(json.dumps({"processed":len(done),"accepted":sum(r["status"]=="accepted_pseudo_label" for r in done.values()),"class":row["class"]}),flush=True)
    summary={"total_processed":len(done),"accepted":sum(r["status"]=="accepted_pseudo_label" for r in done.values()),
        "rejected":sum(r["status"]=="rejected_pseudo_label" for r in done.values()),
        "by_class":{c:{"accepted":sum(r["class"]==c and r["status"]=="accepted_pseudo_label" for r in done.values()),
          "rejected":sum(r["class"]==c and r["status"]=="rejected_pseudo_label" for r in done.values())} for c in CLASSES},
        "reference_status":"unverified automatic pseudo-labels","source_split":"frozen training only","side":side}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":run()
