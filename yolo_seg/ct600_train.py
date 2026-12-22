"""Fine-tune the prior YOLO segmenter for Cyst and Tumor on the expanded cohort."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import yaml

from common import CLASSES, labelme_polygons, write_csv
from target600_data import csv_rows
from target600_evaluate import measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "weights", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=6)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output must be new")
    from ultralytics import YOLO
    args.out.mkdir(parents=True)
    dataset=args.out/"dataset"
    rows=csv_rows(args.data/"manifest.csv")
    for row in rows:
        split=row["split"]
        if split not in ("train","val"):
            raise ValueError("Unexpected split")
        image=args.data/row["image"]
        dest=dataset/split/"images"/image.name
        label=dataset/split/"labels"/(image.stem+".txt")
        dest.parent.mkdir(parents=True,exist_ok=True)
        label.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(image.resolve())
        annotation=json.loads((args.data/row["annotation"]).read_text(encoding="utf-8"))
        polygons, warnings=labelme_polygons(annotation,annotation["imageWidth"],annotation["imageHeight"])
        if warnings:
            raise ValueError(str(warnings))
        width,height=annotation["imageWidth"],annotation["imageHeight"]
        lines=[]
        for cls,points in polygons:
            if cls in (1,2):
                lines.append(str(cls)+" "+" ".join(f"{x/width:.10f} {y/height:.10f}" for x,y in points))
        label.write_text("\n".join(lines)+("\n" if lines else ""),encoding="utf-8")
    config=dataset/"data.yaml"
    config.write_text(yaml.safe_dump({"path":str(dataset.resolve()),"train":"train/images","val":"val/images",
                                      "names":dict(enumerate(CLASSES))},sort_keys=False))
    model=YOLO(str(args.weights),task="segment")
    model.train(data=str(config),classes=[1,2],epochs=args.epochs,imgsz=512,batch=8,device=args.device,
                workers=0,project=str(args.out/"runs"),name="cyst_tumor",exist_ok=False,
                optimizer="AdamW",lr0=.0003,lrf=.1,warmup_epochs=1,seed=42,deterministic=True,
                hsv_h=0.,hsv_s=0.,hsv_v=.05,degrees=3.,translate=.02,scale=.05,
                flipud=0.,fliplr=.5,mosaic=0.,mixup=0.,copy_paste=0.,plots=False,verbose=False)
    checkpoint=args.out/"runs/cyst_tumor/weights/best.pt"
    shutil.copy2(checkpoint,args.out/"best.pt")
    model=YOLO(str(args.out/"best.pt"),task="segment")
    records=[]
    for row in (r for r in rows if r["split"]=="val"):
        with Image.open(args.data/row["image"]) as im:
            image=im.convert("RGB")
        with Image.open(args.data/row["mask"]) as im:
            truth=np.asarray(im).copy()
        result=model.predict(image,imgsz=512,device=args.device,conf=.25,classes=[1,2],
                             retina_masks=True,verbose=False)[0]
        pred=np.zeros(truth.shape,dtype="uint8")
        if result.masks is not None:
            masks=result.masks.data.cpu().numpy()
            labels=result.boxes.cls.cpu().numpy().astype(int)
            scores=result.boxes.conf.cpu().numpy()
            if masks.shape[1:] != truth.shape:
                raise ValueError("Prediction geometry mismatch")
            for i in np.argsort(scores):
                if labels[i] in (1,2):
                    pred[masks[i]>.5]=labels[i]
        for idx,cls in ((1,"Cyst"),(2,"Tumor")):
            records.append({"source":row["source"],"group_id":row["group_id"],
                            "image_class":row["class"],"lesion":cls,**measure(pred,truth,idx)})
    write_csv(args.out/"per_image.csv",list(records[0]),records)
    # The training dataset consists of symlinks to the cohort and is not part of the result.
    print("Cyst/Tumor study complete",flush=True)


if __name__ == "__main__":
    main()
