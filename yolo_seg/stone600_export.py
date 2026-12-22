"""Bundle only frozen training/validation artifacts for the private Stone study."""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

from common import file_sha256
from convert_labelme_to_yolo import read_manifest
from target600_data import csv_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    study=root/"yolo_seg/target_600"
    base=study/"colab_return/expanded"; seed=study/"seed"; data=root/"project_data"
    split=data/"metadata/splits.csv"
    summary=json.loads((seed/"summary.json").read_text())
    if file_sha256(split)!=summary["split_sha256"]: raise ValueError("Frozen split changed")
    frozen=read_manifest(split,True)
    rows=csv_rows(base/"manifest.csv"); seen={r["source"] for r in rows}
    pool=[]
    for r in csv_rows(seed/"pool.csv"):
        if r["class"]=="Normal" or r["source"] in seen: continue
        m=frozen.get(r["source"].removeprefix("images/"))
        if not m or m["split"]!="train" or m["group_id"]!=r["group_id"] or m["class"]!=r["class"] or m["is_duplicate_excluded"]!="false" or m.get("exclusion_reason","none") not in ("none",""):
            raise ValueError("Ineligible candidate")
        pool.append(r)
    if args.out.exists(): p.error("Bundle already exists")
    with zipfile.ZipFile(args.out,"x",allowZip64=True) as z:
        def add(path,name,stored=False):
            z.write(path,"study/"+name,compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
        for name in ("common.py","convert_labelme_to_yolo.py","target600_data.py","target600_propose.py","stone600_expand.py","stone600_train.py"):
            add(root/"yolo_seg"/name,"code/"+name)
        add(root/"src/kidney_ct/networks.py","code/networks.py")
        add(root/"app/assets/runtime/segmenter/best_checkpoint.pt","teacher.pt",True)
        add(root/"app/assets/runtime/deployment.json","deployment.json")
        add(split,"raw/metadata/splits.csv")
        add(seed/"summary.json","seed/summary.json")
        buffer=io.StringIO(newline=""); writer=csv.DictWriter(buffer,fieldnames=["source","class","group_id"])
        writer.writeheader(); writer.writerows(pool)
        z.writestr("study/seed/pool.csv",buffer.getvalue(),compress_type=zipfile.ZIP_DEFLATED)
        add(base/"manifest.csv","base/manifest.csv"); add(base/"summary.json","base/summary.json")
        for r in rows:
            if r["split"] not in ("train","val"): raise ValueError("Unexpected split")
            for field in ("image","mask","annotation"):
                add(base/r[field],"base/"+r[field],field!="annotation")
        for r in pool:
            path=(data/r["source"]).resolve()
            if not path.is_relative_to(data/"images"): raise ValueError("Unsafe path")
            add(path,"raw/"+r["source"],True)
        # Routing is computed locally from the deployed classifier on validation images only.
        import sys
        sys.path.insert(0,str(root))
        from PIL import Image
        import torch
        from app.ui.context import Context
        from src.kidney_ct.inference import load_classifier, predict
        torch.set_num_threads(4)
        ctx=Context.load(root/"app/config.yaml"); classifier=load_classifier(ctx.workspace,ctx.settings)
        routing=[]
        for r in rows:
            if r["split"]=="val":
                with Image.open(base/r["image"]) as image:
                    routing.append({"source":r["source"],"category":predict(image,classifier).category})
        buffer=io.StringIO(newline=""); writer=csv.DictWriter(buffer,fieldnames=["source","category"])
        writer.writeheader(); writer.writerows(routing)
        z.writestr("study/routing.csv",buffer.getvalue(),compress_type=zipfile.ZIP_DEFLATED)
        add(study/"colab_comparison/e0_per_image.csv","e0_per_image.csv")
    print("Bundle",args.out,"SHA256",file_sha256(args.out),flush=True)


if __name__=="__main__": main()
