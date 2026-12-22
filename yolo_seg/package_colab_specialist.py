"""Package one recovered class at a time for an authenticated Colab session."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

COHORT_SHA256 = "5987db12b3f54109a1bbb024c24ba623d8a1f2b5a292463e5eac60893840c926"
E0_SHA256 = "34f4fb35079776ec03c23a4be42d8b5a98594a01e352ecd2a26745ed153146a0"


def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def copy_verified(source: Path, target: Path, expected: str) -> None:
    target.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256()
    with source.open("rb") as inp,target.open("wb") as out:
        for block in iter(lambda:inp.read(1024*1024),b""):
            h.update(block);out.write(block)
    if h.hexdigest()!=expected:
        target.unlink(missing_ok=True)
        raise ValueError(f"Hash mismatch while packaging {source}")


def package_common(e0:Path, trainer:Path, out:Path)->None:
    if out.exists():raise FileExistsError(out)
    if digest(e0)!=E0_SHA256:raise ValueError("E0 checkpoint hash differs from the recorded deployment.")
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.write(e0,"shared/e0.pt")
        z.write(trainer,"shared/train_specialist.py")
        z.writestr("shared/input_hashes.json",json.dumps({"e0_sha256":E0_SHA256,
                                                           "trainer_sha256":digest(trainer)},indent=2)+"\n")


def package_dataset(cls:str,manifest:Path,project_root:Path,cohort_manifest:Path,
                    stage:Path,out:Path)->dict:
    if out.exists() or stage.exists():raise FileExistsError(f"Refusing to overwrite {out} or {stage}")
    if digest(cohort_manifest)!=COHORT_SHA256:raise ValueError("Recovered cohort manifest hash mismatch.")
    with manifest.open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["class"]==cls]
    counts={split:sum(r["experiment_split"]==split for r in rows)
            for split in ("train","val","experiment_test")}
    expected={"Cyst":{"train":490,"val":25,"experiment_test":25},
              "Tumor":{"train":650,"val":25,"experiment_test":25}}[cls]
    if counts!=expected:raise ValueError(f"{cls} frozen split mismatch: {counts}")
    stage.mkdir(parents=True)
    output_rows=[]
    for i,row in enumerate(rows):
        image_source=(project_root/row["image_path"]).resolve()
        mask_source=(cohort_manifest.parent/row["mask_path"]).resolve()
        image_name=f"images/{i:04d}_{Path(row['image_path']).name}"
        mask_name=f"masks/{i:04d}_{Path(row['image_path']).stem}.png"
        copy_verified(image_source,stage/image_name,row["source_image_sha256"])
        copy_verified(mask_source,stage/mask_name,row["mask_sha256"])
        output_rows.append({"class":cls,"experiment_split":row["experiment_split"],"group_id":row["group_id"],
                            "image_file":image_name,"mask_file":mask_name,
                            "image_sha256":row["source_image_sha256"],"mask_sha256":row["mask_sha256"],
                            "mask_source":row["mask_source"],"confidence_tier":row["confidence_tier"],
                            "annotation_source":row["annotation_source"]})
    with (stage/"manifest.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(output_rows[0]));writer.writeheader();writer.writerows(output_rows)
    info={"class":cls,"counts":counts,"experiment_manifest_sha256":digest(manifest),
          "cohort_manifest_sha256":COHORT_SHA256,"patient_ids_available":False,
          "labels":"automatic/legacy recovered masks; not medical ground truth"}
    (stage/"package_info.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(stage.rglob("*")):
            if path.is_file():z.write(path,path.relative_to(stage).as_posix())
    return {**info,"archive":str(out),"archive_bytes":out.stat().st_size,
            "archive_sha256":digest(out),"staging_directory":str(stage)}


def main()->None:
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="kind",required=True)
    common=sub.add_parser("common")
    common.add_argument("--e0",type=Path,required=True)
    common.add_argument("--trainer",type=Path,default=Path(__file__).with_name("colab_specialist_train.py"))
    common.add_argument("--out",type=Path,required=True)
    data=sub.add_parser("dataset")
    data.add_argument("--class",dest="cls",choices=("Cyst","Tumor"),required=True)
    data.add_argument("--manifest",type=Path,required=True)
    data.add_argument("--project-root",type=Path,required=True)
    data.add_argument("--cohort-manifest",type=Path,required=True)
    data.add_argument("--stage",type=Path,required=True)
    data.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.kind=="common":
        package_common(a.e0,a.trainer,a.out);print(f"created {a.out} ({a.out.stat().st_size} bytes)")
    else:
        print(json.dumps(package_dataset(a.cls,a.manifest,a.project_root,a.cohort_manifest,a.stage,a.out),indent=2))


if __name__=="__main__":main()
