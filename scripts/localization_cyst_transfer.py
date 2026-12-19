"""Probe grid sensitivity on linked training groups outside the E0 round-one pool."""
import json
import torch
import numpy as np
from PIL import Image
import yaml

from localization_phase import aligned, segmenter_tensor, decode_logits, restore_mask, Letterbox, load_segmenter
from localization_cases import ROOT,OUT,CACHE,read,check
from localization_transfer import rows,grouped
from localization_score import counts,summarize


def main():
    torch.set_num_threads(3)
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    seg = cfg["segmentation"]
    probe = read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]
    if seg["checkpoint_sha256"]!=probe["segmenter"]:
        raise ValueError("E0 required")
    base = load_segmenter(ROOT,seg,classifier_sha256=cfg["app"]["checkpoint_sha256"])
    folder = ROOT/"outputs/balanced_500"
    manifest = folder/"balanced_500_manifest.csv"
    check(manifest,read(folder/"balanced_500_verification_report.json")["manifest_sha256"])
    records = rows(manifest)
    groups = grouped(records)
    split = ROOT/"project_data/metadata/splits.csv"
    check(split,probe["split"])
    train = {r["relative_path"]:r for r in rows(split) if r["split"]=="train"}
    original = {r["group_id"] for r in rows(ROOT/"project_data/metadata/annotation_set.csv")
                if r["split"]=="train" and r["cohort_round"]=="1"}
    excluded = {groups[r["image"]] for r in records if r["group_id"] in original}
    archive = {r["image"]:r for r in read(CACHE/"train.json")}
    box = Letterbox(512,0)
    results = []
    for r in records:
        name = r["image"]
        if r["class"]!="Cyst" or groups[name] in excluded:
            continue
        if (train[name]["group_id"]!=r["group_id"] or train[name]["is_duplicate_excluded"]!="false"
                or r["split"]!="train" or r["confidence_tier"]!="high" or archive[name]["label"]!="Cyst"):
            raise ValueError(name)
        check(ROOT/"project_data"/name,r["image_sha256"])
        check(ROOT/r["mask_path"],r["mask_sha256"])
        check(CACHE/archive[name]["file"],archive[name]["sha"])
        with Image.open(ROOT/"project_data"/name) as source, Image.open(ROOT/r["mask_path"]) as ref:
            image = source.convert("RGB")
            truth = np.asarray(ref)==1
        native,mean = aligned(base.model,segmenter_tensor(image,base.preprocessing).unsqueeze(0))
        def decode(logits):
            return np.asarray(restore_mask(decode_logits(logits,base.offsets,1),box,image.size))
        a,b = decode(native),decode(mean)
        with np.load(CACHE/archive[name]["file"]) as data:
            if not np.array_equal(data["old"],a):
                raise ValueError("Changed E0")
        results.append(dict(image=name,group=groups[name],source=r["annotation_source"],
                            old=counts(truth,a==1),new=counts(truth,b==1)))
        if len(results)%10==0:
            print(len(results),flush=True)
    report = {k:summarize([r[k] for r in results]) for k in ("old","new")}
    report.update(n=len(results),groups=len({r["group"] for r in results}),
                  improved=sum(r["old"]["dice"]<r["new"]["dice"] for r in results),
                  worse=sum(r["old"]["dice"]>r["new"]["dice"] for r in results))
    print(report)
    (OUT/"cyst_transfer.json").write_text(json.dumps(dict(**report,cases=results),indent=2))


if __name__=="__main__":
    main()
