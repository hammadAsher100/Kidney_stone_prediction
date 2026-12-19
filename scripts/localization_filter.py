"""Learn false-component suppression from high-tier train Cysts. No proposal labels at inference."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
import sklearn

if __package__:
    from .localization_cases import ROOT, OUT, CACHE, check, read, validation
else:
    from localization_cases import ROOT, OUT, CACHE, check, read, validation


def components(gray, mask):
    ids,n = ndi.label(mask,np.ones((3,3)))
    h,w = gray.shape
    features = []
    for i in range(1,n+1):
        region = ids==i
        y,x = np.nonzero(region)
        ring = (ndi.maximum_filter(region,size=11) & ~region)
        vals = gray[region]
        context = gray[ring] if ring.any() else vals
        features.append([len(x)/(w*h),x.mean()/w,y.mean()/h,abs(x.mean()/w-.5),
                         (np.ptp(x)+1)/(np.ptp(y)+1),len(x)/((np.ptp(x)+1)*(np.ptp(y)+1)),
                         vals.mean(),vals.std(),context.mean(),context.std(),
                         float(np.median(vals))-float(np.median(context))])
    return ids,np.asarray(features)


def grouped(rows):
    parents = {}
    def root(k):
        while k in parents:
            k = parents[k]
        return k
    for r in rows:
        a,b = root(r["group_id"]),root(r["near_duplicate_group_id"])
        if a!=b:
            parents[a]=b
    return {r["image"]:root(r["group_id"]) for r in rows}


def apply_filter(model,gray,pred):
    ids,features = components(gray,pred==1)
    if not len(features):
        return pred
    keep = np.r_[False,model.predict_proba(features)[:,1]>=.5]
    return keep[ids].astype(np.uint8)


def score(y,p):
    return 2*int((y & p).sum())/int(y.sum()+p.sum())


def main():
    OUT.mkdir(exist_ok=True)
    base = ROOT/"outputs/balanced_500"
    manifest = base/"balanced_500_manifest.csv"
    sha = read(base/"balanced_500_verification_report.json")["manifest_sha256"]
    check(manifest,sha)
    split = ROOT/"project_data/metadata/splits.csv"
    check(split,read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]["split"])
    with split.open(encoding="utf-8-sig") as f:
        frozen = {r["relative_path"]:r for r in csv.DictReader(f) if r["split"]=="train"}
    with manifest.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    groups = grouped(rows)
    records = {r["image"]:r for r in rows if r["class"]=="Cyst" and r["split"]=="train"
               and r["confidence_tier"]=="high"}
    cases = read(CACHE/"train.json")
    if len(cases)!=200 or {r["image"] for r in cases}!=set(records):
        raise ValueError("Training cohort changed")
    samples = []
    for case in cases:
        name = case["image"]
        r = records[name]
        if frozen[name]["group_id"]!=r["group_id"] or frozen[name]["is_duplicate_excluded"]!="false":
            raise ValueError(name)
        image = ROOT/"project_data"/name
        check(image,r["image_sha256"])
        check(ROOT/r["mask_path"],r["mask_sha256"])
        cache = CACHE/"train/Cyst"/(Path(name).stem+".npz")
        check(cache,case["sha"])
        with Image.open(image) as im, np.load(cache) as archive, Image.open(ROOT/r["mask_path"]) as mask:
            y = archive["truth"]
            if not np.array_equal(mask,y):
                raise ValueError(name)
            pred = archive["old"]
            gray = np.asarray(im.convert("L"))
            ids,x = components(gray,pred==1)
            samples.append((groups[name],ids,x,y==1))
    group_ids = np.array([s[0] for s in samples])
    settings = dict(n_estimators=192,min_samples_leaf=4,class_weight="balanced",random_state=42,n_jobs=1)
    def fit(indices):
        features,labels,weights = [],[],[]
        for i in indices:
            group,ids,x,y = samples[i]
            for j,feature in enumerate(x,1):
                features.append(feature)
                labels.append(bool(np.any((ids==j)&y)))
                weights.append(1/(len(x)*sum(group_ids==group)))
        return ExtraTreesClassifier(**settings).fit(features,labels,sample_weight=weights)
    folds = []
    for train,hold in GroupKFold(5).split(group_ids,groups=group_ids):
        clf = fit(train)
        before,after = [],[]
        for i in hold:
            _,ids,x,y = samples[i]
            before.append(score(y,ids>0))
            keep = np.r_[False,clf.predict_proba(x)[:,1]>=.5] if len(x) else np.array([False])
            after.append(score(y,keep[ids]))
        folds.append(dict(n=len(hold),old=np.mean(before),new=np.mean(after)))
    model = fit(range(len(samples)))
    report = dict(manifest=sha,groups=len(set(group_ids)),settings=settings,sklearn=sklearn.__version__,folds=folds)
    print(report,flush=True)
    folder = OUT/"filter"
    folder.mkdir(exist_ok=True)
    # Archive numerical tree state for provenance without loading executable pickle files.
    trees = {f"{i}_{k}":v for i,t in enumerate(model.estimators_)
             for k,v in t.tree_.__getstate__().items()}
    np.savez_compressed(folder/"trees.npz",**trees)
    report["sha256"] = sha256((folder/"trees.npz").read_bytes()).hexdigest()
    (OUT/"filter.json").write_text(json.dumps(report,indent=2))
    for r,im,_,a,_ in validation():
        if r["label"]=="Cyst":
            start = time.perf_counter()
            mask = apply_filter(model,np.asarray(im.convert("L")),a)
            np.savez_compressed(folder/(Path(r["image"]).stem+".npz"),mask=mask,
                                ms=1000*(time.perf_counter()-start))


if __name__=="__main__":
    main()
