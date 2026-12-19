"""Train-only group cross-validation of native Stone proposals and patch segmentation."""
import os
if __name__=="__main__":
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
if __package__:
    from .localization_filter import grouped
    from .localization_score import counts, summarize
else:
    from localization_filter import grouped
    from localization_score import counts, summarize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/stone_proposals"


def proposals(gray):
    """Return connected bright islands and descriptors at native resolution."""
    h,w = gray.shape
    background = cv2.blur(gray,(21,21))
    bright = cv2.subtract(gray,background)
    items = []
    for k,mask in enumerate((gray>=112, gray>=160, (gray>=80)&(bright>=24))):
        n,ids,stats,centers = cv2.connectedComponentsWithStats(mask.astype("uint8"),8)
        valid = np.flatnonzero((stats[:,4]<=1800)&(stats[:,2]<=64)&(stats[:,3]<=64))
        valid = valid[valid>0]
        if not len(valid):
            continue
        cx,cy = centers[valid].T
        response = bright[cy.astype(int),cx.astype(int)].astype(float)
        weight = response/(1+np.abs(cx/w-.5)+np.abs(cy/h-.5))
        for idx in valid[np.argsort(-weight,kind="stable")[:32]]:
            x,y,dx,dy,area = map(int,stats[idx])
            u,v = centers[idx]
            region = ids[y:y+dy,x:x+dx]==idx
            vals = gray[y:y+dy,x:x+dx][region]
            contrast = bright[y:y+dy,x:x+dx][region]
            features = [k,h,w,u/w,v/h,abs(u/w-.5),dx,dy,area,dx/dy,area/(dx*dy),
                        vals.mean(),vals.std(),vals.max(),contrast.mean(),contrast.max()]
            for r in (5,16,40):
                patch = gray[max(0,int(v)-r):int(v)+r+1,max(0,int(u)-r):int(u)+r+1]
                features.extend([patch.mean(),patch.std(),np.mean(patch>120),np.mean(patch<30)])
            items.append(((x,y,x+dx,y+dy),features,region))
    return items


def boxes(mask):
    n,_,stats,_ = cv2.connectedComponentsWithStats(mask.astype("uint8"),8)
    return [(int(x),int(y),int(x+w),int(y+h)) for x,y,w,h,_ in stats[1:n]]


def iou(a,b):
    x,y,r,d=a
    u,v,m,n=b
    common = max(0,min(r,m)-max(x,u))*max(0,min(d,n)-max(y,v))
    return common/((r-x)*(d-y)+(m-u)*(n-v)-common)


def patch_features(gray,candidate):
    (x,y,r,d),desc,region = candidate
    h,w = gray.shape
    left,top=max(0,x-5),max(0,y-5)
    sl = np.s_[top:d+5,left:r+5]
    patch = gray[sl].astype("float32")
    seed = np.zeros_like(patch,dtype="uint8")
    seed[y-top:d-top,x-left:r-left] = region
    yy,xx = np.indices(patch.shape)
    dist = cv2.distanceTransform(seed,cv2.DIST_L2,3)-cv2.distanceTransform(1-seed,cv2.DIST_L2,3)
    layers = [patch,seed,dist,(xx+left-x+.5)/(r-x)-.5,(yy+top-y+.5)/(d-y)-.5]
    for radius in (3,7,13):
        avg = cv2.blur(patch,(radius,radius))
        layers.extend([avg,patch-avg,cv2.blur(seed.astype('float32'),(radius,radius))])
    layers.extend([np.full_like(patch,desc[j]) for j in (0,8,11,13)])
    return sl,np.stack(layers,axis=-1).reshape(patch.size,-1).astype("float32")


def segment(gray,candidate,model):
    sl,features = patch_features(gray,candidate)
    mask = np.zeros_like(gray,dtype=bool)
    pred = model.predict_proba(features)[:,1].reshape(gray[sl].shape)>=.5
    labels = cv2.connectedComponents(pred.astype("uint8"),8)[1]
    touched = np.unique(labels[(features[:,1].reshape(pred.shape)>0)&pred])
    mask[sl] = np.isin(labels,touched)
    return mask


def predict(gray,model):
    """Return a Boolean mask using the fitted ranker and native pixel model."""
    items = proposals(gray)
    if not items:
        return np.zeros_like(gray,dtype=bool)
    rank,pixels = model
    best = np.argmax(rank.predict([c[1] for c in items]))
    return segment(gray,items[best],pixels)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(path,digest):
    if sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(path)


def prepare():
    base = ROOT/"outputs/balanced_500"
    manifest = base/"balanced_500_manifest.csv"
    check(manifest,json.loads((base/"balanced_500_verification_report.json").read_text())["manifest_sha256"])
    records = read(manifest)
    groups = grouped(records)
    split = ROOT/"project_data/metadata/splits.csv"
    probe = json.loads((ROOT/"outputs/gpu/cuda_probe.json").read_text())["sha256"]
    check(split,probe["split"])
    frozen = {r["relative_path"]:r for r in read(split) if r["split"]=="train"}
    native = json.loads((ROOT/"outputs/segmentation/native_stone/inputs.json").read_text())
    if native["deployment"]!=probe["deployment"]:
        raise ValueError("Changed seed deployment")
    seeds = {r["image"]:r for r in native["rows"] if r["split"]=="train"}
    result = []
    rng = np.random.default_rng(42)
    for row in records:
        if row["class"]!="Stone" or row["confidence_tier"]!="high":
            continue
        name = row["image"]
        rule = frozen[name]
        if (row["split"]!="train" or rule["class"]!="Stone" or rule["group_id"]!=row["group_id"]
                or rule["is_duplicate_excluded"]!="false" or seeds[name]["mask_sha256"]!=row["mask_sha256"]):
            raise ValueError(name)
        path = ROOT/"project_data"/name
        check(path,row["image_sha256"])
        check(ROOT/row["mask_path"],row["mask_sha256"])
        with Image.open(path) as im, Image.open(ROOT/row["mask_path"]) as ref, Image.open(ROOT/seeds[name]["seed"]) as cache:
            rgb = im.convert("RGB")
            if sha256(f"RGB:{rgb.width}:{rgb.height}:".encode()+rgb.tobytes()).hexdigest()!=row["decoded_pixel_sha256"]:
                raise ValueError(name)
            gray = np.asarray(rgb.convert("L"))
            truth,old = np.asarray(ref)==3,np.asarray(cache)==3
        items = proposals(gray)
        gt = boxes(truth)
        targets = np.array([max(iou(c[0],box) for box in gt) for c in items])
        if not len(items):
            raise ValueError(f"No proposals for {name}")
        best = int(targets.argmax())
        training = []
        if targets[best]>=.1:
            sl,features = patch_features(gray,items[best])
            y = truth[sl].ravel()
            ids = rng.choice(len(y),min(len(y),256),replace=False)
            ids = np.union1d(ids,np.flatnonzero(y)[:128])
            training.append((features[ids],y[ids]))
        result.append((name,groups[name],gray,truth,old,items,targets,training))
        if len(result)%50==0:
            print("prepared",len(result),flush=True)
    if len(result)!=322:
        raise ValueError("Unexpected count")
    return result


def fit(cases):
    groups = [r[1] for r in cases]
    x,y,weights,patches = [],[],[],[]
    for name,g,gray,truth,old,items,targets,training in cases:
        x.extend(c[1] for c in items)
        y.extend(targets)
        weights.extend((1+20*targets)/(len(items)*groups.count(g)))
        patches.extend((a,b,np.full(len(b),1/(groups.count(g)*len(b)))) for a,b in training)
    rank = ExtraTreesRegressor(n_estimators=64,min_samples_leaf=3,max_features=.6,random_state=42,n_jobs=1)
    rank.fit(x,y,sample_weight=weights)
    pixels = ExtraTreesClassifier(n_estimators=48,min_samples_leaf=4,max_features="sqrt",random_state=42,n_jobs=1)
    a,b,w = map(np.concatenate,zip(*patches))
    pixels.fit(a,b,sample_weight=w)
    return rank,pixels


def main():
    cv2.setNumThreads(1)
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    cases = prepare()
    groups = [c[1] for c in cases]
    results = []
    for fold,(tr,te) in enumerate(GroupKFold(5).split(groups,groups=groups)):
        rank,pixels = fit([cases[i] for i in tr])
        for i in te:
            name,g,gray,truth,old,items,targets,_ = cases[i]
            order = np.argsort(-rank.predict([c[1] for c in items]))
            selected = segment(gray,items[order[0]],pixels)
            oracle = segment(gray,items[int(targets.argmax())],pixels)
            results.append(dict(image=name,group=g,fold=fold,top1=float(targets[order[0]]),
                                top5=float(targets[order[:5]].max()),all=float(targets.max()),
                                E0=counts(truth,old),ranked=counts(truth,selected),oracle=counts(truth,oracle)))
        print("completed fold",fold,flush=True)
    report = dict(groups=len(set(groups)),n=len(results))
    for key in ("top1","top5","all"):
        report[key] = {str(t):sum(r[key]>=t for r in results) for t in (.1,.5)}
    for key in ("E0","ranked","oracle"):
        report[key] = summarize([r[key] for r in results])
        report[key]["small_dice"] = float(np.mean([r[key]["dice"] for r in results if r[key]["truth"]<20]))
    print(report,flush=True)
    (OUT/"cases.json").write_text(json.dumps(results,indent=2))
    model = fit(cases)
    path = OUT/"model.joblib"
    joblib.dump(model,path,compress=1)
    report.update(seconds=time.perf_counter()-started,sha256=sha256(path.read_bytes()).hexdigest())
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
