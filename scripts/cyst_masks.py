"""Native pixel classifier for predicted Cyst boxes. No production checkpoint changes."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesClassifier
import joblib
import torch

if __package__:
    from .cyst_heatmap import OUT,check,head,encoder,extract,proposals,training,load
    from .localization_score import counts,summarize
else:
    from cyst_heatmap import OUT,check,head,encoder,extract,proposals,training,load
    from localization_score import counts,summarize


def iou(a,b):
    l,t,r,d = a
    x,y,w,h = b
    overlap = max(0,min(r,w)-max(l,x))*max(0,min(d,h)-max(t,y))
    return overlap/((r-l)*(d-t)+(w-x)*(h-y)-overlap)


def patch(gray,box):
    l,t,r,b = box
    x = gray[t:b,l:r].astype("f")/255.
    v,u = np.indices(x.shape,dtype="f")
    u = (u+.5)/x.shape[1]-.5
    v = (v+.5)/x.shape[0]-.5
    center = np.median(x[(u*u+v*v)<=.14])
    features = [u,v,np.abs(u),np.abs(v),u*u+v*v,x,x-center,np.full_like(x,np.log(x.size))]
    for scale in (1,4):
        blur = ndi.gaussian_filter(x,scale)
        features.extend([blur,x-blur,np.sqrt((ndi.gaussian_filter(x*x,scale)-blur*blur).clip(0))])
    return np.stack(features,axis=-1).reshape(x.size,-1)


def jitter(box,shape,rng):
    l,t,r,b = box
    pad = np.array([r-l,b-t,r-l,b-t])*rng.uniform(-.1,.25,4)
    l,t,r,b = np.rint(box+pad*[-1,-1,1,1]).astype(int)
    return [max(0,l),max(0,t),min(shape[1],r),min(shape[0],b)]


def train_pixels(records):
    rng = np.random.default_rng(42)
    groups = Counter(r["group"] for r in records)
    samples = []
    for row in records:
        im,y,_ = load(row)
        for rect in row["boxes"]:
            for _ in range(3):
                box = jitter(rect,im.shape,rng)
                l,t,r,b = box
                truth = y[t:b,l:r].ravel()
                ids = rng.choice(len(truth),min(96,len(truth)),replace=False)
                w = 1/(groups[row["group"]]*len(row["boxes"])*len(ids))
                samples.append((patch(im,box)[ids],truth[ids],np.full(len(ids),w)))
    x,y,w = map(np.concatenate,zip(*samples))
    clf = ExtraTreesClassifier(n_estimators=48,min_samples_leaf=6,random_state=42,n_jobs=1)
    return clf.fit(x,y,sample_weight=w)


def segment(im,box,pixels):
    l,t,r,b = box
    mask = np.zeros(im.shape,bool)
    mask[t:b,l:r] = pixels.predict(patch(im,box)).reshape(b-t,r-l)
    return mask


def detector(fold):
    path = OUT/f"fold{fold}.pt"
    check(path,json.loads(path.with_suffix(".json").read_text())["sha256"])
    model = head()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["weights"])
    return model.eval()


@torch.no_grad()
def locate(im,net,models):
    x = extract(net,im)[None]
    output = torch.stack([m(x)[0] for m in models]).mean(0)
    return proposals(output,im.shape)


def main():
    torch.set_num_threads(2)
    records = training()
    net = encoder()
    results = []
    for fold in range(4):
        model = detector(fold)
        pixels = train_pixels([r for r in records if r["fold"]!=fold])
        for row in records:
            if row["fold"]!=fold:
                continue
            im,y,e0 = load(row)
            predicted = locate(im,net,[model])
            mask = segment(im,predicted[0],pixels)
            # Reference boxes are used only after the operational prediction is fixed.
            oracle = np.logical_or.reduce([segment(im,box,pixels) for box in row["boxes"]])
            scores = [max(iou(box,gt) for gt in row["boxes"]) for box in predicted]
            results.append(dict(**row,proposals=predicted,top1=scores[0],top3=max(scores),
                                E0=counts(y,e0),candidate=counts(y,mask),oracle=counts(y,oracle)))
        print(fold,len(results),flush=True)
    (OUT/"cases.json").write_text(json.dumps(results,indent=2))
    pixels = train_pixels(records)
    path = OUT/"pixels.joblib"
    joblib.dump(pixels,path,compress=1)
    report = dict(sha256=sha256(path.read_bytes()).hexdigest())
    for key in ("all","transfer",*sorted({r["source"] for r in records})):
        subset = [r for r in results if key=="all" or (key=="transfer" and r["transfer"]) or r["source"]==key]
        report[key] = {m:summarize([r[m] for r in subset]) for m in ("E0","candidate","oracle")}
        report[key].update(n=len(subset),top1=sum(r["top1"]>=.1 for r in subset),
                           top3=sum(r["top3"]>=.1 for r in subset),
                           top1_half=sum(r["top1"]>=.5 for r in subset))
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print(report["all"])


if __name__=="__main__":
    main()
