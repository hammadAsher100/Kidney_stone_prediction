"""Training-only localization control. Transfer boxes from anatomically similar frames."""
import json
import cv2
import numpy as np
from cyst_regions import OUT,training,load
from stone_proposals import iou
from cyst_masks import train_pixels,segment,counts,summarize


def align(donor,query,box):
    l,t,r,b = box
    # Transfer surrounding context even for very small proposals.
    x,y = max(l-12,0),max(t-12,0)
    patch = donor[y:b+12,x:r+12]
    x0,y0 = max(x-24,0),max(y-24,0)
    search = query[y0:y+patch.shape[0]+24,x0:x+patch.shape[1]+24]
    result = cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
    dx,dy = cv2.minMaxLoc(result)[3]
    return box+np.array([dx+x0-x,dy+y0-y]*2)


def main():
    cv2.setNumThreads(1)
    items = training()
    frames,rects,scales = [],[],[]
    for row in items:
        im,_,_ = load(row)
        frames.append(cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA))
        scale = 256/np.array(im.shape[::-1]*2)
        scales.append(scale)
        rects.append([np.r_[np.floor(b[:2]*scale[:2]),np.ceil(b[2:]*scale[2:])].astype(int)
                      for b in row["boxes"]])
    similarity = np.corrcoef(np.asarray(frames).reshape(len(items),-1))
    out = []
    for i,row in enumerate(items):
        seen,raw,aligned = set(),[],[]
        for j in np.argsort(-similarity[i]):
            ref = items[j]
            if ref["fold"]==row["fold"] or ref["group"] in seen:
                continue
            seen.add(ref["group"])
            box = max(rects[j],key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
            raw.append(box)
            aligned.append(align(frames[j],frames[i],box))
            if len(seen)==3:
                break
        def scores(boxes):
            return [float(max(iou(b/scales[i],t) for t in row["boxes"])) for b in boxes]
        # Stress test whether the nearest donor must be nearly identical.
        far = next(j for j in np.argsort(-similarity[i])
                   if items[j]["fold"]!=row["fold"] and similarity[i,j]<.90)
        other = max(rects[far],key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
        distant = align(frames[far],frames[i],other)
        def native(b):
            b = b/scales[i]
            return np.r_[np.floor(b[:2]),np.ceil(b[2:])].astype(int).tolist()
        out.append(dict(image=row["name"],group=row["group"],raw=scores(raw),aligned=scores(aligned),
                        near_box=native(aligned[0]),far_box=native(distant),transfer=row["transfer"],
                        correlation=max(similarity[i,k] for k,r in enumerate(items) if r["fold"]!=row["fold"])))
    for fold in range(4):
        pixels = train_pixels([r for r in items if r["fold"]!=fold])
        for record,row in zip(out,items):
            if row["fold"]!=fold:
                continue
            im,y,old = load(row)
            record["E0"] = counts(y,old)
            for key in ("near","far"):
                record[key] = counts(y,segment(im,record[key+"_box"],pixels))
    for subset in (out,[r for r in out if r["transfer"]],[r for r in out if r["correlation"]>=.90]):
        print(len(subset),{k:summarize([r[k] for r in subset]) for k in ("E0","near","far")})
    (OUT/"retrieval.json").write_text(json.dumps(out,indent=2))
    for key in ("raw","aligned"):
        data = np.array([r[key] for r in out])
        for threshold in (.1,.5):
            print(key,threshold,(data[:,0]>=threshold).sum(),(data.max(1)>=threshold).sum())


if __name__=="__main__":
    main()
