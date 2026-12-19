"""Generate training-only review evidence, without changing any annotation."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT/"outputs/cyst_regions/cases.json"
OUT = ROOT/"outputs/cyst_review"
INDEX_HASH = "0acd1945001e792c997f223aa28bba05b179d31d8c760bb7967f4d2b1f1f5084"


def verify_record(row):
    name = row["name"]
    if not re.fullmatch(r"images/Cyst/cyst_[0-9]+[.]jpg",name):
        raise ValueError(name)
    stem = Path(name).stem
    if (row["cache"]!=f"train/Cyst/{stem}.npz" or
            row["mask"]!=f"outputs/balanced_500/artifacts/masks/Cyst/{stem}.png"):
        raise ValueError(name)


def load(row):
    verify_record(row)
    with Image.open(ROOT/"project_data"/row["name"]) as im, Image.open(ROOT/row["mask"]) as ref:
        image = np.array(im.convert("L"))
        y = np.array(ref)
    if y.max()!=1 or y.shape!=image.shape or int(y.sum())!=row["pixels"]:
        raise ValueError(row["name"])
    return image,y>0


def dice(a,b):
    return 2*int((a&b).sum())/int(a.sum()+b.sum())


def ncc(a,b):
    if a.std()==0 or b.std()==0:
        return None
    return float(cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0])


def compare(a,y,b,z):
    """Measure label agreement. Registration never consumes labels."""
    if a.shape!=b.shape:
        return dict(reason="geometry")
    h,w=a.shape
    before=ncc(a,b)
    if before is None:
        return dict(reason="flat")
    (dx,dy),_ = cv2.phaseCorrelate(a.astype("float32"),b.astype("float32"))
    dx,dy=int(round(dx)),int(round(dy))
    best=before
    if 0<max(abs(dx),abs(dy))<=.05*min(h,w):
        aligned=cv2.warpAffine(b,np.float32([[1,0,-dx],[0,1,-dy]]),(w,h))
        score=ncc(a,aligned)
        if score is not None and score>before:
            best=score
        else:
            dx=dy=0
    else:
        dx=dy=0
    # Pad both masks to keep every foreground pixel even after translation.
    pad=max(abs(dx),abs(dy))
    moved=np.roll(np.pad(z,pad),(-dy,-dx),axis=(0,1))
    aligned_y=np.pad(y,pad)
    gap=np.mean(np.argwhere(aligned_y),axis=0)-np.mean(np.argwhere(moved),axis=0)
    return dict(reason="comparable" if best>=.90 else "low_ncc",ncc_before=before,ncc=best,
                shift_x=-dx,shift_y=-dy,dice_before=dice(y,z),dice=dice(aligned_y,moved),
                center_distance_px=float(np.linalg.norm(gap)),area_ratio=float(max(y.sum(),z.sum())/min(y.sum(),z.sum())))


def save(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def font(size):
    for path in ("C:/Windows/Fonts/segoeui.ttf","DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path,size)
        except OSError:
            pass
    return ImageFont.load_default()


def contact_sheet(examples,lookup):
    """Show CT and original indexed label contour for both members, without warping."""
    if not examples:
        return
    image=Image.new("RGB",(1170,106+292*len(examples)),"#f4f8f5")
    draw=ImageDraw.Draw(image)
    draw.text((20,12),"Cyst training pairs   /   consistency review",fill="#154539",font=font(26))
    draw.text((20,52),"Original frames and teal automated contours. Pairs may show different slices. Disagreement is not proof of an error.",fill="#173e33",font=font(17))
    for i,pair in enumerate(examples):
        top=88+292*i
        for side,key in enumerate(("a","b")):
            row=lookup[pair[key]]
            ct,y=load(row)
            contour=y & ~cv2.erode(y.astype("uint8"),np.ones((5,5),"uint8")).astype(bool)
            rgb=np.repeat(ct[:,:,None],3,axis=2)
            rgb[contour]=(42,255,198)
            left=16+side*578
            draw.text((left,top),f"{Path(row['name']).stem}   /   {row['source']}   /   {row['pixels']} px",
                      fill="#194d3c",font=font(16))
            for j,frame in enumerate((Image.fromarray(ct).convert("RGB"),Image.fromarray(rgb))):
                image.paste(ImageOps.pad(frame,(277,232),color="black"),(left+281*j,top+26))
        draw.text((16,top+260),f"Image NCC {pair['ncc']:.3f}    Raw Dice {pair['dice_before']:.3f}    Aligned Dice {pair['dice']:.3f}    Centroid gap {pair['center_distance_px']:.1f} px",font=font(15),fill="#30524a")
    image.save(OUT/"pairs.png")


def main():
    cv2.setNumThreads(1)
    content=CASES.read_bytes()
    if sha256(content).hexdigest()!=INDEX_HASH:
        raise ValueError("Expected the versioned training-only Cyst index")
    records=json.loads(content)
    lookup={r["name"]:r for r in records}
    if len(records)!=200 or len(lookup)!=200:
        raise ValueError("Expected 200 distinct training entries")
    groups=defaultdict(list)
    for r in records:
        verify_record(r)
        groups[r["group"]].append(r)
    OUT.mkdir(exist_ok=True,parents=True)
    pairs=[]
    for g,items in sorted(groups.items()):
        if len(items)<2:
            continue
        if len({r["fold"] for r in items})!=1:
            raise ValueError("Linked group straddles folds")
        frames={r["name"]:load(r) for r in items}
        for a,b in combinations(sorted(frames),2):
            pairs.append(dict(group=g,a=a,b=b,same_source=lookup[a]["source"]==lookup[b]["source"],
                              **compare(*frames[a],*frames[b])))
    credible=sorted([p for p in pairs if p["reason"]=="comparable"],key=lambda p:(p["dice"],-p["ncc"]))
    linked=defaultdict(list)
    for pair in credible:
        for name in ("a","b"):
            linked[pair[name]].append(pair)
    queue=[]
    for r in records:
        evidence=linked.get(r["name"],[])
        flags=[]
        if evidence and evidence[0]["dice"]<.1:
            flags.append("low_linked_overlap")
        if abs(r["contrast"])<=5:
            flags.append("low_absolute_ring_contrast")
        if r["pixels"]<20:
            flags.append("small_region")
        if r["top3"]<.1 and not r["E0"]["tp"]:
            flags.append("proposal_and_E0_miss")
        queue.append(dict(image=r["name"],source=r["source"],group=r["group"],mask=r["mask"],fold=r["fold"],
                          pixels=r["pixels"],contrast=r["contrast"],comparable_peers=len(evidence),
                          minimum_linked_dice=evidence[0]["dice"] if evidence else None,
                          reasons="|".join(flags),flags=len(flags),status="unverified"))
    queue.sort(key=lambda r:("low_linked_overlap" not in r["reasons"],-r["flags"],r["image"]))
    save("queue.csv",queue)
    save("pairs.csv",pairs)
    unique={}
    for p in credible:
        unique.setdefault(p["group"],p)
    contact_sheet(list(unique.values())[:5],lookup)
    report=dict(index_hash=INDEX_HASH,cases=len(records),groups=len(groups),multi_groups=sum(len(x)>1 for x in groups.values()),
                pair_counts=Counter(p["reason"] for p in pairs),comparable_groups=len(unique),
                sources=Counter(r["source"] for r in records),flags=Counter(k for r in queue for k in r["reasons"].split("|") if k),
                flagged_cases=sum(r["flags"]>0 for r in queue),
                policy="Unverified prompts for review only. No label changes. Pairs within a group are correlated.")
    if credible:
        report.update(median_dice=float(np.median([p["dice"] for p in credible])),
                      median_raw=float(np.median([p["dice_before"] for p in credible])),
                      aligned=sum(bool(p["shift_x"] or p["shift_y"]) for p in credible),
                      different_sources=sum(not p["same_source"] for p in credible),
                      disjoint=sum(p["dice"]==0 for p in credible),
                      low_overlap=sum(p["dice"]<.1 for p in credible),
                      groups_with_low_overlap=sum(p["dice"]<.1 for p in unique.values()))
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
