"""Compare independently confirmed historical responses. No reserved annotations loaded."""
import argparse
from datetime import date
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
if __package__:
    from . import reference_review as rr
else:
    import reference_review as rr


def iou(a,b):
    l,t,r,d = a
    x,y,u,v = b
    area = max(0,min(r,u)-max(l,x))*max(0,min(d,v)-max(t,y))
    return area/((r-l)*(d-t)+(u-x)*(v-y)-area)


def extent(lesion):
    if lesion.get("box"):
        x,y,u,v = lesion["box"]
        return [x,y,u+1,v+1]
    if lesion.get("polygon"):
        x,y,w,h = cv2.boundingRect(np.array(lesion["polygon"],np.int32))
        return [x,y,x+w,y+h]
    return None


def measure(auto,review,mask):
    result = dict(status=review["status"],ambiguous=review["ambiguous"])
    if review["ambiguous"] or review["status"]=="uncertain":
        return result
    positive = review["status"]=="present"
    result["presence_agreement"] = positive==bool(auto.any())
    _,_,stats,centers = cv2.connectedComponentsWithStats(auto.astype("uint8"),8)
    boxes = [[int(x),int(y),int(x+w),int(y+h)] for x,y,w,h,_ in stats[1:]]
    targets = review["lesions"]
    result.update(auto_count=len(boxes),review_count=len(targets))
    if positive or boxes:
        # One-to-one assignment. For point-only records require containment in an automatic box.
        scores = np.zeros((len(targets),len(boxes)))
        for i,lesion in enumerate(targets):
            a = extent(lesion)
            x,y = lesion["point"]
            for j,b in enumerate(boxes):
                scores[i,j] = iou(a,b) if a else float(b[0]<=x<b[2] and b[1]<=y<b[3])
        ok = scores>=.1
        pairs = linear_sum_assignment(ok*(len(targets)+1)+scores,maximize=True)
        matches = []
        for i,j in zip(*pairs):
            if ok[i,j]:
                matches.append(dict(review=int(i),automatic=int(j),
                    iou=float(scores[i,j]) if extent(targets[i]) else None,
                    center_px=float(np.linalg.norm(centers[j+1]-targets[i]["point"]))))
        result.update(matches=matches,missing=len(targets)-len(matches),unmatched=len(boxes)-len(matches))
    else:
        result.update(matches=[],missing=0,unmatched=0)
    result["box_count"] = sum(extent(t) is not None for t in targets)
    if mask is not None:
        result["dice"] = dice(auto,mask)
    return result


def dice(a,b):
    total = int(a.sum()+b.sum())
    return 2*int(np.logical_and(a,b).sum())/total if total else None


def localization(item, lesions):
    """Frame-level diagnostic only. Partial geometry cannot establish a proposal miss."""
    boxes = [extent(t) for t in lesions]
    if not boxes or None in boxes:
        return {}
    rr.require(len(item["proposals"])==3,"Expected three frozen proposals")
    scores = [max(iou(p,b) for b in boxes) for p in item["proposals"]]

    def outcome(first,best):
        return "first_hit" if first>=.1 else "ranking_miss" if best>=.1 else "proposal_miss"

    return dict(original_heat_top1=item["top1"],original_heat_top3=item["top3"],
                reviewed_heat_top1=scores[0],reviewed_heat_top3=max(scores),
                original_outcome=outcome(item["top1"],item["top3"]),
                reviewed_outcome=outcome(scores[0],max(scores)))


def agreement(cases):
    valid = [r for r in cases if "presence_agreement" in r]
    matches = [m for r in valid for m in r["matches"]]
    boxes = [m["iou"] for m in matches if m["iou"] is not None]
    masks = [r["dice"] for r in valid if r.get("dice") is not None]
    total = sum(r["box_count"] for r in valid)
    transitions = {}
    for r in valid:
        if "reviewed_outcome" in r:
            pair = r["original_outcome"]+" -> "+r["reviewed_outcome"]
            transitions[pair] = transitions.get(pair,0)+1
    return dict(localization_transitions=transitions,
                submitted=len(cases),uncertain=sum(r["status"]=="uncertain" for r in cases),
                ambiguous=sum(r["ambiguous"] for r in cases),scored=len(valid),
                presence_agreement=sum(r["presence_agreement"] for r in valid)/len(valid) if valid else None,
                missing=sum(r["missing"] for r in valid),unmatched=sum(r["unmatched"] for r in valid),
                boxes=total,box_hits_half=sum(v>=.5 for v in boxes),
                mean_iou_misses_zero=sum(boxes)/total if total else None,
                matched_centers=len(matches),
                median_center_px=float(np.median([m["center_px"] for m in matches])) if matches else None,
                mask_count=len(masks),mean_dice=float(np.mean(masks)) if masks else None)


def confirm(payload,confirmation,sha):
    rr.require(payload["partition"]=="historical" and payload["packet"]==rr.KEY_SHA and
               payload["schema"]==rr.SCHEMA and payload["independent"] is True,"Wrong release")
    rr.require(confirmation["annotations_sha256"]==sha and confirmation["qualification_checked"] is True
               and confirmation["independence_checked"] is True,"Confirmation must match reviewed release")
    for k in ("confirmed_by","evidence_reference"):
        rr.require(isinstance(confirmation[k],str) and confirmation[k].strip(),"Missing provenance")
    rr.require(confirmation["confirmed_by"].strip().casefold()!=payload["reviewer"].strip().casefold(),
               "Separate confirmation required")
    rr.require(date.fromisoformat(payload["date"])<=date.fromisoformat(confirmation["date"])<=date.today(),
               "Invalid confirmation date")


def compare(version,confirmation):
    key = rr.audit()
    folder = rr.version_path(version)/"historical"
    path = folder/"annotations.json"
    raw = path.read_bytes()
    payload = rr.parse_record(raw)
    confirm(payload,confirmation,rr.sha256(raw).hexdigest())
    rr.require(payload["version"]==version and payload["responses"],"No historical reviews for this version")
    manifest = {r["image"]:r for r in rr.rows(rr.ROOT/"outputs/balanced_500/balanced_500_manifest.csv")}
    archive = (rr.ROOT/"outputs/cyst_regions/cases.json").read_bytes()
    old = {r["name"]:r for r in json.loads(archive)}
    cases = {}
    for code,r in payload["responses"].items():
        m = key[code]
        rr.require(m["role"]=="historical","Reserve access forbidden")
        row = manifest[m["image"]]
        rr.require(row["split"]=="train" and row["image_sha256"]==m["sha256"],"Historical case mismatch")
        path = rr.ROOT/row["mask_path"]
        rr.require(rr.digest(path)==row["mask_sha256"],"Original mask changed")
        from PIL import Image
        with Image.open(path) as source:
            auto = np.array(source)>0
        rr.require(auto.shape==(m["height"],m["width"]),"Geometry mismatch")
        mask = rr.validate_case(r,m)
        if mask is not None:
            png = folder/(code+".png")
            rr.require(rr.digest(png)==r["mask_sha256"] and
                       np.array_equal(cv2.imread(str(png),cv2.IMREAD_UNCHANGED),mask),"Edited mask")
        result = measure(auto,r,mask)
        result.update(source=row["annotation_method"],group=m["group"],original_sha256=row["mask_sha256"])
        # Fixed out-of-fold detector predictions, read only after the external confirmation.
        if m["image"] in old and "presence_agreement" in result:
            item = old[m["image"]]
            result.update(localization(item,r["lesions"]))
            if mask is not None:
                with np.load(rr.ROOT/"outputs/final_research"/item["cache"]) as z:
                    rr.require(np.array_equal(z["truth"]==1,auto),"Archived reference changed")
                    result["reviewed_E0_dice"] = dice(z["old"]==1,mask)
                    result["original_E0_dice"] = item["E0"]["dice"]
        cases[code] = result
    all_rows = list(cases.values())
    report = dict(version=version,confirmation=confirmation,overall=agreement(all_rows),
                  detector_archive_sha256=rr.sha256(archive).hexdigest(),
                  pending=34-len(cases),cases=cases,
                  by_source={k:agreement([r for r in all_rows if r["source"]==k])
                             for k in sorted({r["source"] for r in all_rows})})
    with (folder/"comparison.json").open("x",encoding="utf8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("confirmation",type=Path)
    args = parser.parse_args()
    print(compare(args.version,rr.parse_record(args.confirmation.read_bytes()))["overall"])
