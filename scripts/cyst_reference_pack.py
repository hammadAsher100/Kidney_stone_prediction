"""Create local blind review material and separate diagnostic overlays from training only."""
from pathlib import Path
import csv
import json
import random
import shutil
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from cyst_regions import ROOT,rows,read,check,grouped
from cyst_review import font
from cyst_ranking import failures
from cyst_extremal import overlap
import cv2

OUT = ROOT/"outputs/cyst_reference_pack"
BASE = ROOT/"outputs/balanced_500"


def select():
    cases = [r for f in range(4) for r in read(ROOT/f"outputs/cyst_search/fold{f}.json")["cases"]]
    lookup = {r["name"]:r for r in cases}
    chosen = {}
    for pair in rows(ROOT/"outputs/cyst_review/pairs.csv"):
        if pair["reason"]=="comparable" and float(pair["dice"])<.1:
            for k in ("a","b"):
                chosen[pair[k]]="discordant pair"
    used = {lookup[n]["group"] for n in chosen}
    for reason,condition in [
        ("no loose peak",lambda r:failures(r,"heat")=="no_candidate"),
        ("native ranking miss",lambda r:r["ext"]["coverage"]>=.5 and
            overlap([r["ext"]["top"][0][0]],r["boxes"])[0]<.5)]:
        count = 0
        for r in sorted(cases,key=lambda r:(r["correlation"] or 0,r["name"])):
            if r["boxes"] and r["group"] not in used and condition(r):
                chosen[r["name"]]=reason
                used.add(r["group"])
                count+=1
                if count==4:
                    break
    normal = [r for r in cases if not r["boxes"]]
    for r in sorted(normal,key=lambda r:(r["route"]!="Cyst",-r["ext"]["single"]["fp"]))[:3]+[normal[-1]]:
        chosen[r["name"]]="negative control"
    manifest = rows(BASE/"balanced_500_manifest.csv")
    queue = rows(BASE/"balanced_500_annotation_queue.csv")
    links = grouped(manifest+queue)
    blocked = {links[r["image"]] for r in manifest}
    original = {r["group_id"] for r in rows(ROOT/"project_data/metadata/annotation_set.csv")
                if r["split"]=="train" and r["cohort_round"]=="1"}
    blocked.update(links[r["image"]] for r in queue if r["group_id"] in original)
    blocked.update(links[r["image"]] for r in queue if r["class"]!="Cyst")
    audit = rows(BASE/"balanced_500_duplicate_audit.csv")
    # Pairs entirely within unused training groups do not overlap development.
    related = {r[k] for r in audit for k in ("first","second")
               if r["split_first"]!="train" or r["split_second"]!="train"
               or links.get(r["first"]) in blocked or links.get(r["second"]) in blocked}
    reserved = []
    random.Random(42).shuffle(queue)
    for r in queue:
        n = r["image"]
        if r["class"]=="Cyst" and links[n] not in blocked and n not in related:
            reserved.append(n)
            blocked.add(links[n])
            related.update(p[k] for p in audit if n in (p["first"],p["second"]) for k in ("first","second"))
            if len(reserved)==8:
                break
    if len(reserved)!=8:
        raise ValueError("Insufficient isolated groups")
    return chosen,reserved,lookup


def main():
    chosen,reserved,lookup = select()
    split = ROOT/"project_data/metadata/splits.csv"
    check(split,read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]["split"])
    frozen = {r["relative_path"]:r for r in rows(split) if r["split"]=="train" and r["is_duplicate_excluded"]=="false"}
    hashes = {r["image"]:r["image_sha256"] for r in rows(BASE/"train_fingerprints.csv")}
    manifest = {r["image"]:r for r in rows(BASE/"balanced_500_manifest.csv")}
    review = {r["image"]:r for r in rows(ROOT/"outputs/cyst_review/queue.csv")}
    names = list(chosen)+reserved
    random.Random(42).shuffle(names)
    blind = OUT/"blind"
    blind.mkdir(parents=True,exist_ok=True)
    records = {}
    for i,n in enumerate(names,1):
        code = f"R{i:03d}"
        source = ROOT/"project_data"/n
        group = frozen[n]["group_id"]
        check(source,hashes[n])
        shutil.copyfile(source,blind/(code+".jpg"))
        with Image.open(source) as im:
            w,h = im.size
        records[code] = dict(image=n,width=w,height=h,group=group,sha256=hashes[n],
            role="reserve" if n in reserved else "historical",reason=chosen.get(n,"blind reserve"),
            source=manifest[n]["annotation_method"] if n in manifest else None,
            uncertainty=review.get(n,{}).get("reasons",""),status="unreviewed")
    (OUT/"key.json").write_text(json.dumps(records,indent=2))
    with (blind/"template.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id","width","height","reviewer_or_role","date","status","points_json","notes","sha256"])
        for code,m in records.items():
            writer.writerow([code,m["width"],m["height"],"","","pending","[]","",m["sha256"]])
    (blind/"instructions.txt").write_text(
        "Review each native frame before viewing diagnostic material. Save responses as a new CSV. "
        "Enter reviewer identity or qualified role, ISO date, and status present, absent or uncertain. "
        "For present, enter one native [x,y] point per visible renal cyst in points_json, e.g. [[100,210]]. "
        "Use zero-based pixels from the top left. Record side, uncertainty and approximate extent in notes. "
        "Use [] for absent or uncertain. Never infer a location from the file ID. No diagnosis is implied.")
    for page in range(0,len(chosen),4):
        canvas = Image.new("RGB",(1390,1390),"#f4f8f5")
        pen = ImageDraw.Draw(canvas)
        pen.text((18,10),"Unverified    /    Original                         Reference mask                  Heatmap top 3                    Native top 3",font=font(22),fill="#123e37")
        for j,n in enumerate(list(chosen)[page:page+4]):
            code = next(k for k,v in records.items() if v["image"]==n)
            r = lookup[n]
            m = manifest[n]
            check(ROOT/m["mask_path"],m["mask_sha256"])
            with Image.open(ROOT/m["mask_path"]) as mask:
                y = np.asarray(mask)>0
            with Image.open(ROOT/"project_data"/n) as im:
                raw = im.convert("RGB")
            rgb = np.array(raw)
            rgb[y & ~cv2.erode(y.astype("uint8"),np.ones((5,5),"uint8")).astype(bool)] = (0,255,187)
            frames = [raw,Image.fromarray(rgb)]
            for key in ("heat","ext"):
                view = raw.copy()
                draw = ImageDraw.Draw(view)
                for idx,(b,_) in reversed(list(enumerate(r[key]["top"][:3]))):
                    draw.rectangle((b[0],b[1],b[2]-1,b[3]-1),outline="#ffaa22" if idx else "#35ddff",width=3)
                frames.append(view)
            top = 48+j*334
            pen.text((18,top),f"{code}   {Path(n).stem}   /   {chosen[n]}   /   {records[code]['source']}   /   {records[code]['uncertainty']}",font=font(16),fill="#214439")
            for col,frame in enumerate(frames):
                canvas.paste(ImageOps.pad(frame,(337,295),color="black"),(14+col*342,top+26))
        canvas.save(OUT/f"comparison{page//4+1}.png")
    shutil.make_archive(str(OUT/"blind_review"),"zip",blind)
    print(len(chosen),len(reserved))


if __name__=="__main__":
    main()
