"""Create the offline reader and import unverified submissions into immutable versions."""
import argparse
import base64
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT/"outputs/cyst_reference_pack"
KEY_SHA = "6d6efc24b70fdc5fb601825129b35f3bc770136cd32052e479eadbeb7add8434"
SCHEMA = "cyst-review-2"
ORIGINALS_SHA = "a79ef559a5664755439e4a4b233997897f0954ba17c7408e454af44da16cbbc5"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def require(test,reason):
    if not test:
        raise ValueError(reason)


def parse_record(raw):
    def unique(pairs):
        result = dict(pairs)
        require(len(result)==len(pairs),"Duplicate JSON field")
        return result

    def invalid(value):
        raise ValueError("Invalid JSON number")

    record = json.loads(raw,object_pairs_hook=unique,parse_constant=invalid)
    require(type(record) is dict,"Expected JSON object")
    return record


def key():
    path = PACK/"key.json"
    require(digest(path)==KEY_SHA,"The frozen review key changed")
    return json.loads(path.read_text())


def audit():
    if __package__:
        from .localization_filter import grouped
    else:
        from localization_filter import grouped
    records = key()
    base = ROOT/"outputs/balanced_500"
    cohort = rows(base/"balanced_500_manifest.csv")
    queue = rows(base/"balanced_500_annotation_queue.csv")
    meta = ROOT/"project_data/metadata"
    training = {r["relative_path"]:r["group_id"] for r in rows(meta/"splits.csv")
                if r["split"]=="train" and r["is_duplicate_excluded"]=="false"}
    past = {r["group_id"] for r in rows(meta/"annotation_set.csv")
            if r["split"]=="train" and r["cohort_round"]=="1"}
    links = grouped(cohort+queue)
    blocked = {links[r["image"]] for r in cohort}
    blocked.update(links[r["image"]] for r in queue if r["group_id"] in past)
    reserve = {r["image"] for r in records.values() if r["role"]=="reserve"}
    groups = {links[n] for n in reserve}
    require(len(records)==42 and len(groups)==len(reserve)==8 and not groups & blocked,"Group overlap")
    require(len({r["sha256"] for r in records.values()})==42,"Duplicate frame")
    manifest = {r["image"]:r for r in cohort}
    originals = {code:[manifest[r["image"]]["mask_sha256"],manifest[r["image"]]["annotation_method"]]
                 for code,r in records.items() if r["role"]=="historical"}
    require(sha256(json.dumps(originals,sort_keys=True).encode()).hexdigest()==ORIGINALS_SHA,
            "Original mask manifest or provenance changed")
    for code,r in records.items():
        require(training.get(r["image"])==r["group"],"Training split changed")
        require(digest(ROOT/"project_data"/r["image"])==r["sha256"]==
                digest(PACK/"blind"/(code+".jpg")),"Source or blind frame changed")
        if r["role"]=="historical":
            row = manifest[r["image"]]
            require(row["image_sha256"]==r["sha256"] and
                    digest(ROOT/row["mask_path"])==row["mask_sha256"],"Original reference changed")
    for p in rows(base/"balanced_500_duplicate_audit.csv"):
        for a,b in (("first","second"),("second","first")):
            if p[a] in reserve:
                require(p["split_"+b]=="train" and p[b] not in reserve and links.get(p[b]) not in blocked,
                        "Reserve has a conflicting duplicate link")
    return records


def reader_html():
    data = []
    for code,m in audit().items():
        path = PACK/"blind"/(code+".jpg")
        require(digest(path)==m["sha256"],code)
        data.append(dict(id=code,width=m["width"],height=m["height"],sha256=m["sha256"],
                         src="data:image/jpeg;base64,"+base64.b64encode(path.read_bytes()).decode()))
    source = Path(__file__).with_name("reference_reader.html").read_text(encoding="utf8")
    return source.replace("__FRAMES__",json.dumps(data)).replace("__PACK__",KEY_SHA)


def build():
    target = PACK/"CystReview.html"
    target.write_text(reader_html(),encoding="utf8")
    print(target,"42 frames")


def package():
    html = reader_html()
    guide = (ROOT/"REVIEWER_START.txt").read_text(encoding="utf8")
    target = PACK/"IndependentReview-v2.zip"
    with tempfile.TemporaryDirectory(dir=PACK) as d:
        archive = Path(d)/target.name
        with ZipFile(archive,"x") as z:
            for name,text in [("READ_ME.txt",guide),("CystReview.html",html)]:
                z.writestr(ZipInfo(name),text.encode("utf8"),compress_type=ZIP_DEFLATED)
        if target.exists():
            require(digest(target)==digest(archive),"Existing package differs. Preserve it before rebuilding.")
        else:
            archive.rename(target)
    print(target,digest(target))


def point(p,w,h):
    require(type(p)==list and len(p)==2 and all(type(i)==int for i in p)
            and 0<=p[0]<w and 0<=p[1]<h,"Invalid native pixel")
    return p


def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def simple(poly):
    edges = list(zip(poly,poly[1:]+poly[:1]))
    for i,(a,b) in enumerate(edges):
        for j,(c,d) in enumerate(edges[:i]):
            if i==j+1 or (j==0 and i==len(edges)-1):
                continue
            if any(max(a[k],b[k])<min(c[k],d[k]) or max(c[k],d[k])<min(a[k],b[k]) for k in (0,1)):
                continue
            if cross(a,b,c)*cross(a,b,d)<=0 and cross(c,d,a)*cross(c,d,b)<=0:
                return False
    return True


def validate_frame(r,m):
    fields = {"sha256","width","height","lesions","status","ambiguous","notes"}
    require(type(r) is dict and fields<=r.keys(),"Missing case fields")
    require(type(r["width"]) is int and type(r["height"]) is int,"Invalid frame dimensions")
    require(r["sha256"]==m["sha256"] and (r["width"],r["height"])==(m["width"],m["height"]),"Frame changed")


def validate_case(r,m):
    validate_frame(r,m)
    lesions = r["lesions"]
    require(type(lesions)==list and r["status"] in ("present","absent","uncertain")
            and bool(lesions)==(r["status"]=="present"),"Check status and lesions")
    require(type(r["ambiguous"])==bool and isinstance(r["notes"],str),"Invalid ambiguity or notes")
    require(not (r["ambiguous"] or r["status"]=="uncertain") or r["notes"].strip(),"Explain uncertainty")
    w,h = m["width"],m["height"]
    mask = np.zeros((h,w),np.uint8)
    complete = r["status"]!="uncertain"
    centers = set()
    for lesion in lesions:
        require(type(lesion) is dict and "point" in lesion and
                lesion.keys()<={"point","box","polygon"},"Invalid lesion fields")
        x,y = point(lesion["point"],w,h)
        require((x,y) not in centers,"Repeated lesion center")
        centers.add((x,y))
        box = lesion.get("box")
        poly = lesion.get("polygon",[])
        if box is not None:
            require(type(box)==list and len(box)==4,"Invalid box")
            l,t = point(box[:2],w,h)
            u,v = point(box[2:],w,h)
            require(l<u and t<v,"Box needs two distinct corners with width and height")
            require(l<=x<=u and t<=y<=v,"Center outside box")
        require(type(poly)==list and len(poly)<=1024,"Invalid polygon")
        if not poly:
            complete = False
            continue
        for p in poly:
            a,b = point(p,w,h)
            require(box is None or (l<=a<=u and t<=b<=v),"Boundary outside box")
        pts = np.array(poly,np.int32)
        require(len(poly)>=3 and len(set(map(tuple,poly)))==len(poly) and simple(poly)
                and cv2.contourArea(pts)>0 and cv2.pointPolygonTest(pts,(x,y),False)>=0,
                "Check polygon and center")
        cv2.fillPoly(mask,[pts],1)
    return mask if complete else None


def version_path(version):
    require(re.fullmatch(r"v[1-9][0-9]*",version),"Expected v1, v2, ...")
    return PACK/"releases"/version


def ingest(path,version):
    records = audit()
    dest = version_path(version)
    require(not dest.exists(),"Version exists")
    raw = path.read_bytes()
    obj = parse_record(raw)
    require(set(obj)=={"schema","packet","final","reviewer","role","date","independent","cases"},
            "Unexpected submission fields")
    require(obj.get("final") is True,"Progress files are not submissions")
    require(obj["schema"]==SCHEMA and obj["packet"]==KEY_SHA,"Packet mismatch")
    for k in ("reviewer","role","date"):
        require(isinstance(obj[k],str) and obj[k].strip(),"Missing "+k)
    reviewed = date.fromisoformat(obj["date"])
    require(reviewed.isoformat()==obj["date"] and reviewed<=date.today(),"Invalid review date")
    require(obj["independent"] is True,"Independent reading not attested")
    require(type(obj["cases"]) is dict and set(obj["cases"])==set(records),"Unexpected case list")
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/version
        for part in ("historical","reserve"):
            directory = stage/part
            directory.mkdir(parents=True)
            responses = {}
            for code,m in records.items():
                if m["role"]!=part:
                    continue
                r = obj["cases"][code]
                validate_frame(r,m)
                if r["status"]=="pending":
                    require(r["lesions"]==[] and r["notes"]=="" and r["ambiguous"] is False,"Unfinished case "+code)
                    continue
                try:
                    mask = validate_case(r,m)
                except ValueError as exc:
                    raise ValueError(code+" / "+str(exc)) from exc
                item = {k:r[k] for k in ("status","ambiguous","notes","lesions","width","height","sha256")}
                if mask is not None:
                    png = directory/(code+".png")
                    require(cv2.imwrite(str(png),mask),"Mask write failed")
                    item["mask_sha256"] = digest(png)
                responses[code] = item
            payload = dict(version=version,partition=part,verification="submitted",responses=responses,
                           submitted_sha256=sha256(raw).hexdigest(),**{k:obj[k] for k in
                           ("schema","packet","reviewer","role","date","independent")})
            (directory/"annotations.json").write_text(json.dumps(payload,indent=2),encoding="utf8")
        require(any(r["status"]!="pending" for r in obj["cases"].values()),"No reviews")
        stage.rename(dest)
    print("Submitted only.",dest)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action",required=True)
    commands.add_parser("build")
    commands.add_parser("package")
    submit = commands.add_parser("import")
    submit.add_argument("file",type=Path)
    submit.add_argument("version")
    args = parser.parse_args()
    if args.action=="build":
        build()
    elif args.action=="package":
        package()
    else:
        ingest(args.file,args.version)
