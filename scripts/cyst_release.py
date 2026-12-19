"""Validate supplied point reviews. Never modify training data or infer qualifications."""
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re

OUT = Path(__file__).resolve().parents[1]/"outputs/cyst_reference_pack"


def validate(row,meta):
    if not row["reviewer_or_role"].strip():
        raise ValueError("Missing reviewer")
    date.fromisoformat(row["date"])
    status = row["status"]
    points = json.loads(row["points_json"])
    if status not in ("present","absent","uncertain") or type(points)!=list or bool(points)!=(status=="present"):
        raise ValueError("Inconsistent presence")
    if (int(row["width"]),int(row["height"]))!=(meta["width"],meta["height"]):
        raise ValueError("Geometry changed")
    for x,y in points:
        if type(x)!=int or type(y)!=int or not (0<=x<meta["width"] and 0<=y<meta["height"]):
            raise ValueError("Invalid coordinates")
    return dict(**{k:row[k] for k in ("reviewer_or_role","date","status","notes")},points=points,
                source_sha256=meta["sha256"],image=meta["image"])


def release(path,version):
    if not re.fullmatch(r"v[1-9][0-9]*",version):
        raise ValueError("Use v1, v2, ...")
    key = json.loads((OUT/"key.json").read_text())
    data = {"historical":{},"reserve":{}}
    seen = set()
    with path.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            code = row["id"]
            if code in seen or code not in key:
                raise ValueError(code)
            seen.add(code)
            if row["status"]!="pending":
                meta = key[code]
                if row["sha256"]!=meta["sha256"]:
                    raise ValueError("Review packet changed")
                data[meta["role"]][code] = validate(row,meta)
    if not any(data.values()):
        raise ValueError("No supplied reviews")
    folder = OUT/"releases"/version
    folder.mkdir(parents=True,exist_ok=False)
    for role,review in data.items():
        (folder/(role+".json")).write_text(json.dumps(dict(version=version,role=role,
            submitted_csv_sha256=sha256(path.read_bytes()).hexdigest(),responses=review),indent=2))


if __name__=="__main__":
    import sys
    release(Path(sys.argv[1]),sys.argv[2])
