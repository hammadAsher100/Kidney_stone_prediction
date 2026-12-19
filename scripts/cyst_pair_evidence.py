"""Check image registration near each disputed location, without label optimization."""
import json
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from cyst_review import ROOT,load,ncc,font


def local(a,b,y):
    h,w = a.shape
    j,i = np.mean(np.argwhere(y),axis=0).astype(int)
    patch = np.s_[max(0,j-40):j+41,max(0,i-40):i+41]
    return dict(center=[int(i),int(j)],local_ncc=ncc(a[patch],b[patch]),
                mae=float(cv2.absdiff(a[patch],b[patch]).mean()),pixels=int(y.sum()))


def main():
    folder = ROOT/"outputs/cyst_review"
    records = {r["name"]:r for r in json.loads((ROOT/"outputs/cyst_regions/cases.json").read_text())}
    with (folder/"pairs.csv").open() as stream:
        pairs = [p for p in csv.DictReader(stream) if p["reason"]=="comparable" and float(p["dice"])<.1]
    out = ROOT/"outputs/cyst_reference_pack"
    audit = []
    board = Image.new("RGB",(1050,225*6),"#f5fafa")
    draw = ImageDraw.Draw(board)
    for idx,p in enumerate(pairs):
        ra,rb = records[p["a"]],records[p["b"]]
        a,y = load(ra)
        b,z = load(rb)
        shift = np.float32([[1,0,int(p["shift_x"])],[0,1,int(p["shift_y"])]])
        moved = cv2.warpAffine(b,shift,a.shape[::-1])
        reverse = shift.copy()
        reverse[:,2]*=-1
        other = cv2.warpAffine(a,reverse,a.shape[::-1])
        row = dict(pair=[Path(p[k]).stem for k in ("a","b")],methods=[ra["source"],rb["source"]],
                   a=local(a,moved,y),b=local(b,other,z),shape=a.shape,ncc=float(p["ncc"]),
                   flip_max=max(ncc(a,cv2.flip(b,k)) for k in (-1,0,1)),gap=float(p["center_distance_px"]))
        audit.append(row)
        for side,(im,mask,r) in enumerate([(a,y,ra),(b,z,rb)]):
            x0 = (idx%2)*525+side*254
            y0 = idx//2*225
            rgb = cv2.cvtColor(im,cv2.COLOR_GRAY2RGB)
            contours,_ = cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb,contours,-1,(0,255,195),3)
            for c in contours:
                x,t,w,h = cv2.boundingRect(c)
                cv2.rectangle(rgb,(x-6,t-6),(x+w+6,t+h+6),(255,184,47),2)
            draw.text((x0+4,y0),Path(r["name"]).stem+"   "+str(int(mask.sum()))+" px",font=font(15),fill="#123748")
            board.paste(ImageOps.pad(Image.fromarray(rgb),(251,198),color="black"),(x0,y0+21))
        print(row["pair"],*[round(row[k]["local_ncc"],2) for k in ("a","b")],
              round(row["flip_max"],2),round(row["gap"]),row["methods"])
    board.save(out/"locations.png")
    (out/"locations.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
