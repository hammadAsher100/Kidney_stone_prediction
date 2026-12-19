"""Frozen training-fold replay. Never pass a target to the proposal functions."""
import json
import cv2
import joblib
import numpy as np
from cyst_context import spatial,ordered,interleave
from cyst_extremal import regions,overlap
from cyst_search import image
from cyst_regions import ROOT,read,check
from cyst_masks import segment,counts

OUT = ROOT/"outputs/cyst_supervision"
SEARCH = ROOT/"outputs/cyst_search"


def main():
    cv2.setNumThreads(1)
    archive = {r["name"]:r for r in read(SEARCH/"peaks.json")}
    for f in range(4):
        info = read(SEARCH/f"fold{f}.json")
        check(SEARCH/f"model{f}.joblib",info["sha256"])
        rank,pixels = joblib.load(SEARCH/f"model{f}.joblib")
        predictions = read(OUT/f"proposals{f}.json")
        for key in ("discordant","placebo"):
            meta = read(OUT/f"{key}{f}.json")
            check(OUT/f"{key}{f}.pt",meta["sha256"])
            if meta["replay_error"]>1e-6 or set(meta["downweighted"]) & predictions.keys():
                raise ValueError("Replay or split changed")
        for r in info["cases"]:
            name = r["name"]
            original = archive[name]
            if original["fold"]!=f:
                raise ValueError(name)
            im,y = image(original)
            b,x = regions(im)
            s = rank.predict(x) if len(x) else np.empty(0)
            heat = original["peaks"]
            native = ordered(b,s)
            if native!=r["ext"]["top"]:
                raise ValueError("Native replay mismatch")
            prior = spatial(b,heat,im.shape)
            context = ordered(b,s*prior)
            mixed = interleave(heat,native)
            for key,top in dict(context=context,mixed=mixed,**predictions[name]).items():
                pred = segment(im,top[0][0],pixels) if top and r["route"]=="Cyst" else np.zeros_like(y)
                r[key] = dict(top=top,single=counts(y,pred))
            # Diagnostic only. Compare best matching region with the strongest distractor.
            if r["boxes"]:
                target = overlap(b,r["boxes"])
                if target.max(initial=0)>=.5 and np.any(target<.1):
                    pos = int(np.argmax(np.where(target>=.5,s,-1)))
                    neg = int(np.argmax(np.where(target<.1,s,-1)))
                    r["contrast"] = [dict(box=b[i].tolist(),native=float(s[i]),support=float(prior[i]),
                                      intensity=float(x[i,7]),spread=float(x[i,8]),
                                      area=int(np.prod(b[i,2:]-b[i,:2]))) for i in (pos,neg)]
        (OUT/f"cases{f}.json").write_text(json.dumps(info["cases"]))
        print(f,flush=True)


if __name__=="__main__":
    main()
