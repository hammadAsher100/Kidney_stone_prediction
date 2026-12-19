"""Controlled loss intervention with identical batches and original stopping points."""
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import torch
from torch.nn import functional as F

import cyst_heatmap as h
from cyst_regions import rows,read,load,training,ROOT,check
from cyst_peak_replay import decode
from cyst_search import image

OUT = ROOT/"outputs/cyst_supervision"
SEARCH = ROOT/"outputs/cyst_search"


def assign(items,pools,flagged):
    # Each pool has one draw per epoch. Match the number of affected training groups.
    affected = [p for p in pools if any(items[i]["name"] in flagged for i in p)]
    candidates = [p for p in pools if p not in affected]
    def distance(a,b):
        return np.mean([min(abs(np.log(items[i]["pixels"]/items[j]["pixels"]))+
                            3*(items[i]["source"]!=items[j]["source"]) for j in b) for i in a])
    matched = []
    for p in affected:
        q = min(candidates,key=lambda b:distance(p,b))
        matched.extend(q)
        candidates.remove(q)
    return dict(original=set(),discordant={i for p in affected for i in p if items[i]["name"] in flagged},
                placebo=set(matched))


def weighted(output,y,weight):
    mass = y[:,0]
    logp = output[:,0].flatten(1).log_softmax(1).view_as(mass)
    reg = F.smooth_l1_loss(output[:,1:],y[:,1:],reduction="none").sum(1)
    return (((reg-logp)*mass).sum((1,2))*weight).mean()


def replay(f,items,x,y,flagged):
    meta = read(h.OUT/f"fold{f}.json")
    path = h.OUT/f"fold{f}.pt"
    check(path,meta["sha256"])
    ref = torch.load(path,map_location="cpu",weights_only=True)["weights"]
    epoch = min(meta["history"],key=lambda r:r["monitor"])["epoch"]
    groups = sorted({r["group"] for r in items if r["fold"]!=f})
    rng = np.random.default_rng(42+f)
    rng.shuffle(groups)
    assert sorted(groups[::6])==meta["monitor_groups"]
    pools = [[i for i,r in enumerate(items) if r["group"]==g] for g in groups if g not in groups[::6]]
    saved = rng.bit_generator.state
    result = {}
    for arm,indices in assign(items,pools,flagged).items():
        torch.manual_seed(42+f)
        rng.bit_generator.state = saved
        model = h.head()
        opt = torch.optim.AdamW(model.parameters(),lr=.002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,50)
        weights = torch.ones(len(items))
        weights[list(indices)] = .25
        history = []
        for _ in range(epoch):
            order = [int(rng.choice(pools[i])) for i in rng.permutation(len(pools))]
            losses = []
            for start in range(0,len(order),8):
                idx = order[start:start+8]
                batch,target = x[idx].float(),y[idx].clone()
                if rng.random()<.5:
                    batch,target = batch.flip(3),target.flip(3)
                    target[:,1].neg_()
                opt.zero_grad(set_to_none=True)
                value = weighted(model(batch),target,weights[idx])
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
                losses.append(value.item())
            schedule.step()
            history.append(float(np.mean(losses)))
        if arm=="original":
            diff = max(float((v-ref[k]).abs().max()) for k,v in model.state_dict().items())
            if diff>1e-6:
                raise ValueError(("Replay changed",f,diff))
        else:
            file = OUT/f"{arm}{f}.pt"
            torch.save(model.state_dict(),file)
            result[arm] = model.eval()
            file.with_suffix(".json").write_text(json.dumps(dict(sha256=sha256(file.read_bytes()).hexdigest(),
                loss=history,fold=f,replay_error=diff,downweighted=sorted(items[i]["name"] for i in indices))))
    return result


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    items = training()
    flagged = {r["image"] for r in rows(ROOT/"outputs/cyst_review/queue.csv") if "low_linked_overlap" in r["reasons"]}
    assert len(flagged)==22
    net = h.encoder()
    x = torch.empty((len(items),384,h.SIDE,h.SIDE),dtype=torch.float16)
    y = []
    for i,r in enumerate(items):
        im,_,_ = load(r)
        x[i] = h.extract(net,im)
        y.append(h.targets(r["boxes"],im.shape))
    print("Features ready",flush=True)
    y = torch.stack(y)
    records = read(SEARCH/"peaks.json")
    for f in range(4):
        models = replay(f,items,x,y,flagged)
        predictions = {}
        with torch.no_grad():
            for r in records:
                if r["fold"]!=f:
                    continue
                im,_ = image(r)
                features = h.extract(net,im)[None]
                predictions[r["name"]] = {k:decode(m(features)[0],im.shape)[:5] for k,m in models.items()}
        (OUT/f"proposals{f}.json").write_text(json.dumps(predictions))
        print("Fold",f,flush=True)


if __name__=="__main__":
    main()
