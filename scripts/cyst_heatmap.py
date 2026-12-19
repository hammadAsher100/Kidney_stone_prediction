"""Center density and size regression on frozen multiscale ResNet features."""
import json
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from PIL import Image

if __package__:
    from .cyst_regions import ROOT,OUT,check,training,load
else:
    from cyst_regions import ROOT,OUT,check,training,load

SEED = 42
SIDE = 32
WEIGHTS = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def encoder():
    path = ROOT/"outputs/annotation_checkpoints/resnet18-f37072fd.pth"
    check(path,WEIGHTS)
    net = resnet18(weights=None)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.eval()


@torch.no_grad()
def extract(net,gray):
    # Map a fixed normalized coordinate frame to the native image at decoding.
    im = Image.fromarray(gray).resize((256,256),Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(im)).float()[None,None]/255
    x = (x.expand(-1,3,-1,-1)-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    a = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
    b = net.layer2(a)
    c = F.interpolate(net.layer3(b),size=(SIDE,SIDE),mode="bilinear",align_corners=False)
    return torch.cat([b,c],1)[0]


def targets(boxes,shape):
    h,w = shape
    y,x = np.mgrid[:SIDE,:SIDE]+.5
    density = np.zeros_like(x)
    regression = np.zeros((4,SIDE,SIDE))
    for l,t,r,b in boxes:
        cx,cy = (l+r)*SIDE/(2*w),(t+b)*SIDE/(2*h)
        width,height = (r-l)*SIDE/w,(b-t)*SIDE/h
        heat = np.exp(-.5*(((x-cx)/max(.65,width/4))**2+((y-cy)/max(.65,height/4))**2))
        use = heat>density
        for channel,value in enumerate((cx-x,cy-y,np.full_like(x,np.log(width)),np.full_like(y,np.log(height)))):
            regression[channel,use] = value[use]
        density = np.maximum(density,heat)
    return torch.tensor(np.concatenate([(density/density.sum())[None],regression]),dtype=torch.float32)


def head():
    return nn.Sequential(nn.Conv2d(384,24,1),nn.GroupNorm(4,24),nn.SiLU(),nn.Dropout2d(.1),
                         nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,5,1))


def loss(output,y):
    weight = y[:,0]
    logp = output[:,0].flatten(1).log_softmax(1).view_as(weight)
    reg = F.smooth_l1_loss(output[:,1:],y[:,1:],reduction="none").sum(1)
    return ((reg-logp)*weight).sum((1,2)).mean()


def proposals(output,shape):
    h,w = shape
    scores = output[0]
    local = scores==F.max_pool2d(scores[None],3,1,1)[0]
    points = scores.masked_fill(~local,-torch.inf).flatten().topk(3)
    result = []
    for score,idx in zip(points.values,points.indices):
        if not torch.isfinite(score):
            continue
        j,i = divmod(int(idx),SIDE)
        dx,dy,lw,lh = output[1:,j,i].detach().numpy()
        cx,cy = (i+.5+dx)*w/SIDE,(j+.5+dy)*h/SIDE
        bw,bh = np.exp(np.clip([lw,lh],-4,math.log(SIDE)))*[w/SIDE,h/SIDE]
        l,t = int(np.clip(np.floor(cx-bw/2),0,w-1)),int(np.clip(np.floor(cy-bh/2),0,h-1))
        r,b = int(np.clip(np.ceil(cx+bw/2),l+1,w)),int(np.clip(np.ceil(cy+bh/2),t+1,h))
        result.append([l,t,r,b])
    return result


def fit(fold,items,x,y,signature):
    torch.manual_seed(SEED+fold)
    rng = np.random.default_rng(SEED+fold)
    groups = sorted({r["group"] for r in items if r["fold"]!=fold})
    rng.shuffle(groups)
    monitor = set(groups[::6])
    pools = [[i for i,r in enumerate(items) if r["group"]==g] for g in groups if g not in monitor]
    val = [i for i,r in enumerate(items) if r["group"] in monitor]
    model = head()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,50)
    dest = OUT/f"fold{fold}.pt"
    history,best,stale = [],float("inf"),0
    if dest.exists():
        state = torch.load(dest,weights_only=True,map_location="cpu")
        if state["signature"]!=signature:
            raise ValueError("Archive prior run before changing experiment inputs")
        history,best,stale,weights = (state[k] for k in ("history","best","stale","weights"))
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
    while len(history)<50 and stale<9:
        model.train()
        order = [int(rng.choice(pools[i])) for i in rng.permutation(len(pools))]
        losses = []
        for start in range(0,len(order),8):
            idx = order[start:start+8]
            batch,target = x[idx].float(),y[idx].clone()
            if rng.random()<.5:
                batch,target = batch.flip(3),target.flip(3)
                target[:,1].neg_()
            opt.zero_grad(set_to_none=True)
            value = loss(model(batch),target)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            losses.append(value.item())
        schedule.step()
        model.eval()
        with torch.no_grad():
            score = loss(model(x[val].float()),y[val]).item()
        history.append(dict(epoch=len(history)+1,train=float(np.mean(losses)),monitor=score,updates=len(losses)))
        if score<best:
            best,stale = score,0
            weights = {k:v.clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
        tmp = dest.with_suffix(".tmp")
        torch.save(dict(history=history,best=best,stale=stale,weights=weights,model=model.state_dict(),
                        optimizer=opt.state_dict(),scheduler=schedule.state_dict(),rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(),signature=signature),tmp)
        tmp.replace(dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    (OUT/f"fold{fold}.json").write_text(json.dumps(dict(sha256=digest,history=history,signature=signature,
        monitor_groups=sorted(monitor),train_groups=len(pools)),indent=2))
    print(fold,len(history),round(best,3),sum(r["updates"] for r in history),flush=True)


def main():
    torch.set_num_threads(2)
    items = training()
    OUT.mkdir(exist_ok=True,parents=True)
    started = perf_counter()
    sig = hashlib.sha256(Path(__file__).read_bytes()+json.dumps(items).encode()).hexdigest()
    net = encoder()
    x = torch.empty((len(items),384,SIDE,SIDE),dtype=torch.float16)
    y = []
    for i,r in enumerate(items):
        gray,_,_ = load(r)
        x[i] = extract(net,gray)
        y.append(targets(r["boxes"],gray.shape))
    print("Encoded",len(items),round(perf_counter()-started),flush=True)
    y = torch.stack(y)
    for fold in range(4):
        fit(fold,items,x,y,sig)
    print("Seconds",round(perf_counter()-started),flush=True)


if __name__=="__main__":
    main()
