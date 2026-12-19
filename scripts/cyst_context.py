"""Fixed image-only context prior and complementary proposal generator."""
import numpy as np
if __package__:
    from .cyst_extremal import overlap
else:
    from cyst_extremal import overlap


def interleave(heat,native):
    selected = []
    for i in range(max(len(heat),len(native))):
        for seq in (heat,native):
            if i>=len(seq):
                continue
            b = seq[i][0]
            if overlap([b],[p[0] for p in selected])[0]<.4:
                # Reciprocal rank, with ties across frames kept together.
                selected.append([b,1/(len(selected)+1)])
                if len(selected)==5:
                    return selected
    return selected


def spatial(boxes,peaks,shape):
    # Modest tolerance for localization error, normalized to the frame.
    h,w = shape
    a = np.asarray(boxes,dtype=float).reshape(-1,4)
    centers = (a[:,:2]+a[:,2:])/2
    support = np.zeros(len(a))
    for (l,t,r,b),score in peaks[:5]:
        scale = [max((r-l)/2,w/32),max((b-t)/2,h/32)]
        offset = (centers-[(l+r)/2,(t+b)/2])/scale
        likelihood = np.exp(score-peaks[0][1]-.5*(offset**2).sum(1))
        support = np.maximum(support,likelihood)
    return .1+.9*support


def ordered(boxes,scores):
    order = np.argsort(-scores,kind="stable")
    top = []
    while len(order) and len(top)<5:
        i = order[0]
        top.append([boxes[i].tolist(),float(scores[i])])
        order = order[overlap(boxes[order],[boxes[i]])<.4]
    return top
