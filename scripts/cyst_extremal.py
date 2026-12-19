"""Learn expected box overlap from both polarities of stable intensity regions."""
import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def overlap(boxes,truth):
    boxes = np.asarray(boxes).reshape(-1,4)
    result = np.zeros(len(boxes))
    for box in truth:
        lo = np.maximum(boxes[:,:2],box[:2])
        hi = np.minimum(boxes[:,2:],box[2:])
        inter = np.maximum(0,hi-lo).prod(1)
        total = (boxes[:,2:]-boxes[:,:2]).prod(1)+(box[2]-box[0])*(box[3]-box[1])
        result = np.maximum(result,inter/(total-inter))
    return result


def regions(gray):
    h,w = gray.shape
    _,raw = cv2.MSER_create(4,8,min(h*w//6,45000)).detectRegions(gray)
    b = np.unique(np.asarray(raw,dtype=int).reshape(-1,4),axis=0)
    b = b[(b[:,2:]>1).all(1)&(b[:,2:].max(1)<=max(h,w)*.55)]
    l,t,a,d = b.T
    x,y = l+a/2,t+d/2
    features = [x/w,y/h,np.abs(x/w-.5),a/w,d/h,a/d,np.log(a*d)]
    intensity,squares = cv2.integral2(gray,sdepth=cv2.CV_64F,sqdepth=cv2.CV_64F)
    def sample(cx,cy,dx,dy):
        x0 = np.clip(np.floor(cx-dx).astype(int),0,w-1)
        y0 = np.clip(np.floor(cy-dy).astype(int),0,h-1)
        x1 = np.clip(np.ceil(cx+dx).astype(int),x0+1,w)
        y1 = np.clip(np.ceil(cy+dy).astype(int),y0+1,h)
        def avg(z):
            return (z[y1,x1]+z[y0,x0]-z[y1,x0]-z[y0,x1])/((x1-x0)*(y1-y0))
        m = avg(intensity)
        return m,np.sqrt(np.maximum(0,avg(squares)-m*m))
    center,spread = sample(x,y,a/2,d/2)
    features.extend((center,spread))
    for dx,dy in [(a/4,d/4),(a,d),(2*a,2*d),(32,32),(80,80)]:
        m,s = sample(x,y,dx,dy)
        features.extend((m,s,center-m,(center-m)/(s+1)))
    for u,v in ((1,0),(-1,0),(0,1),(0,-1)):
        m,s = sample(x+u*a,y+v*d,a/2,d/2)
        features.extend((m-center,s))
    b[:,2:] += b[:,:2]
    return b,np.stack(features,1).astype("f")


def fit(samples):
    rng = np.random.default_rng(42)
    data = []
    for b,x,truth,weight in samples:
        if not len(b):
            continue
        y = overlap(b,truth)
        # Include positive and near-miss windows plus a fixed background sample.
        ids = np.union1d(np.where(y>=.05)[0],rng.choice(len(y),min(192,len(y)),replace=False))
        weights = 1+12*y[ids]
        data.append((x[ids],y[ids],weight*weights/weights.sum()))
    x,y,w = map(np.concatenate,zip(*data))
    model = ExtraTreesRegressor(n_estimators=48,max_features=.5,min_samples_leaf=4,
                                random_state=42,n_jobs=1)
    return model.fit(x,y,sample_weight=w)


def ranked(model,b,x):
    if not len(b):
        return []
    scores = model.predict(x)
    order = np.argsort(-scores,kind="stable")
    result = []
    while len(order) and len(result)<5:
        best = order[0]
        result.append([b[best].tolist(),float(scores[best])])
        order = order[overlap(b[order],[b[best]])<.4]
    return result
