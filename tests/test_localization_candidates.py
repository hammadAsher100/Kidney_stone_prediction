import numpy as np

from scripts.localization_filter import grouped, apply_filter
from scripts.localization_score import consensus, counts, bootstrap


def test_groups_connect_transitive_neighbors():
    rows = [dict(image=i,group_id=g,near_duplicate_group_id=n)
            for i,(g,n) in enumerate([("a","x"),("b","x"),("b","y"),("c","z")])]
    groups = grouped(rows)
    assert groups[0]==groups[1]==groups[2]!=groups[3]


def test_filter_preserves_native_region_or_removes():
    pred = np.zeros((12,12),np.uint8)
    pred[1:3,1] = pred[10,10] = 1
    class Model:
        def predict_proba(self,x):
            return np.array([[.2,.8],[.9,.1]])
    out = apply_filter(Model(),pred,pred)
    assert out.sum()==2 and out[1,1] and not out[10,10]


def test_consensus_keeps_supported_shape():
    a = np.zeros((6,6),np.uint8)
    a[0,0] = a[1,1] = a[5,5] = 2
    b = np.zeros_like(a)
    b[1,1] = 2
    result = consensus(a,b)
    assert result.sum()==4 and not result[5,5]
    assert counts(a==2,result==2)["dice"] == .8


def test_bootstrap_recomputes_joint_absence_denominator():
    rows = [dict(group="a",channel=c,dice=.6,baseline=.6) for c in ("Cyst","Stone","Tumor")]
    rows.append(dict(group="a",channel="Cyst",dice=None,baseline=0))
    assert np.allclose(bootstrap(rows)["mean"],[.1,.1])
