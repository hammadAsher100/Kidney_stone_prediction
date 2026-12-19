import numpy as np
from scripts.spatial_decode import decode,passes


def test_remote_protects_small_supported_component_and_nearby_satellite():
    a = np.zeros((40,40),bool)
    a[1,1] = a[1,5] = True
    a[24:30,24:30] = True
    b = np.zeros_like(a)
    b[1,1] = True
    assert decode(a,b,"strict").sum()==1
    assert decode(a,b,"remote").sum()==2
    assert np.array_equal(decode(a,np.zeros_like(a),"remote"),a)


def test_lost_detection_cannot_qualify_by_dice():
    base = dict(dice=.1,detections=4,fp=40,false_components=3,precision=.5)
    loss = dict(base,dice=.2,detections=3,fp=20,false_components=1)
    assert passes(dict(E0=base,strict=loss,remote=loss))==[]
