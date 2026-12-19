import numpy as np
import torch
from scripts.cyst_heatmap import targets, proposals, loss, head
from scripts.cyst_masks import segment, iou


def test_single_pixel_box_at_border_survives():
    y = targets([[255,127,256,128]],(128,256))
    assert torch.isclose(y[0].sum(),torch.tensor(1.))
    b = proposals(y,(128,256))[0]
    assert b[2:]==[256,128] and b[0]<256 and b[1]<128
    assert iou(b,b)==1


def test_local_mask_restored_only_inside_native_box():
    class All:
        def predict(self,x):
            assert np.isfinite(x).all()
            return np.ones(len(x),bool)
    mask = segment(np.zeros((5,11),np.uint8),[9,4,11,5],All())
    assert mask.sum()==2 and mask[4,10]


def test_heatmap_gradient():
    m = head()
    t = targets([[34,47,66,78]],(256,256))
    value = loss(m(torch.randn(1,384,32,32)),t[None])
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(m[-1].weight.grad).all()
