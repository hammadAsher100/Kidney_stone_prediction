import numpy as np
from scripts.stone_proposals import boxes, iou, proposals, predict


class Rank:
    def predict(self,x):
        return np.arange(len(x))


class Pixel:
    def predict_proba(self,x):
        return np.stack([1-x[:,1],x[:,1]],axis=1)


def test_native_single_pixel_at_frame_edge_survives():
    image = np.zeros((47,52),dtype=np.uint8)
    image[0,51] = 240
    expected = image>0
    assert boxes(expected)==[(51,0,52,1)]
    assert np.array_equal(predict(image,(Rank(),Pixel())),expected)


def test_blank_frame_does_not_generate_a_lesion():
    image = np.zeros((512,512),np.uint8)
    assert not proposals(image)
    assert not predict(image,None).any()


def test_box_overlap_excludes_touching_boundaries():
    assert iou((0,0,1,1),(1,0,2,1))==0
    assert iou((0,0,1,1),(0,0,1,1))==1
    assert iou((2,1,4,3),(2,1,3,3))==.5
