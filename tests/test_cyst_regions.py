import numpy as np
from scripts.cyst_regions import boxes


def test_boxes_use_half_open_native_coordinates():
    mask = np.zeros((5,9),bool)
    mask[0,0] = mask[1,1] = mask[4,8] = True
    assert boxes(mask).tolist()==[[0,0,2,2],[8,4,9,5]]
    assert boxes(~np.ones_like(mask)).shape==(0,4)
