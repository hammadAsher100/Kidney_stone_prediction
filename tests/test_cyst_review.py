import numpy as np
import pytest

from scripts.cyst_review import compare, verify_record


def test_registration_is_label_independent_and_preserves_tiny_regions():
    a=np.random.default_rng(42).integers(0,255,(96,96),dtype=np.uint8)
    b=np.roll(a,2,axis=1)
    y=np.zeros_like(a,dtype=bool)
    y[32,32]=True
    z=np.roll(y,2,axis=1)
    result=compare(a,y,b,z)
    assert result["shift_x"]==-2 and result["dice"]==1 and result["dice_before"]==0
    wrong=compare(a,y,b,np.roll(z,14,axis=0))
    assert wrong["shift_x"]==-2 and wrong["dice"]==0


def test_unsupported_pairs_remain_unscored():
    x=np.zeros((40,40),dtype=np.uint8)
    assert compare(x,x,x,x)=={"reason":"flat"}
    assert compare(x,x,x.T[:30],x.T[:30])=={"reason":"geometry"}


def test_only_training_records_allowed():
    row=dict(name="images/Cyst/cyst_00123.jpg",mask="outputs/balanced_500/artifacts/masks/Cyst/cyst_00123.png",
             cache="train/Cyst/cyst_00123.npz")
    verify_record(row)
    with pytest.raises(ValueError):
        verify_record(dict(row,cache="val/Cyst/cyst_00123.npz"))
    with pytest.raises(ValueError):
        verify_record(dict(row,name="../cyst_00123.jpg"))
