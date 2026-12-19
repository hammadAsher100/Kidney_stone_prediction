import numpy as np
from scripts.localization_errors import error_parts


def test_excess_and_unrelated_pixels_are_disjoint():
    truth = np.zeros((8,8),bool)
    truth[0,0] = True
    pred = truth.copy()
    pred[1,1] = pred[7,7] = True
    kidney = np.zeros_like(pred)
    kidney[:4,:4] = True
    row = error_parts(truth,pred,kidney)
    assert row["attached_fp"] == row["detached_fp"] == row["outside_fp"] == 1
    assert row["false_regions"] == 1
    assert row["predicted_inside"] == 2


def test_empty_prompt_is_unknown():
    y = np.eye(5,dtype=bool)
    empty = np.zeros_like(y)
    row = error_parts(y,empty,empty)
    assert row["outcome"] == "empty" and row["reference_inside"] is None
    assert error_parts(y,~y,y)["outcome"] == "miss"


def test_prompt_can_remove_real_overlap_with_the_reference():
    y = np.eye(5,dtype=bool)
    row = error_parts(y,y,~y)
    assert row["dice"] == 1 and row["retained_hit"] is False
