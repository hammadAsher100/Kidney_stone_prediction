import numpy as np
import pytest
from scripts.cyst_context import interleave,spatial,ordered
from scripts.cyst_release import validate


def test_fusion_preserves_heat_lead_and_suppresses_duplicates():
    a,b,c = [1,2,9,9],[10,11,20,20],[30,31,42,42]
    heat = [(a,5),(b,2)]
    native = [(a,.8),(c,.7)]
    assert [x for x,_ in interleave(heat,native)]==[a,b,c]
    boxes = np.array([c,a])
    support = spatial(boxes,heat,(64,64))
    assert support[0]<support[1]==1
    assert ordered(boxes,support)[0][0]==a


def test_empty_pool_and_support_floor():
    assert ordered(np.empty((0,4)),np.array([]))==[]
    assert spatial([[0,0,1,1]],[],(10,12))[0]==.1


def test_point_release_requires_real_fields_and_matching_coordinates():
    meta = dict(width=30,height=20,image="synthetic",sha256="test")
    entry = dict(width="30",height="20",reviewer_or_role="test",date="2026-01-01",
                 points_json="[[29,19]]",status="present",notes="")
    assert validate(entry,meta)["points"]==[[29,19]]
    for change in [dict(points_json="[[30,19]]"),dict(status="absent"),dict(reviewer_or_role=""),
                   dict(points_json="[]"),dict(height="22"),dict(points_json="[[true,2]]")]:
        with pytest.raises(ValueError):
            validate(entry|change,meta)
