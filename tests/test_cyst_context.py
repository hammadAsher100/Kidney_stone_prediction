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


def test_release_separates_reserved_responses_and_rejects_stale_csv(tmp_path,monkeypatch):
    import json
    from scripts import cyst_release
    monkeypatch.setattr(cyst_release,"OUT",tmp_path)
    meta = dict(width=4,height=4,image="synthetic",sha256="new",role="reserve")
    (tmp_path/"key.json").write_text(json.dumps({"R001":meta}))
    csv = tmp_path/"synthetic.csv"
    line = ("id,width,height,reviewer_or_role,date,status,points_json,notes,sha256\n"
            "R001,4,4,test,2026-01-01,uncertain,[],test,old\n")
    csv.write_text(line)
    with pytest.raises(ValueError):
        cyst_release.release(csv,"v1")
    csv.write_text(line.replace("old","new"))
    cyst_release.release(csv,"v1")
    folder = tmp_path/"releases/v1"
    assert "R001" in json.loads((folder/"reserve.json").read_text())["responses"]
    assert not json.loads((folder/"historical.json").read_text())["responses"]
    with pytest.raises(FileExistsError):
        cyst_release.release(csv,"v1")
