import json
import pytest
from scripts import reference_review as rr

META = dict(width=10,height=12,sha256="fixture",role="historical")
LESION = dict(point=[4,4],box=[2,2,6,6],polygon=[[2,2],[6,2],[6,6],[2,6]])
CASE = dict(**META,status="present",lesions=[LESION],ambiguous=False,notes="")


def test_no_implied_masks():
    assert rr.validate_case(CASE,META).sum()==25
    for k in ("point","box"):
        lesion = dict(point=[4,4])
        if k=="box":
            lesion["box"]=[2,2,6,6]
        assert rr.validate_case(CASE|dict(lesions=[LESION,lesion]),META) is None
    assert not rr.validate_case(CASE|dict(status="absent",lesions=[]),META).any()
    assert rr.validate_case(CASE|dict(status="uncertain",lesions=[],notes="test"),META) is None


@pytest.mark.parametrize("edit",[dict(status="absent"),dict(ambiguous=True),dict(width=8),
    dict(sha256="wrong"),dict(lesions=[dict(point=[False,1])]),dict(lesions=[LESION|dict(box=[3,3,8,8])]),
    dict(lesions=[dict(point=[1,1],polygon=[[0,0],[8,8],[8,0],[0,8]])])])
def test_reject_bad_annotations(edit):
    with pytest.raises(ValueError):
        rr.validate_case(CASE|edit,META)


def test_split_and_write_once(tmp_path,monkeypatch):
    monkeypatch.setattr(rr,"PACK",tmp_path)
    monkeypatch.setattr(rr,"audit",lambda:{"A":META,"B":META|dict(role="reserve")})
    path = tmp_path/"fixture.json"
    data = dict(schema=rr.SCHEMA,packet=rr.KEY_SHA,final=False,independent=True,
                reviewer="fixture",role="test",date="2025-01-01",cases={"A":CASE,"B":CASE})
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        rr.ingest(path,"v1")
    path.write_text(json.dumps(data|dict(final=True)))
    rr.ingest(path,"v1")
    for role,code in (("historical","A"),("reserve","B")):
        folder = tmp_path/"releases/v1"/role
        payload = json.loads((folder/"annotations.json").read_text())
        assert payload["verification"]=="submitted"
        assert list(payload["responses"])==[code]
        assert rr.digest(folder/(code+".png"))==payload["responses"][code]["mask_sha256"]
    with pytest.raises(ValueError):
        rr.ingest(path,"v1")
