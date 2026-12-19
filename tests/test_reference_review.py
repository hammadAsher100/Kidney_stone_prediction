import json
import pytest
from scripts import reference_review as rr

META = dict(width=10,height=12,sha256="fixture",role="historical")
LESION = dict(point=[4,4],box=[2,2,6,6],polygon=[[2,2],[6,2],[6,6],[2,6]])
CASE = dict(**META,status="present",lesions=[LESION],ambiguous=False,notes="")


@pytest.mark.parametrize("raw",['{"cases":{"A":1,"A":2}}','{"x":NaN}', '[]'])
def test_strict_submission(raw):
    with pytest.raises(ValueError):
        rr.parse_record(raw)


@pytest.mark.parametrize("lesions",[[LESION,LESION],[None],[dict(point=[4,4],box=[4,2,4,6])],
                                    [dict(point=[4,4],polgyon=[])]])
def test_unsupported_geometry(lesions):
    with pytest.raises(ValueError):
        rr.validate_case(CASE|dict(lesions=lesions),META)


def test_partial_submission_validates_pending_identity(tmp_path,monkeypatch):
    monkeypatch.setattr(rr,"PACK",tmp_path)
    monkeypatch.setattr(rr,"audit",lambda:{"A":META,"B":META|dict(role="reserve")})
    path = tmp_path/"fixture.json"
    pending = CASE|dict(status="pending",lesions=[])
    data = dict(schema=rr.SCHEMA,packet=rr.KEY_SHA,final=True,independent=True,
                reviewer="fixture",role="test",date="2025-01-01",cases={"A":CASE,"B":pending})
    for bad in (dict(sha256="edited"),dict(width=10.0),dict(lesions=None),dict(ambiguous=0)):
        data["cases"]["B"] = pending|bad
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            rr.ingest(path,"v1")
        assert not rr.version_path("v1").exists()
    data["cases"]["B"] = pending
    path.write_text(json.dumps(data))
    rr.ingest(path,"v1")
    payload = json.loads((rr.version_path("v1")/"reserve/annotations.json").read_bytes())
    assert payload["responses"]=={} and payload["submitted_sha256"]==rr.digest(path)


def test_no_implied_masks():
    assert rr.validate_case(CASE,META).sum()==25
    for k in ("point","box"):
        lesion = dict(point=[8,8])
        if k=="box":
            lesion["box"]=[7,7,9,9]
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
