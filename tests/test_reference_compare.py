import numpy as np
import pytest
from scripts.reference_compare import agreement,confirm,measure,rr,localization


def test_frozen_ranking_diagnosis_requires_complete_extent():
    item = dict(top1=0,top3=0,proposals=[[0,0,2,2],[4,4,8,8],[10,10,12,12]])
    lesion = dict(point=[5,5], box=[4,4,7,7])
    result = localization(item,[lesion])
    assert result["original_outcome"]=="proposal_miss"
    assert result["reviewed_outcome"]=="ranking_miss"
    assert result["reviewed_heat_top3"]==1
    assert localization(item,[])=={}
    assert localization(item,[lesion,dict(point=[9,9])])=={}
    assert localization(item,[dict(box=[0,0,1,1])])["reviewed_outcome"]=="first_hit"


def case(status="present",ambiguous=False,lesions=None):
    return dict(status=status,ambiguous=ambiguous,lesions=lesions or [])


def test_disjoint_locations_and_unmatched_denominator():
    im = np.zeros((20,20),bool)
    im[1:4,1:4]=True
    im[12:15,12:15]=True
    other = np.zeros_like(im)
    other[1:4,1:4]=True
    other[5:8,5:8]=True
    r = case(lesions=[dict(point=[2,2],box=[1,1,3,3]),dict(point=[6,6],box=[5,5,7,7])])
    result = measure(im,r,other)
    assert result["missing"]==result["unmatched"]==1
    assert result["dice"]==.5
    stats = agreement([result])
    assert stats["box_hits_half"]==1 and stats["mean_iou_misses_zero"]==.5
    assert stats["median_center_px"]==0


def test_point_only_and_duplicate_matches():
    im = np.eye(3,dtype=bool)
    r = case(lesions=[dict(point=[1,1]),dict(point=[2,2])])
    stats = agreement([measure(im,r,None)])
    assert stats["missing"]==1 and stats["matched_centers"]==1
    assert stats["mean_dice"] is None and stats["mean_iou_misses_zero"] is None


def test_uncertainty_and_empty_frames():
    zero = np.zeros((4,4),bool)
    rows = [measure(zero,case(status="uncertain"),None),
            measure(zero,case(status="absent",ambiguous=True),zero),
            measure(zero,case(status="absent"),zero)]
    stats = agreement(rows)
    assert stats["scored"]==1 and stats["mean_dice"] is None
    assert stats["presence_agreement"]==1
    result = measure(~zero,case(status="absent"),zero)
    assert not result["presence_agreement"] and result["dice"]==0 and result["unmatched"]==1
    assert measure(zero,case(lesions=[dict(point=[1,1])]),None)["missing"]==1


def test_reserve_and_unconfirmed_excluded():
    payload = dict(partition="historical",packet=rr.KEY_SHA,schema=rr.SCHEMA,
                   reviewer="fixture",date="2025-01-01",independent=True)
    confirmation = dict(annotations_sha256="fixture",qualification_checked=True,independence_checked=True,
                        confirmed_by="other",evidence_reference="fixture",date="2025-01-01")
    confirm(payload,confirmation,"fixture")
    for edit in [dict(confirmed_by="fixture"),dict(independence_checked=False),
                 dict(qualification_checked=False),dict(annotations_sha256="other")]:
        with pytest.raises(ValueError):
            confirm(payload,confirmation|edit,"fixture")
    with pytest.raises(ValueError):
        confirm(payload|dict(partition="reserve"),confirmation,"fixture")


def test_historical_report_does_not_need_reserve_files(tmp_path,monkeypatch):
    import json
    from PIL import Image
    from scripts.reference_compare import compare
    monkeypatch.setattr(rr,"ROOT",tmp_path)
    monkeypatch.setattr(rr,"PACK",tmp_path)
    common = dict(width=6,height=6,sha256="synthetic",group="fixture")
    monkeypatch.setattr(rr,"audit",lambda:{
        "A":dict(**common,image="one",role="historical"),
        "B":dict(**common,image="two",role="reserve")})
    entry = dict(**common,ambiguous=False,status="present",notes="",
                 lesions=[dict(point=[2,2],polygon=[[1,1],[3,1],[3,3],[1,3]])])
    obj = dict(schema=rr.SCHEMA,packet=rr.KEY_SHA,final=True,independent=True,
               reviewer="fixture",role="test",date="2025-01-01",cases=dict(A=entry,B=entry))
    source = tmp_path/"response.json"
    source.write_text(json.dumps(obj))
    rr.ingest(source,"v1")
    folder = rr.version_path("v1")
    (folder/"reserve").rename(tmp_path/"unavailable")
    historical = folder/"historical"
    im = np.zeros((6,6),np.uint8)
    im[1:4,1:4]=1
    Image.fromarray(im).save(tmp_path/"mask.png")
    monkeypatch.setattr(rr,"rows",lambda path:[dict(image="one",image_sha256="synthetic",
        split="train",mask_path="mask.png",mask_sha256=rr.digest(tmp_path/"mask.png"),
        annotation_method="fixture")])
    archive = tmp_path/"outputs/cyst_regions"
    archive.mkdir(parents=True)
    (archive/"cases.json").write_text("[]")
    confirmation = dict(annotations_sha256=rr.digest(historical/"annotations.json"),
        qualification_checked=True,independence_checked=True,confirmed_by="other",
        evidence_reference="fixture",date="2025-01-01")
    result = compare("v1",confirmation)
    assert result["by_source"]["fixture"]["mean_dice"]==1
    assert list(result["cases"])==["A"]
    with pytest.raises(FileExistsError):
        compare("v1",confirmation)
