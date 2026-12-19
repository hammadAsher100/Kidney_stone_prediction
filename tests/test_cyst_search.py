import numpy as np
from scripts.cyst_extremal import regions,ranked,overlap
from scripts.cyst_ranking import match,metrics,failures


def test_duplicate_proposal_is_false_and_edges_excluded():
    a = [1,1,4,4]
    b = [4,1,7,4]
    items = [(a,1),(a,.9),(b,.8)]
    assert [h for _,h,_ in match(items,[a],.1)]==[True,False,False]
    assert overlap([a,b],[a]).tolist()==[1,0]


def test_normal_tied_score_cannot_be_dropped_from_budget():
    b = [0,0,3,3]
    rows = [dict(boxes=y,heat=dict(top=[(b,1)])) for y in ([b],[])]
    result = metrics(rows,"heat",.5)
    assert result["1"]["precision"]==.5
    assert result["budget_recall"][.25]==0
    assert result["budget_recall"][.5]==1


def test_region_suppression_and_blank_input():
    b,x = regions(np.zeros((64,64),np.uint8))
    assert ranked(None,b,x)==[]
    class Ranker:
        def predict(self,x):
            return np.array([.7,.8,.1])
    b = np.array([[0,0,8,8],[1,1,9,9],[11,11,12,12]])
    assert [p[0] for p in ranked(Ranker(),b,None)]==b[[1,2]].tolist()


def test_failure_modes_are_exclusive():
    a,b = [0,0,4,4],[8,8,12,12]
    for box,coverage,dice,expected in [(b,0,0,"no_candidate"),(b,1,0,"ranking"),
            ([0,0,2,2],.25,.4,"box"),(a,1,.1,"mask"),(a,1,.9,"success")]:
        row = dict(boxes=[a],ext=dict(coverage=coverage,top=[(box,1)],single=dict(dice=dice)))
        assert failures(row,"ext")==expected
