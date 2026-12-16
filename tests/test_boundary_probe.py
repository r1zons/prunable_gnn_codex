"""Check strict boundary handling, information isolation and deterministic selection."""

from decimal import Decimal as D
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from analyze_zhou_rank_cap_offline import DENSE, Measurement, fastest
from replay_boundary_probe import lock_joint, replay


def point(loss, ms):
    return Measurement(D(".9")-D(loss)/100,D(ms)/1000)


def test_open_lower_closed_upper_and_ties():
    estimates = {("a",): point(".5","1"), ("b",): point(".5","2"),
                 ("c",): point(".5","3"), ("high",): point(".60000001","-9"),
                 ("upper",): point(".60","-2"), ("z",): point(".55","-2"),
                 ("d",): point(".55","-2")}
    base, plan, count = lock_joint(estimates,point("0","10"),True,D(".50"),D(".60"))
    assert base == [("a",),("b",),("c",)]
    assert plan[-1] == ("d",) and count==3
    assert lock_joint({("p",):point(".60","20"),**{p:estimates[p] for p in base}},
                      point("0","10"),True,D(".50"),D(".60"))[1][-1] == ("p",)
    assert lock_joint({p:estimates[p] for p in base},point("0","10"),True,D(".50"),D(".60"))[1] == base


def test_plan_locked_before_joint_and_independent_of_unqueried_values():
    orders=[(default,64,32,16) for default in DENSE]
    configs=list(product(*orders))
    initial={p for p in configs if sum(a!=b for a,b in zip(p,DENSE))<=1}
    freezes=[]
    for flip in (False,True):
        calls=[]
        locked=[]
        def measure(p):
            assert p not in calls
            if len(calls)>=13:
                assert locked and len(locked[0]["probes"])==3
            calls.append(p)
            if p==DENSE:
                return point("0","200")
            return point(".26","110") if p in initial else point(".4" if flip else ".8","100")
        _,plan,trace=replay(orders,measure,True,D(".50"),D(".60"),locked.append)
        assert set(calls[:13])==initial and len(set(calls))==len(trace)==16
        freezes.append(plan)
    assert freezes[0]==freezes[1]


def test_feasible_winner_prefers_accuracy_and_key_on_exact_time_ties():
    scores={DENSE:point("0","100"),("z",):point(".4","10"),("x",):point(".4","10"),
            ("w",):point(".5","10"),("fast",):point(".500001","1")}
    assert fastest(scores,scores[DENSE])==("x",)
