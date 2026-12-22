"""Contracts for prospective profiling, exact order controls, and the 12 GiB LRU."""

from decimal import Decimal
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from msu270_order_transfer_policy import DENSE, execute, initial_points, key, lru_trace, schedule, symmetric

REF=dict(ranks=["exact",64,32,16],caps=["all",64,16,4],edge_seeds=[101,202,303],tolerance_pp=".50")
AXES=(REF["ranks"],)*2+(REF["caps"],)*2


def test_order_sets_balance_and_lru():
    r,c=(symmetric(REF,v) for v in ("rank_outer","cap_outer"))
    assert set(r)==set(c) and len(r)==len(c)==16 and r[0]==c[0]==DENSE and r!=c
    ref=dict(arms_a=["rank_outer","cap_outer"],cache_conditions=["cold","prepared"])
    for condition in ref["cache_conditions"]:
        assert sum(schedule(ref,"A",idx,rep,condition)[0]=="rank_outer" for idx in range(6) for rep in range(3))==9
    sequence=[dict(matrix=p,bytes=3) for p in ("a","b","a","c","a","b")]
    got=list(lru_trace(sequence,6))
    assert [r["hit"] for r in got]==[False,False,True,False,True,False]
    assert got[3]["evicted"]==["b"] and got[-1]["evicted"]==["c"]


@pytest.mark.parametrize("arm,nval,ntime",[
    ("fresh",16,16),("profile_four",16,4),("profile_zero",16,0),
    ("cap_outer",16,16),("transfer",2,0),("top_two",3,3)])
def test_budget_lock_and_current_accuracy(arm,nval,ntime,tmp_path):
    keys=initial_points(AXES)
    report=dict(seconds={key(p):str(100-j) for j,p in enumerate(keys)},
                keys=["64-64-64-16","64-32-16-16"][:1 if arm=="transfer" else 2])
    calls=[]
    def measure(p,a,b,phase):
        if phase in ("joint","finalists"):
            assert (tmp_path/"plan_hash.json").is_file()
        calls.append((p,a,b))
        return (Fraction(".89") if p!=DENSE and arm=="transfer" else Fraction(".90")),Decimal("1") if b else None
    winner,trace=execute(arm,measure,REF,report,tmp_path)
    assert sum(a for _,a,b in calls)==nval and sum(b for _,a,b in calls)==ntime
    assert len({p for p,a,b in calls if a})==nval
    if arm=="transfer":
        assert winner==DENSE


def test_profile_shortlist_cannot_see_current_times(tmp_path):
    history=dict(seconds={key(p):str(10+i) for i,p in enumerate(initial_points(AXES))})
    plans=[]
    for i,arm in enumerate(("profile_four","profile_zero","profile_four")):
        out=tmp_path/str(i)
        out.mkdir()
        def measure(p,val,timing,phase):
            a=Fraction(".900") if p==DENSE else Fraction(".895")
            t=Decimal(list(product(*AXES)).index(p)+1)
            return a,(t if i==0 else 1/t) if timing else None
        execute(arm,measure,REF,history,out)
        plans.append(json.loads((out/"plan.json").read_text()))
    assert plans[0]==plans[1]==plans[2]
    with pytest.raises(ValueError,match="13"):
        execute("profile_zero",measure,REF,dict(seconds={}),out)


def test_same_fixed_measurements_across_orders(tmp_path):
    def measure(p,*_):
        return Fraction(".895"),Decimal(1)
    assert execute("rank_outer",measure,REF,{},tmp_path)[0]==execute("cap_outer",measure,REF,{},tmp_path)[0]
    assert len(list(product(*AXES)))==256
    assert sum(1 if p[2:]==DENSE[2:] else 3 for p in product(*AXES))==736
