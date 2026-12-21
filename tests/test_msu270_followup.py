"""Contract tests for locked test scope, independent timing and amortization."""

from decimal import Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import time

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from msu270_followup_protocol import (
    DENSE, arm_order, authorized_row, checked, crossing, file_hash, key, lock_rows,
    row_id, score_fractions, search, validation_pin,
)
from msu270_followup_runtime import Meter, official_splits, tensors_hash
from msu270_replication_policy import CountMeasurement

SETTINGS = dict(edge_seeds=[101, 202, 303])
ORDERS = (("exact",64,32,16),)*2 + (("all",64,16,4),)*2


def test_manifest_aliases_gate_and_two_checkpoints_hashes(tmp_path):
    p = tmp_path / "best.pt"
    tensors = {"value": torch.zeros(3)}
    torch.save(tensors, p)
    assert file_hash(p) != tensors_hash(tensors)
    checked(p, file_hash(p))
    with pytest.raises(ValueError, match="Fingerprint"):
        checked(p, tensors_hash(tensors))
    choices = {"dense":key(DENSE), "one":"64-32-16-16", "alias":"64-32-16-16",
               "svd":"64-32-all-all"}
    rows = lock_rows(choices, SETTINGS)
    assert len(rows) == 5
    score = {"confusion":[[10,2],[4,4]], "count":20, "correct":14, "accuracy":.7,
             "macro_f1":float((Fraction(20,26)+Fraction(8,14))/2)}
    model = {"sha256":"file", "rows":{r:{"validation":validation_pin(score)} for r in rows}}
    receipt = {"checkpoint_sha256":"file", "manifest_sha256":"locked", "inputs":{"split":"fixed"},
               "rows":{r:score.copy() for r in rows}}
    kwargs = {"model":model, "validation":receipt, "manifest_hash":"locked", "expected":{"split":"fixed"}}
    authorized_row(rid=rows[0], **kwargs)
    with pytest.raises(ValueError):
        authorized_row(rid="unlisted", **kwargs)
    with pytest.raises(ValueError):
        authorized_row(rid=rows[0], **{**kwargs,"manifest_hash":"changed"})
    receipt["rows"][rows[-1]]["correct"] = 13
    with pytest.raises(ValueError):
        authorized_row(rid=rows[0], **kwargs)
    assert score_fractions(score) == (Fraction(7,10), (Fraction(20,26)+Fraction(8,14))/2)


def test_split_official_partition(tmp_path):
    import pandas as pd
    split = dict(train=torch.tensor([1,4]),valid=torch.tensor([0]),test=torch.tensor([2,3]))
    for name, ids in split.items():
        pd.Series(ids.numpy()).to_csv(tmp_path/f"{name}.csv.gz",header=False,index=False)
    assert official_splits(tmp_path, 5, tensors_hash(split))["test"].tolist()==[2,3]
    split["test"] = torch.tensor([2,1])
    pd.Series(split["test"].numpy()).to_csv(tmp_path/"test.csv.gz",header=False,index=False)
    with pytest.raises(ValueError):
        official_splits(tmp_path, 5, tensors_hash(split))


def test_timing_boundaries_counterbalance_and_seed_labels():
    meter=Meter()
    started=time.perf_counter()
    with meter.stage("build"):
        with pytest.raises(RuntimeError):
            with meter.stage("nested"):
                pass
    with meter.stage("score"):
        pass
    elapsed=time.perf_counter()-started
    assert meter.summary(elapsed)["residual_seconds"] >= 0
    arms="abcde"
    orders=[arm_order(arms,i,0,17) for i in range(10)]
    assert all(len(set(order))==5 for order in orders)
    assert all([o[i] for o in orders].count(a)==2 for a in arms for i in range(5))
    assert row_id(DENSE,None).endswith("_None")


def test_search_isolation_and_lock_before_feedback(tmp_path):
    dense = Fraction(9,10)
    calls=[]
    def measure(p):
        changes=sum(a!=b for a,b in zip(p,DENSE))
        if changes > 1:
            assert (tmp_path/"plan.json").is_file()
        calls.append(p)
        return CountMeasurement(dense-Fraction(changes,400), Decimal(5-changes), Fraction(1,200))
    path, trace=search("original",measure,ORDERS,Fraction(".50"),Fraction(".10"),(64,64,64,16),tmp_path)
    assert len(calls)==len(set(calls))==len(trace)==16
    assert sum(a!=b for a,b in zip(path,DENSE))==2
    assert path==min((p for p in calls if sum(a!=b for a,b in zip(p,DENSE))==2),key=key)
    assert len(set(product(*ORDERS)))==256


@pytest.mark.parametrize("ca,ta,cb,tb,first,last,regime",[
    (1,.01,0,.02,100,None,"later"),
    (1,.02,0,.02,None,None,"never"),
    (0,.02,0,.02,1,None,"always"),
    (0,.02,1,.01,1,100,"early_only"),
    (0,.02,.005,.01,None,None,"never"),
    (0,.01,0,.02,1,None,"always"),
    (1.001,.01,0,.02,101,None,"later"),
])
def test_crossover(ca,ta,cb,tb,first,last,regime):
    assert crossing(ca,ta,cb,tb)==dict(first=first,last=last,regime=regime)
