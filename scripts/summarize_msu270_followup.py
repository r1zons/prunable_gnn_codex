"""Join verified identities after both experiments and summarize matched crossover outcomes."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

from msu270_followup_protocol import read
from verify_msu270_followup_cost import STUDY, emit


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def spread(values):
    return dict(median=median(values), min=min(values), max=max(values)) if values else dict(median=None,min=None,max=None)


def main(test, cost, output):
    output.mkdir()
    tests=records(test/"test_methods.csv")
    methods={}
    for row in tests:
        index=(row["dataset"],row["seed"],row["configuration"])
        old=methods.setdefault(index,row)
        assert old["test_pass"] == row["test_pass"] and old["test_loss_pp"] == row["test_loss_pp"]
    frozen=read(STUDY/"SELECTION.json")
    archived={(m["dataset"],str(m["seed"]),method):point
              for m in frozen["models"] for method,point in m["methods"].items()}
    runs=records(cost/"cost_runs.csv")
    cross=records(cost/"crossovers.csv")
    for row in runs:
        k=row["dataset"],row["seed"],row["selected"]
        row["matches_archived_choice"]=(archived.get((row["dataset"],row["seed"],row["method"]))==row["selected"])
        row["test_status"]=("pass" if methods[k]["test_pass"]=="True" else "fail") if k in methods else "unknown"
        row["test_loss_pp"]=methods[k]["test_loss_pp"] if k in methods else ""
    for row in cross:
        a=(row["dataset"],row["seed"],row["method_key"])
        b=(row["dataset"],row["seed"],row["baseline_key"])
        row["method_test_status"]=("pass" if methods[a]["test_pass"]=="True" else "fail") if a in methods else "unknown"
        row["baseline_test_status"]=("pass" if methods[b]["test_pass"]=="True" else "fail") if b in methods else "unknown"
        row["quality_qualified_first"] = (row["first"] if row["method_test_status"]==row["baseline_test_status"]=="pass"
                                          and row["unstable"]=="False" else "")
    method_summary=[]
    for group in sorted({(r["dataset"],r["condition"],r["method"]) for r in runs}):
        rows=[r for r in runs if (r["dataset"],r["condition"],r["method"])==group]
        prep=spread([float(r["preparation_seconds"]) for r in rows])
        latency=spread([float(r["deployment_forward_ms"]) for r in rows])
        statuses=Counter(r["test_status"] for r in rows)
        method_summary.append(dict(dataset=group[0],condition=group[1],method=group[2],runs=len(rows),
                                   archived_matches=sum(r["matches_archived_choice"] for r in rows),
                                   **{"prep_"+k+"_seconds":v for k,v in prep.items()},
                                   **{"latency_"+k+"_ms":v for k,v in latency.items()},
                                   test_pass=statuses["pass"],test_fail=statuses["fail"],test_unknown=statuses["unknown"]))
    pair_summary=[]
    main_corr=[r for r in cross if r["primary"]=="True"]
    for group in sorted({(r["dataset"],r["condition"],r["scenario"],r["method"],r["baseline"]) for r in main_corr}):
        g=[r for r in main_corr if (r["dataset"],r["condition"],r["scenario"],r["method"],r["baseline"])==group]
        gains=spread([float(r["benefit_ms"]) for r in g])
        first=spread([int(r["first"]) for r in g if r["first"] and r["regime"]=="later"])
        usable=spread([int(r["quality_qualified_first"]) for r in g if r["quality_qualified_first"] and r["regime"]=="later"])
        pair_summary.append(dict(zip(("dataset","condition","scenario","method","baseline"),group),
                                 pairs=len(g),later=sum(r["regime"]=="later" for r in g),
                                 never=sum(r["regime"]=="never" for r in g),
                                 early_only=sum(r["regime"]=="early_only" for r in g),
                                 identical=sum(r["latency_origin"]=="identical" for r in g),
                                 unstable=sum(r["unstable"]=="True" for r in g),
                                 both_test_pass=sum(r["method_test_status"]==r["baseline_test_status"]=="pass" for r in g),
                                 **{"gain_"+k+"_ms":v for k,v in gains.items()},
                                 **{"arithmetic_later_"+k:v for k,v in first.items()},
                                 **{"quality_later_"+k:v for k,v in usable.items()}))
    emit(output/"cost_summary.csv",method_summary)
    emit(output/"amortization_summary.csv",pair_summary)
    emit(output/"cost_test_identity_join.csv",runs)
    emit(output/"crossovers_with_quality.csv",cross)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test",type=Path)
    cli.add_argument("cost",type=Path)
    cli.add_argument("output",type=Path)
    main(**vars(cli.parse_args()))
