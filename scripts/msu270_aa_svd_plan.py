"""Produce the fixed validation-only AA-SVD row and timing schedule."""

import json
from pathlib import Path
import random
import sys
import yaml


def schedule(cfg):
    """Freeze order per matched arm group, independent of measurements."""
    groups = []
    rng = random.Random(cfg["seed"])
    for condition in map(tuple, cfg["configurations"]):
        arms = ["SS","FF","CC","AA"]
        if list(condition) in cfg["extra_arms"]:
            arms += ["AS","CS","SA","AC"]
        seeds = [None] if condition[2:] == ("all","all") else cfg["edge_seeds"]
        for seed in seeds:
            shuffled = rng.sample(arms,len(arms))
            middle = len(arms)
            orders = []
            for n in range(cfg["warmup"]+cfg["repeats"]):
                offset = n % middle
                order = shuffled[offset:]+shuffled[:offset]
                orders.append(order if (n//middle)%2==0 else order[::-1])
            groups.append(dict(config=condition,seed=seed,arms=arms,orders=orders))
    assert 1+sum(len(group["arms"]) for group in groups)==105
    assert len({(*group["config"],group["seed"]) for group in groups})==len(groups)
    return dict(model_seed_rows=105,groups=groups,
                paired=[dict(name=name,conditions=[cfg["primary"],cfg[condition]],
                             methods=["AA",method])
                        for name,condition,method in [("AA-SS","primary","SS"),("AA-CC","primary","CC"),
                            ("AA-SS-historical","historical_min","SS"),("AA-SS-semester","semester","SS")]])


if __name__=="__main__":
    cfg=yaml.safe_load(Path(sys.argv[1]).read_text())
    with Path(sys.argv[2]).open("x") as stream:
        json.dump(schedule(cfg),stream,indent=2)
        stream.write("\n")
