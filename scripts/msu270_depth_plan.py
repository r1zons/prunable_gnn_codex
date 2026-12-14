"""Freeze depth schedules and compute seed-paired predictions without GPU access."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import random
from statistics import median

import yaml


METRICS = ("delta", "raw", "full")


def row_seeds(config, states, seeds):
    """Use one series only when every layer uses the complete graph."""
    return seeds if any(states[s][1] != "all" for s in config) else [None]


def anchor(depth, layer, state):
    """One changed layer, with all other states Dense."""
    return tuple(state if i == layer else 0 for i in range(depth))


def graph_key(layer, cap, seed):
    """Match the historical labels for independent layer-specific edge prefixes."""
    return "all" if cap == "all" else f"{layer + 1}-{cap}-{seed}"


def build_plan(cfg, depth, bridge):
    """Draw controls before timing and fix a balanced order by layer and rank."""
    states = list(product(cfg["ranks"], cfg["caps"]))
    assert len(set(states)) == 16 and states[0] == ("exact", "all")
    grid = product(range(len(states)), repeat=depth)
    if depth == 2:
        lookup = {str(tuple(map(str, state))): i for i, state in enumerate(states)}
        controls = []
        for key in bridge:
            tokens = key.split("-")
            controls.append(tuple(lookup[str((tokens[i], tokens[i+depth]))] for i in range(depth)))
        diagnostics = [controls[0], controls[1]]
    else:
        diagnostics = [(15, 0, *([6] * (depth - 2))), (0, 9, *([13] * (depth - 2)))]
        eligible = [c for c in grid if sum(s != 0 for s in c) >= 2 and c not in diagnostics]
        controls = random.Random(cfg["design_seed"] + depth).sample(eligible, cfg["depths"][depth]["controls"])
    assert len(set(controls)) == cfg["depths"][depth]["controls"]
    rng = random.Random(cfg["design_seed"] + 100 + depth)
    by_rank = defaultdict(list)
    for layer, state in product(range(depth), range(16)):
        rank, cap = states[state]
        for seed in row_seeds([state], states, cfg["seeds"]):
            if state:
                by_rank[layer, rank].append((layer, state, seed))
    pairs = {}
    for items in by_rank.values():
        first = len(items)//2 + (rng.randrange(2) if len(items) % 2 else 0)
        order = ["isolated"]*first + ["full"]*(len(items)-first)
        rng.shuffle(order)
        pairs.update(zip(items, order))
    acquisition = []
    for seed in [None, *cfg["seeds"]]:
        group = [dict(layer=l, state=s, seed=k, first=first)
                 for (l,s,k),first in pairs.items() if k == seed]
        if seed is None:
            group.extend(dict(layer=l, state=0, seed=None, first="isolated") for l in range(depth))
        # Randomize resident graph groups, then rank ordering within each group.
        groups = defaultdict(list)
        for record in group:
            groups[record["layer"], states[record["state"]][1]].append(record)
        order = list(groups)
        rng.shuffle(order)
        for key in order:
            rng.shuffle(groups[key])
            acquisition.extend(groups[key])
    assert len(acquisition)==40*depth and len(pairs)+1==39*depth+1
    return dict(depth=depth, states=states, seeds=cfg["seeds"], acquisition=acquisition,
                controls=controls, diagnostics=diagnostics, diagnostic_seed=cfg["seeds"][0],
                control_seed=cfg["design_seed"]+depth if depth>2 else cfg["design_seed"],
                counts=dict(configurations=16**depth, prediction_rows=3*16**depth-2*4**depth,
                            isolated=40*depth, anchors=1+39*depth, controls=len(controls)))


def predictions(plan, isolated, full, dense, tail):
    """Calculate config/seed estimates in ms, followed by median across seeds."""
    states, depth = plan["states"], plan["depth"]
    expected={(r["layer"], r["state"],r["seed"]) for r in plan["acquisition"]}
    if set(isolated)!=expected or set(full)!={x for x in expected if x[1]!=0}:
        raise ValueError("Incomplete, duplicate, or unexpected acquisition series")
    rows, aggregate = [], []
    for c in product(range(16), repeat=depth):
        cells = []
        for seed in row_seeds(c, states, plan["seeds"]):
            keys = [(i, s, None if states[s][1] == "all" else seed) for i, s in enumerate(c)]
            result = dict(delta=dense+sum(isolated[k]-isolated[k[0],0,None] for k in keys),
                          raw=tail+sum(isolated[k] for k in keys),
                          full=dense+sum(full[k]-dense for k in keys if k[1]))
            cells.append(result)
            rows.append(dict(config=c, seed=seed, **result))
        aggregate.append(dict(config=c, seeds=len(cells), **{
            m:median(r[m] for r in cells) for m in METRICS}))
    assert len(rows)==plan["counts"]["prediction_rows"]
    assert len(aggregate)==plan["counts"]["configurations"]
    return rows,aggregate


def write_json(path, value):
    """Save reproducible compact JSON with no nonfinite values."""
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/msu270_depth_scaling.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    cfg = yaml.safe_load(opt.config.read_text())
    bridge = json.loads(Path(cfg["bridge_plan"]).read_text())["controls"]
    write_json(opt.output, {depth:build_plan(cfg, depth, bridge) for depth in cfg["depths"]})


if __name__=="__main__":
    main()
