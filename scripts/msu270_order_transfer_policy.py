"""Pure prospective selection and cache protocol for the two MSU-270 studies."""

from decimal import Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path

from msu270_followup_protocol import DENSE, atomic, file_hash, key, parse
from msu270_replication_policy import CountMeasurement, initial_points, predict


def symmetric(ref, outer):
    """Both traversals start at Dense and visit the same sixteen cells."""
    ranks, caps = ref["ranks"], ref["caps"]
    if outer == "rank_outer":
        return [(r,r,k,k) for r,k in product(ranks,caps)]
    if outer == "cap_outer":
        return [(r,r,k,k) for k,r in product(caps,ranks)]
    raise ValueError(f"Unknown order {outer}")


def fastest(values, dense, eligible=None):
    """Resolve ties using current quality and the archived stable key."""
    pool = values if eligible is None else eligible
    return min((p for p in pool if values[p].feasible(dense)),
               key=lambda p: (values[p].seconds, -values[p].accuracy, key(p)))


def execute(arm, measure, ref, evidence, out):
    """Request current validation and timing only when allowed by this arm."""
    tolerance = Fraction(ref["tolerance_pp"]) / 100
    orders = (tuple(ref["ranks"]),)*2 + (tuple(ref["caps"]),)*2
    stage = "initial"
    seen = {}
    events = []

    def observe(point, val=True, timer=False):
        if val and point in seen:
            raise ValueError(f"Repeated validation at {key(point)}")
        accuracy, seconds = measure(point, val, timer, stage)
        if not val:
            accuracy = seen[point].accuracy
        seen[point] = CountMeasurement(accuracy, seconds, tolerance)
        events.append(dict(key=key(point), validation=val, timing=timer, phase=stage))

    if arm in ("rank_outer", "cap_outer"):
        for p in symmetric(ref, arm):
            observe(p, timer=True)
        return fastest(seen, seen[DENSE]), events
    if arm in ("transfer", "top_two"):
        points = [parse(k) for k in evidence["keys"]]
        for p in [DENSE, *points]:
            observe(p, timer=arm=="top_two")
        if arm == "transfer":
            return (points[0] if seen[points[0]].feasible(seen[DENSE]) else DENSE), events
        return fastest(seen, seen[DENSE]), events
    if arm not in ("fresh", "profile_four", "profile_zero"):
        raise ValueError(f"Unknown arm {arm}")
    initial = initial_points(orders)
    for p in initial:
        observe(p, timer=arm=="fresh")
    if arm == "fresh":
        old = seen.copy()
    else:
        if set(evidence["seconds"]) != set(map(key,initial)):
            raise ValueError("Historical timing profile must provide exactly the 13 singleton points")
        old = {p: CountMeasurement(seen[p].accuracy, Decimal(evidence["seconds"][key(p)]), tolerance)
               for p in initial}
        if any(m.seconds <= 0 or not m.seconds.is_finite() for m in old.values()):
            raise ValueError("Historical latency must be positive finite seconds")
    scores = {p: predict(p,old) for p in product(*orders) if p not in old}
    joint = sorted(scores, key=lambda p: (max(0,old[DENSE].accuracy-scores[p].accuracy-tolerance),
                                          scores[p].seconds,key(p)))[:3]
    starter = fastest(old, old[DENSE])
    frozen = dict(initial={key(p):dict(accuracy=str(m.accuracy),seconds=str(m.seconds)) for p,m in old.items()},
                  joint=[key(p) for p in joint], starter=key(starter), negative=sum(m.seconds<0 for m in scores.values()),
                  predictions={key(p):dict(accuracy=str(m.accuracy),seconds=str(m.seconds)) for p,m in scores.items()})
    lock = out / "plan.json"
    atomic(lock,frozen)
    atomic(out / "plan_hash.json",dict(sha256=file_hash(lock)))
    stage = "joint"
    for p in joint:
        observe(p,timer=arm=="fresh")
    if arm=="profile_four":
        stage = "finalists"
        for p in [starter,*joint]:
            observe(p,val=False,timer=True)
        return fastest(seen,seen[DENSE],[starter,*joint]),events
    if arm=="profile_zero":
        predicted = {p:CountMeasurement(m.accuracy,(old[p] if p in old else scores[p]).seconds,tolerance)
                     for p,m in seen.items()}
        return fastest(predicted,predicted[DENSE]),events
    return fastest(seen,seen[DENSE]),events


def schedule(ref_cfg, study, checkpoint_index, repetition, condition):
    """Pair reversal for A and balanced cyclic assignment for six B arms."""
    from msu270_followup_protocol import arm_order

    arms = ref_cfg["arms_"+study.lower()]
    cache_index=ref_cfg["cache_conditions"].index(condition)
    if study=="A":
        return arms[::1 if (checkpoint_index+repetition+cache_index)%2==0 else -1]
    return arm_order(arms,2*repetition+cache_index,checkpoint_index,ref_cfg["order_seed"])


def lru_trace(accesses, capacity):
    """Replay exact cap-matrix order and bytes, excluding the permanent full graph."""
    cache = {}
    for step in accesses:
        label, size = step["matrix"], step["bytes"]
        if label == "all":
            yield dict(hit=True, evicted=[], resident_bytes=sum(cache.values()))
            continue
        hit = label in cache
        removed = []
        if hit:
            size = cache.pop(label)
        else:
            while cache and sum(cache.values()) + size > capacity:
                first = next(iter(cache))
                removed.append(first)
                del cache[first]
        cache[label] = size
        yield dict(hit=hit,evicted=removed,resident_bytes=sum(cache.values()))
