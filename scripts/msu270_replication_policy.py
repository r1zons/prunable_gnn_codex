"""Lock and replay rank/cap policies with exact validation-count arithmetic."""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import random

from analyze_zhou_rank_cap_offline import DENSE, Lookup, fastest, greedy, key, predict
from replay_boundary_probe import digest, lock_joint

POLICIES = ("original", "boundary", "relaxed")


def atomic(path, value):
    """Write a frozen artifact or verify identical contents on replay."""
    path = Path(path)
    content = json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Frozen artifact differs: {path}")
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content)
    temporary.replace(path)


@dataclass(frozen=True)
class CountMeasurement:
    accuracy: Fraction
    seconds: Decimal
    cutoff: Fraction

    def feasible(self, dense):
        """Compare loss to the cutoff without rounding accuracy."""
        return dense.accuracy - self.accuracy <= self.cutoff


def packed(measure):
    """Serialize exact fractions and uninterpreted decimal latencies."""
    return dict(accuracy=str(measure.accuracy), median_seconds=str(measure.seconds))


def initial_points(orders):
    """Dense followed by twelve single-coordinate changes in archived order."""
    return [DENSE, *(DENSE[:i] + (value,) + DENSE[i+1:]
                     for i, levels in enumerate(orders) for value in levels[1:])]


def plan(initial, orders, tolerance, width):
    """Compute all proposals from exactly the common thirteen observations."""
    if set(initial) != set(initial_points(orders)):
        raise ValueError("Planning requires exactly the common observations")
    dense = initial[DENSE]
    estimates = {p: predict(p, initial) for p in product(*orders) if p not in initial}
    baseline, boundary, band = lock_joint(estimates, dense, True, tolerance, tolerance + width)
    relaxed, _, _ = lock_joint(estimates, dense, False, tolerance + width, tolerance + 2 * width)
    proposals = dict(zip(POLICIES, (baseline, boundary, relaxed)))
    record = dict(initial={key(p): packed(m) for p, m in initial.items()},
                  predictions={key(p): packed(m) for p, m in estimates.items()},
                  proposals={name: [key(p) for p in points] for name, points in proposals.items()},
                  tolerance_pp=str(tolerance), boundary_width_pp=str(width), band_count=band,
                  negative_predicted_time=sum(m.seconds < 0 for m in estimates.values()))
    return record, proposals


def query(initial, joint, measure):
    """An isolated observer pays for all thirteen common observations and its own proposals."""
    observer = Lookup(measure)
    observer.query(initial[0], "dense")
    for p in initial[1:]:
        observer.query(p, "single")
    for p in joint:
        if p in observer.observed:
            raise ValueError("Repeated joint probe")
        observer.query(p, "joint")
    return observer


def chosen(observer):
    """Select the fastest measured feasible point from the full observer history."""
    return fastest(observer.observed, observer.observed[DENSE])


def prospective(orders, measure, tolerance, width, directory):
    """Commit a checksummed lock before requesting any joint measurement."""
    initial = initial_points(orders)
    locked, proposals = plan({p: measure(p, "initial") for p in initial}, orders, tolerance, width)
    path = directory / "plan.json"
    atomic(path, locked)
    atomic(directory / "plan.sha256.json", dict(sha256=digest(path)))
    records = {}
    for name in POLICIES:
        observer = query(initial, proposals[name], lambda p: measure(p, name))
        records[name] = dict(winner=key(chosen(observer)), trace=observer.trace)
    atomic(directory / "online.json", records)
    return records


def secondary(name, orders, grid, seed=None, pool=None):
    """Replay archived baselines or a preregistered random control."""
    observe = Lookup(grid.__getitem__)
    observe.query(DENSE, "dense")
    if name == "greedy":
        greedy(observe, orders)
        return observe
    if name == "symmetric":
        candidates = ((r, r, k, k) for r, k in product(orders[0], orders[2]))
    elif name == "svd_only":
        candidates = ((*ranks, "all", "all") for ranks in product(*orders[:2]))
    elif name == "cap_only":
        candidates = (("exact", "exact", *caps) for caps in product(*orders[2:]))
    elif name == "random":
        candidates = random.Random(seed).sample(sorted(set(grid) - {DENSE}, key=key), 15)
    else:
        initial = initial_points(orders)
        candidates = random.Random(seed).sample(sorted(pool, key=key), 3)
        return query(initial, candidates, grid.__getitem__)
    for p in candidates:
        if p != DENSE:
            observe.query(p, name)
    return observe
