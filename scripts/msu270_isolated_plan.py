"""Frozen schedule and estimator arithmetic, without model or GPU dependencies."""

from dataclasses import dataclass
from itertools import product
import random
from statistics import median

DENSE = ("exact", "exact", "all", "all")
BASE = ("exact", "all")
ESTIMATORS = ("raw", "delta", "full")


def key(config):
    """Use the archived configuration key order."""
    return "-".join(map(str, config))


def parts(config):
    """Return one (rank, cap) state per layer."""
    r1, r2, c1, c2 = config
    return (r1, c1), (r2, c2)


def anchor(layer, state):
    """Leave the other layer at its baseline state."""
    rank, cap = state
    return (rank, "exact", cap, "all") if layer == 0 else ("exact", rank, "all", cap)


@dataclass(frozen=True)
class Schedule:
    """Ordered configuration, seed and measurement scopes."""

    ranks: tuple
    caps: tuple
    seeds: tuple
    controls: tuple

    @classmethod
    def from_config(cls, config, reference):
        """Draw held-out controls from sorted keys using only structural eligibility."""
        ranks = tuple(reference["products"]["ranks"])
        caps = tuple(reference["caps"])
        seeds = tuple(reference["seeds"])
        space = cls(ranks, caps, seeds, ())
        fixed = tuple(map(tuple, config["control_required"]))
        eligible = set(space.dual)
        if len(set(fixed)) != len(fixed) or not set(fixed) <= eligible:
            raise ValueError("Invalid fixed controls")
        ordered = sorted(eligible - set(fixed), key=key)
        sampled = random.Random(config["control_seed"]).sample(ordered, config["control_random_count"])
        return cls(ranks, caps, seeds, fixed + tuple(sampled))

    @property
    def grid(self):
        return tuple(sorted(product(self.ranks, self.ranks, self.caps, self.caps), key=key))

    @property
    def dual(self):
        return tuple(cfg for cfg in self.grid if BASE not in parts(cfg))

    @property
    def anchors(self):
        return tuple(cfg for cfg in self.grid if BASE in parts(cfg))

    def graph_groups(self):
        """Keep all ranks at one layer/cap/seed resident together in both methods."""
        yield "all", None
        for seed in self.seeds:
            for cap in self.caps:
                if cap != "all":
                    yield cap, seed

    def layer_series(self):
        """Keys for the measured layer states."""
        return tuple((layer, rank, cap, seed)
                     for cap, seed in self.graph_groups()
                     for layer, rank in product(range(2), self.ranks))

    def repetitions(self, config):
        """Both complete graphs use the single seed-independent measurement."""
        return (None,) if config[2:] == ("all", "all") else self.seeds

    def series(self, configs):
        """Expand configuration keys using the archived seed policy."""
        return tuple((config, seed) for config in configs for seed in self.repetitions(config))

    def graph_keys(self):
        """Keys for the original graph and the 18 layer-specific sampled graphs."""
        return {matrix_key(layer, cfg[2 + layer], seed)
                for cfg, seed in self.series(self.grid) for layer in range(2)}


def matrix_key(layer, cap, seed):
    """Share full matrices across layers, keeping finite-cap seed keys distinct."""
    return "all" if cap == "all" else f"{layer + 1}-{cap}-{seed}"


def predict(schedule, layers, tail, anchors):
    """Return paired-seed predictions and per-configuration medians in milliseconds."""
    expected_layers = set(schedule.layer_series())
    if set(layers) != expected_layers or set(anchors) != set(schedule.series(schedule.anchors)):
        raise ValueError("Measurement coverage does not match the frozen schedule")
    dense = anchors[DENSE, None]
    base1, base2 = (layers[(i, *BASE, None)] for i in range(2))
    predictions = []
    aggregates = []
    for cfg in schedule.grid:
        rows = []
        for seed in schedule.repetitions(cfg):
            a, b = parts(cfg)
            chosen = [seed if state[1] != "all" else None for state in (a, b)]
            t1, t2 = (layers[(i, *state, chosen[i])] for i, state in enumerate((a, b)))
            f1, f2 = (anchors[anchor(i, state), chosen[i]] for i, state in enumerate((a, b)))
            row = dict(config=key(cfg), seed=seed, raw=t1 + t2 + tail,
                       delta=dense + (t1 - base1) + (t2 - base2),
                       full=f1 + f2 - dense)
            rows.append(row)
        predictions.extend(rows)
        aggregates.append(dict(config=key(cfg), seeds=len(rows),
                               **{metric: median(row[metric] for row in rows) for metric in ESTIMATORS}))
    return predictions, aggregates
