"""Extract only measurement-independent graph identities from the verified A100 archive."""

import csv
from pathlib import Path
import sys

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, write
from msu270_isolated_plan import Schedule, key, matrix_key

CONFIG = "configs/experiments/msu270_isolated_layers.yaml"


def prepare(out):
    """Freeze structural control choices and a timing-free graph identity file."""
    cfg = load_yaml(CONFIG)
    reference = Path(cfg["reference"])
    runs = reference / "a100_runs.csv"
    assert sha(runs) == cfg["reference_runs_sha256"]
    assert sha(reference / "a100_grid.csv") == cfg["reference_grid_sha256"]
    schedule = Schedule.from_config(cfg, load_yaml(cfg["rank_cap_config"]))
    expected = {(key(condition), str(seed) if seed is not None else "")
                for condition, seed in schedule.series(schedule.grid)}
    identities = {}
    seen = set()
    with runs.open() as stream:
        for row in csv.DictReader(stream):
            entry = (row["config"], row["seed"])
            assert entry in expected and entry not in seen
            seen.add(entry)
            for i, cap in enumerate(row["config"].split("-")[2:]):
                label = matrix_key(i, cap, row["seed"])
                identity = dict(edges=int(row[f"full_edges_l{i + 1}"]),
                                sha256=row[f"layer{i + 1}_graph_sha256"])
                assert identities.setdefault(label, identity) == identity
    assert seen == expected and set(identities) == schedule.graph_keys()
    out.mkdir(parents=True, exist_ok=True)
    write(out / "matrix-identities.json", identities)
    write(out / "plan.json", dict(controls=[key(c) for c in schedule.controls],
                                 control_seed=cfg["control_seed"], anchor_configs=len(schedule.anchors),
                                 anchor_series=len(schedule.series(schedule.anchors)),
                                 layer_series=len(schedule.layer_series()),
                                 control_series=len(schedule.series(schedule.controls)),
                                 historical_runs_sha256=cfg["reference_runs_sha256"],
                                 historical_grid_sha256=cfg["reference_grid_sha256"]))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
