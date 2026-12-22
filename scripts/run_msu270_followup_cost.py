"""Run independent processes for the validation-only cost and amortization study."""

import argparse
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import time

import torch

from msu270_followup_protocol import (
    DENSE, arm_order, atomic, authorized_row, checked, key, parse, read, row_id, score_fractions, search, seeds_for,
)
from msu270_followup_runtime import (
    Meter, Runtime, environment, parity, prepare, rss, settings, single_pass, sync, tensors_hash,
)
from msu270_replication_policy import CountMeasurement


def read_inputs():
    """Load an integrity-only manifest carrying no archived measurements or test results."""
    return read(Path("research/experiments/msu270_test_amortization_20261221/INPUTS.json"))


def paths(args, env):
    cfg, ref = settings()
    pins = read_inputs()
    pin = pins["datasets"][args.dataset]
    models = [m for m in pins["models"] if m["dataset"] == args.dataset]
    model = next(m for m in models if m["seed"] == args.seed)
    if args.phase == "pilot-worker":
        inputs = args.campaign / f"pilot-inputs-{args.dataset}-{env['job']}"
    else:
        inputs = args.campaign / f"inputs-{args.dataset}"
    return cfg, ref, pin, model, inputs


def common(args, env):
    cfg, ref, pin, model, inputs = paths(args, env)
    return cfg, ref, Runtime(args.dataset, model, pin, args.old, inputs, cfg, ref)


def memory():
    return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                max_rss_kib=rss())


def run_arm(data, cfg, ref, arm, condition, out):
    """Measure one independent optimizer from ready Dense to ready deployment."""
    meter = Meter()
    observed = {}
    cutoff = Fraction(ref["tolerance_pp"]) / 100
    tolerance = Fraction(ref["tolerance_pp"])
    sync()
    torch.cuda.reset_peak_memory_stats()
    initial_memory = memory()
    started = time.perf_counter()
    runner = data.session(condition, meter)

    measurement_seconds = 0.0

    def measure(point):
        nonlocal measurement_seconds
        tick = time.perf_counter()
        cases = []
        for seed in seeds_for(point, ref):
            validation = runner.score(point, seed)
            latency = None if arm == "transfer" else runner.latency(point, seed)
            cases.append(dict(row=row_id(point, seed), seed=seed, validation=validation, latency=latency))
        observed[key(point)] = cases
        accuracy = sum(Fraction(c["validation"]["correct"], c["validation"]["count"]) for c in cases) / len(cases)
        seconds = Decimal(0) if arm == "transfer" else median(Decimal(str(c["latency"]["median_seconds"])) for c in cases)
        measurement_seconds += time.perf_counter() - tick
        return CountMeasurement(accuracy, seconds, cutoff)

    if arm == "dense":
        winner, trace, elapsed, final_seconds = DENSE, [], 0.0, 0.0
        # Diagnostic validation is outside the zero incremental preparation cost.
        cost_memory = memory()
        validation = data.session(condition, Meter()).score(DENSE, None)
        observed[key(DENSE)] = [dict(row=row_id(DENSE, None), seed=None, validation=validation, latency=None)]
    else:
        orders = (tuple(ref["ranks"]),)*2 + (tuple(ref["caps"]),)*2
        policy_started = time.perf_counter()
        winner, trace = search(arm, measure, orders, tolerance, parse(cfg["transfer"][data.model_ref["dataset"]]), out)
        meter.stages["policy_generation_selection_and_bookkeeping"] = time.perf_counter() - policy_started - measurement_seconds
        final_started = time.perf_counter()
        deployment = cfg["deployment_seed"] if tuple(winner[2:]) != DENSE[2:] else None
        ready = runner.build(winner, deployment)
        sync()
        final_seconds = time.perf_counter() - final_started
        elapsed = time.perf_counter() - started
        cost_memory = memory()
        del ready
    if tensors_hash(data.model.state_dict()) != data.model_ref["weights"]:
        raise ValueError("Frozen weights changed during cost measurement")
    return dict(arm=arm, condition=condition, selected=key(winner), logical_queries=len(set(t["configuration"] for t in trace)),
                trace=trace, observed=observed, preparation=meter.summary(elapsed), setup=data.setup,
                final_materialization_seconds=final_seconds, initial_memory=initial_memory, memory=cost_memory,
                graphs=runner.graph_events, prepared_bytes_read=runner.prepared_bytes, gpu_cap_peak_bytes=runner.max_resident_bytes,
                deployment_seed=cfg["deployment_seed"], diagnostic_validation_forwards=1 if arm=="dense" else 0)


@torch.inference_mode()
def confirm(data, names, cfg, ref, seed, dense_start, mandatory_pairs=None):
    """Independently measure selected paths, then alternate matched pairs."""
    runner = data.session("prepared", Meter())
    chosen = {a: parse(p) for a, p in names.items()}
    distinct = sorted(set(chosen.values()), key=key)
    # Charge no timings here to any search.
    independent = {key(p): [{"seed": s, **runner.latency(p, s)} for s in seeds_for(p, ref)] for p in distinct}
    base_times = {p: median(r["median_seconds"] for r in rows) for p, rows in independent.items()}
    by_pair = {}
    rng = random.Random(seed)
    if mandatory_pairs is None:
        mandatory_pairs = ({"original", "dense"}, {"original", "transfer"})
    for a, b in combinations(names, 2):
        mandatory = {a, b} in mandatory_pairs
        p, q = chosen[a], chosen[b]
        if p == q:
            by_pair[f"{a}:{b}"] = dict(identical=True, cases=[])
            continue
        lo, hi = sorted((base_times[key(p)], base_times[key(q)]))
        if not mandatory and hi > lo * (1 + float(ref["near_gap_pct"])/100):
            continue
        cases = []
        seeds = [None] if p[2:] == q[2:] == DENSE[2:] else ref["edge_seeds"]
        for edge in seeds:
            paths = [runner.build(point, edge) for point in (p, q)]
            first = rng.randrange(2)
            warm, measured = [], []
            for i in range(data.ds_cfg["warmup"] + ref["paired_repeats"]):
                order = [(i+first) % 2, (i+first+1) % 2]
                measured_pair = {}
                sync()
                for j in order:
                    forward, matrices = paths[j]
                    measured_pair[(a, b)[j]] = single_pass(lambda: forward(data.features, matrices))
                (warm if i < data.ds_cfg["warmup"] else measured).append(dict(order=[(a,b)[j] for j in order], seconds=measured_pair))
            cases.append(dict(seed=edge, warmup=warm, measured=measured))
        by_pair[f"{a}:{b}"] = dict(identical=False, cases=cases)
    dense_end = runner.latency(DENSE, None)
    return dict(independent=independent, pairs=by_pair, dense_start=dense_start, dense_end=dense_end, memory=memory())


def call(args, phase, out, **flags):
    """Launch a fresh worker with no access to another arm's observations."""
    argv = [sys.executable, "-u", __file__, phase, args.dataset, str(args.seed),
            str(args.old), str(args.products), str(args.campaign), "--out", str(out)]
    for name, value in flags.items():
        argv.extend(("--" + name, str(value)))
    subprocess.run(argv, check=True)


def blocks(args, env, cfg, ref, inputs):
    ready = read(inputs / "ready.json")
    checked(inputs / "ready.pt", ready["common_sha256"])
    if ready["pilot"] or len(ready["prepared"]) != 18:
        raise ValueError("Production requires the separately prepared full inventory")
    for repetition in range(cfg["repetitions"]):
        for condition in cfg["cache_conditions"][::1 if (repetition + cfg["block_offset"]) % 2 == 0 else -1]:
            if args.block != "all" and args.block != f"{condition}-{repetition}":
                continue
            out = args.campaign / f"cost-{args.dataset}-{args.seed}-{condition}-{repetition}-job-{env['job']}"
            out.mkdir()
            order = arm_order(cfg["arms"], 2*repetition+cfg["cache_conditions"].index(condition),
                              cfg["block_offset"], cfg["order_seed"])
            atomic(out / "identity.json", dict(dataset=args.dataset, seed=args.seed, condition=condition, repetition=repetition,
                                               order=order, environment=env, common_sha256=ready["common_sha256"]))
            call(args, "dense-control", out / "dense_start.json")
            names = {}
            for arm in order:
                leaf = out / arm
                leaf.mkdir()
                tick = time.perf_counter()
                call(args, "arm", leaf, arm=arm, condition=condition)
                atomic(leaf / "process.json", dict(wall_seconds=time.perf_counter()-tick))
                names[arm] = read(leaf / "result.json")["selected"]
            atomic(out / "choices.json", {arm:names[arm] for arm in cfg["arms"]})
            call(args, "confirm", out)
            atomic(out / "completed.json", dict(job=env["job"], checkpoint=args.seed,
                                                condition=condition, repetition=repetition))
            print("COMPLETE", args.dataset, args.seed, condition, repetition, flush=True)


def main(args):
    env = environment()
    cfg, ref, pin, model, inputs = paths(args, env)
    if args.phase == "prepare":
        prepare(args.dataset, pin, args.old, args.products, inputs, cfg, ref)
        atomic(inputs / "job.json", env)
    elif args.phase == "pilot":
        work = args.campaign / f"pilot-inputs-{args.dataset}-{env['job']}"
        prepare(args.dataset, pin, args.old, args.products, work, cfg, ref, sizing_pilot=True)
        for condition in cfg["cache_conditions"]:
            call(args, "pilot-worker", work / f"{condition}.json", condition=condition)
        atomic(work / "completed.json", env)
    elif args.phase == "blocks":
        cfg["block_offset"] = next(i for i, m in enumerate(read_inputs()["models"])
                                   if (m["dataset"],m["seed"]) == (args.dataset,args.seed))
        blocks(args, env, cfg, ref, inputs)
    else:
        cfg, ref, data = common(args, env)
        if args.phase == "pilot-worker":
            if "rows" in model or "methods" in model:
                raise ValueError("Cost worker has access to archived decisions")
            check = parity(data)
            try:
                authorized_row({"rows": {}}, "outside_scope", "pilot", {}, {})
            except ValueError:
                denied = True
            else:
                raise RuntimeError("The test gate allowed an unauthorized pilot request")
            runner = data.session(args.condition, Meter())
            finite = (64, "exact", 4, "all")
            with torch.inference_mode():
                valid = runner.score(finite, cfg["deployment_seed"])
                score_fractions(valid)
                samples = runner.latency(finite, cfg["deployment_seed"])
            atomic(args.out, dict(check=check, test_access_denied=denied, validation=valid, timing=samples,
                                  setup=data.setup, graph_events=runner.graph_events, memory=memory(),
                                  stages=dict(runner.meter.stages)))
        elif args.phase == "arm":
            result = run_arm(data, cfg, ref, args.arm, args.condition, args.out)
            result.update(environment=env, checkpoint_sha256=model["sha256"], weights_sha256=model["weights"])
            started = time.perf_counter()
            atomic(args.out / "result.json", result)
            atomic(args.out / "receipt.json", dict(write_seconds=time.perf_counter()-started))
        elif args.phase == "dense-control":
            latency = data.session("prepared", Meter()).latency(DENSE, None)
            atomic(args.out, dict(**latency, environment=env))
        elif args.phase == "confirm":
            scoped_choices = read(args.out / "choices.json")
            dense_start = read(args.out / "dense_start.json")
            if dense_start["environment"]["gpu_uuid"] != env["gpu_uuid"]:
                raise ValueError("Paired block changed the allocated device")
            # The counterbalanced choice order is the preregistered method order, not a result of scoring.
            offset = read(args.out / "identity.json")["repetition"]
            value = confirm(data, scoped_choices, cfg, ref, cfg["order_seed"] + args.seed + offset, dense_start)
            atomic(args.out / "confirmation.json", dict(**value, environment=env))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare","pilot","pilot-worker","blocks","arm","dense-control","confirm"))
    cli.add_argument("dataset", choices=("arxiv", "products"))
    cli.add_argument("seed", type=int)
    for name in ("old", "products", "campaign"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--arm", choices=("dense","transfer","original","symmetric","greedy"))
    cli.add_argument("--condition", choices=("cold","prepared"))
    cli.add_argument("--block", default="all")
    main(cli.parse_args())
