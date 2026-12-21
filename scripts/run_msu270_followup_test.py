"""Score only the checksummed Experiment 3 allowlist after exact validation replay."""

import argparse
from pathlib import Path

import torch

from msu270_followup_protocol import authorized_row, atomic, checked, file_hash, parse, read, score_fractions, validation_pin
from msu270_followup_runtime import (
    Meter, Runtime, environment, parity, settings, stats, test_truth, tensors_hash,
)


@torch.inference_mode()
def run(args):
    cfg, ref = settings()
    manifest_path = checked(Path(cfg["selection"]), args.selection_sha256)
    frozen = read(manifest_path)
    if frozen["counts"] != [54, 42, 102]:
        raise ValueError("Unexpected test scope")
    env = environment()
    pin = frozen["datasets"][args.dataset]
    work = args.campaign / f"inputs-{args.dataset}"
    ready = read(work / "ready.json")
    checked(work / "ready.pt", ready["common_sha256"])
    output = args.campaign / f"test-{args.dataset}"
    output.mkdir(exist_ok=True)
    atomic(output / f"attempt-{env['job']}.json", dict(environment=env, manifest_sha256=args.selection_sha256))
    for model in frozen["models"]:
        if model["dataset"] != args.dataset:
            continue
        folder = output / str(model["seed"])
        folder.mkdir(exist_ok=True)
        data = Runtime(args.dataset, model, pin, args.old, work, cfg, ref)
        runner = data.session("prepared", Meter())
        validation_path = folder / "validation.json"
        ids = dict(split_sha256=pin["inputs"]["split_sha256"], common_sha256=ready["common_sha256"])
        if validation_path.exists():
            validation = read(validation_path)
        else:
            validation = dict(inputs=ids, manifest_sha256=args.selection_sha256, checkpoint_sha256=model["sha256"],
                              rows={}, parity=parity(data))
            for rid, row in model["rows"].items():
                stats_val = runner.score(parse(row["point"]), row["edge_seed"])
                if validation_pin(stats_val) != row["validation"]:
                    atomic(folder / f"validation-failed-{env['job']}.json", dict(row=rid, observed=stats_val,
                                                                              expected=row["validation"]))
                    raise ValueError(f"Validation replay mismatch {model['seed']} {rid}")
                validation["rows"][rid] = stats_val
            atomic(validation_path, validation)
        if not validation["parity"]["verified"] or validation["parity"]["validation_disagreements"]:
            raise ValueError("Validation parity gate failed")
        truth_pack = None
        for rid in model["rows"]:
            checked(manifest_path, args.selection_sha256)
            gate = authorized_row(model, rid, args.selection_sha256, validation, ids)
            path = folder / (rid + ".json")
            core = dict(row=rid, manifest_sha256=args.selection_sha256, validation_sha256=file_hash(validation_path),
                        checkpoint_sha256=model["sha256"], weights_sha256=model["weights"],
                        graphs=gate["graphs"], dataset=args.dataset, seed=model["seed"])
            if path.exists():
                previous = read(path)
                if (any(previous[k] != v for k, v in core.items()) or
                        previous["integrity_sha256"] != digest_row(previous)):
                    raise ValueError(f"Existing test receipt is inconsistent: {path}")
                score_fractions(previous["test"])
                continue
            if truth_pack is None:
                truth_pack = test_truth(args.dataset, args.old, args.products, data)
            indices, truth, split_hash = truth_pack
            forward, matrices = runner.build(parse(gate["point"]), gate["edge_seed"])
            observed = stats(forward(data.features, matrices)[indices], truth)
            score_fractions(observed)
            value = dict(**core, test=observed, test_index_sha256=split_hash, job=env["job"])
            value["integrity_sha256"] = digest_row(value)
            atomic(path, value)
        if tensors_hash(data.model.state_dict()) != model["weights"]:
            raise ValueError("Frozen weights changed")
        del data, runner, truth_pack
    atomic(output / f"completed-{env['job']}.json", dict(job=env["job"], manifest_sha256=args.selection_sha256))


def digest_row(row):
    """Fingerprint a receipt independently of its checksum field."""
    import hashlib
    import json
    fields = {k: v for k, v in row.items() if k != "integrity_sha256"}
    return hashlib.sha256(json.dumps(fields, allow_nan=False, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=("arxiv", "products"))
    for name in ("old", "products", "campaign"):
        cli.add_argument(name, type=Path)
    cli.add_argument("selection_sha256")
    run(cli.parse_args())
