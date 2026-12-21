"""Pure protocol helpers for frozen identities, isolated searches and crossover arithmetic."""

from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json
import random

from msu270_replication_policy import DENSE, Lookup, atomic, chosen, greedy, initial_points, key, packed, predict
from itertools import product


def read(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Fingerprint mismatch: {path}")
    return path


def parse(point):
    return tuple(int(part) if part.isdigit() else part for part in point.split("-"))


def seeds_for(point, cfg):
    return [None] if tuple(point[2:]) == DENSE[2:] else cfg["edge_seeds"]


def row_id(point, seed):
    return f"{key(point)}_{seed}"


def lock_rows(methods, cfg):
    return sorted({row_id(parse(p), s) for p in methods.values() for s in seeds_for(parse(p), cfg)})


def arm_order(arms, block, offset, seed):
    """Balanced cyclic Latin sequence with reversed rotations in the second half."""
    labels = list(arms)
    random.Random(seed).shuffle(labels)
    n = len(labels)
    order = [0]
    for i in range(1, n):
        order.append((i + 1) // 2 if i % 2 else n - i // 2)
    index = block + offset
    result = [labels[(p + index) % n] for p in order]
    return result if index // n % 2 == 0 else list(reversed(result))


def score_fractions(score):
    """Recompute exact accuracy and macro-F1 from a confusion matrix."""
    m = score["confusion"]
    if not m or any(len(row) != len(m) or min(row) < 0 for row in m):
        raise ValueError("Invalid confusion matrix")
    count = sum(map(sum, m))
    correct = sum(m[i][i] for i in range(len(m)))
    if count <= 0 or count != score["count"] or correct != score["correct"]:
        raise ValueError("Confusion matrix counts do not match")
    support = [sum(row) + sum(col) for row, col in zip(m, zip(*m))]
    per_class = [Fraction(2 * m[i][i], n) for i, n in enumerate(support) if n]
    accuracy, f1 = Fraction(correct, count), sum(per_class) / len(per_class)
    if abs(float(f1) - score["macro_f1"]) > 1e-14 or float(accuracy) != score["accuracy"]:
        raise ValueError("Confusion matrix metrics do not match")
    return accuracy, f1


def search(arm, measure, orders, tolerance, transfer, directory):
    """Keep observed rows local to one arm and freeze joint points before feedback."""
    observer = Lookup(measure)
    dense = observer.query(DENSE, "dense")
    if arm == "original":
        for point in initial_points(orders)[1:]:
            observer.query(point, "single")
        estimates = {p: predict(p, observer.observed) for p in product(*orders) if p not in observer.observed}
        joint = sorted(estimates, key=lambda p: (
            max(0, 100*(dense.accuracy-estimates[p].accuracy)-tolerance), estimates[p].seconds, key(p)))[:3]
        locked = dict(initial={key(p): packed(m) for p,m in observer.observed.items()},
                      predictions={key(p): packed(m) for p,m in estimates.items()},
                      proposals={"original":[key(p) for p in joint]}, tolerance_pp=str(tolerance),
                      negative_predicted_time=sum(m.seconds<0 for m in estimates.values()))
        atomic(directory / "plan.json", locked)
        for point in joint:
            observer.query(point, "joint")
    elif arm == "transfer":
        observer.query(transfer, "transfer")
    elif arm == "greedy":
        greedy(observer, orders)
    elif arm == "symmetric":
        for rank, cap in product(orders[0], orders[2]):
            point = (rank, rank, cap, cap)
            if point != DENSE:
                observer.query(point, "symmetric")
    if arm == "transfer":
        # Transfer is an acceptance rule on validation alone.
        winner = transfer if observer.observed[transfer].feasible(dense) else DENSE
    else:
        winner = chosen(observer)
    return winner, observer.trace


def crossing(ca, ta, cb, tb):
    """First positive integer with A no more expensive, including finite early windows."""
    dc = Fraction(str(ca)) - Fraction(str(cb))
    gain = Fraction(str(tb)) - Fraction(str(ta))
    if gain > 0:
        q = dc / gain
        lower = max(1, -(-q.numerator // q.denominator))
        return dict(first=lower, last=None, regime="later" if lower > 1 else "always")
    if gain == 0:
        return dict(first=1 if dc <= 0 else None, last=None, regime="always" if dc <= 0 else "never")
    q = dc / gain
    upper = q.numerator // q.denominator
    return dict(first=1 if upper >= 1 else None, last=upper if upper >= 1 else None,
                regime="early_only" if upper >= 1 else "never")


def validation_pin(score):
    """Fingerprint the exact confusion matrix alongside explicit quality counts."""
    score_fractions(score)
    encoded = json.dumps(score["confusion"], separators=(",", ":"), allow_nan=False).encode()
    return dict(correct=score["correct"], count=score["count"], accuracy=score["accuracy"],
                macro_f1=score["macro_f1"], confusion_sha256=sha256(encoded).hexdigest())


def authorized_row(model, rid, manifest_hash, validation, expected):
    """Authorize one row only after a complete validation receipt matches the frozen design."""
    if (rid not in model["rows"] or validation.get("manifest_sha256") != manifest_hash
            or validation.get("checkpoint_sha256") != model["sha256"]
            or validation.get("inputs") != expected or set(validation.get("rows", {})) != set(model["rows"])):
        raise ValueError("Test scope, checkpoint, validation receipt or input identity differs")
    for row, gate in model["rows"].items():
        if validation_pin(validation["rows"][row]) != gate["validation"]:
            raise ValueError("Archived and reproduced validation differ")
    return model["rows"][rid]
