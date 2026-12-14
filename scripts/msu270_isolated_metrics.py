"""Error summaries for latency predictions, with no fitting or target access."""

from collections import defaultdict
import math
import statistics


def ranks(values):
    """Use one-based average ranks for tied observations."""
    positions = defaultdict(list)
    for position, (label, _) in enumerate(sorted(values.items(), key=lambda pair: pair[1]), 1):
        positions[values[label]].append(position)
    return {label: statistics.mean(positions[value]) for label, value in values.items()}


def percentile(values, fraction):
    """Return a linear percentile between adjacent sorted observations."""
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    left, right = math.floor(position), math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def describe(predicted, measured):
    """Use an equal weight per configuration, preserving signs and rank ties."""
    if set(predicted) != set(measured) or not measured:
        raise ValueError("Prediction and target keys must match")
    if any(not math.isfinite(value) or value <= 0 for value in measured.values()):
        raise ValueError("Targets must be finite and positive")
    if any(not math.isfinite(value) for value in predicted.values()):
        raise ValueError("Predictions must be finite")
    absolute = {key: abs(predicted[key] - target) for key, target in measured.items()}
    ratios = {key: 100 * (predicted[key] - target) / target for key, target in measured.items()}
    ape = [abs(error) for error in ratios.values()]
    p_rank, m_rank = ranks(predicted), ranks(measured)
    correlation = None
    if len(set(p_rank.values())) > 1 and len(set(m_rank.values())) > 1:
        center = (len(p_rank) + 1) / 2
        x = [rank - center for rank in p_rank.values()]
        y = [m_rank[k] - center for k in p_rank]
        correlation = sum(a * b for a, b in zip(x, y)) / math.sqrt(sum(a*a for a in x) * sum(b*b for b in y))
    worst = sorted(measured, key=lambda key: (-abs(ratios[key]), key))[:5]
    return dict(n=len(ape), mape_pct=statistics.mean(ape), mae_ms=statistics.mean(absolute.values()),
                median_ape_pct=statistics.median(ape), p95_ape_pct=percentile(ape, .95), max_ape_pct=max(ape),
                bias_pct=statistics.mean(ratios.values()),
                bias_ms=statistics.mean(predicted[k] - measured[k] for k in measured),
                spearman=correlation, worst=worst)


def selection(predicted, measured, feasible):
    """Retrospectively select the fastest point given an externally provided feasible set."""
    oracle = min(feasible, key=lambda k: (measured[k], k))
    chosen = min(feasible, key=lambda k: (predicted[k], k))
    return dict(chosen=chosen, oracle=oracle, predicted_ms=predicted[chosen], chosen_ms=measured[chosen],
                oracle_ms=measured[oracle], gap_ms=measured[chosen] - measured[oracle],
                gap_pct=100 * (measured[chosen] / measured[oracle] - 1),
                true_rank=sorted(feasible, key=lambda k: (measured[k], k)).index(chosen) + 1)
