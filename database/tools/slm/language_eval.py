"""Corpus-free scoring for paired, closed-set language experiments.

Class 2 is always abstention. A binary item may still receive an abstention.
All estimates use one observation per item, averaging repeated seeds within it.
"""

from __future__ import annotations

import math
import random
from statistics import fmean


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def score(gold, predictions, confidence, *, classes):
    """Return counts, macro F1 and ten-bin top-label expected calibration error."""
    n = len(gold)
    _require(n and len(predictions) == len(confidence) == n, "unaligned decisions")
    _require(classes in (2, 3), "unsupported task")
    matrix = [[0] * 3 for _ in range(3)]
    bins = [[0, 0.0, 0] for _ in range(10)]
    for y, p, c in zip(gold, predictions, confidence, strict=True):
        _require(type(y) is int and 0 <= y < classes, "invalid label")
        _require(type(p) is int and 0 <= p < 3, "invalid prediction")
        _require(type(c) in (int, float) and 0 <= c <= 1, "invalid confidence")
        matrix[y][p] += 1
        bucket = bins[min(int(c * 10), 9)]
        bucket[0] += 1
        bucket[1] += c
        bucket[2] += y == p
    support = [sum(row) for row in matrix]
    _require(all(support[:classes]), "missing class")
    counts = [sum(row[k] for row in matrix) for k in range(3)]
    correct = sum(matrix[k][k] for k in range(classes))
    unsupported = sum(matrix[2][:2])
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "macro_f1": fmean(2 * matrix[k][k] / (counts[k] + support[k]) for k in range(classes)),
        "ece": sum(abs(total - hits) for _, total, hits in bins) / n,
        "abstained": counts[2],
        "unsupported": unsupported,
        "unanswerable": support[2],
        "unsupported_rate": unsupported / support[2] if support[2] else None,
        "wrong_definite": n - correct - counts[2] + matrix[2][2],
        "confusion": matrix,
    }


def paired_interval(families, effects, *, draws=1000, seed=719):
    """Percentile cluster bootstrap for matched, per-item effects in [-1,1].

    Draw whole source families with replacement and keep all related variants.
    Repeated seeds must have been paired and averaged before calling.
    """
    _require(len(families) == len(effects) > 0, "unaligned pairs")
    _require(type(draws) is int and draws >= 100, "insufficient draws")
    grouped = {}
    for family, delta in zip(families, effects, strict=True):
        _require(isinstance(family, str) and family, "missing family")
        _require(type(delta) in (float, int) and -1 <= delta <= 1, "invalid effect")
        grouped.setdefault(family, []).append(delta)
    groups = [(sum(v), len(v)) for _, v in sorted(grouped.items())]
    _require(len(groups) > 1, "insufficient families")
    rng = random.Random(seed)
    replicates = []
    for _ in range(draws):
        sample = rng.choices(groups, k=len(groups))
        replicates.append(sum(x[0] for x in sample) / sum(x[1] for x in sample))
    replicates.sort()
    return {
        "families": len(groups),
        "delta": fmean(effects),
        "low": replicates[math.ceil(0.025 * draws) - 1],
        "high": replicates[math.ceil(0.975 * draws) - 1],
    }


def course_gate(metrics, *, families, prior_loss):
    """Provisional engineering rule on each seed and panel, in fractional units."""
    _require(type(families) is int and 0 < families <= metrics["n"], "invalid family count")
    _require(-1 <= prior_loss <= 1, "invalid prior loss")
    return (
        families >= 200
        and metrics["accuracy"] >= 0.85
        and (metrics["unsupported_rate"] is None or metrics["unsupported_rate"] < 0.05)
        and prior_loss <= 0.02
    )
