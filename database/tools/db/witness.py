"""Projection of an authorized equijoin to a count or a single truth bit.

Gatterbauer, arXiv:2612.50641v1 §3.4–3.6. Multiplicity is observable
until a presence/absence boundary. No rewrite here applies to ranking,
citations, aggregates over counts, or a list of matching rows.
"""

from dataclasses import dataclass

from bcir.kbcir import equijoin
from bcir.kbcir.cost import DIMS, CostVector


def _count(n):
    if type(n) is not int or n < 0:
        raise ValueError("expected a natural multiplicity")
    return n


def connective(op, a, b=None):
    """Equation 7. Logical OR squashes, whereas enumeration adds."""
    a = _count(a)
    if op == "not" and b is None:
        return int(a == 0)
    b = _count(b)
    if op == "and":
        return a * b
    if op == "or":
        return int(a + b > 0)
    if op == "implies":
        return int(a == 0 or b > 0)
    raise ValueError("unknown connective")


@dataclass(frozen=True)
class Candidate:
    name: str
    cost: CostVector


def candidates(left, right, demand):
    """Feasible plans with portable, uncalibrated operation and key-slot counts."""
    equijoin.method(left, right)
    if demand not in ("count", "exists"):
        raise ValueError("unknown observable")
    m, n = sorted((len(left.runs), len(right.runs)))
    work = m + n
    plans = [Candidate("factor", CostVector.of(compute=2 * work, memory=m))]
    if demand == "exists":
        plans.extend(
            [
                Candidate("loop", CostVector.of(compute=m * n)),
                Candidate("semi", CostVector.of(compute=work, memory=m)),
            ]
        )
    return tuple(plans)


def choose(plans, *, memory_weight=1):
    weights = tuple({"compute": 1, "memory": _count(memory_weight)}.get(d, 0) for d in DIMS)
    return min(plans, key=lambda p: p.cost.dot(weights)).name


def project(left, right, demand, *, plan="auto", memory_weight=1):
    """Sum length products (11) or use truth recovery (14) before the join."""
    plans = candidates(left, right, demand)
    if plan == "auto":
        plan = choose(plans, memory_weight=memory_weight)
    if plan not in {p.name for p in plans}:
        raise ValueError("plan does not preserve the observable")
    if plan == "factor":
        count = equijoin.plan(left, right).count
        return count if demand == "count" else int(count > 0)
    small, large = sorted((left.runs, right.runs), key=len)
    if plan == "loop":
        return int(any(a == b for a, _ in small for b, _ in large))
    keys = {a for a, _ in small}
    return int(any(b in keys for b, _ in large))


class Support:
    """A grouped anti-join for functional facts, over admitted rows only.

    For a selected (key, value), require a witness and zero witnesses
    of (key, other value). Duplicates agree. The whole admission matters.
    """

    def __init__(self, entries):
        self._one = {}
        for key, value in entries:
            if type(value) is not str:
                raise ValueError("expected a fact string")
            if self._one.setdefault(key, value) != value:
                self._one[key] = None

    def unique(self, key, value):
        return type(value) is str and self._one.get(key) == value
