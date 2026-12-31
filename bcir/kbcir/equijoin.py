"""AIS-4. Typed equi-join operands and exact cardinality before any pair allocation.

The host binds each column to its authenticated generation and applies
predicates and authority first. Missing and denied rows have no entry.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_PAIRS = 1 << 20
Run = tuple[str | int, tuple[int, ...]]


@dataclass(frozen=True)
class Key:
    generation: str
    rows: int
    kind: str
    layout: str
    runs: tuple[Run, ...]

    def __post_init__(self):
        if type(self.generation) is not str or not re.fullmatch("[0-9a-f]{64}", self.generation):
            raise ValueError("invalid join generation")
        if type(self.rows) is not int or self.rows < 0 or type(self.runs) is not tuple:
            raise ValueError("invalid row domain")
        if self.kind not in ("integer", "string") or self.layout not in ("postings", "order"):
            raise ValueError("unknown join key or layout")
        if self.layout == "order" and self.kind != "integer":
            raise ValueError("only measurements have an ordered index")
        scalar = int if self.kind == "integer" else str
        seen = set()
        keys = set()
        previous = None
        for run in self.runs:
            if type(run) is not tuple or len(run) != 2:
                raise ValueError("invalid index entry")
            value, ids = run
            if type(value) is not scalar or value in keys or type(ids) is not tuple or not ids:
                raise ValueError("invalid or duplicate key")
            if self.layout == "order" and previous is not None and value <= previous:
                raise ValueError("unsorted measurement")
            keys.add(value)
            previous = value
            last = -1
            for row in ids:
                if type(row) is not int or not last < row < self.rows or row in seen:
                    raise ValueError("invalid, repeated or unordered row")
                seen.add(row)
                last = row


@dataclass(frozen=True)
class Plan:
    method: str
    count: int


def method(left: Key, right: Key) -> str:
    """Check compatibility and choose a traversal without counting unrestricted pairs."""
    if left.generation != right.generation:
        raise ValueError("cross-generation join")
    if left.kind != right.kind:
        raise ValueError("different key types")
    return "merge" if left.layout == right.layout == "order" else "postings"


def plan(left: Key, right: Key) -> Plan:
    strategy = method(left, right)
    small, large = sorted((left, right), key=lambda key: len(key.runs))
    counts = {value: len(ids) for value, ids in small.runs}
    total = sum(len(ids) * counts.get(value, 0) for value, ids in large.runs)
    return Plan(strategy, total)
