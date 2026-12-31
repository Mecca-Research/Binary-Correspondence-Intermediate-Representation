"""AIS-4. Materialize exact row handles within a bounded result buffer."""

from __future__ import annotations

from bcir.kbcir.equijoin import MAX_PAIRS, Key, plan


def _merge(a, b):
    i = j = 0
    while i < len(a) and j < len(b):
        x, left = a[i]
        y, right = b[j]
        if x == y:
            yield left, right
        if x <= y:
            i += 1
        if y <= x:
            j += 1


def _postings(a, b):
    if len(a) < len(b):
        index = dict(a)
        for value, ids in b:
            if value in index:
                yield index[value], ids
    else:
        index = dict(b)
        for value, ids in a:
            if value in index:
                yield ids, index[value]


def execute(left: Key, right: Key, *, limit: int = MAX_PAIRS) -> tuple[tuple[int, int], ...]:
    """A generation-local bag, ordered by left then right row, with no truncation."""
    if type(limit) is not int or not 0 <= limit <= MAX_PAIRS:
        raise ValueError("invalid join limit")
    choice = plan(left, right)
    if choice.count > limit:
        raise ValueError("join exceeds result budget")
    walk = _merge if choice.method == "merge" else _postings
    # Each row has one key. Share the right run until final emission and
    # sort only distinct left row handles, never the cross product.
    matched = {i: b for a, b in walk(left.runs, right.runs) for i in a}
    if sum(map(len, matched.values())) != choice.count:
        raise ValueError("join cardinality drift")
    return tuple((i, j) for i in sorted(matched) for j in matched[i])
