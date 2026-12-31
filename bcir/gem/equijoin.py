"""AIS-4. Materialize exact row handles within a bounded result buffer."""

from __future__ import annotations

from bcir.kbcir.equijoin import MAX_PAIRS, Key, method, plan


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


def restrict(
    left: Key, right: Key, ranked: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], ...]:
    """Intersect equality with each left row's ranked right handles, in rank order."""
    if len(ranked) != left.rows:
        raise ValueError("join batch length")
    if sum(map(len, ranked)) > MAX_PAIRS:
        raise ValueError("join exceeds result budget")
    walk = _merge if method(left, right) == "merge" else _postings
    # Share one membership index per matching run, even for a very hot key.
    # The unrestricted cardinality is irrelevant to this bounded intersection.
    matched = {}
    for a, b in walk(left.runs, right.runs):
        members = frozenset(b)
        for i in a:
            matched[i] = members
    result = []
    for i, rows in enumerate(ranked):
        if any(type(j) is not int or not 0 <= j < right.rows for j in rows):
            raise ValueError("invalid ranked row")
        allowed = matched.get(i, ())
        result.append(tuple(j for j in rows if j in allowed))
    return tuple(result)
