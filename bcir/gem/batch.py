"""AIS-3. Coalesce the Q15 scans of independently planned AIS-2 programs.

Each wave reads a union of physical rows. Every distance and top-k remains
private to its member. The dependent second wave uses the actual shortlist.
"""

from __future__ import annotations

import heapq
from array import array
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from ..kbcir.query_cache import Rank
from .query import prepare

MAX_BATCH = 64


@dataclass(frozen=True)
class Scan:
    members: tuple[int, ...]
    dimension: int
    rows: int
    solo_rows: int
    wave: int


@dataclass(frozen=True)
class Result:
    ranks: tuple[Rank, ...]
    scans: tuple[Scan, ...]
    shares: tuple[Fraction, ...]

    @property
    def bytes_read(self):
        return sum(s.rows * s.dimension * 2 for s in self.scans)


def _accumulate(matrix, lanes):
    codes = memoryview(matrix.packed).cast("h")
    visited = 0
    for i in range(len(matrix.ids)):
        active = [(vec, scores) for vec, mask, scores in lanes if mask[i]]
        if not active:
            continue
        visited += 1
        start = i * matrix.dim
        row = tuple(codes[start : start + matrix.dim])
        for vec, scores in active:
            scores[i] += sum((x - y) ** 2 for x, y in zip(vec, row, strict=True))
    return visited


def _mask(size, rows):
    if rows is None:
        return b"\x01" * size
    mask = bytearray(size)
    for i in rows:
        mask[i] = 1
    return bytes(mask)


def _wave(groups, wave, scans, shares, native):
    for matrix, items in groups.values():
        members = tuple(i for i, _ in items)
        lanes = [lane for _, lane in items]
        if native is None:
            visited = _accumulate(matrix, lanes)
        else:
            visited = native.batch_q15(matrix, lanes)
        # Amortize one packed row equally among its readers, with no
        # per-member rounding. Identical masks have identical multiplicity.
        masks = [mask for _, mask, _ in lanes]
        counts = Counter(zip(*masks, strict=True))
        total = solo = 0
        for active, n in counts.items():
            readers = sum(active)
            if readers:
                total += n
                solo += n * readers
                cost = Fraction(2 * matrix.dim * n, readers)
                for i, bit in zip(members, active, strict=True):
                    if bit:
                        shares[i] += cost
        if visited != total:
            raise ValueError("batch union count differs")
        scans.append(Scan(members, matrix.dim, total, solo, wave))


def _prefix(mask, scores, k, native):
    if native is not None:
        result = native.batch_prefix(mask, scores, k)
    else:
        top = heapq.nsmallest(k, ((scores[i], i) for i, b in enumerate(mask) if b))
        result = tuple((i, d) for d, i in top)
    if (
        len(result) != min(k, sum(mask))
        or len({i for i, _ in result}) != len(result)
        or any(not 0 <= i < len(mask) or not mask[i] or d != scores[i] for i, d in result)
        or tuple(sorted(result, key=lambda hit: (hit[1], hit[0]))) != result
    ):
        raise ValueError("invalid batch ranking")
    return result


def execute(queries, host, objective, units, *, epoch=None, native=None):
    """Plan every member before touching any codes. Share only equal immutable matrices."""
    if objective != "EXACTNESS":
        raise ValueError("a batch requires exact Q15 decisions")
    if not 1 <= len(queries) <= MAX_BATCH:
        raise ValueError("batch width outside 1..64")
    base = queries[0]
    n = base.selection.count
    if type(n) is not int or n < 1 or n * len(queries) > 1 << 26:
        raise ValueError("batch scratch limit")
    masks = []
    for q in queries:
        if (q.ids, q.corpus, q.generations) != (base.ids, base.corpus, base.generations):
            raise ValueError("mixed batch catalog")
        if any(type(s.packed) is not bytes for s in q.spaces):
            raise ValueError("batch requires immutable Q15 codes")
        decision, program = prepare(q, host, objective, units, epoch=epoch)
        program.commands()
        masks.append(_mask(n, decision.rows))
    scores = [array("Q", [0]) * n for _ in queries]
    shares = [Fraction(0) for _ in queries]
    scans = []
    ranks = [None for _ in queries]
    groups = {}

    def enqueue(i, s, mask):
        # Keep two contributions if two names in a sum alias the same set.
        # Identity, not hashing all the rows of a protected code buffer.
        # Its owner holds a live immutable reference throughout both waves.
        identity = (id(s.packed), s.provider, s.projection, s.shard)
        key = (identity, 0)
        if key in groups and groups[key][1][-1][0] == i:
            key = (identity, 1)
        _, items = groups.setdefault(key, (s, []))
        items.append((i, (s.vector, mask, scores[i])))

    for i, q in enumerate(queries):
        enqueue(i, q.spaces[0], masks[i])
        if q.fusion == "sum":
            enqueue(i, q.spaces[1], masks[i])
    _wave(groups, 0, scans, shares, native)
    groups.clear()
    shortlists = {}
    for i, q in enumerate(queries):
        hits = _prefix(masks[i], scores[i], q.k * q.breadth, native)
        if q.fusion != "cascade":
            ranks[i] = Rank(hits)
            continue
        shortlists[i] = tuple(sorted(j for j, _ in hits))
        masks[i] = _mask(n, shortlists[i])
        scores[i] = array("Q", [0]) * n
        enqueue(i, q.spaces[1], masks[i])
    if groups:
        _wave(groups, 1, scans, shares, native)
        for i, pool in shortlists.items():
            ranks[i] = Rank(_prefix(masks[i], scores[i], queries[i].k, native), pool)
    result = Result(tuple(ranks), tuple(scans), tuple(shares))
    if sum(shares) != result.bytes_read:
        raise ValueError("nonconserving batch charge")
    return result
