"""AIS-4. Lower catalog operands and derive exact masks over AIS-3 rankings.

Only the trusted service sees row handles. Each input is an ordered pair
(subject, relation). Matching both roles restricts what the reader can see.
The verifier still resolves conflicts across the full live admission.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

from bcir.gem import batch, equijoin
from bcir.kbcir.equijoin import Key
from db import joins
from unicode import batch_lookup, lookup, offline_rag as rag


def lower(side: joins.Side) -> Key:
    layout = "order" if side.field.role == "numeric" else "postings"
    return Key(
        side.snapshot.digest,
        side.snapshot.catalog.rows_total,
        side.field.type,
        layout,
        tuple(side.groups()),
    )


def _slots(pin, size, items):
    groups = {}
    for i, value in items:
        groups.setdefault(value, []).append(i)
    return Key(pin, size, "string", "postings", tuple((v, tuple(ids)) for v, ids in groups.items()))


def masks(pin, pairs, facts, ranked):
    """Intersect two posting joins with each member's actual ranked edges."""
    if len(pairs) != len(ranked):
        raise ValueError("join batch length")
    union = sorted({i for rows in ranked for i in rows})
    if any(type(i) is not int or not 0 <= i < len(facts) for i in union):
        raise ValueError("invalid fact row")
    nodes = [(i, facts[i].pair) for i in union]
    edges = {(q, i) for q, rows in enumerate(ranked) for i in rows}
    for slot in (0, 1):
        queries = _slots(pin, len(pairs), ((j, pair[slot]) for j, pair in enumerate(pairs)))
        records = _slots(pin, len(facts), ((i, pair[slot]) for i, pair in nodes))
        edges.intersection_update(equijoin.execute(queries, records))
    return tuple(tuple(i for i in rows if (q, i) in edges) for q, rows in enumerate(ranked))


@dataclass(frozen=True)
class Grounding:
    address: bytes
    ranked: tuple[int, ...]
    eligible: tuple[int, ...]
    selected: int | None
    answer: rag.Answer


def ground(execution, reader, queries, choose, *, mode="hybrid", k=3, native=None):
    """Run a trusted bounded reader under one epoch. Return no partial batch on failure."""
    questions = tuple(islice(queries, batch.MAX_BATCH + 1))
    if not 1 <= len(questions) <= batch.MAX_BATCH or mode not in rag.MODES:
        raise ValueError("invalid join request")
    pairs = tuple((rag.key(s), rag.key(r)) for s, r in questions)
    index = reader.index
    with execution.publication.read(execution.binding):
        execution._match(index)
        requests = [reader._request(pair, rag.MODES[mode], k) for pair in pairs]
        result = batch_lookup.lookup_many(execution, index, requests, native=native)
        ranked = tuple(tuple(i for i, _ in m.result.matches) for m in result.members)
        for request, hits in zip(requests, ranked, strict=True):
            grant = lookup._current(index, request)
            if grant is None or not set(hits).issubset(grant.rows):
                raise ValueError("join outside admission")
        allowed = masks(execution.binding.epoch.digest.hex(), pairs, reader.catalog.facts, ranked)
        output = []
        for pair, req, member, hits, eligible in zip(
            pairs, requests, result.members, ranked, allowed, strict=True
        ):
            selected = choose(pair, eligible) if eligible else None
            if selected is not None and (type(selected) is not int or selected not in eligible):
                raise ValueError("proposal outside join mask")
            execution._verify(index, req, member.receipt)
            answer = reader._deliver(pair, req, member.receipt.lookup_der, selected)
            output.append(Grounding(member.address, hits, eligible, selected, answer))
        execution._match(index)
        for request in requests:
            lookup._current(index, request)
        return tuple(output)
