"""AIS-3. Trusted lookup service over one live AIS-1 publication.

A cache hit supplies only row handles. The canonical decision, permissions,
late fetch, evidence and the reader's independent release check remain live.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import islice

from bcir.asn1.knowledge_epoch import Kind
from bcir.gem import batch
from bcir.kbcir import query as ir
from bcir.kbcir.query_cache import Price
from db import retrieval
from unicode import envelope, epoch_lookup as el, lookup as l, query_program


@dataclass(frozen=True)
class Member:
    result: l.Result
    receipt: el.Receipt
    address: bytes
    price: Price
    hit: bool
    share: Fraction


@dataclass(frozen=True)
class Response:
    members: tuple[Member, ...]
    scans: tuple[batch.Scan, ...]


def payload_price(q, rows):
    """Standalone Q15 code bytes avoided. Use the cascade's worst-case pool.

    An entry stores a row id and unsigned distance per hit, plus any rerank
    shortlist. Probe two 32-byte digests. Excludes metadata and allocator cost.
    """
    n = q.selection.count if rows is None else len(rows)
    pool = min(n, q.k * q.breadth) if q.fusion == "cascade" else 0
    cost = n * q.spaces[0].dim
    if q.fusion:
        cost += (pool if q.fusion == "cascade" else n) * q.spaces[1].dim
    size = 12 * min(n, q.k) + 4 * pool
    return Price(cost * 2, 64, size, size)


def _materialize(index, req, current, chosen, host, rank):
    """Reconstruct the solo envelope and independently charge the physical scan."""
    selected = chosen.selection
    keys = tuple(i for i, _ in rank.matches)
    if (
        len(keys) != min(req.k, selected.admitted)
        or len(set(keys)) != len(keys)
        or (selected.rows is not None and not set(keys).issubset(selected.rows))
        or any(not 0 <= i < index.snapshot.catalog.rows_total for i in keys)
    ):
        raise l.PlanError("batch returned ineligible handles")
    scans = []
    for stage, pair in enumerate(l._resolve(index, req)):
        rows = rank.shortlist if stage and req.fusion == "cascade" else selected.rows
        limit = min(req.k, selected.admitted)
        if req.fusion == "sum":
            limit = min(l.plan.MAX_TOP_K, selected.admitted)
        elif req.fusion == "cascade" and stage == 0:
            limit *= req.breadth
        l._reference_scans(pair, rows, limit, scans)
    catalog = index.snapshot.catalog
    records = {}
    if current is not None:
        current = l._current(index, req, current.at)
    if req.want_text and keys:
        records = (
            index.authority.registry.fetch(catalog, current, keys, at=current.at)
            if current is not None
            else retrieval.records(catalog, keys)
        )
    cost = l._price(chosen.backend, req, host, selected, catalog.rows_total, tuple(scans))
    return l.Result(chosen, rank.matches, records, current, tuple(scans), cost)


def lookup_many(execution, index, requests, *, native=None, cache=None, host=l.Host(), reads=()):
    """Execute a bounded exact batch. Never accept a caller-supplied cache key."""
    requests = tuple(islice(requests, batch.MAX_BATCH + 1))
    if not 1 <= len(requests) <= batch.MAX_BATCH:
        raise ValueError("invalid batch width")
    if any(req.theta != requests[0].theta for req in requests):
        raise ValueError("mixed batch pressure")
    objective = l.Objective.EXACTNESS
    epoch = execution.binding.epoch
    with execution.publication.read(execution.binding):
        execution._match(index)
        if reads:
            execution.binding.check_reads(reads)
        missing = []
        pending = []
        for i, req in enumerate(requests):
            q, grant = query_program.operands(index, req)
            plans = l._plans(index, req, objective, host, grant)
            chosen = l.plan.choose(plans, objective)
            desc = envelope._describe(index, req, objective, host, plans, chosen)
            price = payload_price(q, chosen.selection.rows)
            # LookupInputs binds exact Q15 vectors, all selectors, the ordered
            # row mask and the entire source receipt (including principal).
            address = desc["address"]
            rank = None if cache is None else cache.get(epoch, address, price)
            if rank is None:
                missing.append((i, q))
            pending.append((grant, chosen, desc, price, rank))
        scans = ()
        fresh = {}
        if missing:
            output = batch.execute(
                [q for _, q in missing],
                ir.Host(host.available, host.kernel_cached, theta=requests[0].theta),
                objective.name,
                asdict(host.model),
                epoch=epoch,
                native=native,
            )
            fresh = {
                i: (rank, charge)
                for (i, _), rank, charge in zip(missing, output.ranks, output.shares, strict=True)
            }
            scans = tuple(
                batch.Scan(
                    tuple(missing[j][0] for j in s.members),
                    s.dimension,
                    s.rows,
                    s.solo_rows,
                    s.wave,
                )
                for s in output.scans
            )
        result = []
        for i, (req, (grant, chosen, desc, price, cached)) in enumerate(
            zip(requests, pending, strict=True)
        ):
            rank, share = fresh[i] if cached is None else (cached, Fraction(0))
            live = _materialize(index, req, grant, chosen, host, rank)
            raw = envelope.wire.encode_lookup(desc | envelope._outcome(live))
            proof = execution.binding.seal(Kind.LOOKUP, raw, admission=el._admission(req))
            result.append(
                Member(
                    live, el.Receipt(raw, proof), desc["address"], price, cached is not None, share
                )
            )
        # Do not commit partial results or use cached evidence as a grant.
        for req, item in zip(requests, result, strict=True):
            envelope._finish(index, req, item.result)
        execution._match(index)
        if cache is not None:
            for i, (rank, _) in fresh.items():
                item = result[i]
                cache.put(epoch, item.address, item.price, rank)
        return Response(tuple(result), scans)
