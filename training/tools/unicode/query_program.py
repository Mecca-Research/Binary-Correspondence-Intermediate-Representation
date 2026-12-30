"""AIS-2 data bridge. The source registry alone grants and refreshes admissions."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from hashlib import sha256

from bcir.gem import query as gem
from bcir.kbcir import query as ir
from db import engine, retrieval
from unicode import lookup as l
from unicode.lookup_checks import require


def _predicate(catalog, term):
    col = term.column
    if term.op in l.plan.RANGE_OPERATORS:
        order = catalog.order[col][: catalog.measured(col)]
        return ir.Predicate(
            term.op, term.values, ordered=tuple((catalog.numeric[col][i], i) for i in order)
        )
    postings = catalog.postings
    by_key = postings["paths"] if col == catalog.table.path else postings["columns"][col]
    return ir.Predicate(
        term.op,
        term.values,
        tuple(
            (None if key == engine.catalog().NULL_KEY else key, tuple(ids))
            for key, ids in by_key.items()
        ),
    )


def operands(index, req, *, packed=True):
    """Copy metadata, not the reference planner's selection or scan estimates."""
    current = l._current(index, req)
    catalog = index.snapshot.catalog
    terms = tuple(map(l.plan.parse_predicate, req.terms))
    missing = tuple(
        sorted(
            {
                p.column
                for p in terms
                if p.column in l.ENGINE_COLUMNS and p.column not in catalog.table.by_name
            }
        )
    )
    admission = current.rows if current else (() if missing else None)
    predicates = () if current or missing else tuple(_predicate(catalog, t) for t in terms)
    spaces = tuple(
        ir.Space(
            s.provider,
            v.provider,
            s.ids,
            s.corpus,
            s.generation,
            s.packed,
            v.codes,
            s.shard_size,
            s.projection_digest,
            v.projection_digest,
            v.projection_generation,
        )
        for s, v in l._resolve(index, req)
    )
    q = ir.Query(
        ir.Selection(catalog.rows_total, admission, predicates),
        tuple(catalog.ids),
        catalog.manifest["fingerprint"],
        (index.snapshot.digest, index.engine_generation, req.generation),
        spaces,
        req.k,
        req.fusion,
        req.breadth,
        req.want_text,
        current is not None,
        missing,
        packed,
    )
    return q, current


def compare(decision, plans, objective):
    expected = l.plan.choose(plans, objective) if any(p.legal for p in plans) else None
    for actual, oracle in zip(decision.candidates, plans, strict=True):
        reasons = tuple(r.partition(":")[0] for r in oracle.refusals)
        require(
            (actual.backend, actual.materialize, actual.refusals, actual.cost.v, decision.rows)
            == (oracle.backend, oracle.materialize, reasons, oracle.cost.v, oracle.selection.rows),
            f"candidate drift for {objective.name} {oracle.label()}",
        )
        require((decision.winner is actual) == (expected is oracle), "wrong query winner")
    return expected


def fingerprint(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def evidence(program, decision, hits, records, programs):
    digest = sha256(program.der).hexdigest()
    proofs = json.loads(program.certificates)
    path, schedule = proofs
    require(
        path["class"] == "TMSAO-1"
        and path["score"] == path["optimum"] == path["lower_bound"]
        and schedule["class"] in ("TMSAO-1", "TMSAO-2")
        and schedule["lower_bound"] <= schedule["incumbent"] <= schedule["heuristic"],
        "query exact evidence",
    )
    key = fingerprint([digest, path["scope"], schedule["scope"]])
    if programs is not None:
        programs.setdefault(
            key,
            dict(der=program.der.hex(), sha256=digest, slots=program.slots, certificates=proofs),
        )
    return dict(
        program=key,
        admitted=fingerprint(decision.rows),
        matches=hits,
        records=fingerprint(records),
        winner=decision.candidates.index(decision.winner),
        candidates=[[c.backend, c.materialize, c.refusals, c.cost.v] for c in decision.candidates],
    )


def run(
    index,
    req,
    *,
    objective=l.Objective.EXACTNESS,
    host=l.Host(),
    epoch=None,
    programs=None,
    timings=None,
    expected=None,
):
    """Compare two executions under one owner. Return only after the last live check."""
    q, current = operands(index, req)
    args = (
        q,
        ir.Host(host.available, host.kernel_cached, theta=req.theta),
        objective.name,
        asdict(host.model),
    )
    decision, program = gem.prepare(*args, epoch=epoch)
    compare(decision, l.candidates_for(index, req, objective, host), objective)
    if expected is None:
        expected = l.run(index, req, objective, host)

    def check():
        nonlocal current
        if current is not None:
            current = l._current(index, req, current.at)

    kernels = l.native.load_kernels()
    rails = (("python", None), ("native", kernels))
    durations = {}
    if timings is not None and (len(timings) // 4 + len(timings)) % 2:
        rails = rails[::-1]
    for rail, impl in rails:
        check()
        start = time.perf_counter_ns()
        hits, scans, realized = gem.execute(*args, program, native=impl, epoch=epoch, trace=True)
        durations[rail] = time.perf_counter_ns() - start
        require(hits == expected.matches, "query Q15 row or distance drift")
        require(
            [asdict(s) for s in scans] == [asdict(s) for s in expected.scans]
            and realized.v == expected.realized_cost.v,
            "realized scan or price drift",
        )
        records = {}
        if req.want_text and hits:
            check()
            keys = tuple(i for i, _ in hits)
            cat = index.snapshot.catalog
            records = (
                index.authority.registry.fetch(cat, current, keys, at=current.at)
                if current is not None
                else retrieval.records(cat, keys)
            )
        require(records == expected.records, "late fetch drift")
    check()
    if timings is not None:
        timings.append(dict(first=rails[0][0], **durations))
    item = evidence(program, decision, hits, records, programs)
    item.update(scans=[asdict(s) for s in scans], realized=realized.v)
    return item
