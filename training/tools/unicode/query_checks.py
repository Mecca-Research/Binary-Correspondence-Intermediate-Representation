"""AIS-2 parity over every entry in the immutable S18 and SLM-2 baseline."""

from __future__ import annotations

from array import array
from dataclasses import asdict, replace
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from bcir.gem import query as gem
from bcir.kbcir import query as ir
from db import engine, relational
from unicode import lookup as l, lookup_examples, query_program as bridge
from unicode.lookup_checks import refuse, require

baseline = engine.load("plan_baseline")


def _chunks(directory, stored, programs):
    chunks, sets, root = engine.load("verify_database").build_workspace(directory)
    catalog = engine.open_catalog(root, chunks)
    require(stored == baseline.record(catalog), "plan baseline changed")
    search = engine.load("search_chunks")
    loaded = search.EmbeddingSet(sets)
    snap = SimpleNamespace(catalog=catalog, digest=catalog.manifest["fingerprint"])
    space = l.Space.from_set("chunks", loaded, snap)
    index = l.Index(snap, (space,), snap.digest)
    provider = l.embed.query_provider(loaded.manifest, dim=loaded.dim)
    kernels = l.native.load_kernels()
    records = {}
    for case in baseline.QUERIES:
        name = case["name"]
        selection = relational.resolve_selection(catalog, case["where"])
        # The public baseline pins the selection and plan but supplies no
        # embedding. Bind the same real provider and text on all three rails.
        vector = l.Vector.encode(provider, "BCIR training " + name.replace("-", " "))
        req = l.LookupRequest(
            snap.digest, (("chunks", vector),), 5, tuple(case["where"]), want_text=True
        )
        q, _ = bridge.operands(index, req, packed=False)
        require(q.selection.rows() == selection.rows, "predicate or sorted seek drift")
        expected = tuple(search.topk_reference(array("h", vector.codes), loaded, 5, selection.rows))
        expected_text = catalog.fetch([i for i, _ in expected])
        for (host, backends), (storage, derived), objective in product(
            baseline.AVAILABILITY, baseline.DERIVED, l.Objective
        ):
            options = ir.Host(frozenset(backends), True, derived, len(catalog.files))
            plans = l.plan.candidates(
                catalog,
                selection,
                top_k=5,
                dim=512,
                want_text=True,
                require_exact=objective is l.Objective.EXACTNESS,
                available_backends=options.available,
                kernel_cached=True,
                files_touched=options.files,
                derived_cached=derived,
            )
            args = (q, options, objective.name, asdict(l.plan.DEFAULT_MODEL))
            decision, program = gem.prepare(*args)
            bridge.compare(decision, plans, objective)
            for implementation in (None, kernels):
                hits = gem.execute(*args, program, native=implementation)
                require(hits == expected, "catalog Q15 parity")
                text = catalog.fetch([i for i, _ in hits])
                require(text == expected_text, "catalog text parity")
            key = "/".join((name, host, storage, objective.name))
            records[key] = bridge.evidence(program, decision, hits, text, programs)
    return records


def _sparse_shards():
    """A wide global request can be legal after filtering each physical shard."""
    n = 2 * ir.MAX_K
    index, req = lookup_examples.example(n, 1, n)
    q, _ = bridge.operands(index, replace(req, k=n))
    host = ir.Host(frozenset({"native"}), True)
    units = asdict(l.plan.DEFAULT_MODEL)
    kernels = l.native.load_kernels()
    for rows in ((), (1,), tuple(range(0, n, 2))):
        filtered = replace(q, selection=ir.Selection(n, rows), protected=True)
        args = filtered, host, "EXACTNESS", units
        decision, program = gem.prepare(*args)
        require(decision.winner.backend == "native", "sparse shard refused")
        expected = gem.execute(*args, program)
        require(len(expected) == len(rows), "sparse shard truncated")
        require(gem.execute(*args, program, native=kernels) == expected, "sparse shard drift")
    refused = ir.plan(q, host, "EXACTNESS", units)
    require(refused.winner is None, "oversized dense shard accepted")


def _negative(directory):
    index, req, _ = lookup_examples.protected(directory)
    other = replace(req, generation="b" * 64)
    vector = req.q[0][1]
    for changed in (
        other,
        replace(req, q=(("A", replace(vector, provider=("moved", "1", 1))),)),
        replace(req, q=(("A", replace(vector, codes=(-32768,))),)),
    ):
        q, _ = bridge.operands(index, changed)
        host = ir.Host(lookup_examples.ALL, True)
        decision = ir.plan(q, host, "EXACTNESS", {})
        require(decision.winner is None, "illegal request priced")
        bridge.compare(
            decision,
            l.candidates_for(index, changed, host=l.Host(host.available, True)),
            l.Objective.EXACTNESS,
        )
    refuse(bridge.run, index, replace(req, admission=replace(req.admission, rows=(1,))))
    # Invalidate the lease after C scoring and before reading any records.
    now = 10
    expiring = replace(index, authority=replace(index.authority, clock=lambda: now))
    execute = gem.execute

    def expire(*args, **kw):
        nonlocal now
        result = execute(*args, **kw)
        if kw.get("native") is not None:
            now = 23
        return result

    with patch.object(gem, "execute", side_effect=expire):
        refuse(bridge.run, expiring, replace(req, want_text=True))
    require(now == 23, "native expiry probe did not run")


def audit(directory, programs=None):
    stored = baseline.load(baseline.DEFAULT_BASELINE)
    fixtures = lookup_examples.fixtures(directory / "protected")
    require(set(fixtures) == set(stored["lookup"]), "lookup inventory")
    lookup = {}
    for name, (index, req) in fixtures.items():
        for (label, backends), objective, theta in product(
            baseline.AVAILABILITY, l.Objective, ("cool", "hot")
        ):
            host = l.Host(frozenset(backends), name != "cold-kernel")
            key = "/".join((name, label, objective.name, theta))
            lookup[key] = bridge.run(
                index,
                replace(req, theta=getattr(l.Theta, theta)()),
                host=host,
                objective=objective,
                programs=programs,
            )
    _sparse_shards()
    _negative(directory / "negatives")
    chunks = _chunks(directory / "real", stored, programs)
    require((len(chunks), len(lookup)) == (696, 288), "query census drift")
    return {"chunks": chunks, "lookup": lookup}


def check(directory):
    records = audit(directory)
    print("AIS-2 checked", sum(map(len, records.values())), "decisions with Python and native Q15")
