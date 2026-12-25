"""SLM-2 contract witnesses. No model, network, time source or accelerator required."""

from __future__ import annotations

from array import array
from dataclasses import replace
from unittest.mock import patch

from db import engine
from unicode import lookup as l
from unicode.lookup_examples import ALL, decisions, example, protected

plan = l.plan
ALL_HOST = l.Host(ALL, True)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def refuse(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except ValueError:
        return
    raise ValueError(f"unexpected acceptance by {call.__name__}")


def stable(index, request, objective=l.Objective.LATENCY):
    def plans(theta):
        return l.candidates_for(index, replace(request, theta=theta), objective, ALL_HOST)

    cold, hot = plans(l.Theta.cool()), plans(l.Theta.hot())
    verdict = lambda group: [(p.backend, p.legal, p.refusals, p.selection) for p in group]
    require(verdict(cold) == verdict(hot), "pressure altered legality")
    for p in cold + hot:
        cost = p.cost.as_dict()
        require(
            not any(
                cost[a]
                for a in (
                    "fabric",
                    "sync",
                    "reliability",
                    "security",
                    "thermal",
                    "power",
                    "contention",
                )
            ),
            "invented price",
        )
        require(p.legal or p.cost == plan.CostVector.zero(), "priced refusal")
    return {p.backend: p for p in cold}


def rules():
    index, req = example()
    (space,) = index.spaces
    _, v = req.q[0]
    pair, cascade = example(fusion="cascade")
    cases = (
        (replace(index, spaces=(replace(space, ids=space.ids[::-1]),)), req),
        (index, replace(req, q=(("A", replace(v, provider=("A", "other", 512))),))),
        (index, replace(req, q=(("A", replace(v, projection_generation="f" * 64)),))),
        (index, replace(req, q=(("A", replace(v, codes=(-32768,) + v.codes[1:])),))),
        (pair, replace(cascade, k=342)),
        (index, replace(req, terms=("uca_primary>=1",))),
    )
    for key, (idx, request) in zip(plan.LEGALITY_RULES[4:], cases, strict=True):
        p = stable(idx, request)["native"]
        require(tuple(r.split(":")[0] for r in p.refusals) == (key,), f"{key}: {p.refusals}")
        old = plan.legality(
            p.backend,
            p.selection,
            require_exact=False,
            available_backends=ALL,
            rows_total=idx.snapshot.catalog.rows_total,
            materialize="none",
            want_text=False,
        )
        require(not old, f"legacy rule accounts for {key}")
        refuse(l.run, idx, request)
        require(key + ":" in l.explain(idx, request), "unexplained refusal")
    require(
        not stable(replace(index, spaces=(replace(space, corpus="f" * 64),)), req)[
            "reference"
        ].legal,
        "substituted corpus",
    )
    for bad in (
        replace(index, engine_generation="0" * 64),
        replace(index, spaces=(replace(space, generation="f" * 64),)),
    ):
        refuse(l.run, bad, req)
    refuse(l.run, index, replace(req, generation=req.generation[:16]))
    refuse(l.run, index, replace(req, k=0))
    refuse(l.run, index, replace(req, q=(("A", replace(v, codes=(0,))),)))
    refuse(replace, space, packed=array("h", [-32768] * 4096).tobytes())
    refuse(replace, cascade, fusion="learned")
    refuse(replace, cascade, breadth=0)
    require(len(l.run(index, replace(req, k=4096)).matches) == 8, "failed k clamp")
    large, query = example(1025, 1, fusion="sum")
    results = stable(large, query)
    require(
        results["reference"].legal
        and all(
            p.refusals == ("fanout: native sum requires every eligible distance",)
            for p in (results["native"], results["both"])
        ),
        "sum fanout",
    )
    for n, d, k, shard in ((1025, 1, 1025, 65536), (2, 4097, 1, 65536), (65537, 1, 1, 65537)):
        a, b = example(n, d, shard)
        require(
            stable(a, replace(b, k=k))["native"].refusals[0].startswith("bounds:"), "call bounds"
        )
    # No large heap allocation is required to test the Q8 capacity fence.
    facts = l._facts(index, req, l._resolve(index, req), plan.Selection(None, 8, True), ())
    for rows, legal in ((16384, True), (16385, False)):
        facts = replace(facts, scans=(plan.Scan(rows, 1, 4096, 1, True),))
        require(bool(tuple(plan._lookup_refusals("q8", 8, 1, facts))) != legal, "Q8 capacity")
    require(l.run(pair, cascade).matches == ((2, 25),), "cascade lost the first mask")
    require(
        l.run(pair, replace(cascade, breadth=1, fusion="sum")).matches == ((3, 25),),
        "sum failed integer tie-break",
    )


def sources(root):
    import source_checks as src

    idx, q, head = protected(root)
    auth, cat = idx.authority, idx.snapshot.catalog
    require(l.run(idx, q).matches == ((0, 81),), "denied row won")
    require(l.run(idx, replace(q, want_text=True)).records == cat.fetch([0]), "protected seek")
    require(not stable(idx, q)["q8"].legal, "rank then filter on protected rows")
    require("admission mask" in l.explain(idx, q), "hidden scope")
    # Call the actual planner under a denied grant, with no access to prices or scores.
    with (
        patch.object(plan, "price", side_effect=AssertionError("priced stale receipt")),
        patch.object(l, "_rank", side_effect=AssertionError("ranked stale receipt")),
    ):
        for receipt in (
            None,
            replace(q.admission, rows=(0, 1)),
            replace(q.admission, user="outsider"),
            replace(q.admission, terms=("kind=code",)),
            replace(q.admission, catalog="0" * 64),
            replace(q.admission, at=11),
        ):
            refuse(l.run, idx, replace(q, admission=receipt))
        for invalid in (None, replace(auth, purpose="train"), replace(auth, clock=lambda: 23)):
            refuse(l.run, replace(idx, authority=invalid), q)
    denied = replace(idx, authority=replace(auth, purpose="train"))
    empty = auth.registry.admit(cat, **dict(src.READER, purpose="train"))
    require(empty.rows == (), "retrieval authorized training")
    with patch.object(l, "_rank", side_effect=AssertionError("scored an empty mask")):
        require(l.run(denied, replace(q, admission=empty)).matches == (), "empty mask widened")
    # Expire between pricing and scoring. Also check a clock rollback during delivery.
    for ticks in ((10, 23), (10, 11, 10)):
        clock = iter(ticks)
        refuse(l.run, replace(idx, authority=replace(auth, clock=clock.__next__)), q)
    plain_rank = l._rank

    def revoke(*args):
        hits = plain_rank(*args)
        auth.registry.apply([dict(src.SAVE, op="revoke", at=10)], base=head)
        return hits

    with patch.object(l, "_rank", side_effect=revoke):
        refuse(l.run, idx, q)
    refuse(l.choose, idx, q)


def catalog_check(root):
    import generation
    import source_checks as src

    snap = generation.publish(root / "uc")
    cat = snap.catalog
    n = cat.rows_total
    stamp = ("scalar-v1", "1", 1)
    codes = array("h", (i % 2 for i in range(n)))
    space = l.Space(
        "A", stamp, tuple(cat.ids), cat.manifest["fingerprint"], snap.digest, codes.tobytes(), 65
    )
    idx = l.Index(snap, (space,), snap.digest)
    req = l.LookupRequest(
        snap.digest,
        (("A", l.Vector(stamp, (1,))),),
        5,
        terms=("code_point>=64", "code_point<=67", "uca_primary>=0"),
        want_text=True,
    )
    got = l.run(idx, req)
    require(
        got.matches == ((65, 0), (67, 0), (64, 1), (66, 1)) and got.records[65]["code_point"] == 65,
        "real Unicode catalog selection",
    )
    # One Q8 view charges even shards with no matching rows.
    q8 = stable(idx, req)["q8"].cost.as_dict()
    model = plan.DEFAULT_MODEL
    expected = (
        (n + 64) // 65 * model.ns_per_kmac_q8
        + n * model.ns_per_row_q8_quantize
        + 5 * model.ns_per_row_seek
        + 4 * model.ns_per_file_open
    )
    require(
        q8["compute"] == expected and q8["memory"] == 2 * n + 5 * 1024, "Q8 charged admitted rows"
    )
    require(
        l.run(idx, replace(req, terms=("code_point>=999999",))).matches == (), "empty predicate"
    )
    reg = l.sources.Registry(root / "registry")
    src.publish(reg, cat, [cat.ids[63], cat.ids[65]])
    receipt = reg.admit(cat, req.terms, **src.READER)
    guarded = replace(idx, authority=l.Authority(reg, "team", "sam", "retrieve", lambda: 10))
    result = l.run(guarded, replace(req, admission=receipt))
    require(
        result.matches == ((65, 0),) and set(result.records) == {65},
        "source and predicate intersection",
    )


def legality(directory):
    rules()
    sources(directory / "sources")
    catalog_check(directory)
    print("SLM-2 legality passed six isolated refusals, live scope and Unicode selection")


def pricing(directory):
    import plan_baseline as baseline

    model = plan.DEFAULT_MODEL
    for kind, ncalls, read, masks in ((None, 3, 11, 0), ("sum", 6, 22, 0), ("cascade", 2, 14, 11)):
        idx, q = example(11, 65, 11 if kind == "cascade" else 4, kind)
        prices = stable(idx, q)
        c = prices["native"].cost.as_dict()
        require(
            c["compute"] == ncalls * model.ns_per_kmac_native
            and c["memory"] == read * 65 * 2 + masks
            and c["compile"] == model.ns_load_cached_kernel,
            f"per-call charges {kind}",
        )
        require(
            prices["both"].cost.as_dict()["verification"]
            == read * model.verification_units_per_row,
            "wrong differential charge",
        )
    idx, q = example()
    cold, hot = l.Theta.cool(), l.Theta.hot()
    require(
        plan.theta_factor(cold) == (256,) * 12 and plan.theta_factor(hot) == (396,) + (256,) * 11,
        "temperature factor drift",
    )
    require(
        plan.theta_factor(l.Theta(mem_pressure=100, contention=100))[1] == 448, "memory factors"
    )
    refuse(plan.theta_factor, l.Theta(thermal=101))
    require(not stable(idx, q, l.Objective.EXACTNESS)["q8"].legal, "exactness lost")
    require(
        stable(idx, q)["q8"].cost.as_dict()["accuracy"] == model.accuracy_penalty_per_result,
        "Q8 accuracy charge",
    )
    stored = baseline.load(engine.REPO_ROOT / baseline.DEFAULT_BASELINE)

    def moved(model):
        trial = dict(stored, lookup=decisions(baseline.AVAILABILITY, model))
        return baseline.compare(stored, trial)

    require(not moved(model), "SLM-2 plan decision drift")
    require(
        any(
            "q8-crossover" in d and "LATENCY" in d
            for d in moved(replace(model, ns_per_kmac_q8=model.ns_per_kmac_q8 // 2))
        ),
        "baseline missed Q8 crossover",
    )
    with patch.object(plan, "THETA_FACTORS", plan.THETA_FACTORS[1:]):
        require(
            any("cold-kernel" in d and "LATENCY" in d for d in moved(model)),
            "baseline missed temperature change",
        )
    count = len(stored["lookup"]) * len(baseline.AVAILABILITY) * len(l.Objective) * 2
    require(count == 288, "missing lookup profiles")
    print(f"Lookup pricing passed exact call counts and {count} pinned decisions")


def database(catalog, loaded, native_ok):
    """Exercise an actual embedding-set/v1, its provider and a live protected mask."""
    import tempfile
    from pathlib import Path

    import source_checks as src

    snapshot = l.SourceSnapshot(catalog)
    space = l.Space.from_set("chunks", loaded, snapshot)
    provider = l.embed.query_provider(loaded.manifest, dim=loaded.dim)
    vector = l.Vector.encode(provider, "BCIR training")
    terms = ("kind=code",)
    with tempfile.TemporaryDirectory() as tmp:
        reg = l.sources.Registry(Path(tmp))
        keys = [catalog.ids[i] for i in l.retrieval.eligible(catalog, terms).rows[:9]]
        require(len(keys) == 9, "database mask fixture")
        src.publish(reg, catalog, keys)
        index = l.Index.protected(
            catalog, (space,), l.Authority(reg, "team", "sam", "retrieve", lambda: 10)
        )
        q = l.LookupRequest(
            snapshot.digest,
            (("chunks", vector),),
            5,
            terms,
            admission=reg.admit(catalog, terms, **src.READER),
        )
        expected = l.run(index, q)
        require(
            len(expected.matches) == 5 and expected.chosen.selection.admitted == 9, "embedding join"
        )
        if native_ok:
            require(l.Host.loaded().kernel_cached, "native probe")
            both = l.Host(frozenset({"both"}), True)
            got = l.run(index, q, host=both)
            require(got.matches == expected.matches and got.scans[0].masked, "masked Q15 parity")
            with patch.object(l.native, "q15_topk", return_value=[(-1, 0)]):
                refuse(l.run, index, q, host=l.Host(frozenset({"native"}), True))
            q8 = l.Host(frozenset({"q8"}), True)
            refuse(l.run, index, q, l.Objective.LATENCY, q8)
            for fusion in ("sum", "cascade"):
                idx, req = example(11, 65, 4, fusion)
                actual = l.run(idx, req, host=both)
                require(actual.matches == l.run(idx, req).matches, "fused Q15 parity")
                if fusion == "cascade":
                    require(
                        actual.realized_cost.as_dict()["compute"]
                        == 4
                        * (
                            plan.DEFAULT_MODEL.ns_per_kmac_reference
                            + plan.DEFAULT_MODEL.ns_per_kmac_native
                        ),
                        "cascade must charge the actual second mask",
                    )
            idx, req = example(8, 64)
            got = l.run(idx, req, l.Objective.LATENCY, q8)
            require(
                got.matches == ((0, 0.0),) and got.chosen.cost == got.realized_cost, "Q8 execution"
            )
