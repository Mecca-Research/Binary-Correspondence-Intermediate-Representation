"""Opt-in scoped execution for the default offline, exact hybrid reader.

One initial admission brackets query construction. One planner call
per pass suffices because only codes and receipt times vary. Every
live check still obtains a new decision. The only journal reuse is the
registry's verified, read-only derivation. See db/sources.py,
unicode/{lookup,envelope,offline_rag}.py and intel_driver/evidence.py.
For the batching motivation see Boncz et al., MonetDB/X100, CIDR 2005,
https://www.cidrdb.org/cidr2005/papers/P19.pdf.
"""

from dataclasses import asdict, replace
from time import perf_counter_ns

from ..evidence import _rank, _Verified
from ..scan import WIDTH
from .frame import Frame


def _requests(reader, pairs):
    """Sample a receipt time per distinct key, preserving its wire identity.

    For a fixed journal and catalog, access can only expire over time.
    The first admission and the live check after encoding bracket every
    sample. A changed head, mask or backwards clock aborts the batch.
    """
    from db import sources
    from unicode import offline_rag as rag

    keys = iter(dict.fromkeys(pairs))
    key = next(keys)
    first = reader._request(key, rag.MODES["hybrid"], 3)
    requests = {key: first}
    if (
        first.terms
        or first.k != 3
        or first.fusion != "sum"
        or tuple(name for name, _ in first.q) != rag.MODES["hybrid"]
        or any(v.provider[2] != WIDTH for _, v in first.q)
    ):
        raise ValueError("incompatible hybrid request")
    clock = reader.index.authority.clock
    at = first.admission.at
    for key in keys:
        at = sources._number(clock(), at)
        # Clone the exact same provider, generation, projection, terms,
        # pressures and materialization. Check the sole varying planner
        # input (Q15 validity) before reusing the first request's plan.
        vectors = tuple((n, replace(v, codes=rag.encode(n, key))) for n, v in first.q)
        if any(
            len(v.codes) != WIDTH
            or any(type(c) is not int or not -32767 <= c <= 32767 for c in v.codes)
            for _, v in vectors
        ):
            raise ValueError("invalid hybrid query codes")
        receipt = first.admission if at == first.admission.at else replace(first.admission, at=at)
        requests[key] = replace(first, q=vectors, admission=receipt)
    return requests


def _pass(reader, requests, kernel, since):
    from unicode import envelope, lookup as l, offline_rag as rag

    index = reader.index
    auth = index.authority
    first = next(iter(requests.values()))
    live = l._current(index, first, max(since, max(r.admission.at for r in requests.values())))
    rows = live.rows
    host = l.Host()
    objective = l.Objective.EXACTNESS
    plans = l._plans(index, first, objective, host, live)
    choice = l.plan.choose(plans, objective)
    if choice.backend != "reference" or choice.selection.rows != rows:
        raise ValueError("incompatible reference plan")
    scans = []
    for pair in l._resolve(index, first):
        l._reference_scans(pair, rows, min(len(rows), l.plan.MAX_TOP_K), scans)
    cost = l._price(
        "reference", first, host, choice.selection, reader.catalog.rows_total, tuple(scans)
    )
    decision = envelope._describe(index, first, objective, host, plans, choice)
    live = l._current(index, first, live.at)
    t = perf_counter_ns()
    rankings = list(_rank(reader, requests, rows, kernel))
    scan_ns = perf_counter_ns() - t

    # Reauthorize the union, including unselected hits. Verify the
    # content of every returned row before consulting any citation.
    live = l._current(index, first, live.at)
    ids = tuple(dict.fromkeys(i for ranking in rankings for i, _ in ranking.matches))
    if ids:
        auth.registry.fetch(reader.catalog, live, ids, at=live.at)
    state = auth.registry._admission_state(live.generation)
    result = l.Result(choice, rankings[0].matches, {}, live, tuple(scans), cost)
    frame = Frame(decision | envelope._outcome(result))
    receipts = {first.admission.at: decision["inputs"]["receipt"]}
    answers = {}
    for (pair, req), ranking in zip(requests.items(), rankings, strict=True):
        hits = ranking.matches
        if len(hits) != min(3, len(rows)) or len(set(i for i, _ in hits)) != len(hits):
            raise ValueError("incomplete ranking")
        selected = next((i for i, _ in hits if reader.catalog.facts[i].pair == pair), None)
        if selected != ranking.selected:
            raise ValueError("inconsistent evidence row")
        at = req.admission.at
        if at not in receipts:
            receipts[at] = envelope._pin(asdict(req.admission))
        raw = frame.encode(receipts[at], req.q, hits)
        if req is first and raw != frame.example:
            raise ValueError("lookup template differs from canonical DER")
        digest = rag.digest(raw)
        if selected is None:
            answer = rag.Answer(None, None, digest, "abstain")
        elif ranking.conflict:
            answer = rag.Answer(None, None, digest, "conflict")
        else:
            fact = reader.catalog.facts[selected]
            pin = fact.citation
            item = (auth.org, pin.source, pin.object)
            obj = state.objects.get(item)
            if (
                not obj
                or (obj["revision"], obj["sha256"]) != (pin.revision, pin.sha256)
                or obj["catalog"] != live.catalog
                or reader.catalog.ids[selected] not in obj["rows"]
                or state.reason(item[:2], item, auth.user, auth.purpose, live.at) != "admitted"
            ):
                raise ValueError("stale citation")
            answer = rag.Answer(fact.value, pin, digest, "supported")
        answers[pair] = (answer, raw)
    return answers, scan_ns, l._current(index, first, live.at).at


def evaluate(reader, raw, queries, parse, predict, *, kernel=None, timings=None):
    """Use the Phase 1 trusted hooks, kernel and release contract.

    This path accepts no external plan, receipt, ranking or DER input.
    Rebuild the plan, journal view, ranking, frame and answers after
    prediction. Nothing from this invocation enters another one.
    """
    from db.sources import Registry
    from slm import evidence_batch as batch
    from slm.grounding import release
    from unicode import lookup, offline_rag as rag

    if type(reader) is not rag.Reader or reader._propose is not None or type(raw) is not bytes:
        raise ValueError("expected a protected default reader and immutable capture")
    index = reader.index
    if (
        index.authority is None
        or type(index.authority.registry) is not Registry
        or index.snapshot.catalog is not reader.catalog
    ):
        raise ValueError("expected a default protected registry")
    queries = tuple(queries)
    if any(q is not None and type(q) is not batch.Query for q in queries):
        raise ValueError("invalid query")
    names = dict.fromkeys(q.pair for q in queries if q)
    fields = {name: (rag.key(name[0]), rag.key(name[1])) for name in names}
    requests = _requests(reader, fields.values()) if fields else {}
    before, first_ns, at = _pass(reader, requests, kernel, 0) if requests else ({}, 0, 0)
    observations = {name: before[key][0] for name, key in fields.items()}
    seen = tuple(observations[q.pair] if q else None for q in queries)
    proposals = tuple(tuple(p) for p in predict(tuple(a.value if a else None for a in seen)))
    if proposals and (not proposals[0] or any(len(p) != len(proposals[0]) for p in proposals)):
        raise ValueError("invalid proposal width")
    if reader.index is not index or reader.catalog is not index.snapshot.catalog:
        raise ValueError("reader changed during inference")
    after, second_ns, at = _pass(reader, requests, kernel, at) if requests else ({}, 0, 0)
    if before != after:
        raise ValueError("evidence changed during inference")
    proofs = {name: _Verified(name, after[key][0]) for name, key in fields.items()}
    allowed = batch._verify(queries, observations, proofs, raw, parse, "indexed")
    result = tuple(
        batch.Decision(a, p, y, tuple(release(v, y) for v in p))
        for a, p, y in zip(seen, proposals, allowed, strict=True)
    )
    if timings is not None:
        timings.update(
            scan_ns=first_ns + second_ns, unique=len(requests), frames=2 if requests else 0
        )
    if requests:
        if reader.index is not index or reader.catalog is not index.snapshot.catalog:
            raise ValueError("reader changed during verification")
        lookup._current(index, next(iter(requests.values())), at)
    return result
