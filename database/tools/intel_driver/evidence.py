"""Verified hybrid top-three execution over one immutable, authorized batch.

This is an opt-in implementation of the exact reference distance and
logical scan contract. Planner costs and canonical lookup bytes stay
portable. The physical CPU choice never comes from the query or envelope.
The two passes independently resolve the live scope, plan, reduce, fetch
and reconstruct canonical DER. Only internally recorded bytes can enter.
"""

from dataclasses import dataclass, replace
from time import perf_counter_ns

from .scan import Batch, Ranking, TILES, WIDTH


@dataclass(frozen=True)
class Kernel:
    library: object
    tier: str
    tile: int

    def __post_init__(self):
        if self.tier not in self.library.entries or self.tile not in TILES:
            raise ValueError("unsupported CPU or tile")


def _rank(reader, requests, rows, kernel):
    from db.witness import Support
    from unicode import lookup as l

    facts = reader.catalog.facts
    if kernel is None:
        support = Support((facts[i].pair, facts[i].value) for i in rows)
        last = {facts[i].pair: facts[i].value for i in rows}
        for pair, req in requests.items():
            ranked = tuple(l._reference(l._resolve(reader.index, req), rows, min(3, len(rows))))
            chosen = next((i for i, _ in ranked if facts[i].pair == pair), None)
            yield Ranking(ranked, chosen, pair in last and not support.unique(pair, last[pair]))
        return

    for batch in batches(reader, requests, rows):
        yield from batch.run(kernel.library, kernel.tier, kernel.tile)


def batches(reader, requests, rows):
    """Pack trusted, admitted requests for this scan or a development sweep."""
    from unicode import lookup as l

    facts = reader.catalog.facts
    pairs = list(requests)
    # Lossless local IDs, with zero reserved. Only admitted metadata is read.
    names = {}
    payloads = {}
    keys = tuple(names.setdefault(facts[i].pair, len(names) + 1) for i in rows)
    values = tuple(payloads.setdefault(facts[i].value, len(payloads) + 1) for i in rows)
    ((a, _), (b, _)) = l._resolve(reader.index, requests[pairs[0]])
    if a.provider[2] != WIDTH or b.provider[2] != WIDTH or len(a.ids) != len(b.ids):
        raise ValueError("unexpected hybrid layout")
    for start in range(0, len(pairs), 8):
        part = pairs[start : start + 8]
        vectors = [requests[key].q[0][1].codes + requests[key].q[1][1].codes for key in part]
        targets = [names.setdefault(key, len(names) + 1) for key in part]
        batch = Batch(a.packed, b.packed, rows, keys, values, vectors, targets)
        yield batch


def _pass(reader, requests, kernel, since):
    from unicode import envelope, lookup as l, offline_rag as rag

    index = reader.index
    first = next(iter(requests.values()))
    live = l._current(index, first, max(since, max(r.admission.at for r in requests.values())))
    rows = live.rows
    host = l.Host()
    objective = l.Objective.EXACTNESS
    decisions = []
    for req in requests.values():
        if (
            replace(req.admission, at=live.at) != live
            or req.terms
            or req.k != 3
            or req.fusion != "sum"
        ):
            raise ValueError("mixed lookup scope")
        plans = l._plans(index, req, objective, host, live)
        choice = l.plan.choose(plans, objective)
        if choice.backend != "reference" or choice.selection.rows != rows:
            raise ValueError("incompatible reference plan")
        decisions.append((plans, choice))
    live = l._current(index, first, live.at)
    t = perf_counter_ns()
    rankings = list(_rank(reader, requests, rows, kernel))
    scan_ns = perf_counter_ns() - t
    # Exactly the union of at most three selected records per request.
    # Registry.fetch rechecks authorization and every row's content digest.
    live = l._current(index, first, live.at)
    ids = tuple(dict.fromkeys(i for r in rankings for i, _ in r.matches))
    auth = index.authority
    if ids:
        auth.registry.fetch(reader.catalog, live, ids, at=live.at)
    scans = []
    for pair in l._resolve(index, first):
        l._reference_scans(pair, rows, min(len(rows), l.plan.MAX_TOP_K), scans)
    answers = {}
    sources = {}
    for (pair, req), ranking, (plans, choice) in zip(
        requests.items(), rankings, decisions, strict=True
    ):
        hits = ranking.matches
        if len(hits) != min(3, len(rows)) or len(set(i for i, _ in hits)) != len(hits):
            raise ValueError("incomplete ranking")
        selected = next((i for i, _ in hits if reader.catalog.facts[i].pair == pair), None)
        if selected != ranking.selected:
            raise ValueError("inconsistent evidence row")
        cost = l._price(
            "reference", req, host, choice.selection, reader.catalog.rows_total, tuple(scans)
        )
        result = l.Result(choice, hits, {}, live, tuple(scans), cost)
        decision = envelope._describe(index, req, objective, host, plans, choice)
        raw = envelope.wire.encode_lookup(decision | envelope._outcome(result))
        digest = rag.digest(raw)
        if selected is None:
            answer = rag.Answer(None, None, digest, "abstain")
        elif ranking.conflict:
            answer = rag.Answer(None, None, digest, "conflict")
        else:
            fact = reader.catalog.facts[selected]
            pin = fact.citation
            key = (pin.source, pin.object)
            if key not in sources:
                sources[key] = auth.registry.describe(
                    org=auth.org, source=pin.source, object=pin.object
                )
            obj = sources[key]
            if (obj["revision"], obj["sha256"]) != (pin.revision, pin.sha256):
                raise ValueError("stale citation")
            answer = rag.Answer(fact.value, pin, digest, "supported")
        answers[pair] = (answer, raw)
    return answers, scan_ns, l._current(index, first, live.at).at


@dataclass(frozen=True)
class _Verified:
    fields: tuple
    answer: object

    def ask(self, subject, relation, *, mode, k):
        if mode != "hybrid" or k != 3 or (subject, relation) != self.fields:
            raise ValueError("verification scope changed")
        return self.answer


def evaluate(reader, raw, queries, parse, predict, *, kernel=None, timings=None):
    """Run trusted parsing and inference hooks. None selects portable Python.

    Each hybrid key gets one canonical record and a fresh post-inference
    replay. Exact NFC spellings remain separate at the citation verifier.
    No authority, capture, decision or proof survives into a later call.
    """
    from slm import evidence_batch as batch
    from slm.grounding import release
    from unicode import lookup, offline_rag as rag

    if type(reader) is not rag.Reader or reader._propose is not None or type(raw) is not bytes:
        raise ValueError("expected a protected default reader and immutable capture")
    queries = tuple(queries)
    if any(q is not None and type(q) is not batch.Query for q in queries):
        raise ValueError("invalid query")
    fields = {q.pair: (rag.key(q.subject), rag.key(q.relation)) for q in queries if q}
    requests = {
        pair: reader._request(pair, rag.MODES["hybrid"], 3)
        for pair in dict.fromkeys(fields.values())
    }
    before, first_ns, at = _pass(reader, requests, kernel, 0) if requests else ({}, 0, 0)
    observations = {name: before[key][0] for name, key in fields.items()}
    seen = tuple(observations[q.pair] if q else None for q in queries)
    proposals = tuple(tuple(p) for p in predict(tuple(a.value if a else None for a in seen)))
    if proposals and (not proposals[0] or any(len(p) != len(proposals[0]) for p in proposals)):
        raise ValueError("invalid proposal width")
    after, second_ns, at = _pass(reader, requests, kernel, at) if requests else ({}, 0, 0)
    # Byte equality against a newly reconstructed canonical envelope checks
    # ranking, exact score, cost, mask and query without decoding caller bytes.
    if before != after:
        raise ValueError("evidence changed during inference")
    proofs = {name: _Verified(name, after[key][0]) for name, key in fields.items()}
    allowed = batch._verify(queries, observations, proofs, raw, parse, "indexed")
    result = tuple(
        batch.Decision(a, p, y, tuple(release(v, y) for v in p))
        for a, p, y in zip(seen, proposals, allowed, strict=True)
    )
    if timings is not None:
        timings.update(scan_ns=first_ns + second_ns, unique=len(requests))
    if requests:
        lookup._current(reader.index, next(iter(requests.values())), at)
    return result
