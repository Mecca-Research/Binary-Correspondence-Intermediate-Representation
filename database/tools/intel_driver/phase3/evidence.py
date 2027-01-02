"""Factor immutable inputs within one protected hybrid evaluation.

Preserve the two fresh admissions, physical scans, fetches and independently
emitted lookup records from intel_driver.phase2.evidence. A query can never
provide a plan, template, row mask or acceptance decision. No cross-call state.
See unicode/{offline_rag,lookup,envelope}.py for the reference contract,
https://www.cidrdb.org/cidr2005/papers/P19.pdf for vectorized execution and
https://www.itu.int/rec/T-REC-X.690-202102-I/en §§8.1, 8.14 and 10.1 for DER.
"""

from dataclasses import asdict, replace
from hashlib import sha256, shake_256
from math import isqrt
from struct import Struct
from time import perf_counter_ns

from bcir.asn1 import unicode_record as wire
from bcir.asn1.length import encode_length
from bcir.asn1.tags import encode_tag

from ..evidence import _rank, _Verified, batches
from ..phase2.frame import Frame, _contents, _fields, _SCORE, _VECTOR
from ..scan import WIDTH


_COUNTS = Struct(f"<{WIDTH}H")
_BIT = bytes(i & 1 for i in range(256))


def _dense(pair, grams):
    """Accumulate one SHAKE sign bit per 16-bit lane, then center exactly.

    A bigram occurs once per position, including repeated equal positions.
    Keeping the exact multiplicities is essential for the Q15 normalization.
    """
    count = sum(len(field) + 1 for field in pair)
    if count >= 65536:
        raise ValueError("dense query exceeds lane capacity")
    total = 0
    for field in pair:
        text = "^" + field + "$"
        for i in range(len(text) - 1):
            key = text[i : i + 2]
            word = grams.get(key)
            if word is None:
                lanes = bytearray(2 * WIDTH)
                lanes[::2] = shake_256(key.encode()).digest(WIDTH).translate(_BIT)
                word = int.from_bytes(lanes, "little")
                if len(grams) < 2048:
                    grams[key] = word
            total += word
    # Each lane is bounded by count. No carry can reach its neighbor.
    signs = [2 * x - count for x in _COUNTS.unpack(total.to_bytes(_COUNTS.size, "little"))]
    scale = max(1, isqrt(sum(v * v for v in signs) << 30))
    return tuple(v * (30000 << 15) // scale for v in signs)


def _requests(reader, keys):
    from db import sources
    from unicode import offline_rag as rag

    pairs = iter(dict.fromkeys(keys))
    pair = next(pairs)
    first = reader._request(pair, rag.MODES["hybrid"], 3)
    grams = {}
    if (
        first.terms
        or first.k != 3
        or first.fusion != "sum"
        or tuple(name for name, _ in first.q) != ("dense", "structured")
        or any(v.provider[2] != WIDTH for _, v in first.q)
        or _dense(pair, grams) != first.q[0][1].codes
    ):
        raise ValueError("incompatible hybrid provider")
    requests = {pair: first}
    at = first.admission.at
    for pair in pairs:
        at = sources._number(reader.index.authority.clock(), at)
        vectors = (
            ("dense", replace(first.q[0][1], codes=_dense(pair, grams))),
            ("structured", replace(first.q[1][1], codes=rag.encode("structured", pair))),
        )
        if any(
            len(v.codes) != WIDTH
            or any(type(c) is not int or not -32767 <= c <= 32767 for c in v.codes)
            for _, v in vectors
        ):
            raise ValueError("invalid hybrid query codes")
        receipt = first.admission if at == first.admission.at else replace(first.admission, at=at)
        requests[pair] = replace(first, q=vectors, admission=receipt)
    return requests


class _Records(Frame):
    """One request-local template. The full typed plan must agree on replay."""

    def __init__(self, decision, outcome, first):
        super().__init__(decision | outcome)
        self.binding = (decision, outcome)
        self.rows = {}
        self.receipts = {first.admission.at: decision["inputs"]["receipt"]}
        self.tag = encode_tag(self._matches)

    def _entry(self, row, score):
        # The row INTEGER has variable length. Locate its companion's
        # fixed OCTET STRING from the schema, once per fetched row.
        if row not in self.rows:
            value = dict(row=row, score=bytes(8))
            wire._check(wire._RankedRow, value)
            raw = wire.MODULE.encode("RankedRow", value)
            _, region = _contents(raw, 0)
            field = _fields(raw, region, wire._RankedRow)["score"]
            if field.stop != len(raw) or field.stop - field.start != 8:
                raise ValueError("unexpected ranking schema")
            self.rows[row] = raw[: field.start]
        return self.rows[row] + _SCORE.pack(score)

    def record(self, req, hits):
        from unicode import envelope

        at = req.admission.at
        if at not in self.receipts:
            self.receipts[at] = envelope._pin(asdict(req.admission))
        p, q, r, s = self._parts
        (_, a), (_, b) = req.q
        data = b"".join(
            (p, self.receipts[at], q, _VECTOR.pack(*a.codes), r, _VECTOR.pack(*b.codes), s)
        )
        digest = sha256(self._standalone + data).digest()
        ranking = b"".join(self._entry(i, d) for i, d in hits)
        body = b"".join(
            (
                self._prefix,
                data,
                self._address,
                digest,
                self._static,
                self.tag,
                encode_length(len(ranking)),
                ranking,
            )
        )
        raw = self._outer + encode_length(len(body)) + body
        if len(raw) > wire.MAX_BYTES:
            raise ValueError("oversized lookup")
        return raw


class _Transaction:
    """Transient vectors, packs and DER structure only. No saved grant."""

    def __init__(self, reader, requests, kernel):
        self.reader = reader
        self.index = reader.index
        self.catalog = reader.catalog
        self.facts = self.catalog.facts
        self.ids = self.catalog.ids
        self.requests = requests
        self.first = next(iter(requests.values()))
        self.at = max(r.admission.at for r in requests.values())
        self.kernel = kernel
        self.jobs = None
        self.frame = None
        self.scan_ns = 0

    def current(self):
        from unicode import lookup

        if (
            self.reader.index is not self.index
            or self.reader.catalog is not self.catalog
            or self.catalog.facts is not self.facts
            or self.catalog.ids is not self.ids
            or self.reader._propose is not None
        ):
            raise ValueError("reader changed during evaluation")
        live = lookup._current(self.index, self.first, self.at)
        self.at = live.at
        return live

    def rank(self, rows):
        kernel = self.kernel
        if kernel is None:
            return list(_rank(self.reader, self.requests, rows, None))
        # The mask has just been revalidated against the same receipt.
        # Reuse the packs, never any match, cost, conflict or score.
        if self.jobs is None:
            self.jobs = tuple(batches(self.reader, self.requests, rows))
        return [r for job in self.jobs for r in job.run(kernel.library, kernel.tier, kernel.tile)]

    def execute(self):
        from unicode import envelope, lookup as l, offline_rag as rag

        first = self.first
        auth = self.index.authority
        live = self.current()
        rows = live.rows
        host = l.Host()
        objective = l.Objective.EXACTNESS
        plans = l._plans(self.index, first, objective, host, live)
        choice = l.plan.choose(plans, objective)
        if choice.backend != "reference" or choice.selection.rows != rows:
            raise ValueError("incompatible reference plan")
        scans = []
        for pair in l._resolve(self.index, first):
            l._reference_scans(pair, rows, min(len(rows), l.plan.MAX_TOP_K), scans)
        cost = l._price(
            "reference", first, host, choice.selection, self.catalog.rows_total, tuple(scans)
        )
        decision = envelope._describe(self.index, first, objective, host, plans, choice)
        self.current()
        start = perf_counter_ns()
        rankings = self.rank(rows)
        self.scan_ns += perf_counter_ns() - start
        live = self.current()
        ids = tuple(dict.fromkeys(i for r in rankings for i, _ in r.matches))
        if ids:
            auth.registry.fetch(self.catalog, live, ids, at=live.at)
        state = auth.registry._admission_state(live.generation)
        outcome = envelope._outcome(
            l.Result(choice, rankings[0].matches, {}, live, tuple(scans), cost)
        )
        if self.frame is None:
            self.frame = _Records(decision, outcome, first)
        elif (decision, outcome) != self.frame.binding:
            raise ValueError("lookup plan or result changed")
        answers = {}
        keys = {}
        for (pair, req), ranking in zip(self.requests.items(), rankings, strict=True):
            hits = ranking.matches
            if len(hits) != min(3, len(rows)) or len(set(i for i, _ in hits)) != len(hits):
                raise ValueError("incomplete ranking")
            selected = None
            for i, _ in hits:
                if i not in keys:
                    keys[i] = self.facts[i].pair
                if keys[i] == pair:
                    selected = i
                    break
            if selected != ranking.selected:
                raise ValueError("inconsistent evidence row")
            raw = self.frame.record(req, hits)
            if req is first and raw != self.frame.example:
                raise ValueError("lookup template differs from canonical DER")
            digest = rag.digest(raw)
            if selected is None:
                answer = rag.Answer(None, None, digest, "abstain")
            elif ranking.conflict:
                answer = rag.Answer(None, None, digest, "conflict")
            else:
                fact = self.facts[selected]
                pin = fact.citation
                item = (auth.org, pin.source, pin.object)
                obj = state.objects.get(item)
                if (
                    not obj
                    or (obj["revision"], obj["sha256"]) != (pin.revision, pin.sha256)
                    or obj["catalog"] != live.catalog
                    or self.ids[selected] not in obj["rows"]
                    or state.reason(item[:2], item, auth.user, auth.purpose, live.at) != "admitted"
                ):
                    raise ValueError("stale citation")
                answer = rag.Answer(fact.value, pin, digest, "supported")
            answers[pair] = (answer, raw)
        self.current()
        return answers


def evaluate(reader, raw, queries, parse, predict, *, kernel=None, timings=None):
    """Exact protected hybrid evaluation with the Phase 2 trusted callback API."""
    from db.sources import Registry
    from slm import evidence_batch as batch
    from slm.grounding import release
    from unicode import offline_rag as rag

    if type(reader) is not rag.Reader or reader._propose is not None or type(raw) is not bytes:
        raise ValueError("expected a protected default reader and immutable capture")
    if (
        reader.index.authority is None
        or type(reader.index.authority.registry) is not Registry
        or reader.index.snapshot.catalog is not reader.catalog
        or type(reader.catalog) is not rag.Catalog
        or type(reader.catalog.facts) is not tuple
        or type(reader.index.spaces) is not tuple
        or type(reader.catalog.ids) is not tuple
    ):
        raise ValueError("expected an immutable default catalog")
    queries = tuple(queries)
    if any(q is not None and type(q) is not batch.Query for q in queries):
        raise ValueError("invalid query")
    names = dict.fromkeys(q.pair for q in queries if q)
    fields = {name: (rag.key(name[0]), rag.key(name[1])) for name in names}
    tx = _Transaction(reader, _requests(reader, fields.values()), kernel) if fields else None
    before = tx.execute() if tx else {}
    observations = {name: before[key][0] for name, key in fields.items()}
    seen = tuple(observations[q.pair] if q else None for q in queries)
    proposals = tuple(tuple(p) for p in predict(tuple(a.value if a else None for a in seen)))
    if proposals and (not proposals[0] or any(len(p) != len(proposals[0]) for p in proposals)):
        raise ValueError("invalid proposal width")
    after = tx.execute() if tx else {}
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
            scan_ns=tx.scan_ns if tx else 0,
            unique=len(tx.requests) if tx else 0,
            frames=int(bool(tx)),
        )
    if tx:
        tx.current()
    return result
