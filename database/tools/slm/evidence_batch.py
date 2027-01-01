"""One trusted, immutable reader and one capture per batch.

Never cache an authorization decision between calls. Even the replay
plans reexecute ranking after inference. A changed admission aborts the
whole batch before any decisions escape. Requires the assembled toolkit
for protected lookups, just like unicode.offline_rag.
"""

from dataclasses import dataclass, replace

from .grounding import ABSTAIN, _field, check_fact, release


@dataclass(frozen=True)
class Query:
    subject: str
    relation: str
    target: str
    negative: bool = False

    def __post_init__(self):
        for name in ("subject", "relation", "target"):
            object.__setattr__(self, name, _field(getattr(self, name)))
        if type(self.negative) is not bool:
            raise ValueError("invalid polarity")

    @property
    def pair(self):
        return self.subject, self.relation


@dataclass(frozen=True)
class Decision:
    observed: object
    proposed: tuple[int, ...]
    allowed: int
    released: tuple[int, ...]


class _Replay:
    """Internal proof from the first search. It is never a caller input."""

    def __init__(self, reader, fields, request, raw, selected, support):
        self.reader = reader
        self.fields = fields
        self.request = request
        self.raw = raw
        self.selected = selected
        self.support = support

    def ask(self, subject, relation, *, mode, k):
        from unicode import offline_rag as rag

        if mode != "hybrid" or k != 3 or (subject, relation) != self.fields:
            raise ValueError("wrong replay scope")
        pair = rag.key(subject), rag.key(relation)
        if self.support is None:
            return self.reader._deliver(pair, self.request, self.raw, self.selected)

        # The same committed mask was checked at construction. Replay verifies
        # query, current admission, exact order, scores, costs and row IDs.
        result = rag.envelope.replay(self.raw, self.reader.index, self.request)
        pin = rag.digest(self.raw)
        if self.selected is None:
            return rag.Answer(None, None, pin, "abstain")
        if self.selected not in result.records:
            raise ValueError("selected row outside replayed ranking")
        fact = self.reader.catalog.facts[self.selected]
        if fact.pair != pair:
            raise ValueError("selected pair changed")
        if not self.support.unique(pair, fact.value):
            return rag.Answer(None, None, pin, "conflict")
        return self.reader._release(
            fact.value, fact.citation, self.request, result, pin, "supported"
        )


def _observe(reader, fields, mode):
    from db.witness import Support
    from unicode import offline_rag as rag

    scope = support = None
    proofs = {}
    answers = {}
    for subject, relation in fields:
        pair = rag.key(subject), rag.key(relation)
        req, result, raw = reader._retrieve(pair, "hybrid", 3)
        if scope is None:
            scope = req
            if mode == "indexed":
                facts = reader.catalog.facts
                support = Support((facts[i].pair, facts[i].value) for i in req.admission.rows)
        elif replace(scope.admission, at=req.admission.at) != req.admission:
            raise ValueError("mixed batch admissions")
        selected = next(
            (i for i, _ in result.matches if reader.catalog.facts[i].pair == pair), None
        )
        fields_key = subject, relation
        proof = _Replay(reader, fields_key, req, raw, selected, support)
        proofs[fields_key] = proof if mode in ("replay", "indexed") else reader
        answers[fields_key] = proof.ask(*fields_key, mode="hybrid", k=3)
    return answers, proofs, scope


def _verify(queries, answers, proofs, raw, parse, mode):
    verified = {}
    for q in queries:
        if q is None:
            yield ABSTAIN
            continue
        obs = answers[q.pair]
        if mode == "scalar":
            yield check_fact(
                proofs[q.pair],
                obs,
                raw,
                lambda text, pair=q.pair: parse(text, *pair),
                subject=q.subject,
                relation=q.relation,
                target=q.target,
                negative=q.negative,
            )
            continue
        if q.pair not in verified:
            # Recheck both the original capture and a fresh ranking once per
            # exact NFC pair. A case-folded lookup key is insufficient here.
            value = None
            if obs.status == "supported":
                fact = parse(_field(obs.value), *q.pair)
                if fact is not None:
                    try:
                        target = _field(fact[2])
                    except ValueError:
                        target = None
                    if (
                        target is not None
                        and check_fact(
                            proofs[q.pair],
                            obs,
                            raw,
                            lambda _, triple=fact: triple,
                            subject=q.subject,
                            relation=q.relation,
                            target=target,
                        )
                        == 1
                    ):
                        value = target
            verified[q.pair] = value
        value = verified[q.pair]
        yield ABSTAIN if value is None else int((value == q.target) != q.negative)


def evaluate(reader, raw, queries, parse, predict, *, mode="indexed"):
    """Run a trusted pure parser and a batch of proposals, then verify and veto.

    parse(text, subject, relation) must derive a unique triple from the
    passage or return None. predict receives the observed values in input
    order, and returns a nonempty tuple of integer labels per question.
    None denotes an unresolved request. Only the default reader is eligible.
    """
    from unicode import offline_rag as rag

    if type(reader) is not rag.Reader or reader._propose is not None:
        raise ValueError("expected the default protected fact reader")
    if mode not in ("scalar", "grouped", "replay", "indexed") or type(raw) is not bytes:
        raise ValueError("unknown plan or invalid capture")
    queries = tuple(queries)
    if any(q is not None and type(q) is not Query for q in queries):
        raise ValueError("invalid query")
    fields = dict.fromkeys(q.pair for q in queries if q is not None)
    answers, proofs, scope = _observe(reader, fields, mode)
    observed = tuple(answers[q.pair] if q is not None else None for q in queries)
    proposed = tuple(tuple(row) for row in predict(tuple(a.value if a else None for a in observed)))
    if proposed and (not proposed[0] or any(len(p) != len(proposed[0]) for p in proposed)):
        raise ValueError("inconsistent proposal width")
    allowed = _verify(queries, answers, proofs, raw, parse, mode)
    decisions = tuple(
        Decision(a, ps, y, tuple(release(p, y) for p in ps))
        for a, ps, y in zip(observed, proposed, allowed, strict=True)
    )
    if scope is not None:
        # Includes nulls, unsupported queries and batches with no releasable
        # proposals. Never let an early answer escape after a later revocation.
        rag.lookup._current(reader.index, scope)
    return decisions
