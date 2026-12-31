"""Offline extractive answers over captured UTF-8 TSV records. No locator is opened.

The publisher provides immutable bytes *after* capture. Policy, revision and
capture identity belong to the registry. Only ask() is a reader-facing operation.
"""

from __future__ import annotations

import hashlib
import json
from array import array
from dataclasses import dataclass
from math import isqrt

from bcir.hosted.training.unicode_normalize import packaged
from unicode import envelope, lookup

MODES = {
    "lexical": ("lexical",),
    "dense": ("dense",),
    "structured": ("structured",),
    "hybrid": ("dense", "structured"),
}
WIDTH = 128


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def key(text):
    if not isinstance(text, str) or not 0 < len(text) <= 512 or any(ord(c) < 32 for c in text):
        raise ValueError("expected a bounded single field")
    engine = packaged().engine
    result = engine.normalize("NFC", engine.casefold(engine.normalize("NFC", text)))
    if not result.strip(" "):
        raise ValueError("empty field")
    return result


def encode(name, pair):
    """Signed Q15. Bag of terms, dense character projection, or separate field codes."""
    if name == "structured":
        return tuple(
            28000 if b & 1 else -28000
            for field in pair
            for b in hashlib.shake_256(field.encode()).digest(WIDTH // 2)
        )
    values = [0] * WIDTH
    for field in pair:
        if name == "lexical":
            for word in field.split(" "):
                if word:
                    values[hashlib.sha256(word.encode()).digest()[0] % WIDTH] += 1
        elif name == "dense":
            text = "^" + field + "$"
            for pos in range(len(text) - 1):
                for i, b in enumerate(
                    hashlib.shake_256(text[pos : pos + 2].encode()).digest(WIDTH)
                ):
                    values[i] += 1 if b & 1 else -1
        else:
            raise ValueError("unknown provider")
    norm = isqrt(sum(v * v for v in values) << 30)
    return tuple(v * (30000 << 15) // max(1, norm) for v in values)


@dataclass(frozen=True)
class Capture:
    source: str
    object: str
    raw: bytes


@dataclass(frozen=True)
class Citation:
    source: str
    object: str
    revision: str
    sha256: str
    begin: int
    end: int


@dataclass(frozen=True)
class Answer:
    value: str | None
    citation: Citation | None
    envelope_sha256: str
    status: str


@dataclass(frozen=True)
class Fact:
    subject: str
    relation: str
    value: str
    citation: Citation

    @property
    def pair(self):
        return key(self.subject), key(self.relation)

    def record(self, identity):
        return dict(id=identity, text="\t".join((self.subject, self.relation, self.value)))


def _parse(capture, revision, sha):
    raw = capture.raw
    if type(raw) is not bytes or not raw or digest(raw) != sha:
        raise ValueError("capture differs from registry")
    offset = 0
    for line in raw.splitlines(keepends=True):
        fields = line.rstrip(b"\r\n").split(b"\t")
        if len(fields) != 3:
            raise ValueError("expected subject, relation and value")
        decoded = tuple(field.decode("utf-8") for field in fields)
        for text in decoded:
            key(text)
        begin = offset + len(fields[0]) + len(fields[1]) + 2
        cite = Citation(
            capture.source, capture.object, revision, sha, begin, begin + len(fields[2])
        )
        yield Fact(*decoded, cite)
        offset += len(line)


class Catalog:
    def __init__(self, facts, unicode_generation):
        self.facts = tuple(facts)
        self.ids = tuple(f"{f.citation.revision}-{f.citation.begin}" for f in facts)
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("empty or duplicate captures")
        self.rows_total = len(self.ids)
        fingerprint = digest(json.dumps(self.ids, separators=(",", ":")).encode())
        self.manifest = dict(
            schema="bcir.offline-facts.v1",
            fingerprint=fingerprint,
            unicode=unicode_generation,
            normalization=packaged().normalization,
        )

    def fetch(self, rows):
        return {i: self.facts[i].record(self.ids[i]) for i in rows}


def publish(registry, org, captures, at, unicode_generation):
    """Index validated revisions in one CAS batch. Never manufacture a grant."""
    return _publish(
        registry,
        org,
        captures,
        at,
        unicode_generation,
        _parse,
        Catalog,
        ("lexical", "dense", "structured"),
    )


def _publish(registry, org, captures, at, unicode_generation, parse, catalog_type, providers):
    from bcir.hosted.training.unicode_profiles import pinned

    pinned(unicode_generation)
    base = registry.current()
    facts, groups = [], []
    for capture in captures:
        item = dict(org=org, source=capture.source, object=capture.object)
        obj = registry.describe(**item)
        start = len(facts)
        facts.extend(parse(capture, obj["revision"], obj["sha256"]))
        if len(facts) == start:
            raise ValueError("empty capture")
        groups.append((item, obj["revision"], start, len(facts)))
    cat = catalog_type(facts, unicode_generation)
    pin = lookup.SourceSnapshot(cat).digest
    spaces = []
    for name in providers:
        codes = array("h")
        for fact in cat.facts:
            codes.extend(encode(name, fact.pair))
        spaces.append(
            lookup.Space(
                name,
                (name, "offline-v1", WIDTH),
                cat.ids,
                cat.manifest["fingerprint"],
                pin,
                codes.tobytes(),
            )
        )
    events = [
        dict(item, op="index", revision=rev, at=at, keys=list(cat.ids[start:end]))
        for item, rev, start, end in groups
    ]
    registry.apply(events, base=base, catalog=cat)
    return cat, tuple(spaces)


class ProtectedSearch:
    """Common service boundary for structured and natural offline captures."""

    def __init__(self, published, authority):
        if authority.purpose != "retrieve":
            raise ValueError("retrieval authority required")
        cat, spaces = published
        self.index = lookup.Index.protected(cat, spaces, authority)
        self.catalog = cat

    def _request(self, pair, providers, k):
        auth = self.index.authority
        receipt = auth.registry.admit(
            self.catalog, org=auth.org, user=auth.user, purpose=auth.purpose, at=auth.clock()
        )
        spaces = {s.name: s.provider for s in self.index.spaces}
        q = tuple((name, lookup.Vector(spaces[name], encode(name, pair))) for name in providers)
        req = lookup.LookupRequest(
            self.index.snapshot.digest,
            q,
            k,
            admission=receipt,
            fusion="sum" if len(q) == 2 else None,
            want_text=True,
        )
        return req

    def _rank(self, pair, providers, k):
        req = self._request(pair, providers, k)
        result, raw = envelope.record(self.index, req)
        return req, result, raw

    def _release(self, value, citation, req, result, pin, status):
        auth = self.index.authority
        obj = auth.registry.describe(org=auth.org, source=citation.source, object=citation.object)
        if (obj["revision"], obj["sha256"]) != (citation.revision, citation.sha256):
            raise ValueError("stale citation")
        lookup._current(self.index, req, result.admission.at)
        return Answer(value, citation, pin, status)


class Reader(ProtectedSearch):
    """Trusted service. The reader can propose one row number or abstain."""

    def __init__(self, published, authority, *, propose=None):
        super().__init__(published, authority)
        if self.catalog.manifest["schema"] != "bcir.offline-facts.v1":
            raise ValueError("expected a structured catalog")
        if propose is not None and not callable(propose):
            raise ValueError("expected a trusted row proposer")
        self._propose = propose

    def _retrieve(self, pair, mode, k):
        return self._rank(pair, MODES[mode], k)

    def _deliver(self, pair, req, raw, selected):
        # Recompute the entire decision after the reader runs, even on abstention.
        result = envelope.replay(raw, self.index, req)
        pin = digest(raw)
        if selected is None:
            return Answer(None, None, pin, "abstain")
        if type(selected) is not int or selected not in result.records:
            raise ValueError("reader proposed a row outside the replayed ranking")
        fact = self.catalog.facts[selected]
        if fact.pair != pair:
            return Answer(None, None, pin, "unsupported")
        # A matching top hit cannot hide a conflicting authorized revision below k.
        for i in result.admission.rows:
            other = self.catalog.facts[i]
            if other.pair == pair and other.value != fact.value:
                return Answer(None, None, pin, "conflict")
        return self._release(fact.value, fact.citation, req, result, pin, "supported")

    def ask(self, subject, relation, *, mode="hybrid", k=3):
        pair = key(subject), key(relation)
        req, result, raw = self._retrieve(pair, mode, k)
        choices = {i: self.catalog.facts[i] for i, _ in result.matches}
        if choices and self._propose is not None:
            selected = self._propose(pair, choices)
        else:
            selected = next((i for i, fact in choices.items() if fact.pair == pair), None)
        return self._deliver(pair, req, raw, selected)
