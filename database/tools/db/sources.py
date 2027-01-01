"""Offline source registry for trusted publishers and policy-aware catalog consumers.

A generation contains canonical events, never captured payloads. The writer supplies
bytes and catalog rows, not digests. Historical replay is evidence only. Only the
current head can admit a read. Neither locators nor payload labels are opened here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import engine, retrieval

SCHEMA = "bcir-training/sources/v1"
KINDS = ("file", "download", "link", "enterprise", "model", "system")
PURPOSES = ("retrieve", "train")
MAX_LOG_BYTES = 16 * 1024 * 1024
# Bound retention independently of the maximum accepted publication size.
MAX_REUSED_LOG_BYTES = 1024 * 1024
MAX_CLOCK = (1 << 63) - 1


def _require(ok, message):
    if not ok:
        raise ValueError(f"sources: {message}")


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid digest")
    return value


def _identity(kind, *parts):
    return _sha(_encode([SCHEMA, kind, *parts]))


def _text(value):
    _require(
        isinstance(value, str)
        and value.strip()
        and len(value) <= 2048
        and all(ord(c) >= 32 and not 0xD800 <= ord(c) <= 0xDFFF for c in value),
        "invalid text",
    )
    return value


def _number(value, minimum=0):
    _require(type(value) is int and minimum <= value <= MAX_CLOCK, "invalid integer")
    return value


def _fields(event, names):
    _require(
        isinstance(event, dict) and set(event) == set(names.split()), "missing or unexpected fields"
    )


def _unique(pairs):
    result = {}
    for name, value in pairs:
        _require(name not in result, "duplicate JSON field")
        result[name] = value
    return result


def parse_json(raw: bytes):
    _require(len(raw) <= MAX_LOG_BYTES, "oversized input")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)


# Input capture and index claims are replaced by locally measured facts before replay.
def _measure(event, payloads, catalog):
    _require(isinstance(event, dict), "expected event")
    if event.get("op") == "capture":
        _fields(event, "op org source object at payload provenance license")
        event = dict(event)
        raw = payloads.get(_text(event.pop("payload")))
        _require(isinstance(raw, bytes), "missing byte payload")
        event.update(sha256=_sha(raw), size=len(raw))
    elif event.get("op") == "index":
        _fields(event, "op org source object revision at keys")
        event = dict(event)
        keys = event.pop("keys")
        _require(
            catalog is not None and isinstance(keys, list) and keys, "expected catalog and keys"
        )
        positions = {key: i for i, key in enumerate(catalog.ids)}
        indices = [positions.get(_text(key)) for key in keys]
        _require(
            None not in indices
            and len(set(indices)) == len(keys)
            and len(positions) == catalog.rows_total,
            "unknown or duplicate catalog key",
        )
        records = retrieval.records(catalog, indices)
        event.update(
            catalog=_sha(_encode(catalog.manifest)),
            rows={catalog.ids[i]: _sha(_encode(records[i])) for i in indices},
        )
    return event


_COMMON = "op org at"
_SOURCE = _COMMON + " source"
_ITEM = _SOURCE + " object"
_REVISION = _ITEM + " revision"
_FIELDS = {
    "policy": _COMMON + " purposes",
    "register": _SOURCE + " kind locator refresh_after retain_for",
    "grant": _SOURCE + " user purposes",
    "save": _SOURCE,
    "capture": _ITEM + " sha256 size provenance license",
    "validate": _REVISION,
    "approve": _REVISION,
    "withdraw": _REVISION,
    "index": _REVISION + " catalog rows",
    "revoke": _SOURCE,
}


@dataclass
class _State:
    clock: int = 0
    sources: dict = field(default_factory=dict)
    policies: dict = field(default_factory=dict)
    grants: dict = field(default_factory=dict)
    objects: dict = field(default_factory=dict)
    owners: dict = field(default_factory=dict)

    def apply(self, event):
        _require(isinstance(event, dict), "expected event")
        op = _text(event.get("op"))
        _require(op in _FIELDS, "unknown operation")
        _fields(event, _FIELDS[op])
        at = _number(event["at"], self.clock)
        self.clock = at
        org = _text(event["org"])
        if op in ("policy", "grant"):
            purposes = event["purposes"]
            _require(
                isinstance(purposes, list)
                and all(p in PURPOSES for p in purposes)
                and len(set(purposes)) == len(purposes),
                "invalid purposes",
            )
            if op == "policy":
                self.policies[org] = purposes
                return
        key = (org, _text(event["source"]))
        if op == "register":
            _require(
                key not in self.sources and event["kind"] in KINDS, "duplicate or invalid source"
            )
            _text(event["locator"])
            _require(
                _number(event["refresh_after"], 1) <= _number(event["retain_for"], 1),
                "refresh interval exceeds retention",
            )
            self.sources[key] = dict(
                event, source_id=_identity("source", *key), saved=False, revoked=False
            )
            return
        src = self.sources.get(key)
        _require(src and not src["revoked"], "unknown or revoked source")
        if op == "revoke":
            src["revoked"] = True
            return
        if op == "save":
            _require(not src["saved"], "already saved")
            src["saved"] = True
            return
        if op == "grant":
            self.grants[(*key, _text(event["user"]))] = purposes
            return
        _require(src["saved"], "save before capture")
        item = (*key, _text(event["object"]))
        obj = self.objects.get(item)
        if op == "capture":
            facts = (
                _digest(event["sha256"]),
                _number(event["size"]),
                _text(event["provenance"]),
                _text(event["license"]),
            )
            if obj and facts == obj["facts"] and at - obj["captured"] < src["retain_for"]:
                obj["checked"] = at
                return
            oid = _identity("object", src["source_id"], item[-1])
            previous = obj["revision"] if obj else None
            self.objects[item] = dict(
                event,
                source_id=src["source_id"],
                object_id=oid,
                revision=_identity("revision", oid, previous, at, *facts),
                previous=previous,
                facts=facts,
                captured=at,
                checked=at,
                validated=False,
                approved=False,
                catalog=None,
                rows={},
            )
            return
        _require(
            obj and obj["revision"] == _digest(event["revision"]), "missing or superseded revision"
        )
        if op == "withdraw":
            obj["approved"] = False
            return
        _require(not _age(src, obj, at), "refresh required")
        if op == "validate":
            obj["validated"] = True
            return
        _require(obj["validated"], "validation required")
        if op == "approve":
            obj["approved"] = True
        elif op == "index":
            manifest = _digest(event["catalog"])
            rows = event["rows"]
            _require(isinstance(rows, dict) and rows, "expected row digests")
            for name, digest in rows.items():
                owner = self.owners.setdefault(
                    (manifest, _text(name)), (obj["revision"], _digest(digest))
                )
                _require(owner == (obj["revision"], digest), "catalog row already bound")
            obj.update(catalog=manifest, rows=rows)

    def reason(self, key, item, user, purpose, at):
        src = self.sources.get(key)
        if not src or src["revoked"]:
            return "unavailable"
        if purpose not in self.policies.get(key[0], ()):
            return "policy"
        if purpose not in self.grants.get((*key, user), ()):
            return "grant"
        obj = self.objects.get(item)
        if not obj:
            return "uncaptured"
        age = _age(src, obj, at)
        if age:
            return age
        if not obj["validated"]:
            return "unvalidated"
        if purpose == "retrieve" and not obj["rows"]:
            return "unindexed"
        if purpose == "train" and not obj["approved"]:
            return "unapproved"
        return "admitted"


def _age(src, obj, at):
    if at - obj["captured"] >= src["retain_for"]:
        return "expired"
    if at - obj["checked"] >= src["refresh_after"]:
        return "stale"
    return None


def _context(state, org, user, purpose, at):
    _text(org)
    _text(user)
    _require(purpose in PURPOSES, "unknown purpose")
    _number(at, state.clock)


def _decision(head, state, *, org, source, object, user, purpose, at):
    _context(state, org, user, purpose, at)
    key = (org, _text(source))
    item = (*key, _text(object))
    obj = state.objects.get(item, {})
    reason = state.reason(key, item, user, purpose, at)
    return dict(
        generation=head,
        org=org,
        source=source,
        object=object,
        user=user,
        purpose=purpose,
        at=at,
        source_id=state.sources.get(key, {}).get("source_id"),
        object_id=obj.get("object_id"),
        revision=obj.get("revision"),
        allowed=reason == "admitted",
        reason=reason,
    )


@dataclass(frozen=True)
class Admission:
    generation: str
    catalog: str
    org: str
    user: str
    purpose: str
    at: int
    terms: tuple[str, ...]
    rows: tuple[int, ...]


class Registry:
    """A single trusted writer commits compare-and-swap batches under a separate root."""

    def __init__(self, root: Path, *, reuse_snapshot=True):
        self._reuse_snapshot = reuse_snapshot
        self._snapshot = None
        self.root = Path(root) / "sources.v1"
        _require(not self.root.is_symlink(), "unexpected registry link")

    def current(self):
        pointer = self.root / "CURRENT"
        _require(not pointer.is_symlink(), "unexpected pointer link")
        if not pointer.exists():
            return None
        raw = pointer.read_bytes()
        _require(len(raw) == 65 and raw.endswith(b"\n"), "invalid pointer")
        return _digest(raw[:-1].decode("ascii"))

    def _read(self, head):
        directory = self.root / _digest(head)
        path = directory / "events.json"
        _require(not directory.is_symlink() and not path.is_symlink(), "unexpected snapshot link")
        with path.open("rb") as stream:
            # read(limit + 1) reserves the entire journal budget even for a
            # tiny publication. Size the request from the opened file. One
            # extra byte detects growth instead of accepting a valid prefix.
            size = os.fstat(stream.fileno()).st_size
            _require(0 <= size <= MAX_LOG_BYTES, "snapshot exceeds registry limit")
            raw = stream.read(size + 1)
            _require(len(raw) == size, "snapshot changed while reading")
        _require(_sha(raw) == head, "damaged snapshot")
        return raw

    @staticmethod
    def _decode(raw):
        log = parse_json(raw)
        _fields(log, "schema events")
        events = log["events"]
        _require(
            log["schema"] == SCHEMA
            and isinstance(events, list)
            and events
            and raw == _encode(log) + b"\n",
            "invalid snapshot",
        )
        state = _State()
        for event in events:
            state.apply(event)
        return events, state

    def _load(self, head):
        # Publication needs a private mutable copy. Explicit verification,
        # metadata returned to callers and historical replay also stay fresh.
        return self._decode(self._read(head))

    def _admission_state(self, head):
        """Reuse only the derivation of one verified journal, never its decisions."""
        raw = self._read(head)
        if not self._reuse_snapshot or len(raw) > MAX_REUSED_LOG_BYTES:
            self._snapshot = None
            return self._decode(raw)[1]
        # Keep the key and value together even if another reader publishes
        # a different entry. No writer or caller receives this state.
        cached = self._snapshot
        if cached is None or cached[0] != head:
            cached = (head, self._decode(raw)[1])
            self._snapshot = cached
        return cached[1]

    def verify(self, generation=None):
        head = self.current() if generation is None else generation
        events, state = self._load(head)
        return dict(
            generation=head,
            events=len(events),
            sources=len(state.sources),
            objects=len(state.objects),
            at=state.clock,
        )

    def apply(self, events, *, base, payloads=None, catalog=None):
        _require(isinstance(events, list) and events, "empty batch")
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root / ".writer"
        lock.mkdir()
        try:
            _require(base == self.current(), "stale base")
            history, state = ([], _State()) if base is None else self._load(base)
            for event in events:
                fact = _measure(event, payloads or {}, catalog)
                state.apply(fact)
                history.append(fact)
            raw = _encode(dict(schema=SCHEMA, events=history)) + b"\n"
            _require(len(raw) <= MAX_LOG_BYTES, "snapshot exceeds registry limit")
            head = _sha(raw)
            destination = self.root / head
            if base is None:
                # A lost CURRENT must not turn a populated registry into a new one.
                # Retrying the identical first commit after an interrupted swap is safe.
                _require(
                    all(p in (lock, destination) for p in self.root.iterdir()),
                    "nonempty registry without CURRENT",
                )
            generations = engine.load("generations")
            with tempfile.TemporaryDirectory(dir=self.root, prefix=".stage-") as tmp:
                stage = Path(tmp) / "snapshot"
                stage.mkdir()
                generations._write_durably(stage / "events.json", raw.decode("ascii"))
                generations.promote(stage, destination, lambda: self._load(head)[0] == history)
            generations._point_at(self.root, head)
            return head
        finally:
            lock.rmdir()

    def describe(self, *, org, source, object=None):
        """Trusted publisher metadata, including the revision needed for validation."""
        _, state = self._load(self.current())
        key = (_text(org), _text(source))
        _require(key in state.sources, "unknown source")
        src = state.sources[key]
        if object is None:
            return src
        item = (*key, _text(object))
        _require(item in state.objects, "unknown object")
        obj = state.objects[item]
        return {k: v for k, v in obj.items() if k not in ("facts", "op")} | {
            "revoked": src["revoked"]
        }

    def decide(self, **request):
        head = self.current()
        _, state = self._load(head)
        return _decision(head, state, **request)

    def replay(self, receipt):
        """Check historical evidence. No bytes, rows or live permissions are returned."""
        _fields(
            receipt,
            "generation org source object user purpose at source_id object_id revision allowed reason",
        )
        head = receipt["generation"]
        _, state = self._load(head)
        request = {k: receipt[k] for k in ("org", "source", "object", "user", "purpose", "at")}
        _require(_encode(receipt) == _encode(_decision(head, state, **request)), "receipt mismatch")
        return True

    def check_bytes(self, raw, *, generation, revision, org, source, object, user, at):
        """Check supplied training bytes against current approval and a pinned revision."""
        _require(generation == self.current(), "stale registry")
        _, state = self._load(generation)
        decision = _decision(
            generation,
            state,
            org=org,
            source=source,
            object=object,
            user=user,
            purpose="train",
            at=at,
        )
        _require(decision["allowed"] and decision["revision"] == revision, "training refused")
        obj = state.objects[(org, source, object)]
        _require(isinstance(raw, bytes) and _sha(raw) == obj["sha256"], "payload mismatch")
        _require(generation == self.current(), "registry changed")
        return True

    def _scope(self, catalog, terms, *, org, user, purpose, at):
        head = self.current()
        state = self._admission_state(head)
        _context(state, org, user, purpose, at)
        manifest = _sha(_encode(catalog.manifest))
        permitted = {}
        for item, obj in state.objects.items():
            if item[0] != org or obj["catalog"] != manifest:
                continue
            if state.reason(item[:2], item, user, purpose, at) == "admitted":
                permitted.update(obj["rows"])
        terms = tuple(terms)
        selected = retrieval.eligible(catalog, terms).rows
        candidates = range(catalog.rows_total) if selected is None else selected
        rows = tuple(i for i in candidates if catalog.ids[i] in permitted)
        return Admission(head, manifest, org, user, purpose, at, terms, rows), permitted

    def admit(self, catalog, terms=(), *, org, user, purpose, at):
        """Intersect a predicate with the live source mask. Empty always means no rows."""
        return self._scope(catalog, terms, org=org, user=user, purpose=purpose, at=at)[0]

    def fetch(self, catalog, admission, rows, *, at):
        """Re-evaluate the scope and check the content of each late-materialized row."""
        _number(at, admission.at)
        current, permitted = self._scope(
            catalog,
            admission.terms,
            org=admission.org,
            user=admission.user,
            purpose=admission.purpose,
            at=at,
        )
        _require(
            current.generation == admission.generation and current.catalog == admission.catalog,
            "stale admission",
        )
        allowed = set(current.rows).intersection(admission.rows)
        rows = tuple(rows)
        _require(all(type(i) is int and i in allowed for i in rows), "row outside scope")
        fetched = retrieval.records(catalog, rows)
        _require(
            set(fetched) == set(rows)
            and all(
                _sha(_encode(record)) == permitted[catalog.ids[i]] for i, record in fetched.items()
            ),
            "catalog row changed",
        )
        _require(self.current() == current.generation, "registry changed")
        return fetched
