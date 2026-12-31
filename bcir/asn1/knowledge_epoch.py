"""AIS-1. Bounded X.690 records for knowledge epochs and detached certificates.

The SHA-256 identity always covers canonical DER. The installed reader needs
neither the corpus nor the ASN.1 front end. An epoch reference is evidence,
never permission to use a source.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property

from .codec import Strictness
from .constraints import Size, ValueRange
from .schema import Component, Module, Primitive, Sequence, SequenceOf
from .tags import Asn1Error, Universal

KNOWLEDGE_MODULE_OID = (1, 3, 6, 1, 4, 1, 62596, 6)
EPOCH = "KnowledgeEpochV1"
CERTIFICATE = "EpochCertificateV1"
MAX_BYTES = 65536


class Kind(IntEnum):
    SELECTION = 0
    LOOKUP = 1
    PLAN = 2
    TMSAO = 3
    STAGE = 4
    CHECKPOINT = 5
    INFERENCE = 6
    ACTION = 7


def _sequence(name, *fields):
    return Sequence(
        tuple(
            Component(key, kind, tag=i, optional=any(optional))
            for i, (key, kind, *optional) in enumerate(fields)
        ),
        name,
    )


_digest = Primitive(Universal.OCTET_STRING, "Digest", Size(ValueRange(32, 32)))
_catalog = _sequence(
    "CatalogRef", ("generation", _digest), ("fingerprint", _digest), ("rowIds", _digest)
)
_catalogs = SequenceOf(_catalog, "Catalogs", Size(ValueRange(1, 64)))
_set = _sequence(
    "SetRef",
    ("catalog", _digest),
    ("rowIds", _digest),
    ("descriptor", _digest),
    ("codes", _digest),
    ("projection", _digest, True),
)
_sets = SequenceOf(_set, "Sets", Size(ValueRange(0, 256)))
_epoch = _sequence(
    EPOCH,
    ("unicode", _digest),
    ("catalogs", _catalogs),
    ("sets", _sets),
    ("tokenizer", _digest),
    ("projection", _digest, True),
    ("checkpoint", _digest, True),
    ("planBaseline", _digest),
    ("registry", _digest, True),
    ("revisions", _digest, True),
)
_kind = Primitive(
    Universal.ENUMERATED, "Kind", enumeration=tuple((k.name.lower(), k.value) for k in Kind)
)
_certificate = _sequence(
    CERTIFICATE,
    ("kind", _kind),
    ("epoch", _digest),
    ("scope", _digest),
    ("payload", _digest),
    ("admission", _digest, True),
)
MODULE = Module(
    "BCIR-Knowledge",
    KNOWLEDGE_MODULE_OID,
    {t.name: t for t in (_digest, _catalog, _catalogs, _set, _sets, _epoch, _kind, _certificate)},
)


def digest(raw: bytes) -> bytes:
    if type(raw) is not bytes:
        raise Asn1Error("expected immutable bytes")
    return hashlib.sha256(raw).digest()


def _pins(*values):
    if any(type(v) is not bytes or len(v) != 32 for v in values):
        raise Asn1Error("expected a SHA-256 digest")


def _options(**fields):
    return {k: v for k, v in fields.items() if v is not None}


def _read(name, raw, strictness):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise Asn1Error("knowledge record byte limit")
    return MODULE.decode(name, raw, strictness=strictness)


@dataclass(frozen=True)
class CatalogRef:
    generation: bytes
    fingerprint: bytes
    row_ids: bytes

    def __post_init__(self):
        _pins(self.generation, self.fingerprint, self.row_ids)

    def value(self):
        return dict(generation=self.generation, fingerprint=self.fingerprint, rowIds=self.row_ids)


@dataclass(frozen=True)
class SetRef:
    catalog: bytes
    row_ids: bytes
    descriptor: bytes
    codes: bytes
    projection: bytes | None = None

    def __post_init__(self):
        _pins(self.catalog, self.row_ids, self.descriptor, self.codes)
        if self.projection is not None:
            _pins(self.projection)

    def value(self):
        return _options(
            catalog=self.catalog,
            rowIds=self.row_ids,
            descriptor=self.descriptor,
            codes=self.codes,
            projection=self.projection,
        )


@dataclass(frozen=True)
class KnowledgeEpoch:
    """References sorted by generation, then by set descriptor within each generation."""

    unicode: bytes
    catalogs: tuple[CatalogRef, ...]
    sets: tuple[SetRef, ...]
    tokenizer: bytes
    plan_baseline: bytes
    projection: bytes | None = None
    checkpoint: bytes | None = None
    registry: bytes | None = None
    revisions: bytes | None = None

    def __post_init__(self):
        _pins(self.unicode, self.tokenizer, self.plan_baseline)
        for pin in (self.projection, self.checkpoint, self.registry, self.revisions):
            if pin is not None:
                _pins(pin)
        if (self.registry is None) != (self.revisions is None):
            raise Asn1Error("registry and revision set must be bound together")
        if (
            type(self.catalogs) is not tuple
            or not 1 <= len(self.catalogs) <= 64
            or any(type(c) is not CatalogRef for c in self.catalogs)
            or type(self.sets) is not tuple
            or len(self.sets) > 256
            or any(type(s) is not SetRef for s in self.sets)
        ):
            raise Asn1Error("invalid catalog or embedding inventory")
        catalogs = {c.generation: c.row_ids for c in self.catalogs}
        if [c.generation for c in self.catalogs] != sorted(catalogs):
            raise Asn1Error("duplicate or unordered catalog generation")
        keys = [(s.catalog, s.descriptor) for s in self.sets]
        if keys != sorted(set(keys)):
            raise Asn1Error("duplicate or unordered embedding set")
        for item in self.sets:
            if catalogs.get(item.catalog) != item.row_ids:
                raise Asn1Error("set refers to a different catalog or row order")
            if item.projection is not None and self.projection != item.projection:
                raise Asn1Error("set refers to a different projection")

    def encode(self):
        return MODULE.encode(
            EPOCH,
            _options(
                unicode=self.unicode,
                catalogs=[c.value() for c in self.catalogs],
                sets=[s.value() for s in self.sets],
                tokenizer=self.tokenizer,
                projection=self.projection,
                checkpoint=self.checkpoint,
                planBaseline=self.plan_baseline,
                registry=self.registry,
                revisions=self.revisions,
            ),
        )

    @cached_property
    def digest(self):
        return digest(self.encode())

    @classmethod
    def decode(cls, raw, *, strictness=Strictness.DER):
        v = _read(EPOCH, raw, strictness)
        return cls(
            v["unicode"],
            tuple(
                CatalogRef(c["generation"], c["fingerprint"], c["rowIds"]) for c in v["catalogs"]
            ),
            tuple(
                SetRef(s["catalog"], s["rowIds"], s["descriptor"], s["codes"], s.get("projection"))
                for s in v["sets"]
            ),
            v["tokenizer"],
            v["planBaseline"],
            v.get("projection"),
            v.get("checkpoint"),
            v.get("registry"),
            v.get("revisions"),
        )


@dataclass(frozen=True)
class Certificate:
    """Detached digest binding for one immutable artifact and its scope."""

    kind: Kind
    epoch: bytes
    scope: bytes
    payload: bytes
    admission: bytes | None = None

    def __post_init__(self):
        if type(self.kind) is not Kind:
            raise Asn1Error("unknown certificate kind")
        _pins(self.epoch, self.scope, self.payload)
        if self.admission is not None:
            _pins(self.admission)

    def encode(self):
        return MODULE.encode(
            CERTIFICATE,
            _options(
                kind=self.kind.value,
                epoch=self.epoch,
                scope=self.scope,
                payload=self.payload,
                admission=self.admission,
            ),
        )

    @classmethod
    def decode(cls, raw, *, strictness=Strictness.DER):
        v = _read(CERTIFICATE, raw, strictness)
        return cls(Kind(v["kind"]), v["epoch"], v["scope"], v["payload"], v.get("admission"))
