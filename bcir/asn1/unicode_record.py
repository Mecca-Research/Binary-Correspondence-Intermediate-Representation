"""BCIR-Unicode v1. The record reader needs only the installed X.690 oracle.

The caller supplies the generation's records_sha256. The catalog projection
and the source files belong to the producer, never to the installed reader.
"""

from __future__ import annotations

import hashlib
import math
from itertools import islice
from pathlib import Path

from .codec import Strictness
from .constraints import Size, ValueRange
from .schema import Component, Module, Primitive, Sequence, SequenceOf
from .tags import Asn1Error, Universal
from .values import BitString

UNICODE_MODULE_OID = (1, 3, 6, 1, 4, 1, 62596, 5)
ROOT = "UnicodeRecords"
MAX_BYTES = 1 << 20
MAX_RECORDS = 4096
CATEGORIES = (
    "Cc Cf Ll Lm Lo Lt Lu Mc Me Mn Nd Nl No Pc Pd Pe Pf Pi Po Ps Sc Sk Sm So Zl Zp Zs".split()
)
BIDI = "AL AN B BN CS EN ES ET FSI L LRE LRI LRO NSM ON PDF PDI R RLE RLI RLO S WS".split()
DECOMPOSITIONS = "Can Com Enc Fin Font Fra Init Iso Med Nar Nb Sml Sqr Sub Sup Vert Wide".split()
STATUSES = ["Allowed", "Restricted"]
IDNA = ["valid", "ignored", "mapped", "deviation", "disallowed"]
ALIASES = ["abbreviation", "alternate", "control", "correction", "figment"]


def _enum(name, labels):
    return Primitive(
        Universal.ENUMERATED,
        name,
        enumeration=tuple((label.lower(), i) for i, label in enumerate(labels)),
    )


def _int(name, high, low=0):
    return Primitive(Universal.INTEGER, name, ValueRange(low, high))


def _sequence(name, *fields):
    return Sequence(
        tuple(
            Component(key, kind, tag=i, optional=any(optional))
            for i, (key, kind, *optional) in enumerate(fields)
        ),
        name,
    )


_POINT = _int("Scalar", 0x10FFFF)
_U8 = _int("U8", 255)
_U16 = _int("U16", 65535)
_U32 = _int("U32", 0xFFFFFFFF)
_NUM = _int("Numerator", 2**63 - 1, 1 - 2**63)
_DEN = _int("Denominator", 2**63 - 1, 1)
_SCRIPT = _int("ScriptIndex", 173)
_BLOCK = _int("BlockIndex", 345)
_TEXT = Primitive(Universal.UTF8_STRING, "Label", Size(ValueRange(1, 256)))
_FLAG = Primitive(Universal.BOOLEAN, "Flag")
_TYPES = Primitive(Universal.BIT_STRING, "IdentifierBits", Size(ValueRange(12, 12)))
_PROPS = Primitive(Universal.BIT_STRING, "PropertyBits", Size(ValueRange(57, 57)))
_CATEGORY = _enum("Category", CATEGORIES)
_BIDI = _enum("BidiClass", BIDI)
_KIND = _enum("DecompositionKind", DECOMPOSITIONS)
_STATUS = _enum("IdentifierStatus", STATUSES)
_IDNA = _enum("DomainStatus", IDNA)
_ALIAS_KIND = _enum("AliasKind", ALIASES)
_MAPPING = SequenceOf(_POINT, "Mapping", Size(ValueRange(1, 18)))
_ALIAS = _sequence("NameAlias", ("name", _TEXT), ("kind", _ALIAS_KIND))
_NAMES = SequenceOf(_ALIAS, "Aliases", Size(ValueRange(0, 32)))
_RATIONAL = _sequence("Rational", ("num", _NUM), ("den", _DEN))
_UCA = _sequence(
    "Collation", ("primary", _U32), ("secondary", _U16), ("tertiary", _U16), ("variable", _FLAG)
)
_IDENTIFIER = _sequence("Identifier", ("status", _STATUS), ("types", _TYPES))
_DOMAIN = _sequence("Domain", ("status", _IDNA), ("mapping", _MAPPING, True))
_AGE = _sequence("Age", ("major", _U8), ("minor", _U8))
_CASE = _sequence("SimpleCase", ("upper", _POINT), ("lower", _POINT), ("title", _POINT))

# Tag 13 is reserved for the later Han projection. Keep the optional fields
# explicit here so omitting one cannot renumber any following component.
RECORD = Sequence(
    (
        Component("codePoint", _POINT, tag=0),
        Component("generalCategory", _CATEGORY, tag=1),
        Component("script", _SCRIPT, tag=2),
        Component("block", _BLOCK, tag=3),
        Component("ccc", _U8, tag=4),
        Component("bidiClass", _BIDI, tag=5),
        Component("decomposition", _MAPPING, tag=6, optional=True),
        Component("decompositionType", _KIND, tag=7, optional=True),
        Component("numeric", _RATIONAL, tag=8, optional=True),
        Component("uca", _UCA, tag=9),
        Component("confusableClass", _POINT, tag=10),
        Component("identifier", _IDENTIFIER, tag=11),
        Component("idna", _DOMAIN, tag=12),
        Component("age", _AGE, tag=14),
        Component("name", _TEXT, tag=15, optional=True),
        Component("aliases", _NAMES, tag=16),
        Component("simpleCase", _CASE, tag=17),
        Component("properties", _PROPS, tag=18),
    ),
    "UnicodeCharacterRecord",
)
_TABLE = SequenceOf(RECORD, ROOT, Size(ValueRange(1, MAX_RECORDS)))
PAGES = "UnicodeRecordPages"
_PAGES = SequenceOf(_TABLE, PAGES, Size(ValueRange(2, 2)))
# Append-only. Older UnicodeRecords retain their tags, encodings and constraints.
_Digest = Primitive(Universal.OCTET_STRING, "Digest", Size(ValueRange(32, 32)))
SHARDS = "UnicodeRecordShards"
MANIFEST = "UnicodeShardManifest"
MAX_SHARDS = 16
MAX_MANIFEST_BYTES = 2048
# Three DER headers: outer sequence (6), manifest (4), payload (6).
MAX_SHARDED_BYTES = MAX_SHARDS * MAX_BYTES + MAX_MANIFEST_BYTES + 16
_Shard = _sequence(
    "UnicodeShard",
    ("base", _U32),
    ("count", _U16),
    ("first", _POINT),
    ("last", _POINT),
    ("octets", _U32),
    ("digest", _Digest),
)
_Directory = SequenceOf(_Shard, "ShardDirectory", Size(ValueRange(3, MAX_SHARDS)))
_Manifest = _sequence(
    MANIFEST,
    ("version", _U8),
    ("rows", _U32),
    ("rowIds", _Digest),
    ("shards", _Directory),
)
_ManifestBytes = Primitive(
    Universal.OCTET_STRING, "ManifestBytes", Size(ValueRange(1, MAX_MANIFEST_BYTES))
)
_ShardBytes = Primitive(
    Universal.OCTET_STRING, "ShardBytes", Size(ValueRange(1, MAX_SHARDS * MAX_BYTES))
)
_Shards = _sequence(SHARDS, ("manifest", _ManifestBytes), ("payload", _ShardBytes))
_QueryCodes = Primitive(Universal.OCTET_STRING, "QueryCodes", Size(ValueRange(2, 8192)))
_ScoreBytes = Primitive(Universal.OCTET_STRING, "ScoreBytes", Size(ValueRange(8, 8)))
_Charge = _int("Charge", 2**63 - 1)
_Pressures = SequenceOf(_U8, "Pressures", Size(ValueRange(8, 8)))
_Axes = SequenceOf(_Charge, "Axes", Size(ValueRange(12, 12)))
_Labels = SequenceOf(_TEXT, "Labels", Size(ValueRange(0, 128)))
_QuerySpace = _sequence(
    "QuerySpace",
    ("name", _TEXT),
    ("model", _TEXT),
    ("revision", _TEXT),
    ("dimension", _U16),
    ("shard", _U32),
    ("codes", _Digest),
    ("query", _QueryCodes),
    ("projection", _Digest, True),
)
_QuerySpaces = SequenceOf(_QuerySpace, "QuerySpaces", Size(ValueRange(1, 2)))
_LookupInputs = _sequence(
    "LookupInputs",
    ("version", _U8),
    ("generation", _Digest),
    ("engine", _Digest),
    ("catalog", _Digest),
    ("rowIds", _Digest),
    ("mask", _Digest),
    ("admitted", _U32),
    ("receipt", _Digest, True),
    ("spaces", _QuerySpaces),
    ("terms", _Labels),
    ("k", _U32),
    ("fusion", _TEXT),
    ("breadth", _U32),
    ("text", _FLAG),
    ("objective", _TEXT),
    ("pressures", _Pressures),
    ("available", _Labels),
    ("cached", _FLAG),
    ("pricing", _Digest),
)
_Candidate = _sequence(
    "Candidate", ("backend", _TEXT), ("legal", _FLAG), ("refusals", _Labels), ("cost", _Axes)
)
_Candidates = SequenceOf(_Candidate, "Candidates", Size(ValueRange(4, 4)))
_LookupScan = _sequence(
    "LookupScan",
    ("rows", _U32),
    ("eligible", _U32),
    ("dimension", _U16),
    ("k", _U16),
    ("masked", _FLAG),
)
_LookupScans = SequenceOf(_LookupScan, "LookupScans", Size(ValueRange(0, 8192)))
_RankedRow = _sequence("RankedRow", ("row", _U32), ("score", _ScoreBytes))
_Ranking = SequenceOf(_RankedRow, "Ranking", Size(ValueRange(0, 1024)))
_LookupEnvelope = _sequence(
    "LookupEnvelope",
    ("inputs", _LookupInputs),
    ("address", _Digest),
    ("candidates", _Candidates),
    ("selected", _TEXT),
    ("scans", _LookupScans),
    ("realized", _Axes),
    ("matches", _Ranking),
)
MODULE = Module(
    "BCIR-Unicode",
    UNICODE_MODULE_OID,
    {
        t.name: t
        for t in (
            _POINT,
            _U8,
            _U16,
            _U32,
            _NUM,
            _DEN,
            _SCRIPT,
            _BLOCK,
            _TEXT,
            _FLAG,
            _TYPES,
            _PROPS,
            _CATEGORY,
            _BIDI,
            _KIND,
            _STATUS,
            _IDNA,
            _ALIAS_KIND,
            _MAPPING,
            _ALIAS,
            _NAMES,
            _RATIONAL,
            _UCA,
            _IDENTIFIER,
            _DOMAIN,
            _AGE,
            _CASE,
            RECORD,
            _TABLE,
            _PAGES,
            _Digest,
            _Shard,
            _Directory,
            _Manifest,
            _ManifestBytes,
            _ShardBytes,
            _Shards,
            _QueryCodes,
            _ScoreBytes,
            _Charge,
            _Pressures,
            _Axes,
            _Labels,
            _QuerySpace,
            _QuerySpaces,
            _LookupInputs,
            _Candidate,
            _Candidates,
            _LookupScan,
            _LookupScans,
            _RankedRow,
            _Ranking,
            _LookupEnvelope,
        )
    },
)


def _check(kind, value):
    """The generic DER codec checks tags and encoding, not X.680 subtypes."""
    if isinstance(kind, Sequence):
        if not isinstance(value, dict) or value.keys() - {c.name for c in kind.components}:
            raise Asn1Error(f"{kind.name}: unexpected field")
        for c in kind.components:
            if c.name in value:
                _check(c.type, value[c.name])
            elif not c.optional:
                raise Asn1Error(f"{kind.name}: missing {c.name}")
    elif isinstance(kind, SequenceOf):
        if not isinstance(value, list) or not kind.constraint.permits(value):
            raise Asn1Error(f"{kind.name}: invalid count")
        for item in value:
            _check(kind.element, item)
    elif kind.universal == Universal.ENUMERATED:
        if type(value) is not int or not 0 <= value < len(kind.enumeration):
            raise Asn1Error(f"{kind.name}: invalid enumeration")
    elif kind.universal == Universal.BIT_STRING:
        if (
            not isinstance(value, BitString)
            or not kind.constraint.inner.permits(value.bit_length)
            or value.octets[-1] & ((1 << value.unused) - 1)
        ):
            raise Asn1Error(f"{kind.name}: invalid bits")
    elif kind.universal == Universal.BOOLEAN:
        if type(value) is not bool:
            raise Asn1Error("invalid Boolean")
    elif kind.universal == Universal.OCTET_STRING:
        if type(value) is not bytes or not kind.constraint.permits(value):
            raise Asn1Error(f"{kind.name}: expected bounded bytes")
    elif (kind is _TEXT and not isinstance(value, str)) or not kind.constraint.permits(value):
        raise Asn1Error(f"{kind.name}: out of range")
    elif kind is _POINT and 0xD800 <= value <= 0xDFFF:
        raise Asn1Error("surrogate scalar")


def _validate(values):
    _check(_TABLE, values)
    previous = -1
    for value in values:
        cp = value["codePoint"]
        if cp <= previous:
            raise Asn1Error("records must be in increasing code-point order")
        previous = cp
        if (
            0xE000 <= cp <= 0xF8FF
            or 0xFDD0 <= cp <= 0xFDEF
            or cp >= 0xF0000
            or cp & 0xFFFF >= 0xFFFE
            or value["confusableClass"] > cp
        ):
            raise Asn1Error("invalid character or representative")
        if ("decomposition" in value) != ("decompositionType" in value):
            raise Asn1Error("unpaired decomposition")
        rational = value.get("numeric")
        if rational and math.gcd(rational["num"], rational["den"]) != 1:
            raise Asn1Error("unreduced numeric value")
        domain = value["idna"]
        status = IDNA[domain["status"]]
        if status == "deviation":
            if {0xDF: [115, 115], 0x3C2: [963], 0x200C: [], 0x200D: []}.get(cp) != domain.get(
                "mapping", []
            ):
                raise Asn1Error("invalid deviation mapping")
        elif (status == "mapped") != ("mapping" in domain):
            raise Asn1Error("invalid domain mapping")
        if not any(value["identifier"]["types"].octets):
            raise Asn1Error("empty identifier type")
        names = [item["name"] for item in value["aliases"]]
        if len(names) != len(set(names)):
            raise Asn1Error("repeated name alias")


def encode_records(values: list[dict]) -> bytes:
    _validate(values)
    raw = MODULE.encode(ROOT, values)
    if len(raw) > MAX_BYTES:
        raise Asn1Error("Unicode record byte limit")
    return raw


def decode_records(raw: bytes, *, strictness: Strictness = Strictness.DER) -> list[dict]:
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_BYTES:
        raise Asn1Error("Unicode record byte limit")
    if strictness is not Strictness.DER and strictness is not Strictness.BER:
        raise Asn1Error("expected DER or BER")
    values = MODULE.decode(ROOT, raw, strictness=strictness)
    _validate(values)
    return values


def _validate_pages(pages):
    if len(pages) != 2 or len(pages[0]) != MAX_RECORDS:
        raise Asn1Error("expected two tables with a full first page")
    for page in pages:
        _validate(page)
    if pages[0][-1]["codePoint"] >= pages[1][0]["codePoint"]:
        raise Asn1Error("overlapping Unicode record pages")


def encode_catalog(values: list[dict]) -> bytes:
    """Use the original table whenever possible. One byte budget covers both pages."""
    if len(values) <= MAX_RECORDS:
        return encode_records(values)
    pages = [values[:MAX_RECORDS], values[MAX_RECORDS:]]
    _validate_pages(pages)
    raw = MODULE.encode(PAGES, pages)
    if len(raw) > MAX_BYTES:
        raise Asn1Error("Unicode catalog byte limit")
    return raw


def _add_ids(digest, values):
    # Same ordered, newline-terminated primary keys as the catalog's ids.txt.
    for row in values:
        digest.update(f"U+{row['codePoint']:04X}\n".encode("ascii"))


def encode_shards(values) -> bytes:
    """Consume at most one table of values at a time. Leave both older roots alone."""
    source = iter(values)
    ids = hashlib.sha256()
    entries = []
    payload = bytearray()
    rows = 0
    while page := list(islice(source, MAX_RECORDS)):
        if len(entries) == MAX_SHARDS:
            raise Asn1Error("Unicode shard limit")
        raw = encode_records(page)
        if entries and entries[-1]["last"] >= page[0]["codePoint"]:
            raise Asn1Error("overlapping Unicode shards")
        entries.append(
            {
                "base": rows,
                "count": len(page),
                "first": page[0]["codePoint"],
                "last": page[-1]["codePoint"],
                "octets": len(raw),
                "digest": hashlib.sha256(raw).digest(),
            }
        )
        payload.extend(raw)
        _add_ids(ids, page)
        rows += len(page)
    manifest = {"version": 1, "rows": rows, "rowIds": ids.digest(), "shards": entries}
    _check(_Manifest, manifest)
    value = {"manifest": MODULE.encode(MANIFEST, manifest), "payload": bytes(payload)}
    _check(_Shards, value)
    return MODULE.encode(SHARDS, value)


def _shard_directory(raw: bytes):
    """Bound the directory before decoding any sequence of entries or any record."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_SHARDED_BYTES:
        raise Asn1Error("Unicode shard envelope byte limit")
    envelope = MODULE.decode(SHARDS, raw, strictness=Strictness.DER)
    _check(_Shards, envelope)
    manifest = MODULE.decode(MANIFEST, envelope["manifest"], strictness=Strictness.DER)
    _check(_Manifest, manifest)
    if manifest["version"] != 1 or MODULE.encode(MANIFEST, manifest) != envelope["manifest"]:
        raise Asn1Error("unsupported or noncanonical Unicode shard manifest")
    payload = envelope["payload"]
    rows = offset = 0
    last = -1
    for shard in manifest["shards"]:
        if (
            shard["base"] != rows
            or rows % MAX_RECORDS
            or not 1 <= shard["count"] <= MAX_RECORDS
            or not last < shard["first"] <= shard["last"]
            or not 1 <= shard["octets"] <= MAX_BYTES
        ):
            raise Asn1Error("invalid Unicode shard range")
        end = offset + shard["octets"]
        if end > len(payload) or hashlib.sha256(payload[offset:end]).digest() != shard["digest"]:
            raise Asn1Error("wrong Unicode shard digest or length")
        last = shard["last"]
        rows += shard["count"]
        offset = end
    if rows != manifest["rows"] or offset != len(payload):
        raise Asn1Error("incomplete Unicode shard coverage")
    return manifest, payload


def decode_shards(raw: bytes, *, ids_sha256: str | None = None) -> list[dict]:
    """Check every shard before releasing rows, even when a request touches only one."""
    manifest, payload = _shard_directory(raw)
    ids = hashlib.sha256()
    values = []
    offset = 0
    for shard in manifest["shards"]:
        end = offset + shard["octets"]
        page = decode_records(payload[offset:end])
        if (
            len(page) != shard["count"]
            or page[0]["codePoint"] != shard["first"]
            or page[-1]["codePoint"] != shard["last"]
        ):
            raise Asn1Error("Unicode shard contents disagree with directory")
        _add_ids(ids, page)
        values.extend(page)
        offset = end
    if ids.digest() != manifest["rowIds"] or (
        ids_sha256 is not None and ids.hexdigest() != ids_sha256
    ):
        raise Asn1Error("wrong Unicode shard row identities")
    return values


def decode_catalog(raw: bytes, *, paged: bool) -> list[dict]:
    """The trusted profile selects the root. Never retry a failed decode as another type."""
    if not paged:
        return decode_records(raw)
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_BYTES:
        raise Asn1Error("Unicode catalog byte limit")
    pages = MODULE.decode(PAGES, raw, strictness=Strictness.DER)
    _validate_pages(pages)
    return pages[0] + pages[1]


def load_records(
    path: Path, *, records_sha256: str, paged: bool = False, sharded: bool = False
) -> list[dict]:
    if sharded and paged:
        raise Asn1Error("ambiguous Unicode record root")
    limit = MAX_SHARDED_BYTES if sharded else MAX_BYTES
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or hashlib.sha256(raw).hexdigest() != records_sha256:
        raise Asn1Error("wrong Unicode record digest or length")
    return decode_shards(raw) if sharded else decode_catalog(raw, paged=paged)


# SLM-4. Wire validation is intentionally independent of service policy.
LOOKUP_ROOT = "LookupEnvelope"


def lookup_address(inputs: dict) -> bytes:
    _check(_LookupInputs, inputs)
    return hashlib.sha256(MODULE.encode("LookupInputs", inputs)).digest()


def encode_lookup(value: dict) -> bytes:
    _check(_LookupEnvelope, value)
    inputs = value["inputs"]
    if inputs["version"] != 1 or lookup_address(inputs) != value["address"]:
        raise Asn1Error("lookup version or content address differs")
    if any(len(s["query"]) != 2 * s["dimension"] for s in inputs["spaces"]):
        raise Asn1Error("query dimension differs")
    raw = MODULE.encode(LOOKUP_ROOT, value)
    if len(raw) > MAX_BYTES:
        raise Asn1Error("oversized lookup")
    return raw


def decode_lookup(raw: bytes, *, strictness: Strictness = Strictness.DER) -> dict:
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise Asn1Error("invalid lookup size")
    if strictness is not Strictness.DER and strictness is not Strictness.BER:
        raise Asn1Error("expected DER or BER")
    value = MODULE.decode(LOOKUP_ROOT, raw, strictness=strictness)
    canonical = encode_lookup(value)
    if strictness is Strictness.DER and canonical != raw:
        raise Asn1Error("noncanonical lookup")
    return value
