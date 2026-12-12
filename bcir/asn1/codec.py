"""The public X.690 codec surface: DER out, BER in.

Two entry points carry the whole contract:

* `encode_der(value)` turns a Python value into DER octets — the only encoding this
  package emits, so a value has exactly one byte string on the wire;
* `decode_der(data, strictness=...)` turns octets back into a Python value, choosing
  how much of BER's sender's-option surface to admit.

`Strictness` is explicit rather than a boolean because "accept BER" and "accept BER
but tell me it was BER" are different operations, and BCIR needs the third one:
`reencode_as_der` accepts a peer's BER and returns the canonical octets, which is how
a foreign artifact enters a system that digests what it stores.
"""

from __future__ import annotations

import re
from enum import Enum

from .der import require_der, to_der
from .tags import Asn1Error, Tag, TagClass, Universal
from .tlv import Tlv, decode_one, encode_tlv
from .values import (
    BitString,
    decode_bitstring,
    decode_boolean,
    decode_integer,
    decode_null,
    decode_octetstring,
    decode_oid,
    decode_real,
    decode_relative_oid,
    decode_string,
    decode_generalizedtime,
    decode_utctime,
    encode_bitstring,
    encode_boolean,
    encode_generalizedtime,
    encode_integer,
    encode_oid,
    encode_real,
    encode_string,
    encode_utctime,
)


class Strictness(Enum):
    """How much of BER's sender's-option surface a decode admits."""

    #: Accept every form X.690 clause 8 permits. Use for bytes from a foreign peer.
    BER = "ber"
    #: Accept only DER (clause 10 + 11). Use at a trust boundary that stores or
    #: digests what it receives — anything else would let a peer choose the digest.
    DER = "der"


# --- Python <-> ASN.1 value mapping -------------------------------------------------
#
# The mapping is deliberately narrow and total: each Python type has exactly one ASN.1
# universal type, so `encode_der` is deterministic without a schema. Anything richer
# (CHOICE, tagged components, OPTIONAL/DEFAULT) is the schema layer's job, because
# those need a type definition to be meaningful.


class Asn1Null:
    """The singleton standing for ASN.1 NULL (Python's `None` means "absent")."""

    _instance: "Asn1Null | None" = None

    def __new__(cls) -> "Asn1Null":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "NULL"


NULL = Asn1Null()


def require_null(value, where: str) -> None:
    """ASN.1 NULL has one abstract value, `NULL`, on every encoding rule (audit 2026-10-06
    §4.5). `None` is not it -- the value model reserves `None` for an ABSENT component -- and
    neither is anything else: PER and OER encoded any value of a NULL type as nothing, and
    XER and JER took `None` and refused `NULL`, so a value one rule decoded was refused by
    another's encoder. Every encoder asks this one predicate."""
    if value is not NULL:
        absent = "; None means an absent component" if value is None else ""
        raise Asn1Error(f"{where}: the value of a NULL is codec.NULL, not {value!r}{absent}")


class Oid(tuple):
    """An OBJECT IDENTIFIER, so it is distinguishable from a plain tuple."""

    def __str__(self) -> str:
        return ".".join(str(arc) for arc in self)


class RelativeOid(tuple):
    """A RELATIVE-OID (X.690 §8.20): arcs with no X*40 + Y packing."""

    def __str__(self) -> str:
        return ".".join(str(arc) for arc in self)


class SetOf(list):
    """A SET OF, so encoding can apply the §11.6 ascending-order rule."""


def _universal(number: int, constructed: bool = False) -> Tag:
    return Tag(TagClass.UNIVERSAL, number, constructed)


def to_tlv(value) -> Tlv:
    """Build the `Tlv` tree for a Python value under the mapping above."""
    if value is NULL or isinstance(value, Asn1Null):
        return Tlv(_universal(Universal.NULL), b"")
    if isinstance(value, bool):  # before int: bool is an int
        return Tlv(_universal(Universal.BOOLEAN), encode_boolean(value))
    if isinstance(value, int):
        return Tlv(_universal(Universal.INTEGER), encode_integer(value))
    if isinstance(value, float):
        return Tlv(_universal(Universal.REAL), encode_real(value))
    if isinstance(value, BitString):
        return Tlv(_universal(Universal.BIT_STRING), encode_bitstring(value))
    if isinstance(value, (bytes, bytearray)):
        return Tlv(_universal(Universal.OCTET_STRING), bytes(value))
    if isinstance(value, str):
        return Tlv(_universal(Universal.UTF8_STRING), encode_string(Universal.UTF8_STRING, value))
    if isinstance(value, Oid):
        return Tlv(_universal(Universal.OBJECT_IDENTIFIER), encode_oid(value))
    if isinstance(value, RelativeOid):
        from .values import encode_relative_oid

        return Tlv(_universal(Universal.RELATIVE_OID), encode_relative_oid(value))
    if isinstance(value, SetOf):
        children = [to_tlv(item) for item in value]
        width = max((len(encode_tlv(c)) for c in children), default=0)
        children.sort(key=lambda c: encode_tlv(c).ljust(width, b"\x00"))  # §11.6
        return Tlv(_universal(Universal.SET, True), b"", children)
    if isinstance(value, (list, tuple)):
        return Tlv(_universal(Universal.SEQUENCE, True), b"", [to_tlv(item) for item in value])
    raise Asn1Error(f"no ASN.1 universal type is mapped to {type(value).__name__}")


#: The types X.690 lets no encoding send constructed, each with its clause.
_PRIMITIVE_ONLY = {
    Universal.BOOLEAN: "8.2.1",
    Universal.INTEGER: "8.3.1",
    Universal.ENUMERATED: "8.4",
    Universal.REAL: "8.5.1",
    Universal.NULL: "8.8.1",
    Universal.OBJECT_IDENTIFIER: "8.19.1",
    Universal.RELATIVE_OID: "8.20.1",
}


def from_tlv(tlv: Tlv, *, strictness: Strictness = Strictness.DER):
    """Recover a Python value from a `Tlv` tree."""
    der = strictness is Strictness.DER
    tag = tlv.tag
    if not tag.is_universal:
        raise Asn1Error(f"{tag} has no universal type; decode it through a schema", tlv.offset)
    number = tag.number
    clause = _PRIMITIVE_ONLY.get(number)
    if clause is not None and tlv.constructed:
        # BER too: only a string or a time may be sent constructed. A constructed NULL
        # (`25 00`, or `a0 00` for `[0] IMPLICIT NULL`) read as NULL under DER -- a second
        # spelling of the one value -- because its empty contents passed 8.8.2; the C twin's
        # value decoders refused the form from the start (bcir_asn1_boolean, _integer, ...).
        raise Asn1Error(
            f"{Universal(number).name}: the encoding shall be primitive (X.690 {clause})",
            tlv.offset,
        )

    if number == Universal.BOOLEAN:
        return decode_boolean(tlv.content, der=der)
    if number == Universal.INTEGER:
        return decode_integer(tlv.content)
    if number == Universal.ENUMERATED:
        return decode_integer(tlv.content)
    if number == Universal.REAL:
        # §11.3 under DER: one spelling per value. Decoded without `der`, the DER rail read
        # `80 FF 02` (1.0 with an even mantissa) as DER though §11.3.1 spells it `80 00 01`.
        return decode_real(tlv.content, der=der)
    if number == Universal.BIT_STRING:
        return decode_bitstring(tlv, der=der)
    if number == Universal.OCTET_STRING:
        return decode_octetstring(tlv, der=der)
    if number == Universal.NULL:
        decode_null(tlv.content)
        return NULL
    if number == Universal.OBJECT_IDENTIFIER:
        return Oid(decode_oid(tlv.content))
    if number == Universal.RELATIVE_OID:
        return RelativeOid(decode_relative_oid(tlv.content))
    if number in _TIME_TYPES:
        return decode_time_value(number, tlv, der=der)
    if number == Universal.SEQUENCE:
        return [from_tlv(child, strictness=strictness) for child in tlv.children]
    if number == Universal.SET:
        return SetOf(from_tlv(child, strictness=strictness) for child in tlv.children)
    try:
        return decode_string(tlv, der=der)
    except Asn1Error:
        raise Asn1Error(
            f"{tag} has no decoder in the value mapping; decode it through a schema", tlv.offset
        ) from None


# --- the time types (X.680 46-47 and 38; X.690 8.25-8.26, 11.7-11.8) -------------------

#: The time types the schema rail carries, each as a `str` in its value notation.
_TIME_TYPES = frozenset(
    {
        Universal.UTC_TIME,
        Universal.GENERALIZED_TIME,
        Universal.DATE,
        Universal.TIME_OF_DAY,
        Universal.DATE_TIME,
    }
)

#: X.680 38.4's three fixed-settings types: the value notation, and where X.690 §8.26 removes
#: its separators. Their settings are fixed (Basic=Date Date=YMD; Basic=Time Time=HMS; both),
#: so the notation is rebuilt from the octets exactly, and an encode/decode pair is a bijection.
_FIXED_TIME = {
    Universal.DATE: (re.compile(r"(\d{4})-(\d\d)-(\d\d)", re.ASCII), "{}-{}-{}", 8),
    Universal.TIME_OF_DAY: (re.compile(r"(\d\d):(\d\d):(\d\d)", re.ASCII), "{}:{}:{}", 6),
    Universal.DATE_TIME: (
        re.compile(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)", re.ASCII),
        "{}-{}-{}T{}:{}:{}",
        14,
    ),
}
_FIXED_SPLITS = {8: (4, 6), 6: (2, 4), 14: (4, 6, 8, 10, 12)}


def encode_time_value(number: int, value) -> bytes:
    """The contents octets of a time type's value -- the one spelling every canonical rule
    carries: X.690 §11.8 and §11.7's for UTCTime and GeneralizedTime, §8.26's separator-free
    form for DATE, TIME-OF-DAY and DATE-TIME. TIME and DURATION, whose value set X.680 §38
    builds from property settings this model does not carry, are refused by name."""
    if not isinstance(value, str):
        raise Asn1Error(f"UNIVERSAL {number}: a time value is a str, not {type(value).__name__}")
    if number == Universal.UTC_TIME:
        return encode_utctime(value)
    if number == Universal.GENERALIZED_TIME:
        return encode_generalizedtime(value)
    if number in _FIXED_TIME:
        pattern, _, _ = _FIXED_TIME[number]
        match = pattern.fullmatch(value)
        if match is None:
            raise Asn1Error(f"{Universal(number).name}: {value!r} is not its X.680 38.4 notation")
        return "".join(match.groups()).encode("ascii")
    raise Asn1Error(
        f"{Universal(number).name}: its value set is built from X.680 38 property settings, "
        f"which the schema rail does not model"
    )


def decode_time_value(number: int, tlv: Tlv, *, der: bool) -> str:
    """A time type's value from its encoding. BER may send one constructed (it is an IMPLICIT
    VisibleString, X.680 46.1/47.1), as segments of OCTET STRING (X.690 8.23.6); DER may not."""
    if tlv.constructed:
        if der:
            raise Asn1Error(
                f"DER encodes {Universal(number).name} primitive (X.690 10.2)", tlv.offset
            )
        content = tlv.flatten_content(Universal.OCTET_STRING)
    else:
        content = tlv.content
    if number == Universal.UTC_TIME:
        return decode_utctime(content, der=der)
    if number == Universal.GENERALIZED_TIME:
        return decode_generalizedtime(content, der=der)
    pattern, shape, width = _FIXED_TIME[number]
    try:
        text = content.decode("ascii")
    except UnicodeDecodeError as exc:
        raise Asn1Error(
            f"{Universal(number).name} contents are not ASCII: {exc}", tlv.offset
        ) from exc
    if len(text) != width or not all("0" <= ch <= "9" for ch in text):
        raise Asn1Error(
            f"{Universal(number).name} contents {text!r} are not its X.690 8.26 form", tlv.offset
        )
    cuts = (0, *_FIXED_SPLITS[width], width)
    return shape.format(*(text[a:b] for a, b in zip(cuts, cuts[1:])))


# --- the public surface --------------------------------------------------------------


def encode_der(value) -> bytes:
    """DER octets for `value` (X.690 clause 8 restricted by clauses 10 and 11)."""
    return encode_tlv(to_tlv(value))


def decode_der(data: bytes, *, strictness: Strictness = Strictness.DER):
    """Decode exactly one encoding; return the Python value.

    Under `Strictness.DER` the encoding must already be canonical — a peer cannot
    choose among equivalent spellings of the same value, which is what makes a digest
    over the octets meaningful.
    """
    tlv = decode_one(data)
    if strictness is Strictness.DER:
        require_der(tlv)
    return from_tlv(tlv, strictness=strictness)


def decode_value(data: bytes, *, strictness: Strictness = Strictness.BER):
    """`decode_der` with BER admitted by default — for bytes from a foreign peer."""
    return decode_der(data, strictness=strictness)


def reencode_as_der(data: bytes) -> bytes:
    """Accept BER and return the canonical DER octets for the same abstract value.

    This is the BER-in/DER-out conversion as a single call: the point at which a
    foreign encoding becomes something BCIR can digest, store, and replay. Idempotent
    — re-encoding DER returns the identical octets, which the round-trip gate pins.
    """
    return encode_tlv(to_der(decode_one(data)))


__all__ = [
    "NULL",
    "Asn1Null",
    "require_null",
    "Oid",
    "RelativeOid",
    "SetOf",
    "Strictness",
    "decode_der",
    "decode_value",
    "encode_der",
    "from_tlv",
    "reencode_as_der",
    "to_tlv",
]
