"""IF-7: what `tools/asn1/cli.py` runs -- transcode, validate and lay out -- over every rule BCIR
builds, so the transfer syntaxes are usable by someone not reading the test suite.

Every rule is the oracle's own encoder and decoder; this adds no spelling of any of them. A
canonical rule's decoder is its strict one (a second spelling is refused, as a trust boundary
needs); BER, BASIC-OER, the BASIC PER variants, BASIC-XER and BASIC-JER read every spelling their
Recommendation allows, and BER has no encoder (DER is its canonical writer).

**Transcoding** decodes under one rule and encodes under another without leaving the type model:
an open type its table resolved travels as the contained value (`schema.as_contained`), so each
rule writes it with its own rules (X.691 11.2, X.696 30); one no table names travels as the
octets it arrived in.

An encoding does not say of which type it is, but for an XER document, whose element has the name of the
type (X.693 8.3.1). So each of these takes a `name`: the type reference that its caller knows the type by.
Without one the element has the name of the built-in type, `<SEQUENCE>` (X.680 14.2, Table 4).

**Validating** is decoding plus the constraint checker (`admit.violations`): the X.690 rules are
constraint-blind, so a DER value outside its type's constraints decodes and is then reported, as a
typed reader would refuse it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .codec import Strictness
from .tags import Asn1Error


def _der_encode(kind, value) -> bytes:
    from .tlv import encode_tlv

    return encode_tlv(kind.encode(value))


def _x690_decode(strictness):
    def decode(kind, data: bytes):
        from .der import require_der
        from .tlv import decode_one

        tlv = decode_one(data)
        if strictness is Strictness.DER:
            require_der(tlv, schema=True)
        return kind.decode(tlv, strictness=strictness)

    return decode


def _rules() -> dict:
    from . import jer, oer, per, xer

    A = per.PerVariant.ALIGNED
    return {
        "der": (_der_encode, _x690_decode(Strictness.DER), True),
        "ber": (None, _x690_decode(Strictness.BER), False),
        "coer": (
            lambda k, v: oer.encode_oer(k, v),
            lambda k, b: oer.decode_oer(k, b, rules=oer.OerRules.CANONICAL),
            True,
        ),
        "boer": (
            lambda k, v: oer.encode_oer(k, v, rules=oer.OerRules.BASIC),
            lambda k, b: oer.decode_oer(k, b, rules=oer.OerRules.BASIC),
            False,
        ),
        "uper": (lambda k, v: per.encode_per(k, v), lambda k, b: per.decode_per(b, k), True),
        "aper": (
            lambda k, v: per.encode_per(k, v, variant=A),
            lambda k, b: per.decode_per(b, k, variant=A),
            True,
        ),
        "buper": (
            lambda k, v: per.encode_per(k, v, rules=per.PerRules.BASIC),
            lambda k, b: per.decode_per(b, k, rules=per.PerRules.BASIC),
            False,
        ),
        "baper": (
            lambda k, v: per.encode_per(k, v, variant=A, rules=per.PerRules.BASIC),
            lambda k, b: per.decode_per(b, k, variant=A, rules=per.PerRules.BASIC),
            False,
        ),
        "cxer": (
            lambda k, v, name=None: xer.encode_xer(k, v, name=name),
            lambda k, b, name=None: xer.decode_xer(b, k, name=name),
            True,
        ),
        "xer": (
            lambda k, v, name=None: xer.encode_xer(k, v, name=name, rules=xer.XerRules.BASIC),
            lambda k, b, name=None: xer.decode_xer(b, k, name=name, rules=xer.XerRules.BASIC),
            False,
        ),
        "cjer": (lambda k, v: jer.encode_jer(k, v), lambda k, b: jer.decode_jer(b, k), True),
        "jer": (
            lambda k, v: jer.encode_jer(k, v, rules=jer.JerRules.BASIC),
            lambda k, b: jer.decode_jer(b, k, rules=jer.JerRules.BASIC),
            False,
        ),
    }


#: Every rule the tool speaks, in the order it lists them.
RULE_NAMES = (
    "der",
    "ber",
    "coer",
    "boer",
    "uper",
    "aper",
    "buper",
    "baper",
    "cxer",
    "xer",
    "cjer",
    "jer",
)


def _rule(name: str):
    table = _rules()
    if name not in table:
        raise Asn1Error(f"no rule {name!r}: the rules are {', '.join(RULE_NAMES)}")
    return table[name]


def _called(rule: str, name: str | None) -> dict:
    """The `name` of a type for the rules whose encodings have it."""
    return {"name": name} if name and rule in ("cxer", "xer") else {}


def encode(kind, value, rule: str, name: str | None = None) -> bytes:
    encoder, _decoder, _canonical = _rule(rule)
    if encoder is None:
        raise Asn1Error(f"{rule} is decode-only; its canonical writer is der")
    return encoder(kind, value, **_called(rule, name))


def decode(kind, data: bytes, rule: str, name: str | None = None):
    _encoder, decoder, _canonical = _rule(rule)
    return decoder(kind, data, **_called(rule, name))


def carrier(rule: str):
    """Whose octets a value that `decode` gives has where it contains another, in its open types and
    in its strings with a contents constraint: a `schema.Carrier`. A text rule's has DER's."""
    from .oer import OerRules
    from .oer import carrier as oer
    from .per import PerRules, PerVariant
    from .per import carrier as per
    from .schema import BER, DER

    _rule(rule)
    return {
        "der": DER,
        "coer": oer(OerRules.CANONICAL),
        "boer": oer(OerRules.BASIC),
        "uper": per(PerVariant.UNALIGNED, PerRules.CANONICAL),
        "aper": per(PerVariant.ALIGNED, PerRules.CANONICAL),
        "buper": per(PerVariant.UNALIGNED, PerRules.BASIC),
        "baper": per(PerVariant.ALIGNED, PerRules.BASIC),
    }.get(rule, BER)


def transcode(kind, data: bytes, source: str, target: str, name: str | None = None) -> bytes:
    """`data`, an encoding under `source`, as the encoding of the same value under `target`."""
    from .schema import as_contained

    value = decode(kind, data, source, name)
    return encode(kind, as_contained(kind, value, carrier(source)), target, name)


@dataclass(frozen=True)
class Verdict:
    """What `validate` found: the decode's refusal, or the constraint checker's violations, or
    neither (`valid`)."""

    rule: str
    valid: bool
    error: str | None
    violations: tuple[str, ...]

    def as_dict(self) -> dict:
        return {
            "rule": self.rule,
            "valid": self.valid,
            "error": self.error,
            "violations": list(self.violations),
        }


def validate(kind, data: bytes, rule: str, name: str | None = None) -> Verdict:
    """Whether `data` is an encoding, under `rule`, of a value of `kind`: decoded (strictly,
    under a canonical rule) and held to the type's constraints."""
    from .admit import violations

    try:
        value = decode(kind, data, rule, name)
    except (Asn1Error, RecursionError, ValueError) as exc:
        return Verdict(rule, False, str(exc) or type(exc).__name__, ())
    found = tuple(violations(kind, value, carrier(rule)))
    return Verdict(rule, not found, None, found)


__all__ = ["RULE_NAMES", "Verdict", "carrier", "decode", "encode", "transcode", "validate"]
