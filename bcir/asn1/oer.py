"""Octet Encoding Rules — Rec. ITU-T X.696 (02/2021) | ISO/IEC 8825-7:2021.

OER is the encoding rule in the ASN.1 suite with the **best decode cost**: everything is
octet-aligned, so a decoder never shifts bits, and most fields are fixed-width words the
target can load directly. That is why it is the right default for a driver-side or DMA-fed
path, and why roadmap phase D pairs it with the native fast path.

**COER out, BASIC-OER in** — the same posture X.690 gets. BCIR digests what it emits, so
it emits only CANONICAL-OER (clause 31), which removes every encoder's option; it accepts
BASIC-OER on input, because the interoperability half of the profile is that a peer built
against an ordinary OER toolkit can still talk to BCIR. X.696 §6.5 NOTE 2 makes this
sound: every CANONICAL-OER encoding is a legal BASIC-OER encoding.

WHAT OER DOES NOT HAVE, and why that shapes this module. There are no tags on the wire
except in a CHOICE (§8.7.1), and no lengths except where a clause asks for one. §6.2 is
explicit: *"without knowledge of the type of the value encoded, it is not possible to
determine the structure of the encoding"*. So unlike `der.py`, none of this can be done
schema-free — every function here takes the type. A decoder that guessed would not be a
lenient decoder, it would be a wrong one.

CONSTRAINTS CHOOSE THE ENCODING. Clauses 10, 13, 14 and 27 select between a fixed-width
and a length-prefixed form from the type's *effective value/size constraint* (§8.2.7,
§8.2.8) — this is where `bcir/asn1/constraints.py` earns its place. `INTEGER (0..255)` is
ONE octet with no length determinant; unconstrained `INTEGER` is a length determinant plus
a variable-size signed number, four times the size for the same abstract value. An
unconstrained type still takes exactly the form it took before constraints existed, so
nothing already emitted moved.

The subtle case is the **extensible** constraint: `(0..255, ...)` is NOT OER-visible
(§8.2.2 g), so it encodes as though unbounded. The marker says the value set may grow in
a later protocol version, and a field sized from today's bounds could not carry
tomorrow's values.
"""

from __future__ import annotations

import struct as _struct
from enum import Enum

from .codec import NULL, require_null
from .constraints import (
    effective_size_constraint,
    effective_value_constraint,
    ieee_width,
    real_spelling_held,
    real_violation_of,
)
from .oer_time import OER_TIMES
from .pdv import external_violation
from .schema import (
    MAX_RECURSION,
    Asn1Type,
    Carrier,
    Choice,
    Component,
    Contained,
    OpenType,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    addition_defaults,
    additions_violation,
    choice_parts,
    comparable,
    elements_to_read,
    empty_element,
    enumerator_violation,
    finished,
    flat_components,
    holds_default,
    in_message,
    one_message,
    open_octets,
    opened,
    require_components,
    require_items,
    resolve,
    string_octets,
    through,
    unknown_components,
    settled_bits,
    split_root,
)
from .tags import MAX_TAG_NUMBER, Asn1Error, Tag, TagClass, Universal, tag_groups
from .values import (
    CONTENTS_CODECS,
    contents_octets,
    contents_value,
    padding_set,
    set_of_key,
    set_of_order_break,
    value_shown,
    time_violation,
    trimmed_bits,
    widened_bits,
)

#: X.696 §32.2 — the object identifiers that name these encoding rules.
BASIC_OER_OID: tuple[int, ...] = (2, 1, 6, 0)
CANONICAL_OER_OID: tuple[int, ...] = (2, 1, 6, 1)


class OerRules(Enum):
    """Which of the two rule sets clause 31 distinguishes."""

    BASIC = 0
    CANONICAL = 1


# --- §8.6 the length determinant --------------------------------------------------------


def encode_length(value: int) -> bytes:
    """§8.6.3–§8.6.5, in the canonical form §31.2 requires.

    Short form for 0..127 (a single octet with bit 8 clear); long form otherwise, whose
    initial octet carries bit 8 set and the *count of subsequent octets* in bits 7..1,
    followed by the length as a variable-size unsigned number in the fewest octets.
    """
    if value < 0:
        raise Asn1Error(f"length determinant cannot be negative: {value}")
    if value < 0x80:  # §8.6.4 short form
        return bytes([value])
    octets = value.to_bytes((value.bit_length() + 7) // 8, "big")  # §31.2 smallest
    if len(octets) > 0x7F:
        raise Asn1Error("length determinant needs more than 127 octets (X.696 8.6.5)")
    return bytes([0x80 | len(octets)]) + octets


def decode_length(data: bytes, offset: int, rules: OerRules = OerRules.BASIC) -> tuple[int, int]:
    """Read a length determinant; return (value, next offset).

    BASIC-OER admits a long form for a length the short form carries, and redundant leading
    zero octets in it (§3.7.12 NOTE). CANONICAL-OER spells every length once
    (§31.2: the short form below 128, the long form in the fewest octets otherwise), so under
    `rules=OerRules.CANONICAL` both are refused -- what `bcir_oer_length` reports as
    non-canonical and the generated codecs' `P_oer_get_len` refuses. Every length this rail
    reads -- a string's, a variable-size integer's, a quantity's, an open type's -- comes
    through here with its caller's rules, so the check has no second site to miss."""
    if offset >= len(data):
        raise Asn1Error("truncated length determinant", offset)
    first = data[offset]
    if not first & 0x80:  # §8.6.4
        return first, offset + 1
    count = first & 0x7F
    if count == 0:
        raise Asn1Error(
            "long-form length determinant with zero subsequent octets (X.696 8.6.5)", offset
        )
    end = offset + 1 + count
    if end > len(data):
        raise Asn1Error("truncated long-form length determinant", offset)
    value = int.from_bytes(data[offset + 1 : end], "big")
    if rules is OerRules.CANONICAL and (data[offset + 1] == 0 or value < 0x80):
        raise Asn1Error(
            f"CANONICAL-OER spells a length once: {value} in a {count}-octet long form has a "
            f"shorter spelling (X.696 31.2)",
            offset,
        )
    return value, end


# --- §3.7.11 / §3.7.12 variable-size numbers -------------------------------------------


def _encode_var_signed(value: int) -> bytes:
    """§3.7.11 as a variable-size signed number, in the fewest octets (§31.4).

    The `+ (value < 0)` is the two's-complement asymmetry: each width reaches one further
    negative than positive, so -128 fits one octet while 128 needs two.
    """
    width = ((value + (value < 0)).bit_length() // 8) + 1
    return value.to_bytes(width, "big", signed=True)


def _encode_var_unsigned(value: int) -> bytes:
    """§3.7.12 as a variable-size unsigned number, in the fewest octets (§31.4)."""
    if value < 0:
        raise Asn1Error(f"unsigned number cannot be negative: {value}")
    return value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big")


def _require_fewest(data: bytes, start: int, end: int, signed: bool, what: str) -> None:
    """§31.4 under CANONICAL-OER: a variable-size number in the fewest octets, as the two
    encoders above write it. An unsigned number's first octet is zero only when it is the
    number's one octet; a signed number's first octet is redundant when it is all sign bits
    and the next octet's top bit repeats them (`P_oer_get_uvar` / `P_oer_get_svar`, the
    generated codecs' readers, refuse exactly these)."""
    if end - start < 2:
        return
    first, second = data[start], data[start + 1]
    if signed:
        redundant = (first == 0x00 and not second & 0x80) or (first == 0xFF and second & 0x80)
    else:
        redundant = first == 0x00
    if redundant:
        raise Asn1Error(
            f"CANONICAL-OER spells {what} in the fewest octets; the leading octet "
            f"{first:#04x} is redundant (X.696 31.4)",
            start,
        )


# --- §8.7 tag encoding (CHOICE alternatives only) --------------------------------------


def encode_tag(tag: Tag) -> bytes:
    """§8.7.2. Bits 8-7 are the class; the number goes in bits 6-1 when it is < 63,
    otherwise those bits are all ones and the number follows base-128, big-endian."""
    lead = int(tag.cls) << 6
    if tag.number < 63:  # §8.7.2.2
        return bytes([lead | tag.number])
    return bytes([lead | 0x3F]) + tag_groups(tag.number)  # §8.7.2.3


def decode_tag(data: bytes, offset: int) -> tuple[Tag, int]:
    """The inverse of `encode_tag`, and the same on both rules: §8.7.2 gives a tag one spelling, not
    an encoder's option that clause 31 takes away. A number below 63 is in the first octet
    (§8.7.2.2), so the long form of one is malformed, and so is a long form whose first group is
    all zeros (§8.7.2.3 c)."""
    if offset >= len(data):
        raise Asn1Error("truncated tag", offset)
    first = data[offset]
    cls = TagClass(first >> 6)
    if (first & 0x3F) != 0x3F:  # §8.7.2.2
        return Tag(cls, first & 0x3F), offset + 1
    number, cursor = 0, offset + 1  # §8.7.2.3
    while True:
        if cursor >= len(data):
            raise Asn1Error("truncated high-tag-number form", offset)
        octet = data[cursor]
        cursor += 1
        if octet == 0x80 and not number:
            raise Asn1Error("a tag number begins with a group of zeros (X.696 8.7.2.3 c)", offset)
        number = (number << 7) | (octet & 0x7F)
        if number > MAX_TAG_NUMBER:
            raise Asn1Error("tag number exceeds the 32-bit decode bound", offset)
        if not octet & 0x80:
            break
    if number < 63:
        raise Asn1Error(
            f"tag number {number} is in the long form, and one below 63 is in the first octet "
            f"(X.696 8.7.2.2)",
            offset,
        )
    return Tag(cls, number), cursor


# --- the primitive types ----------------------------------------------------------------

#: X.696 §27.1 — the known-multiplier character string types. Their per-character octet
#: count is fixed, which is what lets a *size-constrained* one drop its length
#: determinant (§27.2). UTF8String is deliberately absent: a character costs 1..4 octets,
#: so its length is never implied by the character count.
#: The one encoding of NOT-A-NUMBER in the IEEE 754 forms of §12.2 and §12.3 that the encoder writes
#: and CANONICAL-OER reads: the quiet NaN with no payload. BASIC-OER reads each of the others too.
_IEEE_NAN = {4: bytes.fromhex("7fc00000"), 8: bytes.fromhex("7ff8000000000000")}

_KNOWN_MULTIPLIER = frozenset(
    {
        Universal.IA5_STRING,
        Universal.VISIBLE_STRING,
        Universal.PRINTABLE_STRING,
        Universal.NUMERIC_STRING,
        Universal.BMP_STRING,
        Universal.UNIVERSAL_STRING,
    }
)

_STRING_UNIVERSALS = _KNOWN_MULTIPLIER | {
    Universal.UTF8_STRING,
    Universal.TELETEX_STRING,
    Universal.VIDEOTEX_STRING,
    Universal.GRAPHIC_STRING,
    Universal.GENERAL_STRING,
    Universal.OBJECT_DESCRIPTOR,
}


def _integer_form(kind) -> tuple[int | None, bool]:
    """§10.3 / §10.4: the fixed word width an integer's constraint selects, and its sign.

    Returns `(None, signed)` for the length-prefixed variable-size cases §10.3 e) and
    §10.4 e). The split between the two clauses is whether a lower bound EXISTS and is
    non-negative -- not whether the bounds happen to be small -- so a type with no lower
    bound is signed however tight its upper bound is.
    """
    low, high = effective_value_constraint(getattr(kind, "constraint", None))
    if low is not None and low >= 0:  # §10.2 a) -> §10.3, unsigned
        if high is None:
            return None, False
        for width, limit in ((1, 0xFF), (2, 0xFFFF), (4, 0xFFFFFFFF), (8, 0xFFFFFFFFFFFFFFFF)):
            if high <= limit:
                return width, False
        return None, False  # §10.3 e)
    # §10.2 b) -> §10.4, signed. Both bounds must be present and inside the word.
    if low is None or high is None:
        return None, True
    for width in (1, 2, 4, 8):
        bits = width * 8
        if -(1 << (bits - 1)) <= low and high <= (1 << (bits - 1)) - 1:
            return width, True
    return None, True  # §10.4 e)


def _value_violation(kind, value: int) -> str | None:
    """Why `value` is outside the constraint its OER encoding is shaped by, or None: an
    INTEGER's effective value constraint (X.696 10, extensible ones excluded as 10.1 has them)
    and a non-extensible ENUMERATED's enumerators (11). OER's encoder wrote 21 as `INTEGER
    (10..20)` and its decoders read 1001 as `INTEGER (0..1000)` -- values PER refuses on both
    sides, and octets no OER encoder of a value of the type writes."""
    if kind.universal == Universal.INTEGER:
        low, high = effective_value_constraint(getattr(kind, "constraint", None))
        if (low is not None and value < low) or (high is not None and value > high):
            return (
                f"{kind.name}: {value_shown(value)} is outside {low}..{high}, the constraint its OER "
                f"encoding is shaped by (X.696 10.3/10.4)"
            )
    elif kind.universal == Universal.ENUMERATED:
        return enumerator_violation(kind, value)
    return None


def _held(kind, value: int, offset: int) -> int:
    """A decoded INTEGER or ENUMERATED, held to `_value_violation` as the encoder holds it."""
    problem = _value_violation(kind, value)
    if problem:
        raise Asn1Error(problem, offset)
    return value


def _fixed_size(kind) -> int | None:
    """The single length a SIZE constraint fixes, or None when it does not fix one.

    §13.2, §14.1 and §27.2 all turn on the SAME condition: the effective size
    constraint's lower and upper bounds being *identical*. A range is not enough -- only
    an exact length lets the decoder find the end of the field without a determinant.
    """
    low, high = effective_size_constraint(getattr(kind, "constraint", None))
    if low is not None and low == high:
        return low
    return None


def _string_octets(universal: int, value: str) -> bytes:
    """§27.4 — the octets that encode a character string value of this type."""
    from .values import encode_string

    return encode_string(universal, value)


def _encode_primitive(kind: Primitive, value, rules: OerRules) -> bytes:
    universal = kind.universal

    if universal == Universal.BOOLEAN:  # §9
        if not isinstance(value, bool):
            raise Asn1Error(f"{kind.name}: expected bool, got {type(value).__name__}")
        return b"\xff" if value else b"\x00"  # §31.3: TRUE is 255

    if universal == Universal.INTEGER:  # §10
        if isinstance(value, bool) or not isinstance(value, int):
            raise Asn1Error(f"{kind.name}: expected int, got {type(value).__name__}")
        problem = _value_violation(kind, value)
        if problem:
            raise Asn1Error(problem)
        width, signed = _integer_form(kind)
        if width is None:  # §10.3 e) / §10.4 e)
            octets = _encode_var_signed(value) if signed else _encode_var_unsigned(value)
            return encode_length(len(octets)) + octets
        try:
            return value.to_bytes(width, "big", signed=signed)
        except OverflowError:
            raise Asn1Error(
                f"{kind.name}: {value_shown(value)} does not fit the {width}-octet "
                f"{'signed' if signed else 'unsigned'} word its constraint selected "
                f"(X.696 10.3/10.4)"
            ) from None

    if universal == Universal.ENUMERATED:  # §11
        if isinstance(value, bool) or not isinstance(value, int):
            raise Asn1Error(f"{kind.name}: expected int, got {type(value).__name__}")
        problem = _value_violation(kind, value)
        if problem:
            raise Asn1Error(problem)
        if 0 <= value < 0x80:  # §11.3 / §31.5 short form
            return bytes([value])
        octets = _encode_var_signed(value)  # §11.4 long form: SIGNED
        if len(octets) > 0x7F:
            raise Asn1Error("enumerated value needs more than 127 octets (X.696 11.4)")
        return bytes([0x80 | len(octets)]) + octets

    if universal == Universal.NULL:  # §15
        require_null(value, kind.name)
        return b""

    if isinstance(value, Contained):  # a string's contents (X.682 11.4)
        value = string_octets(kind, value, _CARRIERS[rules])

    if universal == Universal.OCTET_STRING:  # §14
        if not isinstance(value, (bytes, bytearray)):
            raise Asn1Error(f"{kind.name}: expected bytes, got {type(value).__name__}")
        fixed = _fixed_size(kind)
        if fixed is not None:  # §14.1: no length determinant
            if len(value) != fixed:
                raise Asn1Error(
                    f"{kind.name}: SIZE ({fixed}) requires exactly {fixed} octets, got "
                    f"{len(value)} (X.696 14.1)"
                )
            return bytes(value)
        return encode_length(len(value)) + bytes(value)  # §14.2

    if universal in CONTENTS_CODECS:  # §21 to §24: a length, then BER's contents octets
        octets = contents_octets(universal, value, kind.name)
        return encode_length(len(octets)) + octets

    if universal in _STRING_UNIVERSALS:  # §27
        if not isinstance(value, str):
            raise Asn1Error(f"{kind.name}: expected str, got {type(value).__name__}")
        octets = _string_octets(universal, value)
        # §27.2 drops the length determinant only for a KNOWN-MULTIPLIER type whose
        # effective size constraint is a single value: only then does the character count
        # fix the octet count. UTF8String never qualifies (§27.1) -- a character costs
        # 1..4 octets there, so its length is never implied.
        if universal in _KNOWN_MULTIPLIER and _fixed_size(kind) is not None:
            fixed = _fixed_size(kind)
            if len(value) != fixed:
                raise Asn1Error(
                    f"{kind.name}: SIZE ({fixed}) requires exactly {fixed} characters, "
                    f"got {len(value)} (X.696 27.2)"
                )
            return octets
        return encode_length(len(octets)) + octets  # §27.3

    if universal == Universal.BIT_STRING:  # §13
        return _encode_bitstring(kind, value)

    if universal == Universal.REAL:  # §12
        from .values import encode_real, real_violation

        problem = real_violation(value) or real_violation_of(kind.constraint, value)
        if problem:
            raise Asn1Error(f"{kind.name}: {problem}")
        width = ieee_width(kind.constraint)
        if width is not None:  # §12.2, §12.3: IEEE 754 binary32 or binary64, network order
            if value != value:
                return _IEEE_NAN[width]
            return _struct.pack(">f" if width == 4 else ">d", value)
        octets = encode_real(value)  # §12.4: DER's contents octets after a length determinant
        return encode_length(len(octets)) + octets

    if universal in (
        Universal.UTC_TIME,
        Universal.GENERALIZED_TIME,
    ):  # §27, by X.680 §46.3 and §47.3
        # X.680 §46.1/§47.1 define both as `[UNIVERSAL n] IMPLICIT VisibleString`, so OER
        # carries the VisibleString octets after a length determinant; CANONICAL-OER holds
        # them to X.690 §11.7/§11.8's spelling (X.696 §31's canonical rules), BASIC-OER to
        # X.680's syntax.
        return _encode_time(kind, value, rules)

    if universal in OER_TIMES.types:  # §29.1.2 to §29.1.5
        if not isinstance(value, str):
            raise Asn1Error(f"{kind.name}: expected str, got {type(value).__name__}")
        fields = OER_TIMES.components(universal, value)
        return encode_value(OER_TIMES.types[universal], fields, rules=rules)

    if universal == Universal.TIME:  # §29.1.1: the rows its property settings choose
        raise Asn1Error(time_violation(universal, value))
    raise Asn1Error(f"OER: no encoding for universal type {universal}")


def _sent_bits(kind: Primitive, value):
    """A value of named bits in as many bits as OER sends it in: the fewest that hold it, and no fewer than the
    effective size constraint has (§13.2.4, §31.6). That one is a range (§8.2.8) and knows nothing of a SIZE with a
    marker (§8.2.2 g); PER's is a set of sizes. Three bits of a type with `SIZE (2 | 5)` are three here and five
    there, and one bit under `SIZE (8, ...)` is one here."""
    if not kind.named_bits:
        return value
    least, _ = effective_size_constraint(kind.constraint)
    short = trimmed_bits(value)
    return widened_bits(short, max(least or 0, short.bit_length))


def _encode_bitstring(kind: Primitive, value) -> bytes:
    """X.696 §13. A fixed size (the effective size constraint a single value) is the bits
    padded with zero bits to an octet boundary and nothing else (§13.2); any other is a
    length determinant counting the octets that follow, an initial octet holding the number
    of unused bits (0..7), and the bits (§13.3), as X.690 §8.6.2 lays them out."""
    from .values import BitString

    if not isinstance(value, BitString):
        raise Asn1Error(f"{kind.name}: expected BitString, got {type(value).__name__}")
    if padding_set(value):
        raise Asn1Error(f"{kind.name}: a padding bit is set (X.696 13.2.2, 13.3.3)")
    value = _sent_bits(kind, settled_bits(kind, value))  # X.680 22.7
    octets = bytes(value.octets)
    fixed = _fixed_size(kind)
    if fixed is not None:
        if value.bit_length != fixed:
            raise Asn1Error(
                f"{kind.name}: SIZE ({fixed}) requires exactly {fixed} bits, got "
                f"{value.bit_length} (X.696 13.2)"
            )
        return octets
    return encode_length(len(octets) + 1) + bytes([value.unused]) + octets


def _encode_time(kind: Primitive, value, rules: OerRules) -> bytes:
    from .values import (
        decode_generalizedtime,
        decode_utctime,
        encode_generalizedtime,
        encode_utctime,
    )

    if not isinstance(value, str):
        raise Asn1Error(f"{kind.name}: expected str, got {type(value).__name__}")
    utc = kind.universal == Universal.UTC_TIME
    if rules is OerRules.CANONICAL:
        octets = encode_utctime(value) if utc else encode_generalizedtime(value)
    else:
        try:
            octets = value.encode("ascii")
        except UnicodeEncodeError:
            raise Asn1Error(f"{kind.name}: {value!r} is not ASCII") from None
        (decode_utctime if utc else decode_generalizedtime)(octets)  # X.680 syntax
    return encode_length(len(octets)) + octets


def _decode_primitive(
    kind: Primitive, data: bytes, offset: int, rules: OerRules
) -> tuple[object, int]:
    universal = kind.universal

    if universal == Universal.BOOLEAN:  # §9
        if offset >= len(data):
            raise Asn1Error("truncated BOOLEAN", offset)
        octet = data[offset]
        if rules is OerRules.CANONICAL and octet not in (0x00, 0xFF):
            raise Asn1Error(
                f"CANONICAL-OER BOOLEAN must be 0 or 255, got {octet} (X.696 31.3)", offset
            )
        return octet != 0, offset + 1  # §9: any non-zero is TRUE

    if universal == Universal.INTEGER:  # §10
        width, signed = _integer_form(kind)
        if width is not None:
            end = offset + width
            if end > len(data):
                raise Asn1Error("truncated fixed-width INTEGER", offset)
            return _held(kind, int.from_bytes(data[offset:end], "big", signed=signed), offset), end
        length, cursor = decode_length(data, offset, rules)
        end = cursor + length
        if length == 0 or end > len(data):
            raise Asn1Error("truncated INTEGER", offset)
        if rules is OerRules.CANONICAL:
            _require_fewest(data, cursor, end, signed, "a variable-size INTEGER")
        return _held(kind, int.from_bytes(data[cursor:end], "big", signed=signed), offset), end

    if universal == Universal.ENUMERATED:  # §11
        if offset >= len(data):
            raise Asn1Error("truncated ENUMERATED", offset)
        first = data[offset]
        if not first & 0x80:  # §11.3 short form
            return _held(kind, first, offset), offset + 1
        count = first & 0x7F
        end = offset + 1 + count
        if count == 0 or end > len(data):
            raise Asn1Error("truncated ENUMERATED long form", offset)
        value = int.from_bytes(data[offset + 1 : end], "big", signed=True)
        if rules is OerRules.CANONICAL:
            # §11.4's long form carries a SIGNED variable-size number, so §31.4 holds it to
            # the fewest octets -- and a value the short form carries (§11.3) is not spelled
            # long at all.
            if 0 <= value < 0x80:
                raise Asn1Error(
                    f"CANONICAL-OER spells ENUMERATED {value} in the short form (X.696 11.3)",
                    offset,
                )
            _require_fewest(data, offset + 1, end, True, "an ENUMERATED long form")
        return _held(kind, value, offset), end

    if universal == Universal.NULL:  # §15
        return NULL, offset

    if universal == Universal.OCTET_STRING:  # §14
        fixed = _fixed_size(kind)
        if fixed is not None:  # §14.1
            end = offset + fixed
            if end > len(data):
                raise Asn1Error("truncated fixed-size OCTET STRING", offset)
            return data[offset:end], end
        length, cursor = decode_length(data, offset, rules)
        end = cursor + length
        if end > len(data):
            raise Asn1Error("truncated OCTET STRING", offset)
        return data[cursor:end], end

    if universal in CONTENTS_CODECS:  # §21 to §24
        length, cursor = decode_length(data, offset, rules)
        end = cursor + length
        if end > len(data):
            raise Asn1Error(f"truncated {kind.name}", offset)
        return contents_value(universal, data[cursor:end]), end

    if universal in _STRING_UNIVERSALS:  # §27.3
        # Reuse X.690's string decoder rather than a second copy of the repertoire and
        # width rules: X.696 §27.4 defines the octets by reference to the same character
        # abstract syntaxes, so the octets->str step is identical and only the framing
        # differs. Wrapping them in a primitive TLV is what lets the one implementation
        # serve both rails.
        from .tlv import Tlv
        from .values import decode_string

        fixed = _fixed_size(kind)
        if universal in _KNOWN_MULTIPLIER and fixed is not None:  # §27.2
            width = {Universal.BMP_STRING: 2, Universal.UNIVERSAL_STRING: 4}.get(universal, 1)
            end = offset + fixed * width
            if end > len(data):
                raise Asn1Error(f"truncated fixed-size {kind.name}", offset)
            return decode_string(Tlv(Tag(TagClass.UNIVERSAL, universal), data[offset:end])), end
        length, cursor = decode_length(data, offset, rules)
        end = cursor + length
        if end > len(data):
            raise Asn1Error(f"truncated {kind.name}", offset)
        return decode_string(Tlv(Tag(TagClass.UNIVERSAL, universal), data[cursor:end])), end

    if universal == Universal.BIT_STRING:  # §13
        return _decode_bitstring(kind, data, offset, rules)

    if universal == Universal.REAL:  # §12
        from .values import decode_real

        width = ieee_width(kind.constraint)
        if width is not None:  # §12.2, §12.3
            end = offset + width
            if end > len(data):
                raise Asn1Error("truncated REAL", offset)
            octets = data[offset:end]
            value = _struct.unpack(">f" if width == 4 else ">d", octets)[0]
            if value != value and rules is OerRules.CANONICAL and octets != _IEEE_NAN[width]:
                raise Asn1Error(
                    f"{kind.name}: NOT-A-NUMBER is one value, and CANONICAL-OER has one encoding for "
                    f"it: {_IEEE_NAN[width].hex()}, not {octets.hex()} (X.696 31.1 NOTE)",
                    offset,
                )
            problem = real_violation_of(kind.constraint, value)
            if problem:
                raise Asn1Error(f"{kind.name}: {problem}", offset)
            return value, end
        length, cursor = decode_length(data, offset, rules)
        end = cursor + length
        if end > len(data):
            raise Asn1Error("truncated REAL", offset)
        # §12.4 sends DER's contents octets on both rules, BASIC included: X.690 §11.3's one
        # spelling of a value, so a second spelling is malformed rather than BASIC's choice.
        if not real_spelling_held(kind.constraint, data[cursor:end]):
            raise Asn1Error(
                f"{kind.name}: a base-2 value is spelt in the binary form only (X.690 11.3.1)",
                offset,
            )
        value = decode_real(data[cursor:end], der=True)
        problem = real_violation_of(kind.constraint, value)
        if problem:
            raise Asn1Error(f"{kind.name}: {problem}", offset)
        return value, end

    if universal in (Universal.UTC_TIME, Universal.GENERALIZED_TIME):
        from .values import decode_generalizedtime, decode_utctime

        length, cursor = decode_length(data, offset, rules)
        end = cursor + length
        if end > len(data):
            raise Asn1Error(f"truncated {kind.name}", offset)
        read = decode_utctime if universal == Universal.UTC_TIME else decode_generalizedtime
        return read(data[cursor:end], der=rules is OerRules.CANONICAL), end

    if universal in OER_TIMES.types:  # §29.1.2 to §29.1.5
        fields, end = _decode_value(OER_TIMES.types[universal], data, offset, rules)
        return OER_TIMES.text(universal, fields), end

    if universal == Universal.TIME:
        raise Asn1Error(time_violation(universal, ""))
    raise Asn1Error(f"OER: no decoding for universal type {universal}")


def _decode_bitstring(kind: Primitive, data: bytes, offset: int, rules: OerRules):
    """X.696 §13, the decoding counterpart. On both rules an unused bit is zero (§13.2.2, §13.3.3:
    clause 31 does not list it among BASIC's options, as it lists the trailing 0 bits of a
    NamedBitList), and an initial octet that claims unused bits past an empty body, or more than
    seven, is malformed."""
    from .values import BitString

    fixed = _fixed_size(kind)
    if fixed is not None:
        count = (fixed + 7) // 8
        end = offset + count
        if end > len(data):
            raise Asn1Error("truncated fixed-size BIT STRING", offset)
        value = BitString(bytes(data[offset:end]), count * 8 - fixed)
        if padding_set(value):
            raise Asn1Error("an unused bit of a BIT STRING is set (X.696 13.2.2)", offset)
        return settled_bits(kind, value), end  # one size, so one form
    length, cursor = decode_length(data, offset, rules)
    end = cursor + length
    if length == 0 or end > len(data):
        raise Asn1Error("truncated BIT STRING", offset)
    unused = data[cursor]
    body = data[cursor + 1 : end]
    if unused > 7 or (not body and unused):
        raise Asn1Error(
            f"BIT STRING initial octet {unused} is not a count of unused bits (X.696 13.3.2)",
            offset,
        )
    value = BitString(bytes(body), unused)
    if padding_set(value):
        raise Asn1Error("an unused bit of a BIT STRING is set (X.696 13.3.3)", offset)
    low, high = effective_size_constraint(getattr(kind, "constraint", None))
    if (low is not None and value.bit_length < low) or (
        high is not None and value.bit_length > high
    ):
        raise Asn1Error(
            f"{kind.name}: {value.bit_length} bits is outside its SIZE (X.696 13.3)", offset
        )
    if rules is OerRules.CANONICAL and _sent_bits(kind, value) != value:
        raise Asn1Error(
            f"{kind.name}: {value.bit_length} bits, and CANONICAL-OER carries the value of a BIT STRING with a "
            f"NamedBitList in {_sent_bits(kind, value).bit_length} (X.696 31.6)",
            offset,
        )
    return settled_bits(kind, value), end


# --- §16 / §18 SEQUENCE and SET ---------------------------------------------------------


def _supplied(comp: Component, value: dict) -> bool:
    """Whether a component's encoding is present, of a `comparable` value. §31.9's DEFAULT rule applies on both rule
    sets here, as it always has on this rail's encoder (COER out); a version bracket is
    present when any of its members is (X.696 16.5, as X.691 19.9 says it for PER)."""
    if comp.group is not None:
        return any(_supplied(member, value) for member in comp.group)
    if comp.name not in value:
        return False
    return not holds_default(comp, value[comp.name])


def _bits_to_octets(bits: list[int]) -> bytes:
    padded = bits + [0] * (-len(bits) % 8)
    return bytes(
        int("".join(str(b) for b in padded[i : i + 8]), 2) for i in range(0, len(padded), 8)
    )


def _addition_value(comp: Component, value: dict):
    # A version bracket's members live FLAT in the parent value (as on the PER rail), and the
    # bracket is encoded as a SEQUENCE of them; a plain addition is its own value.
    if comp.group is not None:
        return {m.name: value[m.name] for m in comp.group if m.name in value}
    return value[comp.name]


def _decode_whole(kind, octets: bytes, rules: OerRules):
    """`octets` as exactly one OER encoding of `kind`, as an open type holds it (X.696 30)."""
    value, used = _decode_value(kind, octets, 0, rules)
    if used != len(octets):
        raise Asn1Error(f"{len(octets) - used} octet(s) after an open type's value (X.696 30)")
    return value


def _encode_fields(kind, value: dict, rules: OerRules) -> bytes:
    """§16 (§18 for SET): the preamble, the root components, then the extension additions.

    **The extension bit is the preamble's FIRST bit.** §16.2.2: when the type has an extension
    marker the preamble begins with a bit saying whether any extension addition is present,
    and the root presence bitmap follows it. This rail used to write the bitmap alone,
    reasoning that "this type model has no extension markers" -- true when it was written,
    false once `Sequence.extensible` existed. From then on `SEQUENCE { a INTEGER (0..255)
    OPTIONAL, ... }` with `a` present encoded as `80 ..` where X.696 spells it `40 ..`, a
    well-formed document a conforming peer reads as an extension addition being present. The
    PER rail had the bit all along (X.691 §19.1), which is what made the omission visible.
    """
    root, additions = split_root(kind)
    unknown = unknown_components(flat_components(root + additions), value)
    if unknown:
        raise Asn1Error(f"{kind.name}: unknown component(s) {unknown}")
    rule = _CARRIERS[rules]
    value = comparable(kind, value, rule)
    violation = additions_violation(kind, value)
    violation = violation or external_violation(kind, value, rule)
    if violation:
        raise Asn1Error(violation)

    flags = [1 if _supplied(comp, value) else 0 for comp in additions]
    present_additions = [comp for comp, here in zip(additions, flags) if here]
    if present_additions and not kind.extensible:  # pragma: no cover - the lowering guards it
        raise Asn1Error(f"{kind.name}: extension additions on a non-extensible type")

    bits: list[int] = []
    if kind.extensible:  # §16.2.2
        bits.append(1 if present_additions else 0)
    body = bytearray()
    for comp in root:
        if comp.name not in value:
            if not (comp.optional or comp.has_default):
                raise Asn1Error(f"{kind.name}: component {comp.name!r} is mandatory")
            bits.append(0)
            continue
        if comp.optional or comp.has_default:  # §16.2.3: one bit per OPTIONAL/DEFAULT root
            # §31.9: a DEFAULT component is encoded as ABSENT when it equals its default.
            here = _supplied(comp, value)
            bits.append(1 if here else 0)
            if not here:
                continue
        body += encode_value(comp.type, value[comp.name], rules=rules)

    # §16.2.4: no bits, no preamble; otherwise zero-padded to whole octets.
    out = (_bits_to_octets(bits) if bits else b"") + bytes(body)
    if not present_additions:
        return out
    # §16.4: the extension addition presence bitmap, encoded as a variable-size BIT STRING
    # (§16.4.1: a length determinant over the initial octet and the bitmap, the initial octet
    # counting the unused trailing bits). It has one bit per addition IN THE TYPE, so a
    # decoder of an older version knows how many open types follow.
    bitmap = _bits_to_octets(flags)
    out += encode_length(1 + len(bitmap)) + bytes([(-len(flags)) % 8]) + bitmap
    for comp in present_additions:  # §16.5: each present addition as an open type (§30)
        inner = encode_value(comp.type, _addition_value(comp, value), rules=rules)
        out += encode_length(len(inner)) + inner
    return out


def _decode_open_type(data: bytes, offset: int, what: str, rules: OerRules) -> tuple[bytes, int]:
    """§30: a length determinant and that many octets, returned for a nested decode."""
    length, cursor = decode_length(data, offset, rules)
    end = cursor + length
    if end > len(data):
        raise Asn1Error(f"{what}: truncated open type (X.696 30)", offset)
    return data[cursor:end], end


def _decode_fields(kind, data: bytes, offset: int, rules: OerRules) -> tuple[dict, int]:
    rule = _CARRIERS[rules]
    there: dict[str, bytes] | None = {} if rules is OerRules.CANONICAL else None
    out, cursor, later = _decode_components(kind, data, offset, rules, there)
    violation = additions_violation(kind, out, later, rule)
    violation = violation or external_violation(kind, out, rule)
    if violation:
        raise Asn1Error(violation, cursor)
    # §31.9: under CANONICAL-OER "each component that is marked DEFAULT shall be encoded as absent if
    # its value is identical to the default value". The encoder has always obeyed it; the decoder did
    # not, so `80 01 01 01 07` and `00 01 07` both decoded to the same abstract value under the
    # CANONICAL rules. A canonical encoding that admits two spellings of one value is not canonical,
    # and BCIR digests these octets. BASIC-OER keeps accepting it -- §31 is a clause-31 restriction,
    # not a clause-16 one.
    return opened(kind, out, rule, there, offset), cursor


def _decode_components(
    kind, data: bytes, offset: int, rules: OerRules, there: dict[str, bytes] | None
) -> tuple[dict, int, bool]:
    """The components of a SEQUENCE or SET, or the members of a version bracket, which is a SEQUENCE of
    them (§16.5): the octets of an open type as they are, for the components around it say what they are.
    Whether a later version's addition was there comes last. `there`, under CANONICAL-OER, is given the
    encoding of each component with a DEFAULT that was."""
    root, additions = split_root(kind)
    optional = [c for c in root if c.optional or c.has_default]
    width_bits = len(optional) + (1 if kind.extensible else 0)
    cursor = offset
    flags: dict[str, bool] = {c.name: True for c in root}
    extended = False
    if width_bits:
        width = (width_bits + 7) // 8
        if cursor + width > len(data):
            raise Asn1Error(f"{kind.name}: truncated preamble (X.696 16.2)", offset)
        bits = "".join(f"{octet:08b}" for octet in data[cursor : cursor + width])
        at = 0
        if kind.extensible:  # §16.2.2: the extension bit leads
            extended = bits[0] == "1"
            at = 1
        for comp in optional:
            flags[comp.name] = bits[at] == "1"
            at += 1
        # §16.2.4 on both rules: "all the unused bits shall be set to 0" is a rule of the encoding,
        # not one of the options clause 31 takes from a BASIC-OER sender.
        if "1" in bits[width_bits:]:
            raise Asn1Error(f"{kind.name}: an unused preamble bit is set (X.696 16.2.4)", offset)
        cursor += width

    out: dict[str, object] = {}
    for comp in root:
        if flags[comp.name]:
            start = cursor
            out[comp.name], cursor = _decode_value(comp.type, data, cursor, rules)
            if there is not None and comp.has_default:
                there[comp.name] = data[start:cursor]
        elif comp.has_default:
            out[comp.name] = comp.default  # absent MEANS the default

    later = False  # an addition of a later version was passed over
    if extended:
        # §16.4: the presence bitmap of the additions, as a variable-size BIT STRING.
        bitmap, cursor = _decode_open_type(data, cursor, f"{kind.name} addition bitmap", rules)
        if not bitmap or bitmap[0] > 7 or (len(bitmap) == 1 and bitmap[0]):
            raise Asn1Error(
                f"{kind.name}: malformed extension addition presence bitmap (X.696 16.4)",
                cursor,
            )
        count = (len(bitmap) - 1) * 8 - bitmap[0]
        if bitmap[-1] & ((1 << bitmap[0]) - 1):  # on both rules, as the preamble's
            raise Asn1Error(
                f"{kind.name}: an unused bit of the addition bitmap is set (X.696 16.4.3)", cursor
            )
        present = [
            index for index in range(count) if bitmap[1 + index // 8] & (0x80 >> (index % 8))
        ]
        if not present:
            # The extension bit said an addition is present and the bitmap names none: two
            # spellings of "no additions", and §16.2.2 sets the bit only when one is there.
            raise Asn1Error(
                f"{kind.name}: the extension bit is set but the addition bitmap is empty "
                f"(X.696 16.2.2)",
                cursor,
            )
        for index in present:  # §16.5: each one an open type
            octets, cursor = _decode_open_type(data, cursor, f"{kind.name} addition {index}", rules)
            if index >= len(additions):
                # A peer built against a NEWER version sent an addition this type does not
                # know. The open type's length is precisely what makes that recoverable: the
                # octets are skipped, not misparsed (the PER rail's posture, X.691 19.9).
                later = True
                continue
            comp = additions[index]
            if comp.group is not None:
                members, used, _later = _decode_components(comp.type, octets, 0, rules, there)
            else:
                item, used = _decode_value(comp.type, octets, 0, rules)
                members = {comp.name: item}
            if used != len(octets):
                raise Asn1Error(
                    f"{kind.name}: {len(octets) - used} octet(s) after addition "
                    f"{comp.name!r} inside its open type (X.696 16.5)",
                    cursor,
                )
            if there is None:
                pass
            elif comp.group is None:
                if comp.has_default:
                    there[comp.name] = octets
            elif not any(
                member.name in there or (member.name in members and not member.has_default)
                for member in comp.group
            ):
                # The encoder leaves out a version bracket whose members are all absent or at their
                # DEFAULTs (`_supplied`), so one sent with none of them is a second spelling of the
                # value without it. A member sent at its DEFAULT is refused with the root's (`opened`).
                raise Asn1Error(
                    f"{kind.name}: version bracket [[{', '.join(m.name for m in comp.group)}]] is "
                    f"present with every member absent or at its DEFAULT; CANONICAL-OER encodes it "
                    f"as absent (X.696 16.5, 31.9)",
                    cursor,
                )
            out.update(members)  # a version bracket's are flat
    for name, default in addition_defaults(additions):
        out.setdefault(name, default)
    return out, cursor, later


# --- §20 CHOICE -------------------------------------------------------------------------


def _outermost_tag(alt: Component, value) -> Tag:
    """§20.1: the tag that says a CHOICE holds `value` in its alternative `alt`. An untagged CHOICE
    has none of its own: its outermost tag is that of ITS chosen alternative, so the tag "will
    appear more than once in the encoding" (NOTE 3), here and where the inner CHOICE begins."""
    tag = alt.outer_tag()
    for _ in range(MAX_RECURSION):
        if tag is not None:
            return tag
        kind = resolve(alt.type)
        if not isinstance(kind, Choice):
            break
        name, value = choice_parts(kind, value)
        alt = _alternative(kind, name)
        tag = alt.outer_tag()
    raise Asn1Error(
        f"alternative {alt.name!r} shows no tag for a CHOICE to begin with (X.680 29.3)"
    )


def _alternative(kind: Choice, name: str) -> Component:
    for alt in kind.alternatives:
        if alt.name == name:
            return alt
    raise Asn1Error(f"{kind.name}: {name!r} is not an alternative")


def open_ended(kind: Choice) -> bool:
    """Whether a tag that no alternative of `kind` has can be one a later version added: to `kind`,
    or to an untagged CHOICE that is one of its alternatives (X.680 29.3, 52.7)."""
    return kind.extensible or any(
        alt.outer_tag() is None
        and isinstance(resolve(alt.type), Choice)
        and open_ended(resolve(alt.type))
        for alt in kind.alternatives
    )


def _decode_choice(kind: Choice, data: bytes, offset: int, rules: OerRules):
    """§20: the chosen alternative's outermost tag, then its value -- in an open type when a later
    version may not know it (§20.2)."""
    tag, cursor = decode_tag(data, offset)
    for alt in kind.alternatives:
        if not any(t.cls is tag.cls and t.number == tag.number for t in alt.expected_tags()):
            continue
        octets, start, end = data, cursor, None
        if alt.extension:
            octets, end = _decode_open_type(data, cursor, f"{kind.name}.{alt.name}", rules)
            start = 0
        if alt.outer_tag() is None:  # §20.1 NOTE 3: an untagged CHOICE, which begins with it again
            again, _ = decode_tag(octets, start)
            if (again.cls, again.number) != (tag.cls, tag.number):
                raise Asn1Error(
                    f"{kind.name}: {alt.name!r} is an untagged CHOICE, whose tag is {tag} outside it "
                    f"and {again} inside it; they are one tag (X.696 20.1 NOTE 3)",
                    offset,
                )
        item, cursor = _decode_value(alt.type, octets, start, rules)
        if end is None:
            return (alt.name, item), cursor
        if cursor != len(octets):
            raise Asn1Error(
                f"{kind.name}: {len(octets) - cursor} octet(s) after {alt.name!r} inside its open "
                f"type (X.696 20.2)",
                offset,
            )
        return (alt.name, item), end
    if open_ended(kind):
        # An alternative added by a newer version. Its open type could be skipped, but a CHOICE
        # has exactly one value and this type has no name for it, so the posture is the PER
        # rail's (X.691 23.8): refuse by name rather than invent.
        raise Asn1Error(
            f"{kind.name}: {tag} is an extension alternative unknown to this version (X.696 20.2)",
            offset,
        )
    raise Asn1Error(f"{kind.name}: {tag} matches no alternative (X.696 20.1)", offset)


# --- the public entry points ------------------------------------------------------------


def encode_value(kind: Asn1Type, value, *, rules: OerRules = OerRules.CANONICAL) -> bytes:
    """Encode one value of `kind`. Emits CANONICAL-OER unless told otherwise."""
    if isinstance(kind, Primitive):
        return _encode_primitive(kind, value, rules)

    if isinstance(kind, (SequenceOf, SetOf)):  # §17 / §19
        items = require_items(kind, value)
        encoded = [encode_value(kind.element, item, rules=rules) for item in items]
        if isinstance(kind, SetOf) and rules is OerRules.CANONICAL:
            # §31.8: ascending order as octet strings, the shorter zero-padded for the
            # comparison only -- the padding never appears in the encoding.
            encoded.sort(key=set_of_key)
        # §17.2: the quantity field is a length determinant followed by the COUNT as a
        # variable-size unsigned number -- not a bare count, and not the byte length.
        count = _encode_var_unsigned(len(items))
        return encode_length(len(count)) + count + b"".join(encoded)

    if isinstance(kind, (Sequence, Set)):  # §16 / §18, and §25, §26 and §28's three (`pdv`)
        return _encode_fields(kind, require_components(kind, value), rules)

    if isinstance(kind, OpenType):  # §30
        # An open type is a length determinant then the contained value's encoding. The
        # contained TYPE is unknown here by definition, so the octets pass through
        # unchanged rather than being re-encoded -- re-encoding would require knowing the
        # type, and guessing it is the one thing an open type forbids. A `Contained` value's type
        # is the one its table tells.
        octets = open_octets(kind, value, _CARRIERS[rules])
        return encode_length(len(octets)) + octets

    if isinstance(kind, Choice):  # §20
        chosen, payload = choice_parts(kind, value)
        alt = _alternative(kind, chosen)
        tag = encode_tag(_outermost_tag(alt, payload))
        inner = encode_value(alt.type, payload, rules=rules)
        if alt.extension:
            # §20.2: an extension alternative's value is an OPEN TYPE, so a decoder of an older
            # version can skip what it cannot read. Writing it bare (as this rail did) made the
            # octets after it unreadable to such a decoder.
            return tag + encode_length(len(inner)) + inner
        return tag + inner

    if isinstance(kind, Reference):  # a recursive definition: the shared resolve and bound
        return through("OER", kind, encode_value, kind.resolved(), value, rules=rules)
    raise Asn1Error(f"no OER encoding for {type(kind).__name__}")


def decode_value(
    kind: Asn1Type, data: bytes, offset: int = 0, *, rules: OerRules = OerRules.BASIC
) -> tuple[object, int]:
    """Decode one value of `kind` at `offset`; return (value, next offset).

    The default accepts BASIC-OER, which is the interoperability half of the profile.
    Pass `rules=OerRules.CANONICAL` at a trust boundary that stores or digests what it
    receives, since otherwise a peer picks the digest by picking a spelling.
    """

    def message():
        value, end = _decode_value(kind, data, offset, rules)
        return finished(kind, value, _CARRIERS[rules]), end

    return one_message(message)


def _as_carrier(rules: OerRules) -> Carrier:
    def encode(kind, value) -> bytes:
        return encode_value(kind, value, rules=rules)

    def decode(kind, octets: bytes):
        return in_message(_decode_whole, kind, octets, rules)

    omits = "CANONICAL-OER encodes it as absent (X.696 31.9)" if rules is OerRules.CANONICAL else ""
    return Carrier(f"{rules.name}-OER", encode, decode, omits=omits)


#: How each rule has one value inside another's encoding: an open type's (§30), and what a string
#: contains.
_CARRIERS = {rules: _as_carrier(rules) for rules in OerRules}
#: The two by their object identifiers, as ENCODED BY names one (X.682 11.6).
CARRIERS = {
    BASIC_OER_OID: _CARRIERS[OerRules.BASIC],
    CANONICAL_OER_OID: _CARRIERS[OerRules.CANONICAL],
}


def carrier(rules: OerRules) -> Carrier:
    """How this rule has one value inside another's encoding (`_CARRIERS`)."""
    return _CARRIERS[rules]


def _decode_value(kind: Asn1Type, data: bytes, offset: int, rules: OerRules) -> tuple[object, int]:
    if isinstance(kind, Primitive):
        return _decode_primitive(kind, data, offset, rules)

    if isinstance(kind, (SequenceOf, SetOf)):  # §17 / §19
        width, cursor = decode_length(data, offset, rules)
        end = cursor + width
        if width == 0 or end > len(data):
            raise Asn1Error(f"{kind.name}: truncated quantity field (X.696 17.2)", offset)
        if rules is OerRules.CANONICAL:
            _require_fewest(data, cursor, end, False, f"{kind.name}'s quantity")
        count = elements_to_read(int.from_bytes(data[cursor:end], "big"), len(data) - end)
        cursor = end
        items = []
        previous = None
        for _ in range(count):
            start = cursor
            item, cursor = _decode_value(kind.element, data, cursor, rules)
            if cursor == start:
                empty_element("OER", kind)
            if isinstance(kind, SetOf) and rules is OerRules.CANONICAL:
                # §31.8: the encoder sorts a SET OF's encodings, the shorter zero-padded for
                # the comparison, so any other order is a second spelling of one SET OF value.
                octets = data[start:cursor]
                if previous is not None and set_of_order_break((previous, octets)) is not None:
                    raise Asn1Error(
                        f"{kind.name}: CANONICAL-OER orders a SET OF's elements by their "
                        f"encodings (X.696 31.8)",
                        start,
                    )
                previous = octets
            items.append(item)
        return items, cursor

    if isinstance(kind, (Sequence, Set)):  # §16 / §18, and §25, §26 and §28's three (`pdv`)
        return _decode_fields(kind, data, offset, rules)

    if isinstance(kind, OpenType):  # §30
        return _decode_open_type(data, offset, kind.name, rules)

    if isinstance(kind, Choice):
        return _decode_choice(kind, data, offset, rules)

    if isinstance(kind, Reference):  # a recursive definition: the shared resolve and bound
        return through("OER", kind, _decode_value, kind.resolved(), data, offset, rules)
    raise Asn1Error(f"no OER decoding for {type(kind).__name__}")


def encode_oer(kind: Asn1Type, value, *, rules: OerRules = OerRules.CANONICAL) -> bytes:
    """§8.5.2: the complete encoding of an outermost type."""
    return encode_value(kind, value, rules=rules)


def decode_oer(kind: Asn1Type, data: bytes, *, rules: OerRules = OerRules.BASIC) -> object:
    """Decode a complete encoding. Trailing octets are an error, not ignored — §6.2 says
    the end of an OER encoding is known only from the type, so leftover octets mean the
    sender and this type disagree."""
    value, cursor = decode_value(kind, data, 0, rules=rules)
    if cursor != len(data):
        raise Asn1Error(
            f"{len(data) - cursor} octet(s) remain after a complete OER encoding", cursor
        )
    return value


__all__ = [
    "BASIC_OER_OID",
    "CANONICAL_OER_OID",
    "OerRules",
    "decode_length",
    "decode_oer",
    "decode_tag",
    "decode_value",
    "encode_length",
    "encode_oer",
    "encode_tag",
    "encode_value",
]
