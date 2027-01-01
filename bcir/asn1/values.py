"""Contents octets for every universal type in X.690 clause 8 (02/2021).

One module per concern would scatter the clause; keeping the whole of clause 8 here
means the normative text and the code stay in reading order, and every function names
the subclause it implements. Each type has an `encode_*` producing the contents octets
in the form DER requires, and a `decode_*` accepting every form BER permits — that
asymmetry *is* the "DER out, BER in" contract, and it lives here rather than in the
caller.

Contents octets only: identifier and length octets belong to `tags`/`length`, and the
structural walk to `tlv`. A few types (bitstring, octetstring, character strings) may
arrive constructed, so their decoders take a `Tlv` rather than raw octets.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from ..refusals import MAX_DIGITS as MAX_DECIMAL_DIGITS
from ..refusals import value_shown
from .tags import Asn1Error, Tag, TagClass, Universal
from .tlv import Tlv

# --- 8.2 boolean ------------------------------------------------------------------


def encode_boolean(value: bool) -> bytes:
    """§8.2 + §11.1: TRUE is 0xFF (BER allows any non-zero; DER pins all-ones)."""
    return b"\xff" if value else b"\x00"


def decode_boolean(content: bytes, *, der: bool = False) -> bool:
    """§8.2.1: exactly one contents octet. Under DER, §11.1 pins TRUE to 0xFF."""
    if len(content) != 1:
        raise Asn1Error(
            f"boolean contents must be a single octet (X.690 8.2.1), got {len(content)}"
        )
    octet = content[0]
    if der and octet not in (0x00, 0xFF):
        raise Asn1Error(f"DER boolean TRUE must be 0xFF (X.690 11.1), got 0x{octet:02x}")
    return octet != 0


# --- 8.3 integer, 8.4 enumerated ---------------------------------------------------


def encode_integer(value: int) -> bytes:
    """§8.3.3: two's complement, §8.3.2: in the fewest possible octets.

    The `+ (value < 0)` is load-bearing: two's complement reaches one value further
    negative than positive at each width, so -128 fits one octet while 128 needs two.
    Taking `bit_length()` of the raw negative value overstates the width at exactly
    those boundaries and emits a redundant leading 0xFF, which §8.3.2 a) forbids.
    """
    width = ((value + (value < 0)).bit_length() // 8) + 1
    return value.to_bytes(width, "big", signed=True)


def decode_integer(content: bytes) -> int:
    """§8.3: reject the padded forms §8.3.2 rules out on every rail.

    By §8.3.2 an integer has as few octets as will hold it, which its NOTE spells out —
    it is a BER rule, not a DER-only one, so a padded integer is rejected even in
    permissive mode.
    """
    if not content:
        raise Asn1Error("integer contents must be at least one octet (X.690 8.3.1)")
    if len(content) > 1:
        first, second = content[0], content[1]
        if first == 0x00 and not second & 0x80:
            raise Asn1Error("integer has a redundant leading 0x00 octet (X.690 8.3.2 b)")
        if first == 0xFF and second & 0x80:
            raise Asn1Error("integer has a redundant leading 0xFF octet (X.690 8.3.2 a)")
    return int.from_bytes(content, "big", signed=True)


#: §8.4: an enumerated value is encoded as the integer it is associated with.
encode_enumerated = encode_integer
decode_enumerated = decode_integer


# --- 8.5 real ----------------------------------------------------------------------

#: §8.5.9 special-value contents octets.
REAL_PLUS_INFINITY = 0x40
REAL_MINUS_INFINITY = 0x41
REAL_NOT_A_NUMBER = 0x42
REAL_MINUS_ZERO = 0x43


# A REAL's base is part of its value: a number other than zero is one value in base 2 and another
# in base 10 (X.680 21.5, NOTE 1), and §11.3 gives each its own encoding, §11.3.1 for base 2 and
# §11.3.2 for base 10. So the value model has a type for each: a float is a base-2 value, and a
# Decimal, finite and other than zero, a base-10 one, exactly. Zero
# and the special values have no base, and are floats.


def real_violation(value) -> str | None:
    """Why `value` is no REAL of this model, or None."""
    if isinstance(value, float) or (isinstance(value, Decimal) and value and value.is_finite()):
        return None
    what = value if isinstance(value, Decimal) else type(value).__name__
    return (
        f"a REAL is a float, base 2, zero or a special value, or a Decimal, base 10, finite and "
        f"not zero (X.680 21.5); not {what}"
    )


def real_key(value: float | Decimal) -> str:
    """A REAL value by content, for a structural identity: mantissa, base and exponent in the one
    spelling X.690 11.3 makes of them, zero and the special values by name. Never a host's print
    of a float, which another rail would have to imitate."""
    if isinstance(value, float) and (value == 0.0 or not math.isfinite(value)):
        name = "nan" if value != value else "inf" if value else "0"
        return ("-" if value == value and math.copysign(1.0, value) < 0 else "") + name
    base, parts = (10, base10_parts) if isinstance(value, Decimal) else (2, base2_parts)
    negative, mantissa, exponent = parts(value)
    return f"{'-' * negative}{mantissa}*{base}^{exponent}"


def real_notation(value: float | Decimal) -> str:
    """A REAL value in X.680 21.6's notation, a finite one other than zero as its SequenceValue: one
    spelling for each value, which names its base and is no host's print of a float."""
    key = real_key(value)
    if "*" not in key:
        named = {"inf": "PLUS-INFINITY", "-inf": "MINUS-INFINITY", "nan": "NOT-A-NUMBER"}
        return named.get(key, key)
    mantissa, _, scale = key.partition("*")
    base, _, exponent = scale.partition("^")
    return f"{{mantissa {mantissa}, base {base}, exponent {exponent}}}"


def real_order(value: float | Decimal | int) -> tuple:
    """What a REAL value is compared by (X.680 51.4.2): MINUS-INFINITY is below every number,
    minus zero above the negative ones and below plus zero, PLUS-INFINITY above every number, and
    NOT-A-NUMBER above that. The base decides nothing: 1 in base 2 is beside 1 in base 10."""
    key = (
        "" if isinstance(value, int) and value else real_key(float(value) if value == 0 else value)
    )
    if "*" in key or not key:
        exact = Decimal(value)
        return (1 if exact < 0 else 4), exact
    return {"-inf": 0, "-0": 2, "0": 3, "inf": 5, "nan": 6}[key], Decimal(0)


def base2_parts(value: float) -> tuple[bool, int, int]:
    """A finite, non-zero float's sign, odd mantissa and exponent: §11.3.1's one spelling."""
    fraction, exponent = math.frexp(abs(value))  # 0.5 <= fraction < 1
    mantissa = int(fraction * (1 << 53))
    zeros = (mantissa & -mantissa).bit_length() - 1
    return value < 0, mantissa >> zeros, exponent - 53 + zeros


def base10_parts(value: Decimal) -> tuple[bool, str, int]:
    """A base-10 REAL's sign, mantissa digits and exponent, with neither the first digit nor the
    last a 0: the one spelling §11.3.2.4 makes of the value's many."""
    sign, digits, exponent = value.as_tuple()
    text = "".join(map(str, digits)).lstrip("0")
    if not isinstance(exponent, int) or not text:
        raise Asn1Error(
            f"{value} is no base-10 REAL, which is finite and not zero (X.680 21.5); zero and the "
            f"special values are floats in this model"
        )
    kept = text.rstrip("0")
    return bool(sign), kept, exponent + len(text) - len(kept)


_DECIMAL = re.compile(r"([+-]?)(\d*)(?:\.(\d*))?(?:[eE]([+-]?)(\d+))?", re.ASCII)
#: The furthest from zero a base-10 REAL's exponent lies here, its mantissa an integer whose last
#: digit is not 0. `Decimal` stops at 10^18, counted from the mantissa's first digit.
MAX_REAL_EXPONENT = 10**17


def base10_value(text: str) -> Decimal | float:
    """The REAL that `text`, a decimal number, writes in base 10: a Decimal in the form of
    `base10_parts`, or a zero, which has no base, as the float it is."""
    sign, whole, fraction, below, tens = _DECIMAL.fullmatch(text).groups(default="")
    digits = (whole + fraction).lstrip("0")
    if not digits:
        return -0.0 if sign == "-" else 0.0
    kept, tens = digits.rstrip("0"), tens.lstrip("0")
    exponent = 0
    if len(tens) <= 18:  # `int` of a peer's digits, once they are known to be few
        exponent = (-1 if below == "-" else 1) * int(tens or 0)
        exponent += len(digits) - len(kept) - len(fraction)
    if len(tens) > 18 or abs(exponent) > MAX_REAL_EXPONENT:
        raise Asn1Error(
            f"the exponent of the base-10 REAL {text!a:.60} is past the range this model holds"
        )
    return Decimal((int(sign == "-"), tuple(map(int, kept)), exponent))


def binary64(text: str) -> float:
    """The binary64 nearest `text`, a decimal number: how a text rule's decimal is read where it
    writes a base-2 REAL. A number past binary64's range is refused, since `float` answers `1E999`
    with infinity and `1E-999` with zero, each a value of its own (§8.5.9, §8.5.2)."""
    value = float(text)
    significand = text.upper().partition("E")[0]
    if math.isinf(value) or (value == 0.0 and any(c in "123456789" for c in significand)):
        raise Asn1Error(
            f"the REAL {text!a:.60} is outside binary64's range; this model carries a base-2 REAL "
            f"as one and refuses a value it would turn into infinity or zero"
        )
    return value


def encode_real(value: float | Decimal) -> bytes:
    """§8.5 with §11.3's canonical form: a Decimal, a base-10 value, in §11.3.2's NR3 form, and a
    float in §11.3.1's: base 2, F = 0, mantissa odd or zero.

    §8.5.2 makes plus zero the empty encoding; §8.5.3 sends minus zero through the
    special-value path. For everything finite and non-zero, §11.3.1 requires the
    mantissa be repeatedly halved until its least significant bit is 1, so that a
    single real value has exactly one encoding.
    """
    problem = real_violation(value)
    if problem:
        raise Asn1Error(problem)
    if isinstance(value, Decimal):
        return encode_real_decimal(value)
    if value != value:  # NaN
        return bytes([REAL_NOT_A_NUMBER])
    if value == math.inf:
        return bytes([REAL_PLUS_INFINITY])
    if value == -math.inf:
        return bytes([REAL_MINUS_INFINITY])
    if value == 0.0:
        return bytes([REAL_MINUS_ZERO]) if math.copysign(1.0, value) < 0 else b""

    negative, mantissa_int, exponent = base2_parts(value)  # §11.3.1: M is odd
    # §11.3.1's fewest octets, by the one two's-complement predicate: `bit_length() // 8 + 1`
    # gave -128 (2^-128's exponent) two octets, `FF 80`, which the DER decoder then refused.
    exponent_octets = encode_integer(exponent)
    first = 0x80  # §8.5.6 a): binary encoding
    if negative:
        first |= 0x40  # §8.5.7.1: S = -1
    # bits 6-5 = 00 (base 2, §8.5.7.2); bits 4-3 = 00 (F = 0, §11.3.1)
    if len(exponent_octets) <= 3:
        first |= len(exponent_octets) - 1  # §8.5.7.4 a)-c)
        prefix = bytes([first])
    else:
        first |= 0b11  # §8.5.7.4 d)
        prefix = bytes([first, len(exponent_octets)])
    body = mantissa_int.to_bytes((mantissa_int.bit_length() + 7) // 8 or 1, "big")
    return prefix + exponent_octets + body


def decode_real(content: bytes, *, der: bool = False) -> float | Decimal:
    """§8.5: binary (any of base 2/8/16, any exponent form), decimal, and specials.

    §8.5.6 to §8.5.8 leave base 8 and 16 to a sender for a base-2 value, and a base-10 value has
    the decimal form alone, so the form says the base: a Decimal for the decimal one, else a float.

    `der` adds clause 11.3, which removes every sender's option §8.5 grants. It is a
    separate argument rather than the default because the BER-in half of the contract must
    keep accepting what §8.5 permits -- the point of checking is to say which clause an
    arriving encoding broke, not to refuse to read it.
    """
    if der:
        _require_der_real(content)
    if not content:
        return 0.0  # §8.5.2: plus zero
    first = content[0]
    if first & 0x80:
        return _decode_real_binary(content)
    if first & 0x40:
        return _decode_real_special(content)
    return _decode_real_decimal(content)


def real_der_violation(content: bytes) -> str | None:
    """Why `content` is not X.690 §11.3's one spelling of a REAL, or None: the predicate the
    DER decoder (`decode_real(der=True)`) and both DER checkers (`der.is_der`, and
    `bcir_asn1_check_der_node` in `runtime/c/bcir_asn1.c`) share. It answers about the
    spelling only. A value this model cannot hold, past binary64, is still DER; the decoder
    refuses it on its own. `is_der` used to ask the decoder, and so called 2^2000's one
    spelling not DER, while the C checker held a REAL to no clause-11 rule at all."""
    try:
        _require_der_real(content)
    except Asn1Error as exc:
        return str(exc)
    return None


def _require_der_real(content: bytes) -> None:
    if not content:
        return  # §8.5.2: plus zero
    first = content[0]
    if first & 0x80:
        fields = _real_binary_fields(content)
        if first & 0b11 == 0b11 and len(fields[2]) <= 3:
            # §8.5.7.4 a) to c) spell an exponent of up to three octets; d)'s count octet is a
            # second spelling of it, which DER does not have (11.3.1): `83 01 FF 01` is 0.5,
            # whose one spelling is `80 FF 01`.
            raise Asn1Error(
                "an exponent of at most three octets takes X.690 8.5.7.4 a)-c), not d)'s count "
                "octet: a second spelling (X.690 11.3.1)"
            )
        _require_der_binary(*fields)
        return
    if first & 0x40:
        _decode_real_special(content)
        return
    form, raw = _real_decimal_field(content)
    if raw != raw.strip(" "):  # §11.3.2.2 forbids SPACE outright; ISO 6093 permits it
        raise Asn1Error(f"decimal real {raw!a:.80} contains SPACE; DER forbids it (X.690 11.3.2.2)")
    if not _NR_GRAMMAR[form].match(raw):
        raise Asn1Error(f"{raw!a:.80} is not an ISO 6093 {_NR_FORMS[form]} field (X.690 8.5.8)")
    _require_der_nr3(form, raw)


def _decode_real_special(content: bytes) -> float:
    """§8.5.9: exactly one contents octet, one of four assigned values."""
    if len(content) != 1:
        raise Asn1Error("a SpecialRealValue encoding has exactly one contents octet (X.690 8.5.9)")
    octet = content[0]
    if octet == REAL_PLUS_INFINITY:
        return math.inf
    if octet == REAL_MINUS_INFINITY:
        return -math.inf
    if octet == REAL_NOT_A_NUMBER:
        return math.nan
    if octet == REAL_MINUS_ZERO:
        return -0.0
    raise Asn1Error(f"0x{octet:02x} is reserved in the SpecialRealValue space (X.690 8.5.9)")


def _real_binary_fields(content: bytes) -> tuple[int, int, bytes, bytes]:
    """§8.5.7's fields of a binary encoding: the base bits, F, the exponent's octets and the
    mantissa's."""
    first = content[0]
    base_bits = (first >> 4) & 0b11
    if base_bits == 0b11:
        raise Asn1Error("real base bits 11 are reserved (X.690 8.5.7.2)")
    scale = (first >> 2) & 0b11  # §8.5.7.3
    form = first & 0b11  # §8.5.7.4

    pos = 1
    if form == 0b11:
        if len(content) < 2:
            raise Asn1Error("truncated real exponent-length octet (X.690 8.5.7.4 d)")
        count = content[1]
        if count < 1:
            raise Asn1Error("real exponent octet count must be >= 1 (X.690 8.5.7.4 d)")
        pos = 2
        if (
            count >= 2
            and len(content) >= 4
            and (
                (content[2] == 0x00 and not content[3] & 0x80)
                or (content[2] == 0xFF and content[3] & 0x80)
            )
        ):
            raise Asn1Error(
                "the first nine bits of a counted exponent are all zeros or all ones "
                "(X.690 8.5.7.4 d)"
            )
    else:
        count = form + 1
    if pos + count > len(content):
        raise Asn1Error("truncated real exponent octets (X.690 8.5.7.4)")
    return base_bits, scale, content[pos : pos + count], content[pos + count :]


def _decode_real_binary(content: bytes) -> float:
    """§8.5.7: sign, base, binary scaling factor F, and one of four exponent forms."""
    sign = -1.0 if content[0] & 0x40 else 1.0
    base_bits, scale, exp_octets, man_octets = _real_binary_fields(content)
    exponent = int.from_bytes(exp_octets, "big", signed=True)
    mantissa = int.from_bytes(man_octets, "big") if man_octets else 0
    # §8.5.7: M = S x N x 2^F, and the encoded value is M x B'^E -- with B' = 2^k, the value
    # N x 2^(F + kE), computed exactly and held to binary64 rather than through float powers,
    # which raised OverflowError past 2^1024 (a traceback on a BER peer's input) and rounded
    # below 2^-1074 to a zero the encoder then spelled differently.
    return exact_binary64(sign < 0, mantissa, scale + (1, 3, 4)[base_bits] * exponent)


def exact_binary64(negative: bool, mantissa: int, exponent: int) -> float:
    """The float that is exactly N x 2^E, or a refusal: this model carries a REAL as a binary64,
    and a value with more than 53 significant bits or outside 2^-1074..2^1024 is not one. X.680
    admits it; the oracle refuses it by name rather than reading a different value."""
    if mantissa == 0:
        return -0.0 if negative else 0.0
    shift = (mantissa & -mantissa).bit_length() - 1  # N odd, so its bits are its precision
    mantissa >>= shift
    exponent += shift
    width = mantissa.bit_length()
    why = (
        "a bit below 2^-1074"
        if exponent < -1074
        else "a bit at or past 2^1024"
        if exponent + width - 1 > 1023
        else f"{width} significant bits, past 53"
        if width > 53
        else ""
    )
    if why:
        raise Asn1Error(
            f"the REAL value is not a binary64 number ({why}); this model carries a REAL as "
            f"one and refuses a value it would round"
        )
    value = math.ldexp(float(mantissa), exponent)
    return -value if negative else value


def _require_der_binary(base_bits: int, scale: int, exp_octets: bytes, man_octets: bytes) -> None:
    """§11.3.1: base 2, F zero, an ODD mantissa, and both fields in the fewest octets.

    §8.5.4 makes base 8 and 16 "a sender's option", and a sender's option is precisely what
    DER removes. The mantissa rule is the one with teeth: §11.3.1's NOTE spells out that
    {M, 2, E} and {M x 2^-n, 2, E + n} are the same real value, so if an even M other than
    zero were taken every value would have unboundedly many encodings -- `80 01 02` and `80 02 01` are
    both 4.0. That is a digest collision on a type BCIR digests.

    §8.5.2 gives plus zero NO contents octets, so a binary encoding whose mantissa is zero
    is a second spelling of a value already spelled exactly once.
    """
    if base_bits != 0:
        raise Asn1Error(
            f"DER uses base 2; this encoding declares base {(2, 8, 16)[base_bits]} "
            f"(X.690 11.3.1, and 8.5.4 makes the base a sender's option BER only)"
        )
    if scale != 0:
        raise Asn1Error(f"the binary scaling factor F shall be zero; got {scale} (X.690 11.3.1)")
    if not man_octets or int.from_bytes(man_octets, "big") == 0:
        raise Asn1Error(
            "a zero mantissa spells the value zero, which X.690 8.5.2 encodes with no "
            "contents octets at all (X.690 11.3.1)"
        )
    if int.from_bytes(man_octets, "big") % 2 == 0:
        raise Asn1Error(
            "the mantissa shall be odd, so that one real value has one encoding (X.690 11.3.1)"
        )
    if man_octets[0] == 0x00:
        raise Asn1Error("the mantissa is not in the fewest octets necessary (X.690 11.3.1)")
    if (
        len(exp_octets) > 1
        and exp_octets[0] in (0x00, 0xFF)
        and (exp_octets[1] & 0x80) == (0x80 if exp_octets[0] == 0xFF else 0x00)
    ):
        raise Asn1Error("the exponent is not in the fewest octets necessary (X.690 11.3.1)")


#: §8.5.8 selects an ISO 6093 number representation in bits 6 to 1.
_NR_FORMS = {0b000001: "NR1", 0b000010: "NR2", 0b000011: "NR3"}


#: ISO 6093's three number representations, as X.690 §8.5.8 selects them. The grammars are
#: written out rather than delegated to `float()` because Python's literal grammar is a
#: STRICT SUPERSET of every one of them: it accepts PEP 515 underscores (`1_0`), the words
#: `nan`/`inf`/`Infinity`, surrounding whitespace, and -- via `int`/`float`'s Unicode
#: handling -- non-ASCII decimal digits. Each of those is a byte string that is not a number
#: in ISO 6093 at all, so accepting it means this decoder and a conforming peer disagree
#: about what arrived. Two of those disagreements are also second spellings of a value that
#: X.690 §8.5.9 already encodes exactly once (`NaN`, `inf`), which is what a canonical
#: encoding exists to prevent.
_NR1 = re.compile(r"\A[+-]?[0-9]+\Z")
_NR2 = re.compile(r"\A[+-]?(?:[0-9]+[.,][0-9]*|[0-9]*[.,][0-9]+)\Z")
_NR3 = re.compile(r"\A[+-]?(?:[0-9]+[.,][0-9]*|[0-9]*[.,][0-9]+)[Ee][+-]?[0-9]+\Z")
_NR_GRAMMAR = {0b000001: _NR1, 0b000010: _NR2, 0b000011: _NR3}


def _real_decimal_field(content: bytes) -> tuple[int, str]:
    """§8.5.8: the declared ISO 6093 form and its field, the octets after the first, as text."""
    form = content[0] & 0b111111
    if form not in _NR_FORMS:
        raise Asn1Error(
            f"ISO 6093 number-representation selector {form:06b} is reserved (X.690 8.5.8)"
        )
    try:
        raw = content[1:].decode("ascii", errors="strict")
    except UnicodeDecodeError as exc:
        raise Asn1Error(
            "an ISO 6093 field is ASCII; a non-ASCII octet is not a digit (X.690 8.5.8)"
        ) from exc
    if not raw:
        raise Asn1Error("decimal real has an empty ISO 6093 field (X.690 8.5.8)")
    return form, raw


def _decode_real_decimal(content: bytes) -> float | Decimal:
    """§8.5.8: an ISO 6093 NR1/NR2/NR3 field in the octets after the first.

    The declared form is enforced, not merely recorded. Reading the selector and then
    handing the field to a general number parser meant `NR1` -- ISO 6093's *integer* form --
    accepted `1.5e3`, so the selector carried no information and a peer had three spellings
    where the clause gives one.
    """
    form, raw = _real_decimal_field(content)
    text = raw.lstrip(" ")  # ISO 6093 permits leading SPACE; DER does not (§11.3.2.2)
    if not _NR_GRAMMAR[form].match(text):
        raise Asn1Error(f"{text!a:.80} is not an ISO 6093 {_NR_FORMS[form]} field (X.690 8.5.8)")
    # ISO 6093 allows the comma. The value is held exactly, in base 10: read as the nearest
    # binary64, as it was, `15.E-1` was written back in base 2, another value (§11.3.2).
    return base10_value(text.replace(",", "."))


#: X.690 §11.3.2's one decimal spelling: NR3 (11.3.2.1), no SPACE (11.3.2.2), a MINUS SIGN or
#: a digit first (11.3.2.3), a mantissa of digits neither the first nor the last of which is 0
#: (11.3.2.4), its last digit followed by FULL STOP and then the exponent mark E (11.3.2.5),
#: and an exponent of no PLUS SIGN and no leading zero, or `+0` (11.3.2.6): `15.E-1` is 1.5.
_DER_NR3 = re.compile(r"-?[1-9](?:[0-9]*[1-9])?\.E(?:\+0|-?[1-9][0-9]*)", re.ASCII)


def _require_der_nr3(form: int, text: str) -> None:
    """§11.3.2's restrictions on the decimal form a DER encoder may write. This read the
    mantissa as digits, FULL STOP, digits, and asked for a fractional digit: it refused
    `1.E+1`, the spelling `encode_real_decimal` writes and 11.3.2.5 asks for, and admitted
    `1.5E-1`, whose last mantissa digit is followed by E, and a COMMA where 11.3.2.5 names
    FULL STOP."""
    if form != 0b000011:
        raise Asn1Error(
            f"DER uses the ISO 6093 NR3 form; this encoding declares "
            f"{_NR_FORMS[form]} (X.690 11.3.2.1)"
        )
    if text[0] == "+":
        raise Asn1Error(
            "a non-negative decimal real begins with a digit, not PLUS SIGN (X.690 11.3.2.3)"
        )
    if not _DER_NR3.fullmatch(text):
        raise Asn1Error(
            f"a DER decimal REAL is the mantissa's digits, neither the first nor the last a 0, "
            f"then FULL STOP and E, then an exponent with no PLUS SIGN or leading zero unless "
            f"it is +0; got {text!a:.80} (X.690 11.3.2.4-11.3.2.6)"
        )


def encode_real_decimal(value: Decimal | float) -> bytes:
    """§8.5.8 + §11.3.2: the NR3 form, no SPACE, normalized as DER requires. A float stands for the
    shortest decimal that reads back to it.

    §11.3.2.4 forbids a leading or trailing zero digit in the mantissa and §11.3.2.6
    forbids a PLUS SIGN or leading zero in a non-zero exponent, so the canonical
    spelling of a decimal real is unique.
    """
    if value == 0:
        return b""  # §8.5.2 takes precedence
    negative, digits, exponent = base10_parts(
        value if isinstance(value, Decimal) else Decimal(repr(value))
    )
    sign = "-" if negative else ""
    return b"\x03" + f"{sign}{digits}.E{exponent or '+0'}".encode("ascii")


# --- 8.6 bitstring -----------------------------------------------------------------


@dataclass(frozen=True)
class BitString:
    """A bitstring: the octets holding the bits, plus how many trailing bits are unused.

    Kept as (octets, unused) rather than a Python int so a value's *length in bits* —
    which X.690 preserves and which callers such as X.509 key usage depend on —
    survives a round trip. `unused` is 0..7 per §8.6.2.2.
    """

    octets: bytes = b""
    unused: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.unused <= 7:
            raise Asn1Error(f"unused-bit count must be 0..7 (X.690 8.6.2.2), got {self.unused}")
        if not self.octets and self.unused:
            raise Asn1Error("an empty bitstring must declare zero unused bits (X.690 8.6.2.3)")

    @property
    def bit_length(self) -> int:
        return len(self.octets) * 8 - self.unused

    def __getitem__(self, index: int) -> int:
        if not 0 <= index < self.bit_length:
            raise IndexError(index)
        return (self.octets[index // 8] >> (7 - index % 8)) & 1


def padding_set(value: BitString) -> bool:
    """Whether a bit past `value`'s last is set. No value has one: X.690 11.2.1, X.696 13 and
    X.697 24 write those bits zero, and a value carrying one is two values to the rails --
    DER and PER cleared it, OER and the constraint checker refused it, and JER wrote it into
    its hex. Every encoder and the checker refuse it now (one predicate, laws.md L14). BER lets
    a sender set one, and its decoder hands back the bits with it clear; every other decoder that
    has such bits in its octets refuses them."""
    return bool(value.unused and value.octets and value.octets[-1] & ((1 << value.unused) - 1))


def clear_padding(octets: bytes, unused: int) -> bytes:
    """`octets` with the last one's `unused` low bits clear: the value a BASIC decoder reads."""
    if not unused or not octets:
        return bytes(octets)
    return bytes(octets[:-1]) + bytes([octets[-1] & (0xFF << unused) & 0xFF])


def trimmed_bits(value: BitString) -> BitString:
    """`value` without its trailing 0 bits. Of a BIT STRING with a NamedBitList those carry nothing
    (X.680 22.7): X.690 11.2.2 and X.691 16.2 write it without them."""
    octets = bytes(value.octets).rstrip(b"\0")
    return BitString(octets, (octets[-1] & -octets[-1]).bit_length() - 1 if octets else 0)


#: The most bits a BIT STRING with a NamedBitList is widened to, or a value of its names has. A SIZE
#: and a named bit's number are the module's to write, so either asks for any number of octets: a
#: value of three octets under `SIZE (10000000000)` is 1.25 GB of zeros.
MAX_NAMED_BITS = 1 << 24


def widened_bits(value: BitString, length: int) -> BitString:
    """`value` with 0 bits added at its end until it has `length`; as it is when it has them."""
    if length <= value.bit_length:
        return value
    if length > MAX_NAMED_BITS:
        raise Asn1Error(
            f"a value of a BIT STRING with a NamedBitList is widened to at most {MAX_NAMED_BITS} "
            f"bits here, and its SIZE asks for {length} (X.691 16.3)"
        )
    octets = bytes(value.octets).ljust((length + 7) // 8, b"\0")
    return BitString(octets, len(octets) * 8 - length)


def set_of_key(octets) -> bytes:
    """What a SET OF's elements are ordered by, each by its encoding: ascending as octet strings, the shorter
    padded at its trailing end with zeros (X.690 11.6). That is the order of the octets without the zeros they
    end with, since a longer one then has an octet that is none where the shorter has ended. Every element was
    padded to the longest instead, and many short ones beside a long one took the product of the two."""
    return bytes(octets).rstrip(b"\x00")


def set_of_order_break(encodings) -> int | None:
    """Where a SET OF's element encodings leave the canonical order (`set_of_key`), or None -- X.690
    §11.6's order, which X.696 §31.8 and CANONICAL-PER take too. The index returned is the first element
    that sorts below the one before it. One comparison for every canonical rail's decoder: OER held a SET
    OF to it and PER held none, so CANONICAL-PER read `[2, 1]` as a second spelling of the
    `[1, 2]` it writes (IF-4c)."""
    previous = None
    for index, octets in enumerate(encodings):
        key = set_of_key(octets)
        if previous is not None and key < previous:
            return index
        previous = key
    return None


def encode_bitstring(value: BitString) -> bytes:
    """§8.6.2 + §11.2.1: the initial unused-bit octet, then the bits; a value with a padding
    bit set is no value (`padding_set`), and is refused rather than cleared."""
    if not value.octets:
        return b"\x00"  # §8.6.2.3
    if padding_set(value):
        raise Asn1Error("a BIT STRING value has a padding bit set (X.690 11.2.1)")
    return bytes([value.unused]) + bytes(value.octets)


def decode_bitstring(tlv: Tlv, *, der: bool = False) -> BitString:
    """§8.6: primitive, or the constructed segmentation of §8.6.3/§8.6.4.

    A constructed bitstring is a series of bitstring segments, each of which carries
    its own unused-bit octet; §8.6.4 requires every segment but the last to hold a
    multiple of eight bits, so only the final segment may declare unused bits.
    """
    if tlv.constructed:
        if der:
            raise Asn1Error(
                "DER forbids the constructed form for bitstring (X.690 10.2)", tlv.offset
            )
        octets = bytearray()
        unused = 0
        for i, child in enumerate(tlv.children):
            if child.tag.number != Universal.BIT_STRING or not child.tag.is_universal:
                raise Asn1Error(
                    "a constructed bitstring segment must itself be a bitstring "
                    "(X.690 8.6.4.1 NOTE 2)",
                    child.offset,
                )
            part = decode_bitstring(child, der=der)
            if unused:
                raise Asn1Error(
                    "only the last segment of a constructed bitstring may have unused "
                    "bits (X.690 8.6.4)",
                    child.offset,
                )
            octets += part.octets
            unused = part.unused
            del i
        return BitString(bytes(octets), unused)

    content = tlv.content
    if not content:
        raise Asn1Error(
            "bitstring contents need an initial unused-bit octet (X.690 8.6.2)", tlv.offset
        )
    unused = content[0]
    if unused > 7:
        raise Asn1Error(f"unused-bit count must be 0..7 (X.690 8.6.2.2), got {unused}", tlv.offset)
    body = content[1:]
    if not body and unused:
        raise Asn1Error(
            "an empty bitstring must declare zero unused bits (X.690 8.6.2.3)", tlv.offset
        )
    if der and body and body[-1] & ((1 << unused) - 1):
        raise Asn1Error(
            "DER requires each unused bit in the final octet to be zero (X.690 11.2.1)", tlv.offset
        )
    return BitString(clear_padding(body, unused), unused)  # BER: the bits, padding clear


# --- 8.7 octetstring, 8.8 null -----------------------------------------------------


def decode_octetstring(tlv: Tlv, *, der: bool = False) -> bytes:
    """§8.7: primitive contents, or the concatenated segments of §8.7.3."""
    if not tlv.constructed:
        return tlv.content
    if der:
        raise Asn1Error("DER forbids the constructed form for octetstring (X.690 10.2)", tlv.offset)
    out = bytearray()
    for child in tlv.children:
        if child.tag.number != Universal.OCTET_STRING or not child.tag.is_universal:
            raise Asn1Error(
                "a constructed octetstring segment must itself be an octetstring "
                "(X.690 8.7.3.2 NOTE 2)",
                child.offset,
            )
        out += decode_octetstring(child, der=der)
    return bytes(out)


def decode_null(content: bytes) -> None:
    """§8.8.2: a NULL has no contents octets."""
    if content:
        raise Asn1Error(f"null contents must be empty (X.690 8.8.2), got {len(content)} octet(s)")
    return None


# --- 8.19 object identifier, 8.20 relative object identifier -----------------------


#: The greatest subidentifier that is written or read, on every rule. X.690 8.19.2 has no bound, and a UUID, the greatest
#: arc that is in use (X.667), is below it.
MAX_SUBIDENTIFIER = 1 << 128


def _encode_subidentifier(value: int) -> bytes:
    """Base-128, most significant group first, bit 8 set on all but the last octet."""
    groups = [value & 0x7F]
    value >>= 7
    while value:
        groups.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(groups))


def _decode_subidentifiers(content: bytes, what: str) -> list[int]:
    """§8.19.2/§8.20.2, including the "fewest possible octets" rule (no leading 0x80)."""
    out: list[int] = []
    value = 0
    started = False
    for i, octet in enumerate(content):
        if not started and octet == 0x80:
            raise Asn1Error(
                f"{what} subidentifier has a redundant leading 0x80 octet "
                f"(X.690 8.19.2: encoded in the fewest possible octets)",
                i,
            )
        started = True
        value = (value << 7) | (octet & 0x7F)
        if value > MAX_SUBIDENTIFIER:
            raise Asn1Error(f"{what} subidentifier is past 2^128", i)
        if not octet & 0x80:
            out.append(value)
            value = 0
            started = False
    if started:
        raise Asn1Error(f"{what} ends mid-subidentifier (X.690 8.19.2)", len(content))
    return out


_TOO_GREAT = (
    "a subidentifier of an object identifier is at most 2^128 here (X.690 8.19.2 has no bound)"
)


def oid_violation(arcs, *, relative: bool = False) -> str | None:
    """Why `arcs` are no OBJECT IDENTIFIER's value (X.680 32.11, X.690 §8.19.4), or no RELATIVE-OID's
    (X.680 33.3), or None. The front end, the checker and every rail ask it, reading and writing: X.690's
    first subidentifier holds no first arc past 2, so `3.1` in JER, XER or GSER was a value that BER, PER
    and OER cannot carry."""
    if relative and not arcs:
        return "a relative object identifier has an arc (X.680 33.3)"
    if len(arcs) < 2 and not relative:
        return "an object identifier has at least two components (X.690 8.19.4)"
    if any(isinstance(arc, bool) or not isinstance(arc, int) or arc < 0 for arc in arcs):
        return "an object identifier component is a number, zero or above (X.680 32.9)"
    if relative:
        return _TOO_GREAT if max(arcs) > MAX_SUBIDENTIFIER else None
    first, second = arcs[0], arcs[1]
    if first > 2:
        return (
            f"the first object identifier component is 0, 1 or 2 (X.690 8.19.4 NOTE), got "
            f"{value_shown(first)}"
        )
    if first < 2 and second >= 40:
        return (
            f"under arc {first} the second component is 0..39 (X.690 8.19.4 NOTE), got "
            f"{value_shown(second)}"
        )
    if max((first * 40 + second, *arcs[2:])) > MAX_SUBIDENTIFIER:
        return _TOO_GREAT
    return None


def encode_oid(arcs: tuple[int, ...] | list[int]) -> bytes:
    """§8.19.4: the first two components pack into one subidentifier as X*40 + Y."""
    arcs = tuple(arcs)
    problem = oid_violation(arcs)
    if problem:
        raise Asn1Error(problem)
    return b"".join(map(_encode_subidentifier, (arcs[0] * 40 + arcs[1], *arcs[2:])))


def decode_oid(content: bytes) -> tuple[int, ...]:
    """§8.19: unpack X*40 + Y back into the first two components."""
    if not content:
        raise Asn1Error("object identifier contents must not be empty (X.690 8.19.2)")
    subs = _decode_subidentifiers(content, "object identifier")
    head = subs[0]
    if head < 40:
        first, second = 0, head
    elif head < 80:
        first, second = 1, head - 40
    else:
        first, second = 2, head - 80
    return (first, second, *subs[1:])


def encode_relative_oid(arcs: tuple[int, ...] | list[int]) -> bytes:
    """§8.20.4: every arc is its own subidentifier — no X*40 + Y packing."""
    problem = oid_violation(arcs, relative=True)
    if problem:
        raise Asn1Error(problem)
    return b"".join(_encode_subidentifier(a) for a in arcs)


def decode_relative_oid(content: bytes) -> tuple[int, ...]:
    """§8.20: as many arcs as subidentifiers, so contents of no octets hold no value."""
    arcs = tuple(_decode_subidentifiers(content, "relative object identifier"))
    problem = oid_violation(arcs, relative=True)
    if problem:
        raise Asn1Error(problem)
    return arcs


# --- 8.21/8.22 OID internationalized resource identifiers --------------------------

#: RFC 3987 2.2's `ucschar`: beside the letters, the digits and "-", ".", "_" and "~", the
#: characters an IRI's path holds as themselves, which is what a Unicode label is made of (X.660
#: 7.5.2). Those that ISO/IEC 10646 gives to no character are let stand, as 7.5.3's NOTE allows.
_UCSCHAR = (
    (0xA0, 0xD7FF),
    (0xF900, 0xFDCF),
    (0xFDF0, 0xFFEF),
    *((plane << 16, (plane << 16) + 0xFFFD) for plane in range(1, 14)),
    (0xE1000, 0xEFFFD),
)


def _label_character(character: str) -> bool:
    if character.isascii():
        return character.isalnum() or character in "-._~"
    return any(low <= ord(character) <= high for low, high in _UCSCHAR)


#: The arcs of the root, by number and by label (X.660 A.2.2), beneath which there are forty (7.6).
_FORTY_BENEATH = frozenset({"0", "ITU-T", "1", "ISO"})


def iri_violation(universal: int, text: str) -> str | None:
    """Why `text` is not the notation of an OID-IRI or a RELATIVE-OID-IRI, or None: the one
    predicate every rule's codec and the checker hold one to (laws.md L14). Arcs apart by solidi,
    an OID-IRI's first after one too (X.680 34.3, 35.3); an arc is an integer with no leading zero
    (X.680 12.26) or a Unicode label (12.27, X.660 7.5), and holds no white space (X.690 8.21.2). An
    OID-IRI identifies an arc from the root (X.680 34.4), of which X.660 7.6 bounds the first two, as
    `oid_violation` does an OBJECT IDENTIFIER's."""
    absolute = universal == Universal.OID_IRI
    name = "an OID-IRI" if absolute else "a RELATIVE-OID-IRI"
    if text.startswith("/") is not absolute:
        rule = "begins with" if absolute else "does not begin with"
        return f"{text!a:.80}: {name} {rule} a solidus (X.680 34.3, 35.3)"
    arcs = (text[1:] if absolute else text).split("/")
    for arc in arcs:
        if not arc:
            return f"{text!a:.80}: {name} has an empty arc (X.680 34.3)"
        if is_ascii_digits(arc):
            if not is_number_form(arc):
                return f"{text!a:.80}: the arc {arc!a:.80} has a leading zero (X.680 12.26)"
        elif not all(map(_label_character, arc)):
            return f"{text!a:.80}: the arc {arc!a:.80} is not a Unicode label (X.680 12.27)"
        elif arc[0] == "-" or arc[-1] == "-" or arc[2:4] == "--":
            return (
                f"{text!a:.80}: the arc {arc!a:.80} is not a Unicode label: a hyphen begins it or ends it, or two "
                f"are its third and fourth characters (X.660 7.5.4)"
            )
    if not absolute:
        return None
    if is_ascii_digits(arcs[0]) and arcs[0] not in ("0", "1", "2"):
        return f"{text!a:.80}: the arc of the root is 0, 1 or 2, or a label (X.660 7.6)"
    if arcs[0] in _FORTY_BENEATH and len(arcs) > 1 and is_ascii_digits(arcs[1]):
        if len(arcs[1]) > 2 or int(arcs[1]) > 39:
            return f"{text!a:.80}: under arc {arcs[0]!a:.80} a number is 0..39 (X.660 7.6)"
    return None


def _iri_octets(universal: int, value: str) -> bytes:
    problem = iri_violation(universal, value)
    if problem:
        raise Asn1Error(problem)
    return value.encode("utf-8")


def _iri_text(universal: int, content: bytes) -> str:
    name = Universal(universal).name.replace("_", "-")
    try:
        value = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Asn1Error(f"{name} contents are not valid UTF-8: {exc}") from exc
    problem = iri_violation(universal, value)
    if problem:
        raise Asn1Error(problem)
    return value


def encode_oid_iri(value: str) -> bytes:
    """§8.21.2: the UTF-8 encoding of the XML value notation, no white space."""
    return _iri_octets(Universal.OID_IRI, value)


def decode_oid_iri(content: bytes) -> str:
    """§8.21.2."""
    return _iri_text(Universal.OID_IRI, content)


def encode_relative_oid_iri(value: str) -> bytes:
    """§8.22.2: as §8.21, without the leading solidus."""
    return _iri_octets(Universal.RELATIVE_OID_IRI, value)


def decode_relative_oid_iri(content: bytes) -> str:
    """§8.22.2."""
    return _iri_text(Universal.RELATIVE_OID_IRI, content)


#: §8.19 to §8.22: how the contents octets of the four identifier types are written and read. PER
#: (X.691 24 to 27) and OER (X.696 21 to 24) send each as those octets after their number.
CONTENTS_CODECS = {
    Universal.OBJECT_IDENTIFIER: (encode_oid, decode_oid),
    Universal.RELATIVE_OID: (encode_relative_oid, decode_relative_oid),
    Universal.OID_IRI: (encode_oid_iri, decode_oid_iri),
    Universal.RELATIVE_OID_IRI: (encode_relative_oid_iri, decode_relative_oid_iri),
}


def contents_octets(universal: int, value, name: str) -> bytes:
    """The contents octets of `value`, of the type `universal` of `CONTENTS_CODECS` that a message
    calls `name`: an IRI's value is its text and a RELATIVE-OID's a `RelativeOid`, the values the DER
    rail takes, and no other."""
    from .codec import RelativeOid

    if universal in (Universal.OID_IRI, Universal.RELATIVE_OID_IRI):
        expected = str
    else:
        expected = RelativeOid if universal == Universal.RELATIVE_OID else tuple
    if not isinstance(value, expected):
        raise Asn1Error(f"{name}: expected {expected.__name__}, got {type(value).__name__}")
    return CONTENTS_CODECS[universal][0](value)


def contents_value(universal: int, content: bytes):
    """The value whose contents octets are `content`: `contents_octets`' other half. An OBJECT
    IDENTIFIER is an `Oid` on every rail: a plain tuple is a SEQUENCE to the schema-free mapping, so
    a value PER decoded was refused by the DER encoder of an open type holding it (IF-3)."""
    from .codec import Oid, RelativeOid

    value = CONTENTS_CODECS[universal][1](content)
    if universal == Universal.OBJECT_IDENTIFIER:
        return Oid(value)
    return RelativeOid(value) if universal == Universal.RELATIVE_OID else value


# --- X.680 clause 12's digit productions --------------------------------------------------
#
# Every numeric field in the two TEXT transfer syntaxes -- XER's XMLSignedNumber, realnumber
# and XMLObjectIdentifierValue, JER's object-identifier string -- is spelled with these and
# nothing else. X.680 §12.26 says it outright for an arc: as many digits as it takes, each of
# them one of the ten characters from DIGIT ZERO to DIGIT NINE.
#
# That has to be checked with a predicate that means the same thing. Python's `str.isdigit()`
# and a regex `\d` are both Unicode-aware, so they answer True for ARABIC-INDIC DIGIT EIGHT
# and FULLWIDTH DIGIT FOUR -- characters the production does not contain. Those rails carry
# UTF-8 by design, so unlike the octet-based rails there is no earlier ASCII decode to catch
# it, and `int()` then converts them happily: `<S>٤٢</S>` decoded to the INTEGER 42.


def is_ascii_digits(text: str) -> bool:
    """True when `text` is one or more characters from DIGIT ZERO to DIGIT NINE."""
    return bool(text) and all("0" <= character <= "9" for character in text)


def is_number_form(text: str) -> bool:
    """§12.8's `number`, and §12.26's arc: ASCII digits, no leading zero unless single.

    Were a zero read before other digits, `1.2.0840` and `1.2.840` would be two spellings
    of one object identifier.
    """
    return is_ascii_digits(text) and (len(text) == 1 or text[0] != "0")


def decimal_integer(text: str) -> int:
    """`text`, decimal digits with an optional minus sign, as an int. CPython answers a number past
    its bound with a ValueError; a peer's octets reach this, so here it is a refusal (laws.md L1)."""
    try:
        return int(text)
    except ValueError:
        raise Asn1Error(
            f"a number of {len(text)} characters is longer than this rail converts "
            f"({MAX_DECIMAL_DIGITS} digits)"
        ) from None


def integer_text(value: int) -> str:
    """`value` in decimal digits, under the bound `decimal_integer` keeps."""
    try:
        return str(value)
    except ValueError:
        raise Asn1Error(
            f"a number of {value.bit_length()} bits is longer than this rail writes in decimal "
            f"({MAX_DECIMAL_DIGITS} digits)"
        ) from None


def dotted_arcs(where: str, text: str) -> tuple[int, ...]:
    """The arcs of an object identifier written as numbers apart by full stops, for the encoders
    that take one so: each a number with no leading zero (X.680 12.26). `int` read `1.+2`, `1.1_0`
    and a Unicode digit, and an empty arc was dropped."""
    parts = text.split(".")
    if not all(map(is_number_form, parts)):
        raise Asn1Error(f"{where}: {text!a:.80} is not numbers apart by full stops (X.680 32.3)")
    return tuple(map(decimal_integer, parts))


# --- 8.23 restricted character strings ---------------------------------------------

#: §8.23.5/§8.23.7/§8.23.8/§8.23.10: how each restricted string maps to octets. The
#: ISO/IEC 2022 registered sets that NumericString..GeneralString draw on are all
#: ASCII-compatible in their assumed G0 (registration 6) state, which is the only
#: state a conforming encoder may use for the types whose Table 3 row forbids explicit
#: escape sequences.
_STRING_CODECS: dict[int, str] = {
    Universal.UTF8_STRING: "utf-8",  # §8.23.10
    Universal.NUMERIC_STRING: "ascii",  # §8.23.4 via VisibleString
    Universal.PRINTABLE_STRING: "ascii",
    Universal.IA5_STRING: "ascii",
    Universal.VISIBLE_STRING: "ascii",
    Universal.GRAPHIC_STRING: "utf-8",
    Universal.GENERAL_STRING: "utf-8",
    Universal.TELETEX_STRING: "latin-1",  # T.61 approximated
    Universal.VIDEOTEX_STRING: "latin-1",
    Universal.UNIVERSAL_STRING: "utf-32-be",  # §8.23.7: 4-octet canonical
    Universal.BMP_STRING: "utf-16-be",  # §8.23.8: 2-octet BMP
    Universal.OBJECT_DESCRIPTOR: "utf-8",  # §8.25 -> GraphicString
}

#: X.680 §41.4 Table 10: the PrintableString repertoire, and NumericString's digits
#: plus SPACE. Enforced because these are *restricted* types — a decoder that accepts
#: out-of-repertoire octets silently widens the type.
_PRINTABLE = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 '()+,-./:=?")
_NUMERIC = frozenset("0123456789 ")


def is_restricted_string(number: int) -> bool:
    """Whether UNIVERSAL `number` is a restricted character string type (X.680 §41)."""
    return number in _STRING_CODECS


def encode_string(tag_number: int, value: str) -> bytes:
    """The octet string of §8.23.3 for the given universal character string type."""
    codec = _STRING_CODECS.get(tag_number)
    if codec is None:
        raise Asn1Error(f"UNIVERSAL {tag_number} is not a restricted character string")
    _check_repertoire(tag_number, value)
    try:
        return value.encode(codec)
    except UnicodeEncodeError as exc:
        raise Asn1Error(
            f"value is outside the {Universal(tag_number).name} repertoire: {exc}"
        ) from exc


def string_violation(number: int, value: str) -> str | None:
    """Why `value` is no value of the restricted character string type `number`, or None where
    `encode_string` has octets for it: the one predicate for it (laws.md L14), which a rule of text
    has to ask, since it could write any character."""
    try:
        encode_string(number, value)
    except Asn1Error as refused:
        return str(refused)
    return None


def decode_string(tlv: Tlv, *, der: bool = False) -> str:
    """§8.23, and in every form that §8.23.6 leaves to a sender."""
    number = tlv.tag.number
    codec = _STRING_CODECS.get(number)
    if codec is None:
        raise Asn1Error(f"UNIVERSAL {number} is not a restricted character string", tlv.offset)
    if tlv.constructed and der:
        raise Asn1Error(
            "DER forbids the constructed form for character strings (X.690 10.2)", tlv.offset
        )
    # §8.23.3 encodes every character string as an OCTET STRING under the implicit tag of
    # its type, and §8.14.4's implicit tag replaces only the OUTERMOST tag -- so §8.7.3.2's
    # recursion runs over an octetstring and its NOTE 2 applies: each segment has the tag
    # universal 4, as §8.23.5 has it.
    octets = tlv.flatten_content(Universal.OCTET_STRING) if tlv.constructed else tlv.content
    return decode_string_octets(number, octets, offset=tlv.offset)


def decode_string_octets(number: int, octets: bytes, *, offset: int = -1) -> str:
    """A restricted character string's value from its §8.23.5 octets -- the inverse of
    `encode_string`, and the one reading every rule that carries those octets shares (BER and
    DER, and JER's §38.2 hex of them)."""
    codec = _STRING_CODECS.get(number)
    if codec is None:
        raise Asn1Error(f"UNIVERSAL {number} is not a restricted character string", offset)
    if number in (Universal.UNIVERSAL_STRING, Universal.BMP_STRING):
        width = 4 if number == Universal.UNIVERSAL_STRING else 2
        if len(octets) % width:
            raise Asn1Error(
                f"{Universal(number).name} contents must be a multiple of {width} "
                f"octets (X.690 8.23.{7 if width == 4 else 8})",
                offset,
            )
    try:
        value = bytes(octets).decode(codec)
    except UnicodeDecodeError as exc:
        raise Asn1Error(
            f"{Universal(number).name} contents are not valid {codec}: {exc}", offset
        ) from exc
    _check_repertoire(number, value, offset=offset)
    return value


def _check_repertoire(number: int, value: str, offset: int = -1) -> None:
    if number == Universal.PRINTABLE_STRING:
        bad = sorted(set(value) - _PRINTABLE)
        if bad:
            raise Asn1Error(
                f"character(s) {bad!a:.80} are outside the PrintableString repertoire (X.680 41.4)",
                offset,
            )
    elif number == Universal.NUMERIC_STRING:
        bad = sorted(set(value) - _NUMERIC)
        if bad:
            raise Asn1Error(
                f"character(s) {bad!a:.80} are outside the NumericString repertoire (X.680 41.2)",
                offset,
            )
    elif number in _RANGED_REPERTOIRES:
        bad = sorted({c for c in value if not char_admitted(number, ord(c))})
        if bad:
            raise Asn1Error(
                f"character(s) {bad!a:.80} are outside the {Universal(number).name} repertoire",
                offset,
            )


#: The restricted string types whose repertoire is a range of code points (X.680 41, Table 8).
_RANGED_REPERTOIRES = frozenset(
    {
        Universal.IA5_STRING,
        Universal.VISIBLE_STRING,
        Universal.BMP_STRING,
        Universal.UNIVERSAL_STRING,
    }
)


def char_admitted(number: int, code: int) -> bool:
    """Whether code point `code` is a character of restricted string type `number`, as every rail
    reads it: IA5String 0..127; VisibleString 32..126, the ISO 646 graphics and SPACE; BMPString
    U+0000..U+FFFD, the plane's cells but the last two (X.680 41.15), and UniversalString
    U+0000..U+10FFFF, neither with a surrogate (none is a character); PrintableString and NumericString their X.680 sets. The X.690 rail held
    VisibleString to 0..127 and BMPString to whatever UTF-16 decodes, so DER carried `\x01` and an
    astral character through a surrogate pair that PER refused; PER read a lone surrogate into
    either and raised ValueError on a UniversalString code past U+10FFFF (IF-4e). One predicate
    for both now."""
    if number == Universal.PRINTABLE_STRING:
        return chr(code) in _PRINTABLE if 0 <= code < 128 else False
    if number == Universal.NUMERIC_STRING:
        return chr(code) in _NUMERIC if 0 <= code < 128 else False
    if number == Universal.IA5_STRING:
        return 0 <= code <= 127
    if number == Universal.VISIBLE_STRING:
        return 32 <= code <= 126
    if 0xD800 <= code <= 0xDFFF or code < 0:
        return False
    if number == Universal.BMP_STRING:
        return code <= 0xFFFD
    if number == Universal.UNIVERSAL_STRING:
        return code <= 0x10FFFF
    return True


@functools.cache
def type_characters(number: int) -> tuple[tuple[int, int], ...]:
    """The code points `char_admitted` admits to restricted string type `number`, as ascending ranges."""
    ends = [
        0
    ]  # where what is admitted changes: within the first 256 code points, and at each of these
    ends += [*range(1, 257), 0xD800, 0xE000, 0xFFFE, 0x10000, 0x110000]
    ranges: list[tuple[int, int]] = []
    for low, after in itertools.pairwise(ends):
        if char_admitted(number, low):
            if ranges and ranges[-1][1] == low - 1:
                low = ranges.pop()[0]
            ranges.append((low, after - 1))
    return tuple(ranges)


#: The first and last character of each restricted string type whose characters are not every
#: code point: what MIN and MAX are in its permitted alphabet (X.680 51.4.4).
_CHARACTER_ENDS = {
    Universal.NUMERIC_STRING: (" ", "9"),
    Universal.PRINTABLE_STRING: (" ", "z"),
    Universal.VISIBLE_STRING: (" ", "~"),
    Universal.IA5_STRING: ("\x00", "\x7f"),
    Universal.BMP_STRING: ("\x00", "\ufffd"),
}


def first_and_last(number: int) -> tuple[str, str | None]:
    """The first and last character of string type `number`, in X.680 clause 43's order. PER gives
    a UniversalString 2^32 character values (X.691 30.5.3) and no string here holds the last of
    them, so it has None: U+10FFFF for it would take 21 bits where a peer writes 32."""
    if number == Universal.UNIVERSAL_STRING:
        return ("\x00", None)
    return _CHARACTER_ENDS.get(number, ("\x00", "\U0010ffff"))


def character_at(cells: tuple[int, ...]) -> str | None:
    """The character a Quadruple `{group, plane, row, cell}` or a Tuple `{column, row}` names
    (X.680 41.8), or None when `cells` are neither."""
    if len(cells) == 2 and 0 <= cells[0] <= 7 and 0 <= cells[1] <= 15:
        return chr(cells[0] << 4 | cells[1])
    if len(cells) == 4 and all(0 <= cell <= 255 for cell in cells):
        code = int.from_bytes(bytes(cells), "big")
        if code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF:
            return chr(code)
    return None


# --- 8.25 useful types: UTCTime and GeneralizedTime --------------------------------

#: X.690 §11.8 and §11.7's spellings, matched WHOLE (`fullmatch`) and over ASCII digits only:
#: `$` also matches before a trailing newline, so `991231235959Z\n` passed as DER -- a second
#: spelling of one instant -- and `\d` without `re.ASCII` admits every Unicode digit, which the
#: encoder then failed to encode with a UnicodeEncodeError instead of refusing (laws.md L1).
_UTCTIME_DER = re.compile(r"\d{12}Z", re.ASCII)
_GENTIME_DER = re.compile(r"\d{14}(\.\d+)?Z", re.ASCII)
#: X.680 §47.3 and §46.3, the spellings BER admits: a decoder of a peer's BER still reads a
#: time, not any ASCII text.
_UTCTIME_BER = re.compile(r"\d{10}(\d\d)?(Z|[+-]\d{4})", re.ASCII)
_GENTIME_BER = re.compile(r"\d{10}(\d\d(\d\d)?)?([.,]\d+)?(Z|[+-]\d\d(\d\d)?)?", re.ASCII)


_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


#: The first year of a DATE and a DATE-TIME: their setting is Year=Basic, 1582 to 9999, and an earlier year has another
#: (X.680 38.4.1, 38.4.3, Table 6).
_FIRST_BASIC_YEAR = 1582


def _day_ok(year: int | None, month: int, day: int) -> bool:
    if not 1 <= month <= 12 or day < 1:
        return False
    if month == 2 and day == 29 and year is not None:
        return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    return day <= _DAYS[month - 1]


_UTC = re.compile(r"(\d\d)(\d\d)(\d\d)(\d\d)(\d\d)(\d\d)?(Z|[+-]\d{4})", re.ASCII)
_GENERALIZED = re.compile(
    r"(\d{4})(\d\d)(\d\d)(\d\d)(?:(\d\d)(?:(\d\d))?)?(?:[.,](\d+))?(Z|[+-]\d{2}(?:\d{2})?)?",
    re.ASCII,
)
_DATE = re.compile(r"(\d{4})-(\d\d)-(\d\d)", re.ASCII)
_TIME_OF_DAY = re.compile(r"(\d\d):(\d\d):(\d\d)", re.ASCII)
_DATE_TIME = re.compile(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)", re.ASCII)
#: A DURATION is weeks alone, or any of the six others in this order, those of a day after a `T`;
#: the last one written may have a fraction (X.691 32.6.2-32.6.4, ISO 8601's designators).
_DURATION = re.compile(
    r"P(?:(?P<weeks>N)W|(?:(?P<years>N)Y)?(?:(?P<months>N)M)?(?:(?P<days>N)D)?"
    r"(?P<time>T(?:(?P<hours>N)H)?(?:(?P<minutes>N)M)?(?:(?P<seconds>N)S)?)?)".replace(
        "N", r"\d+(?:[.,]\d+)?"
    ),
    re.ASCII,
)
#: A DURATION's elements, most significant first, as its notation and X.691 32.6.1 both order them.
DURATION_ELEMENTS = ("years", "months", "weeks", "days", "hours", "minutes", "seconds")


def _clock_ok(hours: int, minutes: int, seconds: int) -> bool:
    """A TIME-OF-DAY's clock. X.691 32.3.7 gives its hours 0..24 and its seconds 0..60: 24:00:00
    is the midnight a day ends with, the one time with 24 hours, and a 60th second is a leap
    second's."""
    if hours == 24:
        return minutes == 0 and seconds == 0
    return hours <= 23 and minutes <= 59 and seconds <= 60


def _zone_ok(zone: str | None) -> bool:
    if not zone or zone == "Z":
        return True
    hours = int(zone[1:3])
    minutes = int(zone[3:5]) if len(zone) == 5 else 0
    return hours <= 23 and minutes <= 59


#: The time types (X.680 38, 46, 47), each a `str` in its value notation; TIME among them, whose values no rail has.
TIME_TYPES = frozenset(
    {
        Universal.UTC_TIME,
        Universal.GENERALIZED_TIME,
        Universal.TIME,
        Universal.DATE,
        Universal.TIME_OF_DAY,
        Universal.DATE_TIME,
        Universal.DURATION,
    }
)


def time_violation(universal: int, text: str) -> str | None:
    """The one calendar predicate every rail holds a time to (laws.md L14): the codecs' decoders
    and encoders, XER and JER, and the constraint checker. X.680 §46 (GeneralizedTime), §47
    (UTCTime) and §38's DATE, TIME-OF-DAY, DATE-TIME and DURATION: the syntax, and the calendar the
    digits name. `re.ASCII` throughout: a Unicode digit is not a time digit (laws.md, never a
    host-language parser on wire text)."""
    if universal == Universal.UTC_TIME:
        m = _UTC.fullmatch(text)
        if m is None:
            return f"{text!a:.80} is not YYMMDDhhmm[ss] with Z or a +-hhmm offset (X.680 47.3)"
        yy, mo, dd, hh, mi, ss, zone = m.groups()
        year = 2000 + int(yy) if int(yy) < 50 else 1900 + int(yy)  # leap years agree either way
        if not (
            _day_ok(year, int(mo), int(dd))
            and int(hh) <= 23
            and int(mi) <= 59
            and (ss is None or int(ss) <= 59)
            and _zone_ok(zone)
        ):
            return f"{text!a:.80} names no instant of the calendar (X.680 47.3)"
        return None
    if universal == Universal.GENERALIZED_TIME:
        m = _GENERALIZED.fullmatch(text)
        if m is None:
            return f"{text!a:.80} is not X.680 46.3's YYYYMMDDhh[mm[ss]][.f][Z|+-hh[mm]]"
        yyyy, mo, dd, hh, mi, ss, _frac, zone = m.groups()
        if not (
            _day_ok(int(yyyy), int(mo), int(dd))
            and int(hh) <= 23
            and (mi is None or int(mi) <= 59)
            # The 60th is a leap second's (ISO 8601), whatever the hour and the minute; a UTCTime has none (47.3 b).
            and (ss is None or int(ss) <= 60)
            and _zone_ok(zone)
        ):
            return f"{text!a:.80} names no instant of the calendar (X.680 46.3)"
        return None
    if universal == Universal.DATE:
        m = _DATE.fullmatch(text)
        if (
            m is None
            or int(m[1]) < _FIRST_BASIC_YEAR
            or not _day_ok(int(m[1]), int(m[2]), int(m[3]))
        ):
            return f"{text!a:.80} is not a DATE (X.680 38.4.1, YYYY-MM-DD from 1582 on)"
        return None
    if universal == Universal.TIME_OF_DAY:
        m = _TIME_OF_DAY.fullmatch(text)
        if m is None or not _clock_ok(int(m[1]), int(m[2]), int(m[3])):
            return f"{text!a:.80} is not a TIME-OF-DAY (X.680 38.4.2, hh:mm:ss)"
        return None
    if universal == Universal.DATE_TIME:
        m = _DATE_TIME.fullmatch(text)
        if (
            m is None
            or int(m[1]) < _FIRST_BASIC_YEAR
            or not _day_ok(int(m[1]), int(m[2]), int(m[3]))
            or not _clock_ok(int(m[4]), int(m[5]), int(m[6]))
        ):
            return (
                f"{text!a:.80} is not a DATE-TIME (X.680 38.4.3, YYYY-MM-DDThh:mm:ss from 1582 on)"
            )
        return None
    if universal == Universal.DURATION:
        if len(text) > MAX_DECIMAL_DIGITS:
            return f"a DURATION of {len(text)} characters is longer than this model holds"
        if duration_parts(text) is None:
            return f"{text!a:.80} is not a DURATION (X.680 38.4.4, PnYnMnDTnHnMnS or PnW)"
        return None
    return (
        f"{Universal(universal).name}: its value set is built from X.680 38 property settings, "
        f"which this compiler does not model"
    )


def text_violation(universal: int, text: str) -> str | None:
    """Why `text` is no value of `universal`, a type whose values are `str`: a restricted character
    string, an IRI or a time. JER, XER and GSER each ask it of what they write and of what they read;
    the rules of octets have it from the codec of the contents octets that they share."""
    if is_restricted_string(universal):
        return string_violation(universal, text)
    if universal in (Universal.OID_IRI, Universal.RELATIVE_OID_IRI):
        return iri_violation(universal, text)
    return time_violation(universal, text)


def duration_parts(text: str) -> tuple[tuple[str, str, str], ...] | None:
    """The elements `text`, a DURATION's notation, writes: (element, digits, fraction digits) each,
    most significant first, or None when it is not one. Only the last may have a fraction, and no
    element's digits have a leading zero, which would be a second spelling of its number."""
    match = _DURATION.fullmatch(text)
    if match is None or match["time"] == "T":
        return None
    parts = []
    for element in DURATION_ELEMENTS:
        if match[element] is not None:
            digits, _, fraction = match[element].replace(",", ".").partition(".")
            if not is_number_form(digits):
                return None
            parts.append((element, digits, fraction))
    if not parts or any(fraction for _element, _digits, fraction in parts[:-1]):
        return None
    return tuple(parts)


_DESIGNATOR = dict(zip(DURATION_ELEMENTS, "YMWDHMS"))


def duration_text(parts) -> str:
    """The canonical notation of a DURATION of these elements (`duration_parts`): X.690 11.9.1's,
    which has a full stop before a fraction and no zero element but the last."""
    kept = [part for part in parts[:-1] if part[1] != "0"] + [parts[-1]]
    out, in_day = "P", False
    for element, digits, fraction in kept:
        if element in ("hours", "minutes", "seconds") and not in_day:
            out, in_day = out + "T", True
        out += digits + (f".{fraction}" if fraction else "") + _DESIGNATOR[element]
    return out


def canonical_time(universal: int, text: str) -> str:
    """The one notation that X.690 §11 gives what `text` names, refused where it names nothing: of a
    GeneralizedTime and a UTCTime §11.7's and §11.8's (`_in_utc`), of a DURATION §11.9.1's. A DATE,
    a TIME-OF-DAY and a DATE-TIME have one notation each: no fraction, no time difference and no
    interval for §11.9.1's a) to d) to rewrite."""
    problem = time_violation(universal, text)
    if problem:
        raise Asn1Error(problem)
    if universal == Universal.DURATION:
        return duration_text(duration_parts(text))
    return _in_utc(universal, text) if universal in _INSTANTS else text


#: The two times that X.690 §11 has in UTC, whatever clock they are written by.
_INSTANTS = frozenset({Universal.UTC_TIME, Universal.GENERALIZED_TIME})


def _in_utc(universal: int, text: str) -> str:
    """X.690 §11.7 and §11.8: the instant that `text` names, one that `time_violation` has no fault to
    find with, by the clock of UTC, with its seconds, and with a fraction of them where that is not zero,
    without a zero at its end. Midnight begins a day: no hour is the 24th (X.680 46.2, 47.3). A leap second
    is the 60th of its minute by every clock, and no second of the next. A GeneralizedTime that does not
    say how far its clock is from UTC (X.680 46.3 a) names none."""
    utc = universal == Universal.UTC_TIME
    *clock, zone = (_UTC if utc else _GENERALIZED).fullmatch(text).groups()
    fraction = "" if utc else clock.pop() or ""
    if zone is None:
        raise Asn1Error(
            f"{text!a:.80} is a local time that does not say how far it is from UTC, and the canonical "
            f"rules have a GeneralizedTime in UTC alone (X.690 11.7.1)"
        )
    # The fraction is one of the last element there: of a minute, or of an hour (X.680 46.3 a 3).
    unit = 1 if clock[5] is not None else 60 if clock[4] is not None else 3600
    digits, carry = [], 0
    for digit in reversed(fraction):  # of any number, so never one `int` of them all
        carry, left = divmod(carry + int(digit) * unit, 10)
        digits.append(str(left))
    fraction = "".join(reversed(digits)).rstrip("0")
    year, month, day, hours, minutes, seconds = (int(field or 0) for field in clock)
    minutes += hours * 60 + carry // 60
    seconds += carry % 60
    if zone != "Z":  # UTC is the local time less what follows it (X.680 46.3 c, 47.3 c)
        ahead = int(zone[1:3]) * 60 + int(zone[3:] or 0)
        minutes += ahead if zone[0] == "-" else -ahead
    step, minutes = divmod(minutes, 1440)  # to the day before, to none, or to the day after
    if utc:
        year += 2000 if year < 50 else 1900
    year, month, day = _day_beside(year, month, day, step)
    if not 0 <= year <= 9999:
        raise Asn1Error(f"{text!a:.80} is in UTC of a year that has not four digits (X.690 11.7.1)")
    out = f"{year % 100:02d}" if utc else f"{year:04d}"
    out += f"{month:02d}{day:02d}{minutes // 60:02d}{minutes % 60:02d}{seconds:02d}"
    return out + (f".{fraction}Z" if fraction else "Z")


def _day_beside(year: int, month: int, day: int, step: int) -> tuple[int, int, int]:
    """The day `step` days after this one, by -1, 0 or 1."""
    if _day_ok(year, month, day + step):
        return year, month, day + step
    year, month = year + (month + step - 1) // 12, (month + step - 1) % 12 + 1
    if step > 0:
        return year, month, 1
    return year, month, next(last for last in (31, 30, 29, 28) if _day_ok(year, month, last))


def _hold_calendar(universal: int, value: str) -> None:
    """A time's digits name an instant, or the value is refused. Every codec checked only the
    spelling: `991331235959Z` (month 13) and `20240230000000Z` (30 February) passed DER, PER,
    OER, XER and JER, while the constraint checker refused them -- two predicates (L14)."""
    problem = time_violation(universal, value)
    if problem:
        raise Asn1Error(problem)


def encode_utctime(value: str) -> bytes:
    """§8.25 + §11.8: YYMMDDHHMMSSZ, however the value's text spells the instant (`canonical_time`)."""
    if not isinstance(value, str):
        raise Asn1Error(f"UTCTime: expected str, got {type(value).__name__}")
    return canonical_time(Universal.UTC_TIME, value).encode("ascii")


def decode_utctime(content: bytes, *, der: bool = False) -> str:
    try:
        value = content.decode("ascii")
    except UnicodeDecodeError as exc:
        raise Asn1Error(f"UTCTime contents are not ASCII: {exc}") from exc
    if der and not _UTCTIME_DER.fullmatch(value):
        raise Asn1Error(f"DER UTCTime must be YYMMDDHHMMSSZ (X.690 11.8), got {value!a:.80}")
    if not _UTCTIME_BER.fullmatch(value):
        raise Asn1Error(
            f"UTCTime contents are not X.680 47.3's YYMMDDhhmm[ss](Z|+-hhmm): {value!a:.80}"
        )
    _hold_calendar(Universal.UTC_TIME, value)
    return value


def encode_generalizedtime(value: str) -> bytes:
    """§8.25 + §11.7: YYYYMMDDHHMMSS[.f]Z, however the value's text spells the instant (`canonical_time`)."""
    if not isinstance(value, str):
        raise Asn1Error(f"GeneralizedTime: expected str, got {type(value).__name__}")
    return canonical_time(Universal.GENERALIZED_TIME, value).encode("ascii")


def decode_generalizedtime(content: bytes, *, der: bool = False) -> str:
    try:
        value = content.decode("ascii")
    except UnicodeDecodeError as exc:
        raise Asn1Error(f"GeneralizedTime contents are not ASCII: {exc}") from exc
    if der:
        if not _GENTIME_DER.fullmatch(value):
            raise Asn1Error(
                f"DER GeneralizedTime must be YYYYMMDDHHMMSS[.f]Z (X.690 11.7), got {value!a:.80}"
            )
        if "." in value and value.rstrip("Z").endswith("0"):
            raise Asn1Error(
                f"DER GeneralizedTime omits trailing fractional zeros (X.690 11.7.3), got {value!a:.80}"
            )
    if not _GENTIME_BER.fullmatch(value):
        raise Asn1Error(
            f"GeneralizedTime contents are not X.680 46.3's YYYYMMDDhh[mm[ss]][.f][Z|+-hh[mm]]: "
            f"{value!a:.80}"
        )
    _hold_calendar(Universal.GENERALIZED_TIME, value)
    return value


# --- 8.26 TIME and the types that are made of it ----------------------------------

#: §8.26.2.2, §8.26.3.2, §8.26.4.2: the contents octets of the three types whose notation has one
#: width are its digits, so the separators §8.26 removes go back where each stood.
_TIME_DIGITS = {
    Universal.DATE: ((4, 2, 2), "{}-{}-{}"),
    Universal.TIME_OF_DAY: ((2, 2, 2), "{}:{}:{}"),
    Universal.DATE_TIME: ((4, 2, 2, 2, 2, 2), "{}-{}-{}T{}:{}:{}"),
}


def encode_time(universal: int, notation: str) -> bytes:
    """§8.26, over §11.9.1's canonical notation: a DATE's, a TIME-OF-DAY's and a DATE-TIME's
    digits, and a DURATION without its `P`. TIME, whose value set X.680 §38 builds from property
    settings this model does not carry, is refused by name."""
    text = canonical_time(universal, notation)
    if universal == Universal.DURATION:
        return text[1:].encode("ascii")
    return re.sub("[-:T]", "", text).encode("ascii")


def decode_time(universal: int, content: bytes, *, der: bool = False) -> str:
    """§8.26: the notation the contents octets were made from, in its canonical form, which is the
    only one DER writes (§11.9.1)."""
    name = Universal(universal).name.replace("_", "-")
    try:
        text = content.decode("ascii")
    except UnicodeDecodeError as exc:
        raise Asn1Error(f"{name} contents are not ASCII: {exc}") from exc
    if universal in _TIME_DIGITS:
        widths, shape = _TIME_DIGITS[universal]
        if len(text) != sum(widths) or not is_ascii_digits(text):
            raise Asn1Error(f"{name} contents {text!a:.80} are not its X.690 8.26 form")
        cuts = [0]
        for width in widths:
            cuts.append(cuts[-1] + width)
        return canonical_time(universal, shape.format(*(text[a:b] for a, b in zip(cuts, cuts[1:]))))
    canonical = canonical_time(universal, f"P{text}")
    if der and canonical != f"P{text}":
        raise Asn1Error(
            f"DER writes the {name} {text!a:.80} as {canonical[1:]!a:.80}: a full stop before a fraction, "
            f"and no zero element but the last (X.690 11.9.1)"
        )
    return canonical


__all__ = [
    "BitString",
    "DURATION_ELEMENTS",
    "MAX_DECIMAL_DIGITS",
    "MAX_NAMED_BITS",
    "TIME_TYPES",
    "MAX_REAL_EXPONENT",
    "MAX_SUBIDENTIFIER",
    "base2_parts",
    "base10_parts",
    "base10_value",
    "binary64",
    "exact_binary64",
    "real_violation",
    "canonical_time",
    "decimal_integer",
    "dotted_arcs",
    "duration_parts",
    "duration_text",
    "integer_text",
    "value_shown",
    "iri_violation",
    "oid_violation",
    "string_violation",
    "text_violation",
    "time_violation",
    "trimmed_bits",
    "widened_bits",
    "REAL_MINUS_INFINITY",
    "REAL_MINUS_ZERO",
    "REAL_NOT_A_NUMBER",
    "REAL_PLUS_INFINITY",
    "decode_bitstring",
    "decode_boolean",
    "decode_enumerated",
    "decode_generalizedtime",
    "decode_integer",
    "decode_null",
    "decode_octetstring",
    "decode_oid",
    "decode_oid_iri",
    "decode_real",
    "decode_relative_oid",
    "decode_relative_oid_iri",
    "decode_string",
    "decode_string_octets",
    "decode_time",
    "decode_utctime",
    "encode_bitstring",
    "encode_boolean",
    "encode_enumerated",
    "encode_generalizedtime",
    "encode_integer",
    "encode_oid",
    "encode_oid_iri",
    "encode_real",
    "encode_real_decimal",
    "encode_relative_oid",
    "encode_relative_oid_iri",
    "encode_string",
    "encode_time",
    "encode_utctime",
    "is_ascii_digits",
    "is_number_form",
]
