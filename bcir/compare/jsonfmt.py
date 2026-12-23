"""IF-10: the minimal compiled JSON format -- hypotheses H1 and H4, measured.

The interface roadmap's §5 asks whether JSON data can be compiled to an encoding that is minimal,
fast and canonical, and whether that encoding is anything other than ASN.1 with a schema. Four
hypotheses answer it. This module measures the two that need no schema:

* **H1, schemaless.** `MODULE`'s `JsonValue` is a JSON value as one ASN.1 type: a CHOICE of null,
  boolean, integer, a REAL within IEEE 754 binary64 (IF-8a), string, array and object, under
  canonical OER and unaligned PER. It is held against CBOR (RFC 8949's deterministic encoding) and
  MessagePack on the same values (`sizes`). The roadmap expects a STOP: without a schema there is
  little to take out of the bytes. It is measured so that the expectation becomes a number.
* **H4, canonical identity.** A document's content address is the SHA-256 of `canonical`: its
  value's canonical OER, members sorted by their keys' UTF-8 octets (`digest`). Two documents with
  equal JSON values must get one digest and unequal values never share one, as JCS (RFC 8785,
  `jcs`) gives one serialization per value. The test is a generated corpus with an adversarial
  key-order, number-spelling and string-escape set.

**What equal means.** A JSON number is an IEEE 754 double, as I-JSON (RFC 7493) and JCS read it.
`normalize` gives each value one Python spelling:
- a number with an integral value of at most 2**53 - 1 in magnitude is an `int`; any other is a
  `float`, so `1`, `1.0`, `1e0` and `10E-1` are one value, and so are `-0` and `0`;
- a string is its code points, whatever its escapes;
- an object's member order is not part of its value, and a duplicate key is refused (RFC 7493
  2.3), as no single value holds two.

CBOR and MessagePack encode these same normalized values, so every size is the same work.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal

#: H1's type: a JSON value, schemaless.
MODULE = """JsonFormat DEFINITIONS AUTOMATIC TAGS ::= BEGIN
JsonValue ::= CHOICE {
  null NULL,
  boolean BOOLEAN,
  integer INTEGER,
  real REAL (0 | WITH COMPONENTS { mantissa (-9007199254740991..9007199254740991), base (2),
    exponent (-1074..971) }),
  string UTF8String,
  array SEQUENCE OF JsonValue,
  object SEQUENCE OF Member
}
Member ::= SEQUENCE { key UTF8String, value JsonValue }
END
"""
#: The integers a double holds exactly: I-JSON's interoperable range (RFC 7493 2.2).
SAFE = (1 << 53) - 1


class JsonFormatError(ValueError):
    """A document with no single JSON value: a duplicate key, a lone surrogate, a non-finite
    number."""


def _pairs(pairs):
    seen = set()
    for key, _value in pairs:
        if key in seen:
            raise JsonFormatError(f"duplicate key {key!r} (RFC 7493 2.3)")
        seen.add(key)
    return dict(pairs)


def _number(x) -> int | float:
    if isinstance(x, int) and not isinstance(x, bool):
        if -SAFE <= x <= SAFE:
            return x
        x = float(x)  # past 2**53 a JSON number is the double nearest it (I-JSON, JCS)
    if not math.isfinite(x):
        raise JsonFormatError(f"{x} is no JSON number")
    if x == int(x) and -SAFE <= x <= SAFE:
        return int(x)  # 1.0 is 1, and -0 is 0
    return x


def normalize(value):
    """`value`, parsed JSON, in this module's one spelling per value (see the module's notes)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _number(value)
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise JsonFormatError("a lone surrogate is no Unicode string (RFC 7493 2.1)") from None
        return value
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in normalize_keys(value).items()}
    raise JsonFormatError(f"{type(value).__name__} is no JSON value")


def normalize_keys(obj: dict) -> dict:
    for key in obj:
        normalize(key)
    return obj


def parse(text: str):
    """A JSON text's normalized value; a duplicate key is refused."""
    return normalize(json.loads(text, object_pairs_hook=_pairs))


def to_asn1(value):
    """A normalized value as a value of `JsonValue`: an object's members in their keys' UTF-8
    order, so every object has one."""
    from bcir.asn1.codec import NULL

    if value is None:
        return ("null", NULL)
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, int):
        return ("integer", value)
    if isinstance(value, float):
        return ("real", value)
    if isinstance(value, str):
        return ("string", value)
    if isinstance(value, list):
        return ("array", [to_asn1(v) for v in value])
    members = sorted(value.items(), key=lambda kv: kv[0].encode("utf-8"))
    return ("object", [{"key": k, "value": to_asn1(v)} for k, v in members])


def types() -> dict:
    from bcir.frontends.asn1 import compile_module

    return compile_module(MODULE, "JsonFormat").types


def canonical(value, kinds: dict | None = None) -> bytes:
    """`value`'s canonical OER: the octets H4's identity is the digest of."""
    from bcir.asn1.oer import encode_oer

    return encode_oer((kinds or types())["JsonValue"], to_asn1(value))


def from_asn1(v):
    """A `JsonValue` value back as a normalized value."""
    alt, held = v
    if alt == "null":
        return None
    if alt in ("boolean", "integer", "real", "string"):
        return held
    if alt == "array":
        return [from_asn1(x) for x in held]
    return {m["key"]: from_asn1(m["value"]) for m in held}


def decode(data: bytes, kinds: dict | None = None):
    """Canonical OER octets back as a normalized value."""
    from bcir.asn1.oer import decode_oer

    return from_asn1(decode_oer((kinds or types())["JsonValue"], data))


def digest(value, kinds: dict | None = None) -> str:
    return hashlib.sha256(canonical(value, kinds)).hexdigest()


def plain(item):
    """A CBOR or MessagePack item read back as JSON's data model: a map's pairs become an object,
    and a repeated key is refused, since JSON's object has none (RFC 8259 4, RFC 7493 2.3)."""
    from bcir.formats.cbor import CborMap
    from bcir.formats.msgpack import MsgMap

    if isinstance(item, (CborMap, MsgMap)):
        out = {}
        for k, v in item.pairs:
            if not isinstance(k, str) or k in out:
                raise JsonFormatError(f"a map key {k!r} no JSON object carries")
            out[k] = plain(v)
        return out
    if isinstance(item, (list, tuple)):
        return [plain(v) for v in item]
    return item


def forms(value, kinds: dict | None = None) -> dict:
    """`value` in each H1 form: JSON text minified, CBOR deterministic, MessagePack, and
    `JsonValue` under canonical OER and unaligned PER. Each form must decode back to `value`, or
    the forms are not the same work and none is measured."""
    from bcir.asn1 import per
    from bcir.formats import cbor, msgpack

    kinds = kinds or types()
    out = {
        "json": json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        "cbor": cbor.encode(value, deterministic=True),
        "msgpack": msgpack.pack(value),
        "coer": canonical(value, kinds),
        "uper": per.encode_per(kinds["JsonValue"], to_asn1(value)),
    }
    back = {
        "json": lambda b: parse(b.decode("utf-8")),
        "cbor": lambda b: normalize(plain(cbor.decode(b))),
        "msgpack": lambda b: normalize(plain(msgpack.unpack(b))),
        "coer": lambda b: decode(b, kinds),
        "uper": lambda b: from_asn1(per.decode_per(b, kinds["JsonValue"])),
    }
    for form, octets in out.items():
        if back[form](octets) != value:
            raise JsonFormatError(f"{form} does not carry the value it measures")
    return out


def sizes(value, kinds: dict | None = None) -> dict:
    """The octets `value` takes in each H1 form (`forms`)."""
    return {form: len(octets) for form, octets in forms(value, kinds).items()}


#: The value kinds `uper_over_cbor` attributes octets to, in the record's column order.
KINDS = ("null", "boolean", "integer", "real", "string", "key", "array", "object")


def _cbor_head(n: int) -> int:
    """Octets of a CBOR head carrying `n` (RFC 8949 3): the kind and `n` in one octet below 24."""
    return 1 if n < 24 else 2 if n < 256 else 3 if n < 65536 else 5 if n < 1 << 32 else 9


def _per_length(n: int) -> int:
    """Bits of X.691 11.9's unconstrained length determinant for `n`, fragments included: an
    octet per fragment of 16K to 64K, then the rest's (zero included) in one octet below 128 or
    two below 16K."""
    bits = 0
    while n >= 16384:
        bits += 8
        n -= min(4, n // 16384) * 16384
    return bits + (8 if n < 128 else 16)


def uper_over_cbor(value) -> dict:
    """Where `JsonValue`'s unaligned PER spends bits against deterministic CBOR, by value kind:
    each value's PER bits (the CHOICE's three-bit index, then its body) less its CBOR head and
    body. Keys carry no index. The sum, added to CBOR's octets and padded once, is PER's
    octets, so the attribution is exact (the measuring tool holds it to that)."""
    from bcir.asn1.values import encode_real
    from bcir.formats import cbor

    bits = dict.fromkeys(KINDS, 0)
    stack = [value]
    while stack:
        x = stack.pop()
        if x is None:
            bits["null"] += 3 - 8
        elif isinstance(x, bool):
            bits["boolean"] += 3 + 1 - 8
        elif isinstance(x, int):
            octets = (x + (x < 0)).bit_length() // 8 + 1  # two's complement, X.691 12.2.6
            bits["integer"] += 3 + _per_length(octets) + 8 * octets - 8 * len(cbor.encode(x))
        elif isinstance(x, float):
            body = len(encode_real(x))
            bits["real"] += (
                3 + _per_length(body) + 8 * body - 8 * len(cbor.encode(x, deterministic=True))
            )
        elif isinstance(x, str):
            n = len(x.encode("utf-8"))
            bits["string"] += 3 + _per_length(n) - 8 * _cbor_head(n)
        elif isinstance(x, list):
            bits["array"] += 3 + _per_length(len(x)) - 8 * _cbor_head(len(x))
            stack.extend(x)
        else:
            bits["object"] += 3 + _per_length(len(x)) - 8 * _cbor_head(len(x))
            for k, v in x.items():
                n = len(k.encode("utf-8"))
                bits["key"] += _per_length(n) - 8 * _cbor_head(n)
                stack.append(v)
    return bits


def attribution(value, octets: dict) -> dict:
    """`uper_over_cbor` in octets, each kind's rounded; refused unless its bits, added to CBOR's
    octets and padded once, are exactly UPER's (`octets` as `sizes` gives them)."""
    bits = uper_over_cbor(value)
    if (8 * octets["cbor"] + sum(bits.values()) + 7) // 8 != octets["uper"]:
        raise JsonFormatError("the attribution does not sum to UPER's octets")
    return {kind: round(b / 8) for kind, b in bits.items()}


# --- JCS, RFC 8785: H4's comparator -----------------------------------------------------------------


def jcs_number(x: int | float) -> str:
    """RFC 8785 3.2.2.3: ECMAScript's Number serialization of a double."""
    x = float(x)
    if x == 0:
        return "0"
    if not math.isfinite(x):
        raise JsonFormatError("JCS has no spelling for a non-finite number")
    sign = "-" if x < 0 else ""
    t = Decimal(repr(abs(x))).normalize().as_tuple()  # repr: the shortest digits that round-trip
    digits = "".join(map(str, t.digits))
    k = len(digits)
    n = t.exponent + k  # x = 0.d1..dk * 10**n
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * (-n) + digits
    e = n - 1
    mantissa = digits[0] + ("." + digits[1:] if k > 1 else "")
    return f"{sign}{mantissa}e{'+' if e >= 0 else '-'}{abs(e)}"


#: RFC 8785 3.2.2.2: the two-character escapes, the only ones besides \u00XX for other controls.
_SHORT = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _jcs_string(s: str) -> str:
    out = ['"']
    for ch in s:
        if ch in _SHORT:
            out.append(_SHORT[ch])
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out) + '"'


def jcs(value) -> str:
    """RFC 8785's canonical JSON of a normalized value: members sorted by their keys' UTF-16 code
    units, numbers as ECMAScript writes them, the string escapes §3.2.2.2 names and no others."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return jcs_number(value)
    if isinstance(value, str):
        return _jcs_string(value)
    if isinstance(value, list):
        return "[" + ",".join(jcs(v) for v in value) + "]"
    members = sorted(value.items(), key=lambda kv: kv[0].encode("utf-16-be"))
    return "{" + ",".join(f"{_jcs_string(k)}:{jcs(v)}" for k, v in members) + "}"


# --- H4's adversarial corpus ------------------------------------------------------------------------

#: Keys whose UTF-8 and UTF-16 orders differ (U+E000 sorts after U+1F600 in UTF-8, before it in
#: UTF-16), keys that differ only in case or by a combining mark, and a key needing escapes.
_KEYS = ("a", "A", "b", "id", "id_str", "\ue000", "\U0001f600", "e\u0301", "\u00e9", 'q"\\', "")
_STRINGS = ("", "x", "/", "\u00e9", "e\u0301", "\U0001f600", "a\nb\tc", "\x00\x1f", '"\\', "\u2028")
_FLOATS = (0.5, -0.25, 0.1, 0.30000000000000004, 1e21, 1e-7, 1e-6, 5e-324, 1.7976931348623157e308,
           123.456, -1e100, 1.0000000000000002, 9007199254740994.0)  # fmt: skip
_INTS = (0, 1, -1, 7, 255, 256, -129, SAFE, -SAFE, SAFE + 2, 1 << 60, (1 << 64) + 1)


def random_value(rng, depth: int = 0):
    """A JSON value drawn for H4: every kind, numbers at the spellings' and doubles' edges."""
    kinds = ["null", "bool", "int", "float", "string"] + (
        ["array", "object"] * 2 if depth < 3 else []
    )
    kind = rng.choice(kinds)
    if kind == "null":
        return None
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "int":
        return normalize(rng.choice(_INTS))
    if kind == "float":
        return normalize(rng.choice(_FLOATS))
    if kind == "string":
        return rng.choice(_STRINGS)
    if kind == "array":
        return [random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    keys = rng.sample(_KEYS, rng.randrange(5))
    return {k: random_value(rng, depth + 1) for k in keys}


def _spell_number(rng, x: int | float) -> str:
    """One of the JSON spellings of `x`'s value (RFC 8259 6's grammar): its exact digits D times
    10**E written plain, with the point moved, with an exponent of either case and sign, or with
    zeros padded on; zero also as `-0` and `0.0e7`."""
    if x == 0:
        return rng.choice(("0", "-0", "0.0", "0e0", "-0.0E+3", "0.000"))
    t = Decimal(repr(float(x)) if isinstance(x, float) else str(x)).normalize().as_tuple()
    sign = "-" if t.sign else ""
    d, e = "".join(map(str, t.digits)), t.exponent  # value = d * 10**e, d without leading zeros

    def plain(d: str, e: int) -> str:
        if e >= 0:
            return d + "0" * e
        k = -e
        return d[:-k] + "." + d[-k:] if k < len(d) else "0." + "0" * (k - len(d)) + d

    form = rng.randrange(5)
    if form == 0:
        body = plain(d, e)
    elif form == 1:  # scientific: d1.d2...dk e(n-1)
        body = (
            d[0] + ("." + d[1:] if len(d) > 1 else "") + rng.choice("eE") + f"{e + len(d) - 1:+d}"
        )
    elif form == 2:  # the digits as they are, the exponent bare when positive
        body = d + rng.choice("eE") + (str(e) if e >= 0 and rng.random() < 0.5 else f"{e:+d}")
    elif form == 3:  # zeros padded on, the exponent made up for them
        pad = rng.randrange(1, 4)
        body = d + "0" * pad + "e" + f"{e - pad:+d}"
    else:  # plain, with a fraction of zeros where there is none
        body = plain(d, e)
        body += ("" if "." in body else ".") + "0" * rng.randrange(1, 3)
    return sign + body


def _spell_string(rng, s: str) -> str:
    out = ['"']
    for ch in s:
        cp = ord(ch)
        if ch in '"\\' or cp < 0x20 or rng.random() < 0.3:
            if cp > 0xFFFF:  # a surrogate pair, the only escape JSON has for it
                hi, lo = 0xD800 + ((cp - 0x10000) >> 10), 0xDC00 + ((cp - 0x10000) & 0x3FF)
                out.append(f"\\u{hi:04x}\\u{lo:04X}")
            elif ch == "/" and rng.random() < 0.5:
                out.append("\\/")
            else:
                out.append(f"\\u{cp:04x}" if rng.random() < 0.5 else f"\\u{cp:04X}")
        else:
            out.append(ch)
    return "".join(out) + '"'


def spell(rng, value) -> str:
    """A JSON text of `value` chosen adversarially: members shuffled, numbers and strings respelled,
    whitespace scattered."""
    ws = rng.choice(("", " ", "\n", "\t", " \r\n "))
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return _spell_number(rng, value)
    if isinstance(value, str):
        return _spell_string(rng, value)
    if isinstance(value, list):
        return "[" + ws + ("," + ws).join(spell(rng, v) for v in value) + ws + "]"
    items = list(value.items())
    rng.shuffle(items)
    return (
        "{"
        + ws
        + ("," + ws).join(f"{_spell_string(rng, k)}{ws}:{ws}{spell(rng, v)}" for k, v in items)
        + "}"
    )


def identity_census(seed: int, count: int, variants: int, kinds: dict | None = None) -> dict:
    """H4 over a generated corpus: `count` values, each respelled `variants` times. Returns the
    counts of values, texts, distinct digests and distinct JCS forms, and every failure: a value
    whose texts reach two digests or two JCS forms, or two values whose digests agree while their
    JCS forms differ (or the other way)."""
    import random

    rng = random.Random(seed)
    kinds = kinds or types()
    by_digest: dict[str, str] = {}
    failures = []
    texts = 0
    for i in range(count):
        value = random_value(rng)
        seen_d, seen_j = set(), set()
        for _ in range(variants):
            text = spell(rng, value)
            texts += 1
            got = parse(text)
            seen_d.add(digest(got, kinds))
            seen_j.add(jcs(got))
        if len(seen_d) != 1 or len(seen_j) != 1:
            failures.append(
                f"value {i}: {len(seen_d)} digests and {len(seen_j)} JCS forms over its texts"
            )
            continue
        (d,), (j,) = seen_d, seen_j
        if decode(canonical(value, kinds), kinds) != value:
            failures.append(f"value {i}: its canonical form does not decode back to it")
        if by_digest.setdefault(d, j) != j:
            failures.append(f"value {i}: its digest is another value's (JCS {j[:40]!r})")
    jcs_forms = set(by_digest.values())
    if len(jcs_forms) != len(by_digest):
        failures.append(f"{len(by_digest)} digests for {len(jcs_forms)} JCS forms")
    return {
        "values": count,
        "texts": texts,
        "digests": len(by_digest),
        "jcs": len(jcs_forms),
        "failures": failures,
    }
