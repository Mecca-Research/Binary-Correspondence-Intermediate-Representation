"""IF-15: CBOR (RFC 8949) -- the data model, preferred and deterministic encoding, and a decoder
whose policies are declared, not implied.

**The data model** (RFC 8949 §2, §3): unsigned and negative integers as Python `int` (a value
outside 64 bits travels as a bignum, tag 2 or 3, §3.4.3), byte strings as `bytes`, text strings as
`str` (well-formed UTF-8, §3.1), arrays as `list`, maps as `CborMap` (an ordered list of pairs,
since a CBOR map key may be any data item and a Python dict cannot hold a list as a key), floats
as `float`, `False`, `True`, `None` (null), `UNDEFINED`, `Simple(n)` for the other simple values,
and `Tag(number, item)`.

**Writing.** Preferred serialization (§4.1): every head in its shortest form, every length
definite, and a float in the shortest of half, single and double precision that keeps its value. A NaN
is one value here, whatever its significand, and `f97e00` is how it is written (§4.2.2). `encode(..., deterministic=True)` adds RFC 8949 §4.2.1's Core
Deterministic Encoding: map keys sorted by their encodings' bytewise lexicographic order. A bignum is
written only where the integer does not fit 64 bits (§3.4.3: preferred). What the reader would refuse as
invalid is not written: a map with two equal keys, a tag that §3.4 defines around something else than
its definition has.

**Reading**, with the policies RFC 8949 leaves to an application declared in `Policy`:

* well-formedness (§3, Appendix F) is never a policy: a reserved additional information value
  (28-30), a break outside an indefinite item, an indefinite-length chunk of another major
  type, a simple value below 32 in two octets (§3.3), a truncated item and trailing octets are
  refused, by name;
* validity: a text string that is not UTF-8 is refused (§5.3.1), and so is a tag that §3.4 defines
  around an item of another type: 0, 1, 2 to 5, 24 and 32 to 36 (21 to 23 may have any item). What the
  content says is the application's to check (§5.3.2): the text of a date, a URI, the octets of tag 24.
  A tag that is not known is carried, never refused;
* `duplicates` -- "refuse" (the default; §5.6 lets a decoder refuse) or "last" / "first". Two keys are
  one where §5.6.1 has them equal (`identity`), however each was written: 1 in one octet and in two, a
  string in chunks and in one piece, a map in two orders, an integer and the bignum of its value;
* `deterministic` -- refuse anything §4.2.1 would not write: a head longer than needed, an
  indefinite length, an unsorted map, a float with a shorter exact form;
* `max_depth` and `max_items` bound nesting and the items one call may produce.

Every exit is a value or a `CborError` (docs/security/laws.md L1).
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass

from bcir.refusals import Refusal, value_shown

MAX_DEPTH = 256
MAX_ITEMS = 1 << 20


class CborError(Refusal, ValueError):
    """Octets refused: not well-formed, not valid, or against a declared policy."""


@dataclass(frozen=True)
class Tag:
    number: int
    item: object


def _is_number(value, most: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= most


@dataclass(frozen=True)
class Simple:
    value: int

    def __post_init__(self):
        if not _is_number(self.value, 255) or 20 <= self.value <= 31:
            raise CborError(
                f"simple({value_shown(self.value)}) is not an unassigned simple value "
                f"(RFC 8949 §3.3)"
            )


class _Undefined:
    def __repr__(self) -> str:
        return "undefined"


UNDEFINED = _Undefined()


@dataclass(frozen=True)
class CborMap:
    """A map as its pairs, in the order read or given."""

    pairs: tuple = ()

    @classmethod
    def of(cls, mapping: dict) -> "CborMap":
        return cls(tuple(mapping.items()))


@dataclass(frozen=True)
class Policy:
    duplicates: str = "refuse"
    deterministic: bool = False
    max_depth: int = MAX_DEPTH
    max_items: int = MAX_ITEMS
    tags: bool = True  # check the tags RFC 8949 §3.4 defines

    def __post_init__(self):
        if self.duplicates not in ("refuse", "first", "last"):
            raise ValueError(f"duplicates are refused, first or last, not {self.duplicates!r}")


STRICT = Policy()
DETERMINISTIC = Policy(deterministic=True)


# --- items as the data model has them -------------------------------------------------------------


def identity(item, known: dict | None = None):
    """What an item is in the data model: equal for two items exactly where §5.6.1 has them equal. 1 is
    not 1.0, -0.0 is 0.0, a NaN is a NaN, and a map has no order. `known` keeps the items with items in
    them that were asked for, by their `id`, each beside what it is, so that keys within keys are gone
    through once; an array stands in a set, which keeps its hash as a tuple does not."""
    if isinstance(item, float):
        return float, item if item == item else "NaN"
    for kind in (bool, int, str):
        if isinstance(item, kind):
            return kind, item
    if isinstance(item, (bytes, bytearray)):
        return bytes, bytes(item)
    if known is not None and id(item) in known:
        return known[id(item)][1]
    if _is_bignum(item):
        same = int, bignum(item.number, item.item)
    elif isinstance(item, Tag):
        same = "tag", item.number, identity(item.item, known)
    elif isinstance(item, (list, tuple)):
        same = "array", frozenset([tuple([identity(x, known) for x in item])])
    elif isinstance(item, (CborMap, dict)):
        pairs = item.pairs if isinstance(item, CborMap) else item.items()
        same = "map", frozenset([(identity(k, known), identity(v, known)) for k, v in pairs])
    else:
        return type(item), item
    if known is not None:
        known[id(item)] = (item, same)
    return same


def bignum(number: int, octets: bytes) -> int:
    """The integer that tag 2 or 3 around these octets is (§3.4.3)."""
    n = int.from_bytes(octets, "big")
    return n if number == 2 else -1 - n


def _is_bignum(x) -> bool:
    return isinstance(x, Tag) and x.number in (2, 3) and isinstance(x.item, (bytes, bytearray))


def _basic(x) -> bool:
    """Whether an item is an integer of major type 0 or 1."""
    return type(x) is int and -(1 << 64) <= x < 1 << 64


def _tag_violation(n: int, x) -> str | None:
    """What a tag that §3.4 defines has in the place of what its definition says."""
    if n == 0 and not isinstance(x, str):
        return "tag 0 holds a text string (RFC 8949 §3.4.1)"
    if n == 1 and not (_basic(x) or isinstance(x, float)):
        return "tag 1 holds an integer or a float (RFC 8949 §3.4.2)"
    if n in (2, 3) and not isinstance(x, (bytes, bytearray)):
        return f"tag {n} holds a byte string (RFC 8949 §3.4.3)"
    if n in (4, 5):
        two = isinstance(x, (list, tuple)) and len(x) == 2
        if not (two and _basic(x[0]) and (type(x[1]) is int or _is_bignum(x[1]))):
            return f"tag {n} holds an array of two integers, [exponent, mantissa] (RFC 8949 §3.4.4)"
    if n == 24 and not isinstance(x, (bytes, bytearray)):
        return "tag 24 holds a byte string (RFC 8949 §3.4.5.1)"
    if 32 <= n <= 36 and not isinstance(x, str):
        return f"tag {n} holds a text string (RFC 8949 §3.4.5.3)"
    return None


# --- writing --------------------------------------------------------------------------------------


def _head(major: int, n: int) -> bytes:
    if n < 24:
        return bytes([major << 5 | n])
    if n < 1 << 8:
        return bytes([major << 5 | 24, n])
    if n < 1 << 16:
        return bytes([major << 5 | 25]) + n.to_bytes(2, "big")
    if n < 1 << 32:
        return bytes([major << 5 | 26]) + n.to_bytes(4, "big")
    return bytes([major << 5 | 27]) + n.to_bytes(8, "big")


def _float(x: float) -> bytes:
    if math.isnan(x):
        return b"\xf9\x7e\x00"
    try:
        h = struct.pack(">e", x)
        if struct.unpack(">e", h)[0] == x or (math.isinf(x)):
            return b"\xf9" + h
    except OverflowError:
        pass
    try:
        s = struct.pack(">f", x)
        if struct.unpack(">f", s)[0] == x:
            return b"\xfa" + s
    except OverflowError:
        pass
    return b"\xfb" + struct.pack(">d", x)


def encode(item, *, deterministic: bool = False) -> bytes:
    """`item` in preferred serialization; with `deterministic`, RFC 8949 §4.2.1's."""
    out = bytearray()
    _write(item, out, deterministic, 0, {})
    return bytes(out)


def _write(item, out: bytearray, det: bool, depth: int, known: dict) -> None:
    if depth > MAX_DEPTH:
        raise CborError(f"nesting past {MAX_DEPTH}")
    if item is False:
        out += b"\xf4"
    elif item is True:
        out += b"\xf5"
    elif item is None:
        out += b"\xf6"
    elif item is UNDEFINED:
        out += b"\xf7"
    elif isinstance(item, Simple):
        out += bytes([0xE0 | item.value]) if item.value < 24 else bytes([0xF8, item.value])
    elif isinstance(item, int):
        if 0 <= item < 1 << 64:
            out += _head(0, item)
        elif -(1 << 64) <= item < 0:
            out += _head(1, -1 - item)
        else:  # a bignum (§3.4.3): the shortest big-endian magnitude, no leading zero
            n = item if item >= 0 else -1 - item
            mag = n.to_bytes((n.bit_length() + 7) // 8, "big")
            out += _head(6, 2 if item >= 0 else 3) + _head(2, len(mag)) + mag
    elif isinstance(item, float):
        out += _float(item)
    elif isinstance(item, (bytes, bytearray)):
        out += _head(2, len(item)) + bytes(item)
    elif isinstance(item, str):
        try:
            raw = item.encode("utf-8")
        except UnicodeEncodeError:
            raise CborError(
                "a text string holding a lone surrogate is not UTF-8 (RFC 8949 §3.1)"
            ) from None
        out += _head(3, len(raw)) + raw
    elif isinstance(item, (list, tuple)):
        out += _head(4, len(item))
        for x in item:
            _write(x, out, det, depth + 1, known)
    elif isinstance(item, (CborMap, dict)):
        pairs = item.pairs if isinstance(item, CborMap) else tuple(item.items())
        encoded, keys = [], set()
        for k, v in pairs:
            kb = bytearray()
            _write(k, kb, det, depth + 1, known)
            vb = bytearray()
            _write(v, vb, det, depth + 1, known)
            encoded.append((bytes(kb), bytes(vb)))
            keys.add(identity(k, known))
        if len(keys) != len(pairs):
            raise CborError("a map with two equal keys is not valid (RFC 8949 §5.3.1)")
        if det:
            encoded.sort(key=lambda kv: kv[0])
        out += _head(5, len(encoded))
        for kb, vb in encoded:
            out += kb + vb
    elif isinstance(item, Tag):
        if not _is_number(item.number, (1 << 64) - 1):
            raise CborError(f"tag {value_shown(item.number)} is outside 0..2**64-1")
        wrong = _tag_violation(item.number, item.item)
        if wrong:
            raise CborError(wrong)
        if _is_bignum(item):  # as the integer that it is
            return _write(bignum(item.number, item.item), out, det, depth, known)
        out += _head(6, item.number)
        _write(item.item, out, det, depth + 1, known)
    else:
        raise CborError(f"no CBOR data item for {type(item).__name__}")


# --- reading --------------------------------------------------------------------------------------


_BREAK = object()


class _Reader:
    def __init__(self, data: bytes, policy: Policy):
        self.d = data
        self.i = 0
        self.p = policy
        self.items = 0
        self.known: dict = {}  # what the keys are, and the items in them (`identity`)

    def fail(self, message: str):
        raise CborError(f"octet {self.i}: {message}")

    def take(self, n: int) -> bytes:
        if self.i + n > len(self.d):
            self.fail(f"the item is truncated: {n} more octets needed, {len(self.d) - self.i} left")
        b = self.d[self.i : self.i + n]
        self.i += n
        return b

    def argument(self, ai: int, major: int) -> int | None:
        """The head's argument, None for an indefinite length; refusals for 28-30 and, under
        the deterministic policy, any argument longer than needed."""
        if ai < 24:
            return ai
        if ai in (28, 29, 30):
            self.fail(f"additional information {ai} is reserved (RFC 8949 §3)")
        if ai == 31:
            return None
        width = 1 << (ai - 24)
        start = self.i
        n = int.from_bytes(self.take(width), "big")
        if self.p.deterministic and major != 7:
            shortest = (
                0 if n < 24 else 1 if n < 1 << 8 else 2 if n < 1 << 16 else 4 if n < 1 << 32 else 8
            )
            if width != shortest:
                self.i = start
                self.fail(
                    f"{n} written in {width} octets where {shortest} suffice (RFC 8949 §4.2.1)"
                )
        return n

    def next(self):
        """The data item that begins here, within none."""
        try:
            x = self.item(0)
        except RecursionError:  # pragma: no cover - max_depth stops it first
            raise CborError("nesting too deep") from None
        if x is _BREAK:
            self.i -= 1
            self.fail("a break outside an indefinite-length item (RFC 8949 §3.2.1)")
        return x

    def item(self, depth: int):
        if depth > self.p.max_depth:
            self.fail(f"nesting past {self.p.max_depth}")
        self.items += 1
        if self.items > self.p.max_items:
            self.fail(f"more than {self.p.max_items} items")
        ib = self.take(1)[0]
        major, ai = ib >> 5, ib & 31
        if major == 7:
            return self.simple(ai)
        n = self.argument(ai, major)
        if major == 0:
            if n is None:
                self.fail("an unsigned integer has no indefinite length (RFC 8949 §3.2)")
            return n
        if major == 1:
            if n is None:
                self.fail("a negative integer has no indefinite length (RFC 8949 §3.2)")
            return -1 - n
        if major in (2, 3):
            if n is None:
                if self.p.deterministic:
                    self.fail(
                        "an indefinite-length string (RFC 8949 §4.2.1 requires definite lengths)"
                    )
                chunks = []
                while True:
                    if self.i < len(self.d) and self.d[self.i] == 0xFF:
                        self.i += 1
                        break
                    cb = self.take(1)[0]
                    if cb >> 5 != major or cb & 31 == 31:
                        self.i -= 1
                        self.fail(
                            "an indefinite-length string's chunk is not a definite string of its type (RFC 8949 §3.2.3)"
                        )
                    m = self.argument(cb & 31, major)
                    chunks.append(self.take(m))
                raw = b"".join(chunks)
            else:
                raw = self.take(n)
            if major == 2:
                return raw
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                self.fail("a text string that is not UTF-8 (RFC 8949 §5.3.1)")
        if major == 4:
            out = []
            if n is None:
                if self.p.deterministic:
                    self.fail("an indefinite-length array (RFC 8949 §4.2.1)")
                while True:
                    x = self.item(depth + 1)
                    if x is _BREAK:
                        return out
                    out.append(x)
            if n > len(self.d) - self.i:
                self.fail(
                    f"an array of {n} items cannot fit the {len(self.d) - self.i} octets left"
                )
            for _ in range(n):
                x = self.item(depth + 1)
                if x is _BREAK:
                    self.fail("a break inside a definite-length array (RFC 8949 §3.2.1)")
                out.append(x)
            return out
        if major == 5:
            return self.map(n, depth)
        # major 6: a tag
        if n is None:
            self.fail("a tag has no indefinite form (RFC 8949 §3)")
        at = self.i
        x = self.item(depth + 1)
        if x is _BREAK:
            self.fail("a break where a tag's item belongs")
        return self.tag(n, x, at)

    def map(self, n, depth: int) -> CborMap:
        pairs = []
        keys: dict = {}
        last = None
        if n is None and self.p.deterministic:
            self.fail("an indefinite-length map (RFC 8949 §4.2.1)")
        if n is not None and 2 * n > len(self.d) - self.i:
            self.fail(f"a map of {n} pairs cannot fit the {len(self.d) - self.i} octets left")
        count = 0
        while n is None or count < n:
            start = self.i
            k = self.item(depth + 1)
            if k is _BREAK:
                if n is None:
                    break
                self.fail("a break inside a definite-length map")
            raw = self.d[start : self.i]
            v = self.item(depth + 1)
            if v is _BREAK:
                self.fail("a map key with no value (RFC 8949 §3.2.1)")
            if self.p.deterministic and last is not None and raw <= last:
                self.i = start
                self.fail("map keys out of bytewise order or repeated (RFC 8949 §4.2.1)")
            last = raw
            same = identity(k, self.known)
            if same in keys:
                if self.p.duplicates == "refuse":
                    self.i = start
                    self.fail(
                        "a duplicate map key (RFC 8949 §5.6; refused by this decoder's policy)"
                    )
                if self.p.duplicates == "last":
                    pairs[keys[same]] = (k, v)
                count += 1
                continue
            keys[same] = len(pairs)
            pairs.append((k, v))
            count += 1
        return CborMap(tuple(pairs))

    def simple(self, ai: int):
        if ai < 20:
            return Simple(ai)
        if ai == 20:
            return False
        if ai == 21:
            return True
        if ai == 22:
            return None
        if ai == 23:
            return UNDEFINED
        if ai == 24:
            v = self.take(1)[0]
            if v < 32:
                self.i -= 1
                self.fail(f"simple({v}) in two octets (RFC 8949 §3.3: values below 32 take one)")
            return Simple(v)
        if ai in (25, 26, 27):
            width = 1 << (ai - 24)
            start = self.i
            raw = self.take(width)
            x = struct.unpack({2: ">e", 4: ">f", 8: ">d"}[width], raw)[0]
            if self.p.deterministic and _float(x) != bytes([0xE0 | ai]) + raw:
                self.i = start
                self.fail(
                    "a NaN written otherwise than f97e00 (RFC 8949 §4.2.2)"
                    if x != x
                    else "a float with a shorter exact form (RFC 8949 §4.2.1 preferred serialization)"
                )
            return x
        if ai in (28, 29, 30):
            self.fail(f"additional information {ai} is reserved (RFC 8949 §3)")
        return _BREAK  # 31

    def tag(self, n: int, x, at: int):
        """A tag around `x`, which was read from `at` on."""
        if not self.p.tags:
            return Tag(n, x)
        wrong = _tag_violation(n, x)
        if wrong:
            self.fail(wrong)
        if n in (1, 4, 5):  # an integer that was read from a bignum is none of major type 0 or 1
            if n > 1:
                ai = self.d[at] & 31
                at += 1 + (1 << (ai - 24) if 24 <= ai < 28 else 0)
            if self.d[at] >> 5 == 6:
                self.fail(
                    "tag 1 around a bignum (RFC 8949 §3.4.2)"
                    if n == 1
                    else f"tag {n} with a bignum for its exponent (RFC 8949 §3.4.4)"
                )
        if n in (2, 3):
            m = bignum(n, x)
            if self.p.deterministic and (_basic(m) or x[:1] == b"\x00"):
                self.fail("a bignum preferred serialization would not write (RFC 8949 §3.4.3)")
            return m
        return Tag(n, x)


def decode(data: bytes, policy: Policy = STRICT):
    """The one data item `data` holds, all of it; `CborError` otherwise."""
    r = _reader(data, policy)
    x = r.next()
    if r.i != len(r.d):
        r.fail(f"{len(r.d) - r.i} octets follow the data item")
    return x


def decode_sequence(data: bytes, policy: Policy = STRICT) -> list:
    """The data items that `data` holds one behind another, any number of them (RFC 8742)."""
    r = _reader(data, policy)
    items = []
    while r.i < len(r.d):
        items.append(r.next())
    return items


def _reader(data: bytes, policy: Policy) -> _Reader:
    if not isinstance(data, (bytes, bytearray)):
        raise CborError("CBOR is read from octets")
    return _Reader(bytes(data), policy)


# --- diagnostic notation (§8), for reports and tests --------------------------------------------


MAX_DIGITS = 1024  # of a number in this notation; a greater integer is written as the bignum it is


def diagnostic(item) -> str:
    if item is False:
        return "false"
    if item is True:
        return "true"
    if item is None:
        return "null"
    if item is UNDEFINED:
        return "undefined"
    if isinstance(item, Simple):
        return f"simple({item.value})"
    if isinstance(item, int):
        if abs(item) < 10**MAX_DIGITS:
            return str(item)
        n = item if item >= 0 else -1 - item
        return f"{2 if item >= 0 else 3}(h'{n.to_bytes((n.bit_length() + 7) // 8, 'big').hex()}')"
    if isinstance(item, float):
        if math.isnan(item):
            return "NaN"
        if math.isinf(item):
            return "Infinity" if item > 0 else "-Infinity"
        return repr(item)
    if isinstance(item, (bytes, bytearray)):
        return f"h'{item.hex()}'"
    if isinstance(item, str):
        return json.dumps(item, ensure_ascii=False)
    if isinstance(item, (list, tuple)):
        return "[" + ", ".join(diagnostic(x) for x in item) + "]"
    if isinstance(item, (CborMap, dict)):
        pairs = item.pairs if isinstance(item, CborMap) else item.items()
        return "{" + ", ".join(f"{diagnostic(k)}: {diagnostic(v)}" for k, v in pairs) + "}"
    if isinstance(item, Tag):
        return f"{item.number}({diagnostic(item.item)})"
    raise CborError(f"no CBOR data item for {type(item).__name__}")


class _Diag:
    """RFC 8949 §8's diagnostic notation, the subset Appendix A writes: numbers as JSON has them,
    Infinity, NaN, strings with JSON's escapes (surrogate pairs joined), h'' byte strings, arrays and
    maps, their indefinite-length forms `[_ ...]`, `{_ ...}` and `(_ ...)`, tags, simple values and the
    four named simple values. An indefinite-length item reads as its definite value, the abstract one,
    and tag 2 or 3 around octets as an integer, as `decode` has them."""

    _NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")
    _STRING = re.compile(r'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9A-Fa-f]{4}))*"')
    _HEX = re.compile(r"h'((?:[ \t\r\n]*[0-9A-Fa-f][ \t\r\n]*[0-9A-Fa-f])*[ \t\r\n]*)'")

    def __init__(self, text: str):
        self.s = text
        self.i = 0
        self.depth = 0

    def fail(self, message: str):
        raise CborError(f"diagnostic notation, offset {self.i}: {message}")

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\r\n":
            self.i += 1

    def lit(self, t: str) -> bool:
        if self.s.startswith(t, self.i):
            self.i += len(t)
            return True
        return False

    def value(self):
        self.depth += 1
        if self.depth > MAX_DEPTH + 1:
            self.fail(f"nesting past {MAX_DEPTH}")
        x = self._value()
        self.depth -= 1
        return x

    def _value(self):
        self.ws()
        s, i = self.s, self.i
        for name, v in (
            ("false", False),
            ("true", True),
            ("null", None),
            ("undefined", UNDEFINED),
            ("Infinity", math.inf),
            ("-Infinity", -math.inf),
            ("NaN", math.nan),
        ):
            if s.startswith(name, i) and not (
                i + len(name) < len(s) and s[i + len(name)].isalnum()
            ):
                self.i += len(name)
                return v
        if self.lit("simple("):
            n = self.number()
            self.want(")")
            if not isinstance(n, int):
                self.fail("a simple value has an integer")
            return Simple(n)
        if s.startswith("h'", i):
            return bytes.fromhex(self.match(self._HEX, "octets in hexadecimal between quotes")[1])
        if s.startswith('"', i):
            return self.string()
        if self.lit("[_"):
            return self.seq("]")
        if self.lit("["):
            return self.seq("]")
        if self.lit("{_") or self.lit("{"):
            pairs = []
            self.ws()
            if self.lit("}"):
                return CborMap(())
            while True:
                k = self.value()
                self.ws()
                self.want(":")
                v = self.value()
                pairs.append((k, v))
                self.ws()
                if self.lit(","):
                    continue
                self.want("}")
                return CborMap(tuple(pairs))
        if self.lit("(_"):
            parts = self.seq(")")
            for kind in (bytes, str):
                if all(isinstance(p, kind) for p in parts):
                    return kind().join(parts)
            self.fail("chunks of two types")
        n = self.number()
        if isinstance(n, int) and self.lit("("):
            inner = self.value()
            self.ws()
            self.want(")")
            if not 0 <= n < 1 << 64:
                self.fail("a tag number is outside 0..2**64-1")
            made = Tag(n, inner)
            return bignum(n, inner) if _is_bignum(made) else made
        return n

    def want(self, t: str):
        if not self.lit(t):
            self.fail(f"expected {t!r}")

    def seq(self, close: str) -> list:
        out = []
        self.ws()
        if self.lit(close):
            return out
        while True:
            out.append(self.value())
            self.ws()
            if self.lit(","):
                continue
            self.want(close)
            return out

    def match(self, form: re.Pattern, what: str) -> re.Match:
        found = form.match(self.s, self.i)
        if found is None:
            self.fail(f"expected {what}")
        self.i = found.end()
        return found

    def number(self):
        self.ws()
        found = self.match(self._NUMBER, "a data item")
        if len(found[0]) > MAX_DIGITS:
            self.fail(f"a number of more than {MAX_DIGITS} digits")
        return float(found[0]) if found[1] or found[2] else int(found[0])

    def string(self) -> str:
        read = json.loads(
            self.match(self._STRING, "a string between quotes, with JSON's escapes")[0]
        )
        if any("\ud800" <= c <= "\udfff" for c in read):
            self.fail("half a surrogate pair")
        return read


def parse_diagnostic(text: str):
    """The data item diagnostic notation `text` writes (the subset `_Diag` reads)."""
    d = _Diag(text)
    v = d.value()
    d.ws()
    if d.i != len(d.s):
        d.fail("text follows the item")
    return v


__all__ = [
    "CborError",
    "CborMap",
    "DETERMINISTIC",
    "Policy",
    "STRICT",
    "Simple",
    "Tag",
    "UNDEFINED",
    "bignum",
    "decode",
    "decode_sequence",
    "diagnostic",
    "encode",
    "identity",
    "parse_diagnostic",
]
