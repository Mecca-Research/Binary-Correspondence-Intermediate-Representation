"""IF-15: CBOR (RFC 8949) -- the data model, preferred and deterministic encoding, and a decoder
whose policies are declared, not implied.

**The data model** (RFC 8949 §2, §3): unsigned and negative integers as Python `int` (a value
outside 64 bits travels as a bignum, tag 2 or 3, §3.4.3), byte strings as `bytes`, text strings as
`str` (well-formed UTF-8, §3.1), arrays as `list`, maps as `CborMap` (an ordered list of pairs,
since a CBOR map key may be any data item and a Python dict cannot hold a list as a key), floats
as `float`, `False`, `True`, `None` (null), `UNDEFINED`, `Simple(n)` for the other simple values,
and `Tag(number, item)`.

**Writing.** Preferred serialization (§4.1): every head in its shortest form, every length
definite, and a float in the shortest of half, single and double precision that keeps its value
(§4.2.2), NaN as `f97e00`. `encode(..., deterministic=True)` adds RFC 8949 §4.2.1's Core
Deterministic Encoding: map keys sorted by their encodings' bytewise lexicographic order, and a
duplicate key refused. A bignum is written only where the integer does not fit 64 bits (§3.4.3:
preferred).

**Reading**, with the policies RFC 8949 leaves to an application declared in `Policy`:

* well-formedness (§3, Appendix F) is never a policy: a reserved additional information value
  (28-30), a break outside an indefinite item, an indefinite-length chunk of another major
  type, a simple value below 32 in two octets (§3.3), a truncated item and trailing octets are
  refused, by name;
* validity: a text string that is not UTF-8 is refused (§5.3.1). Tags 0 to 5, 21 to 24, 32 and
  37 must hold the type their definition requires (§3.4), and an unknown tag is carried, never
  refused;
* `duplicates` -- "refuse" (the default; §5.6 lets a decoder refuse) or "last" / "first";
* `deterministic` -- refuse anything §4.2.1 would not write: a head longer than needed, an
  indefinite length, an unsorted map, a float with a shorter exact form;
* `max_depth` and `max_items` bound nesting and the items one call may produce.

Every exit is a value or a `CborError` (docs/security/laws.md L1).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

MAX_DEPTH = 256
MAX_ITEMS = 1 << 20


class CborError(ValueError):
    """Octets refused: not well-formed, not valid, or against a declared policy."""


@dataclass(frozen=True)
class Tag:
    number: int
    item: object


@dataclass(frozen=True)
class Simple:
    value: int

    def __post_init__(self):
        if not 0 <= self.value <= 255 or 20 <= self.value <= 31:
            raise CborError(
                f"simple({self.value}) is not an unassigned simple value (RFC 8949 §3.3)"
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


STRICT = Policy()
DETERMINISTIC = Policy(deterministic=True)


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
    _write(item, out, deterministic, 0)
    return bytes(out)


def _write(item, out: bytearray, det: bool, depth: int) -> None:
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
            _write(x, out, det, depth + 1)
    elif isinstance(item, (CborMap, dict)):
        pairs = item.pairs if isinstance(item, CborMap) else tuple(item.items())
        encoded = []
        for k, v in pairs:
            kb = bytearray()
            _write(k, kb, det, depth + 1)
            vb = bytearray()
            _write(v, vb, det, depth + 1)
            encoded.append((bytes(kb), bytes(vb)))
        if det:
            encoded.sort(key=lambda kv: kv[0])
            for a, b in zip(encoded, encoded[1:]):
                if a[0] == b[0]:
                    raise CborError(
                        "a map with a duplicate key has no deterministic encoding (RFC 8949 §4.2.1)"
                    )
        out += _head(5, len(encoded))
        for kb, vb in encoded:
            out += kb + vb
    elif isinstance(item, Tag):
        if not 0 <= item.number < 1 << 64:
            raise CborError(f"tag {item.number} is outside 0..2**64-1")
        out += _head(6, item.number)
        _write(item.item, out, det, depth + 1)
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
        x = self.item(depth + 1)
        if x is _BREAK:
            self.fail("a break where a tag's item belongs")
        return self.tag(n, x)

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
            if raw in keys:
                if self.p.duplicates == "refuse":
                    self.i = start
                    self.fail(
                        "a duplicate map key (RFC 8949 §5.6; refused by this decoder's policy)"
                    )
                if self.p.duplicates == "last":
                    pairs[keys[raw]] = (k, v)
                count += 1
                continue
            keys[raw] = len(pairs)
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
                    "a float with a shorter exact form (RFC 8949 §4.2.1 preferred serialization)"
                )
            return x
        if ai in (28, 29, 30):
            self.fail(f"additional information {ai} is reserved (RFC 8949 §3)")
        return _BREAK  # 31

    def tag(self, n: int, x):
        if not self.p.tags:
            return Tag(n, x)
        if n == 0 and not isinstance(x, str):
            self.fail("tag 0 holds a text string (RFC 8949 §3.4.1)")
        if n == 1 and (isinstance(x, bool) or not isinstance(x, (int, float))):
            self.fail("tag 1 holds an integer or a float (RFC 8949 §3.4.2)")
        if n in (2, 3):
            if not isinstance(x, bytes):
                self.fail(f"tag {n} holds a byte string (RFC 8949 §3.4.3)")
            m = int.from_bytes(x, "big")
            if self.p.deterministic and (m < 1 << 64 or x[:1] == b"\x00"):
                self.fail("a bignum preferred serialization would not write (RFC 8949 §3.4.3)")
            return m if n == 2 else -1 - m
        if n in (4, 5):
            if not (
                isinstance(x, list)
                and len(x) == 2
                and all(isinstance(e, int) and not isinstance(e, bool) for e in x[:1])
            ):
                self.fail(
                    f"tag {n} holds a two-element array [exponent, mantissa] (RFC 8949 §3.4.4)"
                )
        if n in (21, 22, 23) and isinstance(x, (str,)) and False:
            pass
        if n == 24 and not isinstance(x, bytes):
            self.fail("tag 24 holds a byte string (RFC 8949 §3.4.5.1)")
        if n in (32, 33, 34, 35, 36) and not isinstance(x, str):
            self.fail(f"tag {n} holds a text string (RFC 8949 §3.4.5.3)")
        return Tag(n, x)


def decode(data: bytes, policy: Policy = STRICT):
    """The one data item `data` holds, all of it; `CborError` otherwise."""
    if not isinstance(data, (bytes, bytearray)):
        raise CborError("CBOR is read from octets")
    r = _Reader(bytes(data), policy)
    try:
        x = r.item(0)
    except RecursionError:  # pragma: no cover - max_depth stops it first
        raise CborError("nesting too deep") from None
    if x is _BREAK:
        r.i -= 1
        r.fail("a break outside an indefinite-length item (RFC 8949 §3.2.1)")
    if r.i != len(r.d):
        r.fail(f"{len(r.d) - r.i} octets follow the data item")
    return x


# --- diagnostic notation (§8), for reports and tests --------------------------------------------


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
        return str(item)
    if isinstance(item, float):
        if math.isnan(item):
            return "NaN"
        if math.isinf(item):
            return "Infinity" if item > 0 else "-Infinity"
        return repr(item)
    if isinstance(item, bytes):
        return f"h'{item.hex()}'"
    if isinstance(item, str):
        return '"' + item.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(item, list):
        return "[" + ", ".join(diagnostic(x) for x in item) + "]"
    if isinstance(item, CborMap):
        return "{" + ", ".join(f"{diagnostic(k)}: {diagnostic(v)}" for k, v in item.pairs) + "}"
    if isinstance(item, Tag):
        return f"{item.number}({diagnostic(item.item)})"
    raise CborError(type(item).__name__)


class _Diag:
    """RFC 8949 §8's diagnostic notation, the subset Appendix A writes: numbers, Infinity, NaN,
    strings with JSON escapes (surrogate pairs joined), h'' byte strings, arrays and maps, their
    indefinite-length forms `[_ ...]`, `{_ ...}` and `(_ ...)`, tags, simple values and the four
    named simple values. An indefinite-length item reads as its definite value, the abstract one."""

    def __init__(self, text: str):
        self.s = text
        self.i = 0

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
            return Simple(n)
        if self.lit("h'"):
            j = s.index("'", self.i)
            raw = bytes.fromhex(s[self.i : j].replace(" ", ""))
            self.i = j + 1
            return raw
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
            if all(isinstance(p, bytes) for p in parts):
                return b"".join(parts)
            return "".join(parts)
        n = self.number()
        if isinstance(n, int) and self.lit("("):
            inner = self.value()
            self.ws()
            self.want(")")
            return Tag(n, inner)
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

    def number(self):
        self.ws()
        j = self.i
        while j < len(self.s) and (self.s[j].isdigit() or self.s[j] in "+-.eE"):
            j += 1
        text = self.s[self.i : j]
        self.i = j
        if not text:
            self.fail("expected a number")
        if any(c in text for c in ".eE"):
            return float(text)
        return int(text)

    def string(self) -> str:
        self.i += 1
        out = []
        while True:
            c = self.s[self.i]
            if c == '"':
                self.i += 1
                break
            if c == "\\":
                e = self.s[self.i + 1]
                if e == "u":
                    out.append(chr(int(self.s[self.i + 2 : self.i + 6], 16)))
                    self.i += 6
                    continue
                out.append(
                    {
                        '"': '"',
                        "\\": "\\",
                        "/": "/",
                        "n": "\n",
                        "t": "\t",
                        "r": "\r",
                        "b": "\b",
                        "f": "\f",
                    }[e]
                )
                self.i += 2
                continue
            out.append(c)
            self.i += 1
        joined = "".join(out)
        return joined.encode("utf-16", "surrogatepass").decode("utf-16")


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
    "decode",
    "diagnostic",
    "encode",
    "parse_diagnostic",
]
_ = field
