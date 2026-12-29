"""IF-18: MessagePack, per its specification (github.com/msgpack/msgpack, spec.md), with an
extension-type registry per profile.

**The data model** (spec "Type system"): nil (`None`), booleans, integers in -2**63..2**64-1,
Float (`float`: the spec's Float is one type, "a IEEE 754 double precision floating point number";
float 32 and float 64 are two of its formats), str (UTF-8 `str`), bin (`bytes`), array (`list`),
map (`MsgMap`, ordered pairs: a key may be any object), and extension types (`Ext(type, data)`),
the predefined timestamp type -1 read as `Timestamp(seconds, nanoseconds)`.

**Writing** follows the spec's "Serialization: type to format conversion" and its rule "serializers
SHOULD use the format which represents the data in the smallest number of bytes": every value in
the smallest format that holds it (fixint, int 8..64, fixstr, str 8..32, bin 8..32, fixarray,
array 16/32, fixmap, map 16/32, fixext 1..16, ext 8..32), a Float in float 32 when binary32 holds
it exactly (a NaN when its payload survives the narrowing, decided on the bits, not by the host's
conversion), the timestamp in the 32-, 64- or 96-bit form the spec's pseudo-code chooses. Many
implementations write every Float in float 64; `LENIENT` reads them.

**Reading** refuses, by name: the never-used byte 0xc1, a truncated item, trailing bytes, a str
that is not UTF-8, a timestamp whose nanoseconds pass 999999999 or whose length is none of 4, 8,
12, a duplicate map key (the spec leaves duplicates to the application; this decoder declares
"refuse", or "last"/"first" by `Profile`; keys compare as values, by their smallest spelling, so a
lenient reader cannot be passed one key twice in two spellings), an extension type the profile's registry does not admit
(`Profile.extensions`; the default admits -1 and every application type 0..127, and refuses the
reserved -128..-2), and depth or item counts past their bounds. `strict` (the default for a
profile that digests) also refuses every encoding the writer would not produce: a longer format
than needed, so one value has one spelling.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from bcir.refusals import Refusal, value_shown

MAX_DEPTH = 256
MAX_ITEMS = 1 << 20


class MsgpackError(Refusal, ValueError):
    """Bytes refused, or a value with no MessagePack form."""


def _whole(v) -> bool:
    """Whether it is an integer, which True and False are not."""
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class Ext:
    type: int
    data: bytes

    def __post_init__(self):
        if not _whole(self.type) or not -128 <= self.type <= 127:
            raise MsgpackError(f"extension type {value_shown(self.type)} is outside -128..127")
        if self.type == -1:
            raise MsgpackError("extension type -1 is the timestamp's: `Timestamp` is its value")
        if not isinstance(self.data, (bytes, bytearray)):
            raise MsgpackError(f"an extension holds octets, not {value_shown(self.data)}")


@dataclass(frozen=True)
class Timestamp:
    """The predefined extension type -1: seconds since 1970-01-01T00:00:00Z, and nanoseconds."""

    seconds: int
    nanoseconds: int = 0

    def __post_init__(self):
        if not _whole(self.nanoseconds) or not 0 <= self.nanoseconds <= 999_999_999:
            raise MsgpackError("a timestamp's nanoseconds are 0..999999999")
        if not _whole(self.seconds) or not -(1 << 63) <= self.seconds < 1 << 63:
            raise MsgpackError("a timestamp's seconds are a signed 64-bit integer")


@dataclass(frozen=True)
class MsgMap:
    pairs: tuple = ()

    @classmethod
    def of(cls, mapping: dict) -> "MsgMap":
        return cls(tuple(mapping.items()))


@dataclass(frozen=True)
class Profile:
    duplicates: str = "refuse"
    strict: bool = True
    extensions: frozenset = field(default_factory=lambda: frozenset(range(-1, 128)))
    max_depth: int = MAX_DEPTH
    max_items: int = MAX_ITEMS


DEFAULT = Profile()
LENIENT = Profile(strict=False)


def _narrow(x: float) -> bytes | None:
    """The float 32 bits that hold `x` exactly, or None: decided on the binary64 bits."""
    (bits,) = struct.unpack(">Q", struct.pack(">d", x))
    sign, exp, mant = bits >> 63, (bits >> 52) & 0x7FF, bits & ((1 << 52) - 1)
    if exp == 0x7FF:  # infinity or NaN: exact when the low 29 payload bits are clear
        if mant & ((1 << 29) - 1):
            return None
        return struct.pack(">I", sign << 31 | 0xFF << 23 | mant >> 29)
    if exp == 0 and mant == 0:
        return struct.pack(">I", sign << 31)
    try:
        raw = struct.pack(">f", x)
    except OverflowError:
        return None
    return raw if struct.unpack(">f", raw)[0] == x else None


def _widen(raw: bytes) -> float:
    """float 32 bits as a Float, exactly (a NaN's payload kept, on the bits)."""
    (bits,) = struct.unpack(">I", raw)
    if (bits >> 23) & 0xFF == 0xFF and bits & 0x7FFFFF:
        return struct.unpack(
            ">d", struct.pack(">Q", (bits >> 31) << 63 | 0x7FF << 52 | (bits & 0x7FFFFF) << 29)
        )[0]
    return struct.unpack(">f", raw)[0]


# --- writing --------------------------------------------------------------------------------------


def _ts_bytes(t: Timestamp) -> bytes:
    if t.nanoseconds == 0 and 0 <= t.seconds < 1 << 32:
        return struct.pack(">I", t.seconds)
    if 0 <= t.seconds < 1 << 34:
        return struct.pack(">Q", t.nanoseconds << 34 | t.seconds)
    return struct.pack(">Iq", t.nanoseconds, t.seconds)


def _len_head(n: int, fix: int | None, fix_max: int, codes: tuple, what: str) -> bytes:
    if fix is not None and n <= fix_max:
        return bytes([fix | n])
    for code, width in codes:
        if n < 1 << (8 * width):
            return bytes([code]) + n.to_bytes(width, "big")
    raise MsgpackError(f"a {what} of {n} is past MessagePack's 2**32-1")


def pack(value) -> bytes:
    out = bytearray()
    _pack(value, out, 0)
    return bytes(out)


def _pack(v, out: bytearray, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise MsgpackError(f"nesting past {MAX_DEPTH}")
    if v is None:
        out.append(0xC0)
    elif v is False:
        out.append(0xC2)
    elif v is True:
        out.append(0xC3)
    elif isinstance(v, int):
        if 0 <= v <= 0x7F:
            out.append(v)
        elif -32 <= v < 0:
            out.append(v & 0xFF)
        elif 0 <= v < 1 << 64:
            for code, width in ((0xCC, 1), (0xCD, 2), (0xCE, 4), (0xCF, 8)):
                if v < 1 << (8 * width):
                    out += bytes([code]) + v.to_bytes(width, "big")
                    break
        elif -(1 << 63) <= v < 0:
            for code, width in ((0xD0, 1), (0xD1, 2), (0xD2, 4), (0xD3, 8)):
                if v >= -(1 << (8 * width - 1)):
                    out += bytes([code]) + v.to_bytes(width, "big", signed=True)
                    break
        else:
            raise MsgpackError(
                f"{value_shown(v)} is outside MessagePack's integers (-2**63..2**64-1)"
            )
    elif isinstance(v, float):
        narrow = _narrow(v)
        out += b"\xca" + narrow if narrow is not None else b"\xcb" + struct.pack(">d", v)
    elif isinstance(v, str):
        try:
            raw = v.encode("utf-8")
        except UnicodeEncodeError:
            raise MsgpackError("a str holding a lone surrogate is not UTF-8") from None
        out += _len_head(len(raw), 0xA0, 31, ((0xD9, 1), (0xDA, 2), (0xDB, 4)), "str") + raw
    elif isinstance(v, (bytes, bytearray)):
        out += _len_head(len(v), None, 0, ((0xC4, 1), (0xC5, 2), (0xC6, 4)), "bin") + bytes(v)
    elif isinstance(v, (list, tuple)):
        out += _len_head(len(v), 0x90, 15, ((0xDC, 2), (0xDD, 4)), "array")
        for x in v:
            _pack(x, out, depth + 1)
    elif isinstance(v, (MsgMap, dict)):
        pairs = v.pairs if isinstance(v, MsgMap) else tuple(v.items())
        if not isinstance(pairs, (list, tuple)) or any(
            not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in pairs
        ):
            raise MsgpackError("a map holds pairs of a key and a value")
        out += _len_head(len(pairs), 0x80, 15, ((0xDE, 2), (0xDF, 4)), "map")
        for k, x in pairs:
            _pack(k, out, depth + 1)
            _pack(x, out, depth + 1)
    elif isinstance(v, (Ext, Timestamp)):
        etype, data = (-1, _ts_bytes(v)) if isinstance(v, Timestamp) else (v.type, v.data)
        n = len(data)
        fixed = {1: 0xD4, 2: 0xD5, 4: 0xD6, 8: 0xD7, 16: 0xD8}
        if n in fixed:
            out.append(fixed[n])
        else:
            out += _len_head(n, None, 0, ((0xC7, 1), (0xC8, 2), (0xC9, 4)), "ext")
        out += (etype & 0xFF).to_bytes(1, "big") + data
    else:
        raise MsgpackError(f"no MessagePack form for {type(v).__name__}")


# --- reading --------------------------------------------------------------------------------------


class _Reader:
    def __init__(self, data: bytes, p: Profile):
        self.d = data
        self.i = 0
        self.p = p
        self.items = 0

    def fail(self, message: str):
        raise MsgpackError(f"byte {self.i}: {message}")

    def take(self, n: int) -> bytes:
        if n > len(self.d) - self.i:
            self.fail(f"truncated: {n} more bytes needed, {len(self.d) - self.i} left")
        b = self.d[self.i : self.i + n]
        self.i += n
        return b

    def uint(self, w: int) -> int:
        return int.from_bytes(self.take(w), "big")

    def shortest(self, n: int, fits_smaller: bool, what: str, at: int):
        if self.p.strict and fits_smaller:
            self.i = at
            self.fail(
                f"{what} {n} written in a longer format than needed (the spec's smallest format)"
            )

    def value(self, depth: int):
        if depth > self.p.max_depth:
            self.fail(f"nesting past {self.p.max_depth}")
        self.items += 1
        if self.items > self.p.max_items:
            self.fail(f"more than {self.p.max_items} items")
        at = self.i
        b = self.take(1)[0]
        if b <= 0x7F:
            return b
        if b >= 0xE0:
            return b - 0x100
        if 0x80 <= b <= 0x8F:
            return self.map(b & 0x0F, depth)
        if 0x90 <= b <= 0x9F:
            return self.array(b & 0x0F, depth)
        if 0xA0 <= b <= 0xBF:
            return self.str_(b & 0x1F)
        if b == 0xC0:
            return None
        if b == 0xC1:
            self.i = at
            self.fail("0xc1 is never used (the spec)")
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b in (0xC4, 0xC5, 0xC6):
            w = {0xC4: 1, 0xC5: 2, 0xC6: 4}[b]
            n = self.uint(w)
            self.shortest(n, w > 1 and n < 1 << (8 * (w // 2)), "a bin of", at)
            return self.take(n)
        if b in (0xC7, 0xC8, 0xC9):
            w = {0xC7: 1, 0xC8: 2, 0xC9: 4}[b]
            n = self.uint(w)
            fixed = n in (1, 2, 4, 8, 16)
            self.shortest(n, fixed or (w > 1 and n < 1 << (8 * (w // 2))), "an ext of", at)
            return self.ext(n, at)
        if b == 0xCA:
            return _widen(self.take(4))
        if b == 0xCB:
            x = struct.unpack(">d", self.take(8))[0]
            if self.p.strict and _narrow(x) is not None:
                self.i = at
                self.fail(
                    f"a Float {x!r} written in float 64 that float 32 holds: a longer format than needed"
                )
            return x
        if 0xCC <= b <= 0xCF:
            w = 1 << (b - 0xCC)
            n = self.uint(w)
            self.shortest(
                n, n <= 0x7F or (w > 1 and n < 1 << (8 * (w // 2))), "an unsigned integer", at
            )
            return n
        if 0xD0 <= b <= 0xD3:
            w = 1 << (b - 0xD0)
            n = int.from_bytes(self.take(w), "big", signed=True)
            smaller = n >= -32 if n < 0 else True
            if w > 1:
                half = 1 << (8 * (w // 2) - 1)
                smaller = smaller or -half <= n
            self.shortest(n, smaller, "a signed integer", at)
            return n
        if 0xD4 <= b <= 0xD8:
            return self.ext({0xD4: 1, 0xD5: 2, 0xD6: 4, 0xD7: 8, 0xD8: 16}[b], at)
        if b in (0xD9, 0xDA, 0xDB):
            w = {0xD9: 1, 0xDA: 2, 0xDB: 4}[b]
            n = self.uint(w)
            self.shortest(n, n <= 31 or (w > 1 and n < 1 << (8 * (w // 2))), "a str of", at)
            return self.str_(n)
        if b in (0xDC, 0xDD):
            w = 2 if b == 0xDC else 4
            n = self.uint(w)
            self.shortest(n, n <= 15 or (w == 4 and n < 1 << 16), "an array of", at)
            return self.array(n, depth)
        w = 2 if b == 0xDE else 4
        n = self.uint(w)
        self.shortest(n, n <= 15 or (w == 4 and n < 1 << 16), "a map of", at)
        return self.map(n, depth)

    def str_(self, n: int) -> str:
        raw = self.take(n)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            self.fail("a str that is not UTF-8 (the spec: str holds UTF-8)")

    def array(self, n: int, depth: int) -> list:
        if n > len(self.d) - self.i:
            self.fail(f"an array of {n} cannot fit the {len(self.d) - self.i} bytes left")
        return [self.value(depth + 1) for _ in range(n)]

    def map(self, n: int, depth: int) -> MsgMap:
        if 2 * n > len(self.d) - self.i:
            self.fail(f"a map of {n} pairs cannot fit the {len(self.d) - self.i} bytes left")
        pairs: list = []
        seen: dict = {}
        for _ in range(n):
            at = self.i
            k = self.value(depth + 1)
            raw = self.d[at : self.i] if self.p.strict else pack(k)
            v = self.value(depth + 1)
            if raw in seen:
                if self.p.duplicates == "refuse":
                    self.i = at
                    self.fail("a duplicate map key (refused by this profile)")
                if self.p.duplicates == "last":
                    pairs[seen[raw]] = (k, v)
                continue
            seen[raw] = len(pairs)
            pairs.append((k, v))
        return MsgMap(tuple(pairs))

    def ext(self, n: int, at: int):
        etype = int.from_bytes(self.take(1), "big", signed=True)
        if etype not in self.p.extensions:
            self.i = at
            self.fail(f"extension type {etype} is not in this profile's registry")
        data = self.take(n)
        if etype != -1:
            return Ext(etype, data)
        if n == 4:
            return Timestamp(int.from_bytes(data, "big"), 0)
        if n == 8:
            v = int.from_bytes(data, "big")
            ns, s = v >> 34, v & ((1 << 34) - 1)
            if ns > 999_999_999:
                self.i = at
                self.fail("a timestamp 64's nanoseconds pass 999999999 (the spec)")
            t = Timestamp(s, ns)
        elif n == 12:
            ns, s = struct.unpack(">Iq", data)
            if ns > 999_999_999:
                self.i = at
                self.fail("a timestamp 96's nanoseconds pass 999999999 (the spec)")
            t = Timestamp(s, ns)
        else:
            self.i = at
            self.fail(f"a timestamp of {n} bytes (the spec: 4, 8 or 12)")
        if self.p.strict and _ts_bytes(t) != data:
            self.i = at
            self.fail("a timestamp in a longer form than needed (the spec's smallest format)")
        return t


def unpack(data: bytes, profile: Profile = DEFAULT):
    if not isinstance(data, (bytes, bytearray)):
        raise MsgpackError("MessagePack is read from bytes")
    r = _Reader(bytes(data), profile)
    try:
        v = r.value(0)
    except RecursionError:  # pragma: no cover
        raise MsgpackError("nesting too deep") from None
    if r.i != len(r.d):
        r.fail(f"{len(r.d) - r.i} bytes follow the value")
    return v


__all__ = [
    "DEFAULT",
    "Ext",
    "LENIENT",
    "MsgMap",
    "MsgpackError",
    "Profile",
    "Timestamp",
    "pack",
    "unpack",
]
