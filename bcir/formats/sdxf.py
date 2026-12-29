"""IF-18: SDXF, the Structured Data eXchange Format (RFC 3072).

A chunk is a 6-octet header and its content (RFC 3072 §2.1): a chunk ID (1..65535, big-endian),
a flag byte, a 3-octet big-endian length, then the content. The flag byte (§2.5) carries the data
type in its top three bits -- 0 pending (inconsistent), 1 structure, 2 bit string, 3 numeric, 4
character, 5 float, 6 UTF-8, 7 reserved -- then compressed (0x10), encrypted (0x08), short
(0x04) and array (0x02); bit 0x01 is reserved. A structure's content is a list of chunks (§2.2);
a short chunk carries its value in the length field itself, three octets, with no body (§2.6); an
array chunk's content is a 2-octet count followed by that many elements of one length (§7).

**The value model.** `Chunk(id, type, value, array=False, compressed=False)`, where `value` is a
list of chunks for a structure, `bytes` for a bit string or character data, `int` for numeric
(big-endian two's complement, RFC 3072 §2.3 and §4), `float` for float (IEEE 754 binary32 or
binary64 by length), `str` for UTF-8, and a list for an array. A writer refuses any other kind of value
by name. In a compressed array the count is part of what is compressed: §5 and §7 both put a header right
behind that of the chunk, and what is behind a compression header can only be read decompressed.

**Writing** is deterministic, in the shortest form RFC 3072 allows: a numeric value carried short
(§2.6, sign-extended into the length field's three octets) when it fits 24 bits, otherwise (and in
arrays and compressed chunks) in the fewest of 1, 2, 4 or 8 octets that hold it; a float in 8 octets unless marked 4 (`width=4`); character
and bit-string data of exactly 3 octets carried short (a short chunk has no length, so shorter data
cannot be). Compression uses method 1, RFC 3072's "Run Length 1" (§5), when asked; trailing blanks
are kept, never cut. RFC 3072 defines no single spelling of a value, so the reader does not refuse
a longer one: SDXF digests the octets it is given.

**Reading** refuses, by name: a chunk ID of 0, a reserved data type (7) or flag bit (0x01), the
combinations §2.10 forbids (array with short, short or array on a structure, short on a float), a
length past the octets left or past the enclosing structure, a structure whose children overrun
it, an array whose count and element length do not fill it, a float whose length is neither 4
nor 8, a numeric past 8 octets (this profile: the RFC's API holds a `long`), UTF-8 that is not
(this profile's rule: §9 leaves UTF-8 to the application), a pending (inconsistent, §11.1) chunk unless the profile admits it, and
encrypted chunks (§6 names no algorithm a reader could use; refused rather than passed through).
Compressed chunks are decompressed under method 1 and refused under any other method (2,
deflate, is outside this profile: a decompression bomb is a resource the reader would commit
before it knew the size, docs/security/laws.md L3); the declared original length bounds the output
as it is produced, and every declaration is charged against one budget for the whole read
(`MAX_INFLATED`), so nested compressed structures cannot multiply it. §5 lets a writer cut trailing blanks and a reader restore them with its
`filler` (§8.2.1): `decode(..., filler=0x20)` pads a short decompression; without a filler, a
decompression that falls short of its declared length is refused.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from bcir.refusals import Refusal, value_shown

MAX_DEPTH = 64
MAX_LENGTH = (1 << 24) - 1
#: The octets one decode may decompress in all. Each compressed chunk declares at most 2**24-1, but
#: a compressed structure can hold a million compressed children: the budget is the whole read's.
MAX_INFLATED = 1 << 26

PENDING, STRUCTURE, BITS, NUMERIC, CHAR, FLOAT, UTF8 = range(7)
_NAMES = ("pending", "structure", "bit string", "numeric", "character", "float", "UTF-8")
COMPRESSED, ENCRYPTED, SHORT, ARRAY, RESERVED = 0x10, 0x08, 0x04, 0x02, 0x01


class SdxfError(Refusal, ValueError):
    """Octets refused, or a chunk with no SDXF form."""


def _whole(v) -> bool:
    """Whether it is an integer, which True and False are not."""
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class Chunk:
    id: int
    type: int
    value: object
    array: bool = False
    compressed: bool = False
    width: int = 0  # a float's width in octets (4 or 8; 0 is read as 8)

    def __post_init__(self):
        if not _whole(self.type) or self.type not in range(7):
            raise SdxfError(f"data type {value_shown(self.type)} is none of RFC 3072 §2.5")
        if self.type == FLOAT:
            object.__setattr__(self, "width", self.width or 8)
            if not _whole(self.width) or self.width not in (4, 8):
                raise SdxfError(f"a float is 4 or 8 octets, not {value_shown(self.width)}")
        if not _whole(self.id) or not 1 <= self.id <= 0xFFFF:
            raise SdxfError(f"chunk ID {value_shown(self.id)} is outside 1..65535 (RFC 3072 §2.1)")


# --- method 1: Run Length 1 (RFC 3072 §5) --------------------------------------------------------


def rl1_compress(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    literal = bytearray()

    def flush():
        while literal:
            part = literal[:128]
            del literal[:128]
            out.append(len(part) - 1)
            out.extend(part)

    while i < len(data):
        j = i
        while j < len(data) and data[j] == data[i] and j - i < 128:
            j += 1
        run = j - i
        if run > 2:
            flush()
            out.append((-(run - 1)) & 0xFF)
            out.append(data[i])
            i = j
        else:
            literal.extend(data[i:j])
            i = j
    flush()
    return bytes(out)


def rl1_decompress(data: bytes, original: int, filler: int | None = None) -> bytes:
    out = bytearray()
    i = 0
    while i < len(data):
        n = data[i] - 256 if data[i] > 127 else data[i]
        i += 1
        if n == -128:
            continue
        if n >= 0:
            if i + n + 1 > len(data):
                raise SdxfError("a Run Length 1 literal runs past the data (RFC 3072 §5)")
            out += data[i : i + n + 1]
            i += n + 1
        else:
            if i >= len(data):
                raise SdxfError("a Run Length 1 run has no byte to repeat (RFC 3072 §5)")
            out += bytes([data[i]]) * (-n + 1)
            i += 1
        if len(out) > original:
            raise SdxfError(
                "the decompressed data passes its declared original length (RFC 3072 §5)"
            )
    if len(out) < original and filler is not None:
        out += bytes([filler]) * (original - len(out))
    if len(out) != original:
        raise SdxfError(
            f"decompressed to {len(out)} octets, declared {original}, and no filler (RFC 3072 §5, §8.2.1)"
        )
    return bytes(out)


# --- writing --------------------------------------------------------------------------------------


def _int_bytes(v: int) -> bytes:
    for n in (1, 2, 4, 8):
        if -(1 << (8 * n - 1)) <= v < 1 << (8 * n - 1):
            return v.to_bytes(n, "big", signed=True)
    raise SdxfError(f"numeric {value_shown(v)} does not fit 8 octets")


def _listed(c: Chunk, what: str):
    """The value of a chunk that holds several."""
    if not isinstance(c.value, (list, tuple)):
        raise SdxfError(f"{what} holds a list, not {value_shown(c.value)}")
    return c.value


def _element(c: Chunk, v) -> bytes:
    t = c.type
    if t == NUMERIC:
        if not _whole(v):
            raise SdxfError("a numeric chunk holds an integer")
        return _int_bytes(v)
    if t == FLOAT:
        if not isinstance(v, float) and not _whole(v):
            raise SdxfError("a float chunk holds a number")
        try:
            return struct.pack(">f" if c.width == 4 else ">d", v)
        except (OverflowError, struct.error):  # the second for an integer of too many digits
            raise SdxfError(f"{value_shown(v)} does not fit binary{8 * c.width}") from None
    if t == UTF8:
        if not isinstance(v, str):
            raise SdxfError("a UTF-8 chunk holds text")
        try:
            return v.encode("utf-8")
        except UnicodeEncodeError:
            raise SdxfError("text with a lone surrogate has no UTF-8 form") from None
    if t in (BITS, CHAR):
        if not isinstance(v, (bytes, bytearray)):
            raise SdxfError(f"a {_NAMES[t]} chunk holds octets")
        return bytes(v)
    raise SdxfError(f"a {_NAMES[t]} chunk has no element form")


def encode(c: Chunk, depth: int = 0) -> bytes:
    if depth > MAX_DEPTH:
        raise SdxfError(f"structures nest past {MAX_DEPTH}")
    flags = c.type << 5
    if c.type == PENDING:
        raise SdxfError("a pending chunk is a writer's state, never written out (RFC 3072 §11.1)")
    if c.type == STRUCTURE:
        if c.array:
            raise SdxfError("an array of structures is forbidden (RFC 3072 §2.10)")
        for x in _listed(c, "a structure"):
            if not isinstance(x, Chunk):
                raise SdxfError(f"a structure holds chunks, not {value_shown(x)}")
        body = b"".join(encode(x, depth + 1) for x in c.value)
    elif c.array:
        elems = [_element(c, v) for v in _listed(c, "an array")]
        width = max((len(e) for e in elems), default=0)
        if c.type == NUMERIC:
            elems = [v.to_bytes(width, "big", signed=True) for v in c.value]
        if any(len(e) != width for e in elems):
            raise SdxfError("an array's elements share one length (RFC 3072 §7)")
        if len(elems) > 0xFFFF:
            raise SdxfError("an array holds at most 65535 elements (a 2-octet count)")
        body = len(elems).to_bytes(2, "big") + b"".join(elems)
        flags |= ARRAY
    else:
        body = _element(c, c.value)
        fits = (
            -(1 << 23) <= c.value < 1 << 23
            if c.type == NUMERIC
            else c.type in (BITS, CHAR, UTF8) and len(body) == 3
        )
        if fits and not c.compressed:
            value = c.value.to_bytes(3, "big", signed=True) if c.type == NUMERIC else body
            return c.id.to_bytes(2, "big") + bytes([flags | SHORT]) + value
    if c.compressed:
        packed = rl1_compress(body)
        body = b"\x01" + len(body).to_bytes(3, "big") + packed
        flags |= COMPRESSED
    if len(body) > MAX_LENGTH:
        raise SdxfError(f"a chunk's content of {len(body)} octets passes 3 octets of length")
    return c.id.to_bytes(2, "big") + bytes([flags]) + len(body).to_bytes(3, "big") + body


# --- reading --------------------------------------------------------------------------------------


def _read(
    data: bytes, i: int, end: int, depth: int, pending: bool, filler: int | None, budget: list
):
    if depth > MAX_DEPTH:
        raise SdxfError(f"offset {i}: structures nest past {MAX_DEPTH}")
    if end - i < 6:
        raise SdxfError(f"offset {i}: a chunk header is 6 octets, {end - i} left")
    cid = int.from_bytes(data[i : i + 2], "big")
    flags = data[i + 2]
    length = int.from_bytes(data[i + 3 : i + 6], "big")
    t = flags >> 5
    if cid == 0:
        raise SdxfError(f"offset {i}: chunk ID 0 (RFC 3072 §2.1: a non-zero positive number)")
    if t == 7:
        raise SdxfError(f"offset {i}: data type 7 is reserved (RFC 3072 §2.5)")
    if flags & RESERVED:
        raise SdxfError(f"offset {i}: the reserved flag bit is set (RFC 3072 §2.5)")
    if t == PENDING and not pending:
        raise SdxfError(f"offset {i}: a pending (inconsistent) chunk (RFC 3072 §11.1)")
    if flags & ENCRYPTED:
        raise SdxfError(f"offset {i}: an encrypted chunk (RFC 3072 §6 names no algorithm; refused)")
    short, array = bool(flags & SHORT), bool(flags & ARRAY)
    if short and array:
        raise SdxfError(f"offset {i}: array and short together (RFC 3072 §2.10)")
    if t in (STRUCTURE,) and (short or array):
        raise SdxfError(f"offset {i}: short or array on a structure (RFC 3072 §2.10)")
    if t == FLOAT and short:
        raise SdxfError(f"offset {i}: short on a float (RFC 3072 §2.10)")
    if short:
        if flags & COMPRESSED:
            raise SdxfError(f"offset {i}: a short chunk has no body to compress")
        raw = data[i + 3 : i + 6]
        return Chunk(cid, t, _value(t, raw, i, short=True), False, False), i + 6
    if length > end - (i + 6):
        raise SdxfError(f"offset {i}: a length of {length} passes the {end - i - 6} octets left")
    body = data[i + 6 : i + 6 + length]
    compressed = bool(flags & COMPRESSED)
    if compressed:
        if len(body) < 4:
            raise SdxfError(f"offset {i}: a compression header is 4 octets (RFC 3072 §5)")
        method, original = body[0], int.from_bytes(body[1:4], "big")
        if method != 1:
            raise SdxfError(
                f"offset {i}: compression method {method} is outside this profile (method 1 only)"
            )
        if original > budget[0]:
            raise SdxfError(
                f"offset {i}: declares {original} decompressed octets past this read's budget ({budget[0]} left)"
            )
        budget[0] -= original
        body = rl1_decompress(body[4:], original, filler)
    nxt = i + 6 + length
    if t == STRUCTURE:
        kids = []
        j = 0
        while j < len(body):
            kid, j = _read(body, j, len(body), depth + 1, pending, filler, budget)
            kids.append(kid)
        return Chunk(cid, t, kids, False, compressed), nxt
    if array:
        if len(body) < 2:
            raise SdxfError(f"offset {i}: an array chunk begins with a 2-octet count (RFC 3072 §7)")
        count = int.from_bytes(body[:2], "big")
        rest = body[2:]
        if count == 0:
            if rest:
                raise SdxfError(f"offset {i}: an empty array with octets after its count")
            return Chunk(cid, t, [], True, compressed), nxt
        if len(rest) % count:
            raise SdxfError(
                f"offset {i}: {len(rest)} octets do not split into {count} elements (RFC 3072 §7)"
            )
        w = len(rest) // count
        values = [_value(t, rest[k * w : (k + 1) * w], i) for k in range(count)]
        return Chunk(cid, t, values, True, compressed, w if t == FLOAT else 0), nxt
    return Chunk(cid, t, _value(t, body, i), False, compressed, len(body) if t == FLOAT else 0), nxt


def _value(t: int, raw: bytes, at: int, short: bool = False):
    if t == NUMERIC:
        if not raw:
            raise SdxfError(f"offset {at}: an empty numeric chunk")
        if len(raw) > 8:
            raise SdxfError(
                f"offset {at}: a numeric of {len(raw)} octets (this profile: at most 8)"
            )
        return int.from_bytes(raw, "big", signed=True)
    if t == FLOAT:
        if len(raw) == 4:
            return struct.unpack(">f", raw)[0]
        if len(raw) == 8:
            return struct.unpack(">d", raw)[0]
        raise SdxfError(f"offset {at}: a float of {len(raw)} octets (binary32 or binary64)")
    if t == UTF8:
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise SdxfError(
                f"offset {at}: UTF-8 content that is not UTF-8 (this profile; RFC 3072 §9 leaves it to the application)"
            ) from None
    return bytes(raw)


def decode(
    data: bytes,
    *,
    pending: bool = False,
    filler: int | None = None,
    max_inflated: int = MAX_INFLATED,
) -> Chunk:
    if not isinstance(data, (bytes, bytearray)):
        raise SdxfError("SDXF is read from octets")
    data = bytes(data)
    if filler is not None and not 0 <= filler <= 255:
        raise SdxfError("a filler is one octet")
    c, end = _read(data, 0, len(data), 0, pending, filler, [max_inflated])
    if end != len(data):
        raise SdxfError(f"offset {end}: trailing octets after the chunk ({len(data) - end})")
    return c


__all__ = [
    "ARRAY",
    "BITS",
    "CHAR",
    "COMPRESSED",
    "Chunk",
    "FLOAT",
    "NUMERIC",
    "STRUCTURE",
    "SdxfError",
    "UTF8",
    "decode",
    "encode",
    "rl1_compress",
    "rl1_decompress",
]
