"""IF-18: MessagePack and SDXF (RFC 3072), `bcir/formats/msgpack.py` and `sdxf.py`
(docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-18).

* **MessagePack** -- every format of the specification's overview table, each with its first byte;
  the "type to format" rule (the smallest format) over random values, and a strict reader that
  refuses every longer spelling a lenient reader reads to the same value (Class A, both halves);
  the timestamp extension's three forms as the specification's pseudo-code chooses them; an
  extension-type registry per profile (the reserved types refused by default); each refusal named.
* **SDXF** -- RFC 3072's own examples: §2.3's length 300 as `00 01 2C`, §2.5's flag layout, §3.4's
  nested structure, §7's array layout and §5's Run Length 1; §2.10's forbidden combinations, the
  reserved type and flag, encryption and other compression methods refused by name; a declared
  original length bounding decompression.

Both readers are total on mutations (every exit a value or the format's error).
`tools/testing/faults/msgpack-sdxf.json` breaks each of these.
"""

from __future__ import annotations

import math
import os
import random
import struct

from bcir.formats import msgpack as M
from bcir.formats import sdxf as X

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"


def _refused(fn, error, *fragments):
    try:
        fn()
    except error as exc:
        for f in fragments:
            assert f in str(exc), (f, str(exc))
        return exc
    raise AssertionError(f"not refused: {fragments}")


# --- MessagePack ----------------------------------------------------------------------------------

#: The specification's overview table: one value per format, and the bytes the smallest format
#: writes for it.
FORMATS = (
    ("positive fixint", 127, "7f"),
    ("fixmap", M.MsgMap.of({"a": 1}), "81a16101"),
    ("fixarray", [1, 2], "920102"),
    ("fixstr", "a", "a161"),
    ("nil", None, "c0"),
    ("false", False, "c2"),
    ("true", True, "c3"),
    ("bin 8", b"\x01", "c40101"),
    ("bin 16", b"x" * 256, "c50100" + "78" * 256),
    ("bin 32", b"x" * 65536, "c600010000" + "78" * 65536),
    ("ext 8", M.Ext(5, b"abc"), "c70305616263"),
    ("ext 16", M.Ext(5, b"x" * 256), "c8010005" + "78" * 256),
    ("ext 32", M.Ext(5, b"x" * 65536), "c90001000005" + "78" * 65536),
    ("float 32", 1.5, "ca3fc00000"),
    ("float 64", 0.1, "cb3fb999999999999a"),
    ("uint 8", 128, "cc80"),
    ("uint 16", 256, "cd0100"),
    ("uint 32", 65536, "ce00010000"),
    ("uint 64", 1 << 32, "cf0000000100000000"),
    ("int 8", -33, "d0df"),
    ("int 16", -129, "d1ff7f"),
    ("int 32", -32769, "d2ffff7fff"),
    ("int 64", -(1 << 31) - 1, "d3ffffffff7fffffff"),
    ("fixext 1", M.Ext(5, b"\x01"), "d40501"),
    ("fixext 2", M.Ext(5, b"\x01\x02"), "d5050102"),
    ("fixext 4", M.Ext(5, b"\x01\x02\x03\x04"), "d60501020304"),
    ("fixext 8", M.Ext(5, bytes(8)), "d705" + "00" * 8),
    ("fixext 16", M.Ext(5, bytes(16)), "d805" + "00" * 16),
    ("str 8", "a" * 32, "d920" + "61" * 32),
    ("str 16", "a" * 256, "da0100" + "61" * 256),
    ("str 32", "a" * 65536, "db00010000" + "61" * 65536),
    ("array 16", [0] * 16, "dc0010" + "00" * 16),
    ("array 32", [0] * 65536, "dd00010000" + "00" * 65536),
    (
        "map 16",
        M.MsgMap(tuple((i, 0) for i in range(16))),
        "de0010" + "".join(f"{i:02x}00" for i in range(16)),
    ),
    ("negative fixint", -32, "e0"),
)


def test_every_format_of_the_specifications_table_is_written_and_read():
    seen = set()
    for name, value, hexed in FORMATS:
        assert M.pack(value).hex() == hexed, name
        assert M.unpack(bytes.fromhex(hexed)) == value, name
        seen.add(bytes.fromhex(hexed)[0])
    assert len(FORMATS) == 35
    # the first bytes cover every non-fix format code 0xc0..0xdf except 0xc1 (never used) and
    # map 32, which needs 65536 pairs (written below)
    assert set(range(0xC0, 0xE0)) - seen == {0xC1, 0xDF}
    assert M.pack(M.MsgMap(tuple((i, 0) for i in range(65536))))[:5].hex() == "df00010000"


def test_the_timestamp_takes_the_smallest_of_its_three_forms():
    for t, hexed in (
        (M.Timestamp(0), "d6ff00000000"),  # timestamp 32
        (M.Timestamp((1 << 32) - 1), "d6ffffffffff"),
        (M.Timestamp(1, 1), "d7ff0000000400000001"),  # timestamp 64
        (M.Timestamp((1 << 34) - 1, 999_999_999), "d7ffee6b27ffffffffff"),
        (M.Timestamp(1 << 34), "c70cff000000000000000400000000"),  # timestamp 96
        (M.Timestamp(-1, 0), "c70cff00000000ffffffffffffffff"),
    ):
        assert M.pack(t).hex() == hexed, t
        assert M.unpack(bytes.fromhex(hexed)) == t
    # a longer form than needed is a second spelling: read leniently, refused strictly
    wide = "c70cff00000000" + "0000000000000000"
    assert M.unpack(bytes.fromhex(wide), M.LENIENT) == M.Timestamp(0)
    _refused(lambda: M.unpack(bytes.fromhex(wide)), M.MsgpackError, "longer form")
    _refused(
        lambda: M.unpack(bytes.fromhex("d7ff" + "ffffffff00000000")), M.MsgpackError, "nanoseconds"
    )
    _refused(lambda: M.unpack(bytes.fromhex("d5ff0000")), M.MsgpackError, "2 bytes")


def _bits(x: float) -> str:
    return struct.pack(">d", x).hex()


def test_a_float_takes_float_32_when_binary32_holds_it_exactly():
    """The spec's Float is one type and float 32/64 two of its formats; "serializers SHOULD use the
    format which represents the data in the smallest number of bytes"."""
    for x, hexed in (
        (0.0, "ca00000000"),
        (-0.0, "ca80000000"),
        (math.inf, "ca7f800000"),
        (-math.inf, "caff800000"),
        (math.nan, "ca7fc00000"),
        (2.0**-149, "ca00000001"),
        (3.4028234663852886e38, "ca7f7fffff"),
        (2.0**-150, "cb3690000000000000"),
        (1e300, "cb7e37e43c8800759c"),
        (1 / 3, "cb3fd5555555555555"),
    ):
        raw = M.pack(x)
        assert raw.hex() == hexed, (x, raw.hex())
        assert _bits(M.unpack(raw)) == _bits(x)
    # a NaN goes to float 32 only when its payload survives, decided on the bits both ways
    wide_nan = struct.unpack(">d", bytes.fromhex("7ff8000000000001"))[0]
    assert (
        M.pack(wide_nan).hex() == "cb7ff8000000000001"
        and _bits(M.unpack(M.pack(wide_nan))) == "7ff8000000000001"
    )
    narrow_nan = struct.unpack(">d", bytes.fromhex("7ff8000020000000"))[0]
    assert (
        M.pack(narrow_nan).hex() == "ca7fc00001"
        and _bits(M.unpack(bytes.fromhex("ca7fc00001"))) == "7ff8000020000000"
    )
    # float 64 holding a value float 32 holds is the second spelling: read leniently, refused strictly
    _refused(lambda: M.unpack(bytes.fromhex("cb3ff8000000000000")), M.MsgpackError, "longer format")
    assert M.unpack(bytes.fromhex("cb3ff8000000000000"), M.LENIENT) == 1.5


def _value(rng, depth=0):
    roll = rng.random()
    if depth > 3 or roll < 0.55:
        return rng.choice(
            [
                rng.randint(-(1 << 63), (1 << 64) - 1),
                rng.randint(-40, 300),
                rng.choice([0.0, 1.5, -2.25, math.inf, 0.1, -1e300]),
                "".join(rng.choice("aé水") for _ in range(rng.randint(0, 40))),
                bytes(rng.randrange(256) for _ in range(rng.randint(0, 40))),
                None,
                True,
                False,
                M.Ext(rng.randint(0, 127), bytes(rng.randint(0, 20))),
                M.Timestamp(rng.randint(-5, 1 << 35), rng.randint(0, 999_999_999)),
            ]
        )
    if roll < 0.8:
        return [_value(rng, depth + 1) for _ in range(rng.randint(0, 20))]
    keys = {}
    for _ in range(rng.randint(0, 18)):
        keys[rng.choice([rng.randint(-5, 300), "k" + str(rng.randint(0, 99))])] = _value(
            rng, depth + 1
        )
    return M.MsgMap(tuple(keys.items()))


def _respell(raw: bytes) -> bytes | None:
    """The first item of `raw` in the next wider format of its family, when it has one."""
    b = raw[0]
    if b <= 0x7F:
        return bytes([0xCC, b]) + raw[1:]
    if b >= 0xE0:
        return bytes([0xD0, b]) + raw[1:]
    if 0xA0 <= b <= 0xBF:
        return bytes([0xD9, b & 0x1F]) + raw[1:]
    if 0x90 <= b <= 0x9F:
        return bytes([0xDC, 0, b & 0x0F]) + raw[1:]
    if 0x80 <= b <= 0x8F:
        return bytes([0xDE, 0, b & 0x0F]) + raw[1:]
    if b == 0xCC:
        return bytes([0xCD, 0]) + raw[1:]
    if b == 0xCA:  # float 32 -> float 64
        return b"\xcb" + struct.pack(">d", struct.unpack(">f", raw[1:5])[0]) + raw[5:]
    if b == 0xC4:
        return bytes([0xC5, 0]) + raw[1:]
    if b == 0xD9:
        return bytes([0xDA, 0]) + raw[1:]
    if 0xD4 <= b <= 0xD8:  # fixext -> ext 8
        n = {0xD4: 1, 0xD5: 2, 0xD6: 4, 0xD7: 8, 0xD8: 16}[b]
        return bytes([0xC7, n]) + raw[1:]
    return None


def test_one_spelling_the_smallest_format_and_its_respellings():
    rng = random.Random(4506)
    respelled = 0
    for _ in range(300 if _THOROUGH else 100):
        v = _value(rng)
        raw = M.pack(v)
        assert M.unpack(raw) == v
        assert M.pack(M.unpack(raw)) == raw
        second = _respell(raw)
        if second is not None:
            respelled += 1
            assert M.unpack(second, M.LENIENT) == v
            _refused(lambda s=second: M.unpack(s), M.MsgpackError, "longer")
    assert respelled > 40


def test_the_extension_registry_is_per_profile():
    raw = M.pack(M.Ext(2, b"x"))
    assert M.unpack(raw) == M.Ext(2, b"x")
    narrow = M.Profile(extensions=frozenset({-1, 0, 1}))
    _refused(
        lambda: M.unpack(raw, narrow),
        M.MsgpackError,
        "extension type 2 is not in this profile's registry",
    )
    for reserved in (-2, -100, -128):
        _refused(lambda r=reserved: M.unpack(M.pack(M.Ext(r, b"x"))), M.MsgpackError, "registry")


def test_each_messagepack_refusal_is_named():
    for hexed, fragment in (
        ("c1", "never used"),
        ("cc05", "longer format"),
        ("d9206161", "truncated"),
        ("a2c328", "not UTF-8"),
        ("82a16101a16102", "duplicate map key"),
        ("0000", "follow the value"),
        ("dc0010", "cannot fit"),
    ):
        _refused(lambda h=hexed: M.unpack(bytes.fromhex(h)), M.MsgpackError, fragment)
    assert M.unpack(bytes.fromhex("82a16101a16102"), M.Profile(duplicates="last")) == M.MsgMap(
        (("a", 2),)
    )
    assert M.unpack(bytes.fromhex("82a16101a16102"), M.Profile(duplicates="first")) == M.MsgMap(
        (("a", 1),)
    )
    # keys compare as values: a lenient reader is not passed the key 1 twice in two spellings
    lenient_refuse = M.Profile(strict=False)
    _refused(
        lambda: M.unpack(bytes.fromhex("82 01c0 cc01c0"), lenient_refuse),
        M.MsgpackError,
        "duplicate map key",
    )
    _refused(
        lambda: M.unpack(bytes.fromhex("82 ca3fc00000c0 cb3ff8000000000000c0"), lenient_refuse),
        M.MsgpackError,
        "duplicate",
    )
    assert M.unpack(bytes.fromhex("82 01c0 ca3f800000c0")) == M.MsgMap(
        ((1, None), (1.0, None))
    )  # Integer 1 and Float 1.0 differ
    _refused(lambda: M.pack(1 << 64), M.MsgpackError, "outside MessagePack's integers")
    _refused(lambda: M.unpack(b"\x91" * 300 + b"\x00"), M.MsgpackError, "nesting past")


# --- SDXF ------------------------------------------------------------------------------------------


def test_rfc_3072s_header_examples():
    # §2.3: a length of 300 is 00 01 2C, big-endian, as the chunk ID is
    c = X.Chunk(0x0102, X.CHAR, b"x" * 300)
    raw = X.encode(c)
    assert raw[:6] == bytes.fromhex("0102 80 00012c")
    assert X.decode(raw) == c
    # §2.5: the data type in the top three bits, then compressed, encrypted, short, array, reserved
    assert [
        X.encode(X.Chunk(1, t, v))[2] >> 5
        for t, v in (
            (X.STRUCTURE, []),
            (X.BITS, b"abcd"),
            (X.NUMERIC, 1 << 40),
            (X.CHAR, b"abcd"),
            (X.FLOAT, 1.0),
            (X.UTF8, "abcd"),
        )
    ] == [1, 2, 3, 4, 5, 6]


def test_rfc_3072s_nested_example_round_trips():
    """§3.4.1's chunk: 3301 holding 3302, 3303, the structure 3304 (3305, 3306) and 3307."""
    ex = X.Chunk(
        3301,
        X.STRUCTURE,
        [
            X.Chunk(3302, X.CHAR, b"first chunk"),
            X.Chunk(3303, X.CHAR, b"second chunk"),
            X.Chunk(
                3304,
                X.STRUCTURE,
                [
                    X.Chunk(3305, X.CHAR, b"chunk in a structure"),
                    X.Chunk(3306, X.CHAR, b"next chunk in a structure"),
                ],
            ),
            X.Chunk(3307, X.CHAR, b"third chunk"),
        ],
    )
    raw = X.encode(ex)
    inner = 6 + 20 + 6 + 25
    assert len(raw) == 6 + (6 + 11) + (6 + 12) + (6 + inner) + (6 + 11)
    assert raw[:6] == bytes.fromhex("0ce5 20") + (len(raw) - 6).to_bytes(3, "big")
    assert X.decode(raw) == ex


def test_arrays_short_chunks_and_run_length_1():
    a = X.Chunk(3, X.NUMERIC, [1, 2, 300], array=True)
    raw = X.encode(a)
    assert raw == bytes.fromhex(
        "0003 62 000008 0003 0001 0002 012c"
    )  # §7: CT, then EL-wide elements
    assert X.decode(raw) == a
    s = X.Chunk(1, X.NUMERIC, 300)
    assert X.encode(s) == bytes.fromhex("0001 64 00012c")  # §2.6: the value in the length field
    assert X.decode(X.encode(s)) == s
    for v, hexed in (
        (1 << 20, "0001 64 100000"),
        (-(1 << 23), "0001 64 800000"),
        (1 << 23, "0001 60 000004 00800000"),
        (-(1 << 23) - 1, "0001 60 000004 ff7fffff"),
        (1 << 40, "0001 60 000008 0000010000000000"),
    ):
        assert X.encode(X.Chunk(1, X.NUMERIC, v)) == bytes.fromhex(hexed), v
        assert X.decode(bytes.fromhex(hexed)).value == v
    # character data is short only at exactly three octets: a short chunk has no length
    assert X.encode(X.Chunk(1, X.CHAR, b"abc")) == bytes.fromhex("0001 84 616263")
    assert X.encode(X.Chunk(1, X.CHAR, b"ab")) == bytes.fromhex("0001 80 000002 6162")
    assert X.decode(X.encode(X.Chunk(1, X.UTF8, "\u00e9a"))).value == "\u00e9a"
    f4 = X.Chunk(1, X.FLOAT, 1.5, width=4)
    assert X.encode(f4) == bytes.fromhex("0001 a0 000004 3fc00000") and X.decode(X.encode(f4)) == f4
    assert X.decode(X.encode(X.Chunk(1, X.FLOAT, 0.1))) == X.Chunk(1, X.FLOAT, 0.1, width=8)
    neg = X.Chunk(1, X.NUMERIC, -2)
    assert X.encode(neg) == bytes.fromhex("0001 64 fffffe") and X.decode(X.encode(neg)).value == -2
    data = b"aaaaaaaaaabc" + b" " * 40 + b"xyz"
    packed = X.rl1_compress(data)
    assert packed[:2] == bytes([(-9) & 0xFF, 0x61])  # §5: n < 0 replicates the next byte -n+1 times
    assert X.rl1_decompress(packed, len(data)) == data
    assert X.rl1_decompress(bytes([0x80, 0x01, 0x61, 0x62]), 2) == b"ab"  # -128 is ignored
    # "more then two consecutive identical characters are replaced": a pair stays literal
    assert X.rl1_compress(b"aabccc") == bytes([0x02, 0x61, 0x61, 0x62, 0xFE, 0x63])
    assert X.rl1_compress(b"q" * 130) == bytes([0x81, 0x71, 0x01, 0x71, 0x71])  # runs stop at 128
    c = X.Chunk(4, X.CHAR, data, compressed=True)
    assert X.decode(X.encode(c)) == c
    # §5: a writer may cut trailing blanks; the reader's filler (§8.2.1) restores them
    cut = "0004 90 000008 01 00000a 02616263"
    _refused(lambda: X.decode(bytes.fromhex(cut)), X.SdxfError, "no filler")
    assert X.decode(bytes.fromhex(cut), filler=0x20).value == b"abc" + b" " * 7
    s2 = X.Chunk(5, X.STRUCTURE, [X.Chunk(6, X.NUMERIC, 7), c], compressed=True)
    assert X.decode(X.encode(s2)) == s2


def test_one_budget_bounds_every_decompression_of_a_read():
    """docs/security/laws.md L3: nested compressed structures cannot multiply the budget."""
    child = X.encode(X.Chunk(2, X.CHAR, b"a" * 50_000, compressed=True))
    assert len(child) < 1_000
    nest = X.encode(X.Chunk(1, X.STRUCTURE, [X.Chunk(3, X.CHAR, b"z")] * 1, compressed=False))
    parent = bytes.fromhex("0001 20") + (len(child) * 40).to_bytes(3, "big") + child * 40
    assert len(X.decode(parent).value) == 40  # 2,000,000 octets inflated: inside the default budget
    _refused(
        lambda: X.decode(parent, max_inflated=1_999_999), X.SdxfError, "past this read's budget"
    )
    assert X.decode(parent, max_inflated=2_000_000).value[39].value == b"a" * 50_000
    assert X.decode(nest).value == [X.Chunk(3, X.CHAR, b"z")]


def test_each_sdxf_refusal_is_named():
    for hexed, fragment in (
        ("0000 80 000001 61", "chunk ID 0"),
        ("0001 e0 000000", "data type 7 is reserved"),
        ("0001 81 000001 61", "reserved flag bit"),
        ("0001 86 000001 61", "array and short together"),
        ("0001 24 000000", "short or array on a structure"),
        ("0001 a4 000000", "short on a float"),
        ("0001 88 000001 61", "an encrypted chunk"),
        ("0001 90 000006 02000001 6161", "method 2 is outside this profile"),
        ("0001 90 000007 01000001 016162", "passes its declared original length"),
        ("0001 60 000009 000000000000000001", "a numeric of 9 octets"),
        ("0001 60 000000", "an empty numeric chunk"),
        ("0001 62 000002 0002", "empty numeric"),
        ("0001 90 000006 01000100 0061", "declared 256"),
        ("0001 80 000009 61", "passes the"),
        ("0001 a0 000003 000000", "a float of 3 octets"),
        ("0001 c0 000002 c328", "not UTF-8"),
        ("0001 00 000000", "pending"),
        ("0001 20 000004 00020800", "a chunk header is 6 octets"),
        ("0001 82 000005 0002616263", "do not split into 2 elements"),
        ("0001 84 616263 00", "trailing octets after the chunk (1)"),
    ):
        _refused(lambda h=hexed: X.decode(bytes.fromhex(h)), X.SdxfError, fragment)
    _refused(lambda: X.Chunk(0, X.CHAR, b""), X.SdxfError, "outside 1..65535")
    _refused(
        lambda: X.encode(X.Chunk(1, X.STRUCTURE, [], array=True)),
        X.SdxfError,
        "array of structures",
    )
    _refused(lambda: X.Chunk(1, X.FLOAT, 1.0, width=2), X.SdxfError, "4 or 8 octets")
    _refused(lambda: X.encode(X.Chunk(1, X.PENDING, [])), X.SdxfError, "never written out")
    _refused(
        lambda: X.encode(X.Chunk(1, X.CHAR, [b"a", b"bb"], array=True)),
        X.SdxfError,
        "share one length",
    )
    _refused(lambda: X.encode(X.Chunk(1, X.NUMERIC, True)), X.SdxfError, "holds an integer")
    assert X.decode(bytes.fromhex("0001 00 000000"), pending=True) == X.Chunk(1, X.PENDING, b"")
    assert X.decode(bytes.fromhex("0001 82 000002 0003")).value == [
        b"",
        b"",
        b"",
    ]  # three empty elements


_SDXF_SEEDS = (
    lambda r: X.Chunk(
        9,
        X.STRUCTURE,
        [
            X.Chunk(10, X.CHAR, bytes(r.randrange(256) for _ in range(r.randint(0, 9)))),
            X.Chunk(11, X.NUMERIC, r.randint(-1 << 40, 1 << 40)),
        ],
    ),
    lambda r: X.Chunk(
        3, X.NUMERIC, [r.randint(-300, 300) for _ in range(r.randint(0, 6))], array=True
    ),
    lambda r: X.Chunk(
        4, X.CHAR, b"ab" * r.randint(1, 4) + b" " * r.randint(0, 30), compressed=True
    ),
    lambda r: X.Chunk(
        5,
        X.STRUCTURE,
        [
            X.Chunk(6, X.FLOAT, 0.5, width=r.choice([4, 8])),
            X.Chunk(7, X.UTF8, "\u00e9t\u00e9"),
            X.Chunk(8, X.BITS, b"\x01\x02\x03"),
        ],
        compressed=True,
    ),
)


def test_both_readers_are_total_on_mutations():
    rng = random.Random(3072)
    for _ in range(400 if _THOROUGH else 150):
        raw = bytearray(M.pack(_value(rng)))
        for _ in range(rng.randint(1, 3)):
            k = rng.randrange(len(raw) + 1)
            raw.insert(k, rng.randrange(256)) if rng.random() < 0.5 else raw.__setitem__(
                min(k, len(raw) - 1), rng.randrange(256)
            )
        try:
            M.unpack(bytes(raw))
        except M.MsgpackError:
            pass
        sd = bytearray(X.encode(rng.choice(_SDXF_SEEDS)(rng)))
        for _ in range(rng.randint(1, 3)):
            k = rng.randrange(len(sd))
            sd[k] = rng.randrange(256) if rng.random() < 0.7 else sd[k] ^ (1 << rng.randrange(8))
        try:
            X.decode(bytes(sd))
        except X.SdxfError:
            pass
