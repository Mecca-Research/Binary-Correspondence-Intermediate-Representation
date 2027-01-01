"""IF-15: CBOR (RFC 8949), `bcir/formats/cbor.py` (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-15).

* **RFC 8949 Appendix A, both ways** -- every example decodes to its diagnostic notation's value,
  and every example written in preferred serialization is what `encode` writes; the rows the RFC
  writes otherwise (wider NaN and infinity, indefinite lengths) decode and are refused by the
  deterministic policy.
* **Appendix F.1** -- every not-well-formed item is refused by name, never a Python exception.
* **One spelling** -- the deterministic profile (§4.2.1) refuses every second spelling of a random
  value: a longer head, an indefinite length, a wider float, an unsorted map, a duplicate key,
  a bignum that fits 64 bits -- and the strict decoder reads each to the same value (Class A:
  both halves).
* **Declared policies** -- duplicate keys refused, last or first wins as declared, where two keys are
  one that §5.6.1 has equal; what the tags §3.4 defines may hold, on reading and on writing alike;
  depth and item bounds.
* **Items one behind another** (RFC 8742), and the diagnostic notation, whose reader ends in a value or
  a refusal by name too.

`tools/testing/faults/cbor.json` breaks each of these.
"""

from __future__ import annotations

import json
import math
import os
import random

from bcir.formats import cbor as B

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_VECTORS = os.path.join(os.path.dirname(B.__file__), "testdata", "rfc8949-vectors.json")


def _vectors() -> dict:
    with open(_VECTORS, encoding="utf-8") as fh:
        return json.load(fh)


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or (
            a == b and math.copysign(1, a) == math.copysign(1, b)
        )
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, B.CborMap) and isinstance(b, B.CborMap):
        return len(a.pairs) == len(b.pairs) and all(
            _same(x[0], y[0]) and _same(x[1], y[1]) for x, y in zip(a.pairs, b.pairs)
        )
    if isinstance(a, B.Tag) and isinstance(b, B.Tag):
        return a.number == b.number and _same(a.item, b.item)
    return type(a) is type(b) and a == b


def _refused(fn, *fragments):
    try:
        fn()
    except B.CborError as exc:
        for f in fragments:
            assert f in str(exc), (f, str(exc))
        return exc
    raise AssertionError(f"not refused: {fragments}")


def test_every_appendix_a_example_reads_and_the_preferred_ones_are_written():
    rows = _vectors()["appendix_a"]
    assert len(rows) == 81
    written = decode_only = 0
    for row in rows:
        raw = bytes.fromhex(row["hex"])
        want = B.parse_diagnostic(row["diagnostic"])
        assert _same(B.decode(raw), want), row
        if B.encode(want) == raw:
            written += 1
            assert _same(B.decode(raw, B.DETERMINISTIC), want)
        else:
            decode_only += 1  # the RFC's deliberately non-preferred rows
            _refused(lambda r=raw: B.decode(r, B.DETERMINISTIC))
    assert written == 64 and decode_only == 17
    # where the RFC lists a value twice, the preferred spelling is the one written
    for value, hexed in (
        (math.nan, "f97e00"),
        (math.inf, "f97c00"),
        (-math.inf, "f9fc00"),
        (-0.0, "f98000"),
    ):
        assert B.encode(value).hex() == hexed, value


def test_every_appendix_f_item_is_refused_by_name():
    bad = _vectors()["not_well_formed"]
    assert len(bad) == 94
    for hexed in bad:
        exc = _refused(lambda h=hexed: B.decode(bytes.fromhex(h)))
        assert str(exc).startswith("octet "), exc


def test_the_refusals_name_their_clause():
    for hexed, fragment in (
        ("1c", "reserved"),
        ("f818", "two octets"),
        ("5f00ff", "chunk"),
        ("ff", "break outside"),
        ("81ff", "break inside a definite-length array"),
        ("1f", "no indefinite length"),
        ("62c328", "not UTF-8"),
        ("0001", "follow the data item"),
        ("a2616101616102", "duplicate map key"),
        ("c06161" + "", ""),
    ):
        if fragment:
            _refused(lambda h=hexed: B.decode(bytes.fromhex(h)), fragment)
    _refused(lambda: B.decode(bytes.fromhex("c001")), "tag 0 holds a text string")
    _refused(lambda: B.decode(bytes.fromhex("c26161")), "tag 2 holds a byte string")
    _refused(lambda: B.decode(bytes.fromhex("d81801")), "tag 24 holds a byte string")


def _random_item(rng: random.Random, depth: int = 0):
    roll = rng.random()
    if depth > 3 or roll < 0.5:
        return rng.choice(
            [
                rng.randint(-(1 << 70), 1 << 70),
                rng.randint(-30, 30),
                rng.choice(
                    [
                        0.0,
                        -0.0,
                        1.5,
                        1.1,
                        65504.0,
                        1e300,
                        math.inf,
                        -math.inf,
                        3.4028234663852886e38,
                    ]
                ),
                bytes(rng.randrange(256) for _ in range(rng.randint(0, 5))),
                "".join(rng.choice("aé水𐅑") for _ in range(rng.randint(0, 4))),
                True,
                False,
                None,
                B.UNDEFINED,
                B.Simple(rng.choice([0, 16, 255])),
            ]
        )
    if roll < 0.7:
        return [_random_item(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    if roll < 0.9:
        keys = {}
        for _ in range(rng.randint(0, 4)):
            keys[rng.choice([rng.randint(-5, 300), "k" + str(rng.randint(0, 9)), b"x"])] = (
                _random_item(rng, depth + 1)
            )
        return B.CborMap(tuple(keys.items()))
    return B.Tag(rng.choice([1000, 55799, 4096]), _random_item(rng, depth + 1))


def _respell(raw: bytes, rng: random.Random) -> bytes | None:
    """A second spelling of the first head in `raw`: the same argument in a longer head."""
    ib = raw[0]
    major, ai = ib >> 5, ib & 31
    if major == 7 or ai >= 27:
        return None
    if ai < 24:
        n, rest = ai, raw[1:]
    else:
        w = 1 << (ai - 24)
        n, rest = int.from_bytes(raw[1 : 1 + w], "big"), raw[1 + w :]
    wider = {24: 25, 25: 26, 26: 27}.get(ai, 24 if n < 256 else 25)
    width = 1 << (wider - 24)
    return bytes([major << 5 | wider]) + n.to_bytes(width, "big") + rest


def test_one_spelling_the_deterministic_profile_refuses_every_second_spelling():
    rng = random.Random(8949)
    n = 400 if _THOROUGH else 120
    respelled = 0
    for _ in range(n):
        item = _random_item(rng)
        raw = B.encode(item, deterministic=True)
        assert _same(B.decode(raw, B.DETERMINISTIC), _canon(item))
        assert B.encode(B.decode(raw), deterministic=True) == raw
        second = _respell(raw, rng)
        if second is not None:
            respelled += 1
            assert _same(B.decode(second), B.decode(raw))  # the strict reader: the same value
            _refused(lambda s=second: B.decode(s, B.DETERMINISTIC), "suffice")
    assert respelled > n // 3
    # an indefinite length, a wider float, an unsorted map, a small bignum
    for hexed in ("9f01ff", "fa3fc00000", "a2616201616101", "c2420100"):
        B.decode(bytes.fromhex(hexed))
        _refused(lambda h=hexed: B.decode(bytes.fromhex(h), B.DETERMINISTIC))


def _canon(item):
    """The value a decoder returns for `item` (a dict-ordered map sorts under determinism)."""
    if isinstance(item, list):
        return [_canon(x) for x in item]
    if isinstance(item, B.CborMap):
        pairs = sorted(
            ((B.encode(k, deterministic=True), _canon(k), _canon(v)) for k, v in item.pairs)
        )
        return B.CborMap(tuple((k, v) for _, k, v in pairs))
    if isinstance(item, B.Tag):
        return B.Tag(item.number, _canon(item.item))
    return item


def test_duplicate_key_policies_are_declared():
    raw = bytes.fromhex("a2616101616102")  # {"a": 1, "a": 2}
    _refused(lambda: B.decode(raw), "duplicate map key")
    assert B.decode(raw, B.Policy(duplicates="last")) == B.CborMap((("a", 2),))
    assert B.decode(raw, B.Policy(duplicates="first")) == B.CborMap((("a", 1),))


_EQUAL_KEYS = (  # the octets of two keys that §5.6.1 has equal, and that this reader's values have
    ("01", "1801"),
    ("20", "3900" + "00"),
    ("01", "c24101"),  # the bignum of the integer's value
    ("c249010000000000000000", "c24a00010000000000000000"),
    ("6161", "7f6161ff"),
    ("426162", "5f41614162ff"),
    ("820102", "9f0102ff"),
    ("80", "9fff"),
    ("a201020304", "a203040102"),
    ("a201020304", "bf03040102ff"),
    ("81a201020304", "81a203040102"),
    ("a1a20102030400", "a1a20304010200"),
    ("f90000", "f98000"),  # 0.0 and -0.0
    ("f93e00", "fa3fc00000"),
    ("f97e00", "fa7fc00001"),  # a NaN is a NaN here
    ("d903e801", "da000003e801"),
    ("f4", "f4"),
)
_OTHER_KEYS = (  # and of two that are not
    ("01", "f93c00"),
    ("01", "f5"),
    ("00", "f4"),
    ("01", "20"),
    ("02", "e2"),
    ("f6", "f7"),
    ("6161", "4161"),
    ("01", "8101"),
    ("80", "a0"),
    ("820102", "820201"),
    ("8101", "82010" + "1"),
    ("a10102", "a10201"),
    ("a10102", "820102"),
    ("d903e801", "01"),
    ("d903e801", "d903e901"),
    ("f93e00", "f9be00"),
)


def test_two_keys_are_one_where_the_data_model_has_them_equal():
    for rows, equal in ((_EQUAL_KEYS, True), (_OTHER_KEYS, False)):
        for one, other in rows:
            a, b = (B.decode(bytes.fromhex(x)) for x in (one, other))
            assert (B.identity(a) == B.identity(b)) is equal, (one, other)
            read = bytes.fromhex(f"a2{one}00{other}01")
            pairs = B.CborMap(((a, 0), (b, 1)))
            if not equal:
                assert len(B.decode(read).pairs) == 2 and _same(B.decode(B.encode(pairs)), pairs)
                continue
            _refused(lambda r=read: B.decode(r), "duplicate map key")
            for deterministic in (False, True):
                _refused(
                    lambda p=pairs, d=deterministic: B.encode(p, deterministic=d), "two equal keys"
                )
            for wins, value in (("first", 0), ("last", 1)):
                ((_, v),) = B.decode(read, B.Policy(duplicates=wins)).pairs
                assert v == value, (one, other, wins)
    try:
        B.Policy(duplicates="Last")
    except ValueError as exc:
        assert "refused, first or last" in str(exc)
    else:
        raise AssertionError("a policy that nobody defines was taken")


def test_a_key_within_keys_is_gone_through_once():
    asked = 0
    identity = B.identity

    def counted(item, known=None):
        nonlocal asked
        asked += 1
        return identity(item, known)

    deep = b"\xa1\x81" * 100 + b"\x99\x27\x10" + b"\x01" * 10_000 + b"\x00" * 100
    B.identity = counted
    try:
        for work in (lambda: B.decode(deep), lambda x=B.decode(deep): B.encode(x)):
            asked = 0
            work()
            assert asked < 11_000, asked
    finally:
        B.identity = identity


_TAGS = (  # (tags, what they hold, what they do not)
    ((0, 32, 33, 34, 35, 36), ("", "x"), (0, b"x", None, ["x"])),
    ((1,), (0, -1, (1 << 64) - 1, 1.5, math.inf), ("x", None, True, 1 << 64, [1], B.Tag(1000, 1))),
    ((2, 3), (), (1, "x", [b"x"], None)),
    (
        (4, 5),
        ([-2, 27315], [0, 1 << 70], [-(1 << 64), -(1 << 70)]),
        ([1], [1, 2, 3], [1.0, 2], [1, 2.0], [1, "x"], [1 << 64, 1], [True, 1], [1, True], "x", 1),
    ),
    ((24,), (b"", b"\x01"), ("x", 1, [b"\x01"])),
    ((21, 22, 23, 37, 1000), (1, "x", b"x", [b"x"], None), ()),
)


def test_a_tag_holds_what_its_definition_says_on_both_sides():
    other = B.Policy(tags=False)
    for numbers, good, bad in _TAGS:
        for n in numbers:
            for x in good:
                assert _same(B.decode(B.encode(B.Tag(n, x))), B.Tag(n, x)), (n, x)
            for x in bad:
                raw = B._head(6, n) + B.encode(x)
                for act in (lambda r=raw: B.decode(r), lambda t=B.Tag(n, x): B.encode(t)):
                    _refused(act, f"tag {n} ")
                assert isinstance(B.decode(raw, other), B.Tag)
    # an integer that is written as a bignum is one of neither major type 0 nor 1
    for hexed in ("c1c24101", "c482c2410101", "c49802c2410101", "c59fc2410101ff"):
        _refused(lambda h=hexed: B.decode(bytes.fromhex(h)), "a bignum")
    assert B.decode(bytes.fromhex("c48201c24101")) == B.Tag(4, [1, 1])


def test_a_bignum_is_written_as_the_integer_it_is():
    for number, octets, hexed in (
        (2, b"", "00"),
        (2, b"\0\x01", "01"),
        (3, b"", "20"),
        (3, b"\xff" * 8, "3bffffffffffffffff"),
        (2, b"\0\x01" + bytes(8), "c249010000000000000000"),
        (3, bytearray(b"\x01" + bytes(8)), "c349010000000000000000"),
    ):
        raw = B.encode(B.Tag(number, octets), deterministic=True)
        assert raw.hex() == hexed, (number, octets, raw.hex())
        assert B.encode(B.decode(raw, B.DETERMINISTIC)) == raw


def test_a_sequence_is_its_items_one_behind_another():
    rng = random.Random(8742)
    assert B.decode_sequence(b"") == []
    assert B.decode_sequence(bytearray(b"\x01\x61a\x80")) == [1, "a", []]
    for _ in range(300 if _THOROUGH else 60):
        items = [_random_item(rng) for _ in range(rng.randint(0, 5))]
        raw = b"".join(map(B.encode, items))
        read = B.decode_sequence(raw)
        assert len(read) == len(items) and all(map(_same, read, items))
    for hexed, policy, words in (
        ("016261", B.STRICT, "octet 2: the item is truncated"),
        ("01ff", B.STRICT, "octet 1: a break outside"),
        ("011801", B.DETERMINISTIC, "octet 2: 1 written in 1 octets"),
        ("010203", B.Policy(max_items=2), "more than 2 items"),
        ("01" + "81" * 300 + "00", B.STRICT, "nesting past"),
    ):
        _refused(lambda h=hexed, p=policy: B.decode_sequence(bytes.fromhex(h), p), words)
    for act in (B.decode, B.decode_sequence):
        _refused(lambda a=act: a("01"), "CBOR is read from octets")


def test_the_diagnostic_notation_reads_what_it_writes_and_refuses_by_name():
    rng = random.Random(8950)
    for item in (
        *(_random_item(rng) for _ in range(400 if _THOROUGH else 100)),
        'a"\\\n\x01\u2028\U0001f600',
        1 << 20_000,
        -(1 << 20_000),
        10**1023,
        [{"a": bytearray(b"x")}, (1.0, 1e16, -0.0)],
    ):
        text = B.diagnostic(item)
        assert _same(B.parse_diagnostic(text), B.decode(B.encode(item))), text[:80]
    assert B.parse_diagnostic("(_ h'01 02', h'\t03')") == b"\1\2\3"
    assert B.parse_diagnostic('"\\ud83d\\ude00\\/"') == "\U0001f600/"
    for text, words in (
        ("", "expected a data item"),
        ("tru", "expected a data item"),
        ("nullx", "expected a data item"),
        ("+1", "expected a data item"),
        ("\u0663", "expected a data item"),
        ("01", "text follows the item"),
        ("1.", "text follows the item"),
        ("0x10", "text follows the item"),
        ("1 2", "text follows the item"),
        ("1" * 5000, "a number of more than 1024 digits"),
        ("h'0", "expected octets in hexadecimal"),
        ("h'012'", "expected octets in hexadecimal"),
        ("h'zz'", "expected octets in hexadecimal"),
        ('"a', "expected a string"),
        ('"\\', "expected a string"),
        ('"\\x"', "expected a string"),
        ('"\\u00g0"', "expected a string"),
        ('"a\nb"', "expected a string"),
        ('"\\ud800"', "half a surrogate pair"),
        ("simple(1.5)", "a simple value has an integer"),
        ("simple(24)", "simple(24)"),
        ("simple(1", "expected ')'"),
        ("-1(0)", "a tag number is outside"),
        (f"{1 << 64}(0)", "a tag number is outside"),
        ("1(0", "expected ')'"),
        ("[1 2]", "expected ']'"),
        ("{1}", "expected ':'"),
        ("{1: 2", "expected '}'"),
        ("(_ 1, 2)", "chunks of two types"),
        ("(_ \"a\", h'00')", "chunks of two types"),
        ("[" * 5000, "nesting past"),
    ):
        exc = _refused(lambda t=text: B.parse_diagnostic(t), words)
        assert len(str(exc)) < 120, exc


def test_bounds_end_in_a_refusal():
    deep = b"\x81" * 300 + b"\x00"
    _refused(lambda: B.decode(deep), "nesting past")
    _refused(lambda: B.decode(bytes.fromhex("9a7fffffff")), "cannot fit")
    _refused(
        lambda: B.decode(bytes.fromhex("83010203"), B.Policy(max_items=3)), "more than 3 items"
    )


def test_the_decoder_is_total_on_mutations():
    rng = random.Random(7049)
    for _ in range(600 if _THOROUGH else 200):
        raw = bytearray(B.encode(_random_item(rng)))
        for _ in range(rng.randint(1, 3)):
            k = rng.randrange(len(raw) + 1)
            op = rng.random()
            if op < 0.5 and raw:
                raw[min(k, len(raw) - 1)] = rng.randrange(256)
            elif op < 0.75:
                raw.insert(k, rng.randrange(256))
            elif raw:
                del raw[min(k, len(raw) - 1)]
        try:
            B.decode(bytes(raw))
        except B.CborError:
            pass
