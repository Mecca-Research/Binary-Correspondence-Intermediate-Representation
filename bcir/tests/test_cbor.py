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
* **Declared policies** -- duplicate keys refused, last or first wins as declared; validity of
  the tags §3.4 defines; depth and item bounds.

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
    _refused(lambda: B.encode(B.CborMap(((1, 2), (1, 3))), deterministic=True), "duplicate key")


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
