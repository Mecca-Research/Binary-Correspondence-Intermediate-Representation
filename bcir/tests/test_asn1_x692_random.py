"""X.692 (02/2021) over random specifications: the bits that `asn1_x692_peer` works out for each value, from the clauses
and without the rail, are what an encoder writes and what a decoder takes, and damaged ones never lead astray."""

from __future__ import annotations

from random import Random

from bcir.asn1.tlv import Asn1Error
from bcir.tests.asn1_x692_peer import drawn
from bcir.tests.test_asn1_x692_bits import (
    _codec,
    _planned,
    _refusal,
    _sizes_that_are_known,
)


def _specifications(seeds: range, depth: int = 2):
    for seed in seeds:
        r = Random(seed)
        text, value = drawn(r, depth)
        yield r, text, _codec.__wrapped__(text), value


def _held(seeds: range, values: int, depth: int = 2) -> None:
    told = 0
    for _, text, codec, value in _specifications(seeds, depth):
        for _ in range(values):
            given, bits, shown = value()
            if bits is None:
                said = _refusal(codec.bits, given)
                assert "does not tell elements of no bits" in said, (text, given, said)
                continue
            got = codec.bits(given)
            assert got == bits, (text, given, got, bits)
            assert codec.read(bits) == (shown, len(bits)), (text, given, bits)
            told += 1
    assert told > len(seeds) * values * 0.9, told


def test_random_specifications_have_the_bits_that_their_clauses_give():
    _held(range(250), 6)


def test_deeper_ones_have_them_as_well():
    _held(range(1000, 1040), 6, depth=4)


def test_what_their_plans_say_of_sizes_is_what_the_encodings_have():
    known = 0
    for seed in range(3000, 3150):
        text, value = drawn(Random(seed), 2)
        made = _planned(text)
        for _ in range(4):
            given, bits, _ = value()
            if bits is not None:
                known += len(_sizes_that_are_known(*made, given))
    assert known > 1000, known


def test_damaged_bits_are_refused_or_those_of_another_value():
    """A field that somebody gives has to say what is told by it, and padding is read whatever it is."""

    def again(codec, value):
        return codec.read(codec.bits(value))[0]

    taken = refused = 0
    for r, text, codec, value in _specifications(range(2000, 2160)):
        for _ in range(4):
            given, bits, _ = value()
            if not bits:
                continue
            for _ in range(6):
                at = r.randrange(len(bits))
                one = r.choice(
                    (bits[:at], bits[:at] + "10"[int(bits[at])] + bits[at + 1 :], bits + "1")
                )
                try:
                    got = codec.read(one)[0]
                except Asn1Error:
                    refused += 1
                    continue
                said = _refusal(again, codec, got)
                assert said == f"taken: {got!r}" or "and what it tells is" in said, (
                    text,
                    one,
                    got,
                    said,
                )
                taken += 1
    assert min(taken, refused) > 500, (taken, refused)
