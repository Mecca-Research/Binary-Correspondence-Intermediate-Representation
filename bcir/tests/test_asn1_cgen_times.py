"""The useful time types in the generated C: structs of their numbers, and what those have to be.

DATE, TIME-OF-DAY and DATE-TIME (X.680 38.4) are digits in X.690 (8.26) and SEQUENCEs of small numbers in PER (X.691
32.2.3, 32.2.7, 32.3.7, 32.4.1) and OER (X.696 29.2.3, 29.3.5, 29.1.5). The encodings of the rows below are worked out
by hand from those clauses, and the oracle and the C are held to them alike, writing and reading, by every rule.
"""

from __future__ import annotations

import os
import random

from bcir.asn1.generate import random_value
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import Codecs, by_hand, held, in_octets, sanitized
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_RULES = ("der", "coer", "uper", "aper")
#: The rules that a reader has, and which of the four its octets are of.
_READS = {rule: rule for rule in _RULES} | {"der!": "der", "buper": "uper", "baper": "aper"}

_TYPES = compile_module(
    """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
    Date ::= DATE           Clock ::= TIME-OF-DAY           Moment ::= DATE-TIME
    Own ::= [5] DATE        Set ::= SET OF DATE
    In ::= SEQUENCE { a BOOLEAN, d DATE, c TIME-OF-DAY OPTIONAL, m DATE-TIME, z BOOLEAN }
    Left ::= SEQUENCE { d DATE DEFAULT "2024-02-29", c TIME-OF-DAY DEFAULT "24:00:00", z BOOLEAN, ...,
      m DATE-TIME DEFAULT "1999-12-31T23:59:60", l SEQUENCE OF TIME-OF-DAY }
    Pick ::= CHOICE { d DATE, c TIME-OF-DAY, ..., m DATE-TIME, l SEQUENCE OF DATE-TIME }
    Dates ::= SEQUENCE OF DATE    Clocks ::= SEQUENCE OF TIME-OF-DAY    Moments ::= SEQUENCE OF DATE-TIME
    END""",
    "t",
).module.types


def _how() -> dict:
    return sanitized() if _THOROUGH and _CC else {"level": "-O0"}


def _each(der: bytes, coer: bytes, fields: str) -> dict:
    """What each rule has: PER's of its fields, which `|` aligns where the variant is ALIGNED."""
    return {"der": der, "coer": coer, **_per(fields)}


def _per(fields: str) -> dict:
    return {rule: in_octets(fields, rule == "aper") for rule in ("uper", "aper")}


def _reads(root: str, each: dict) -> list:
    """The octets of each rule in `each`, for every reader of them."""
    return [(root, reads, each[rule]) for reads, rule in _READS.items() if rule in each]


# --- a DATE -----------------------------------------------------------------------------------------

#: Years as PER has them, in the alternative that has each, behind a length where that has any size; and as OER has them.
_YEARS = {
    1582: ("11 | 00000010 00000110 00101110", "02062e"),
    1748: ("11 | 00000010 00000110 11010100", "0206d4"),
    1749: ("10 | 00000000", "0206d5"),
    2004: ("10 | 11111111", "0207d4"),
    2005: ("00 0000", "0207d5"),
    2020: ("00 1111", "0207e4"),
    2021: ("01 | 00000000", "0207e5"),
    2276: ("01 | 11111111", "0208e4"),
    2277: ("11 | 00000010 00001000 11100101", "0208e5"),
    9999: ("11 | 00000010 00100111 00001111", "02270f"),
}


def test_a_date_has_its_year_in_the_alternative_that_holds_it():
    """X.691 32.2.3, both ends of each. The month and the day behind it are 4 and 5 bits, and in OER octets."""
    rows = []
    for year, (fields, octets) in _YEARS.items():
        for month, day in ((1, 1), (12, 31), (6, 15)):
            digits = f"{year:04}{month:02}{day:02}"
            each = _each(
                b"\x1f\x1f\x08" + digits.encode(),
                bytes.fromhex(octets) + bytes([month, day]),
                f"{fields} {month - 1:04b} {day - 1:05b}",
            )
            rows.append(("Date", f"{year:04}-{month:02}-{day:02}", each))
    by_hand(_TYPES, rows, **_how())


#: The last day of each month of a year that is no leap year, and of February in some that are and some that are not.
_LAST = [
    (2010, at, day) for at, day in enumerate((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31), 1)
]
_LAST += [(year, 2, 29) for year in (2000, 2004, 2020, 2016)]
_LAST += [(year, 2, 28) for year in (2005, 2006, 2019, 2002)]
_CENTURIES = [
    (year, 2, 29 if year in (2000, 1600, 2400) else 28) for year in range(1600, 2500, 100)
]


def _date(year: int, month: int, day: int) -> dict:
    """The octets that a DATE of these numbers has, whether there is such a day or not."""
    fields = f"11 | 00000010 {year:016b}"
    if 1749 <= year <= 2276:
        fields = f"00 {year - 2005:04b}" if 2005 <= year <= 2020 else f"10 | {year - 1749:08b}"
        fields = f"01 | {year - 2021:08b}" if year > 2020 else fields
    return _each(
        b"\x1f\x1f\x08" + f"{year:04}{month:02}{day:02}".encode(),
        b"\x02" + year.to_bytes(2, "big") + bytes([month, day]),
        f"{fields} {month - 1:04b} {day - 1:05b}",
    )


def test_a_date_is_a_day_of_the_calendar():
    """X.680 38.4.1: each month has its days, and February one more in a leap year; the first year is 1582 (Table 6)."""
    last = _LAST + _CENTURIES
    past = [(year, month, day + 1) for year, month, day in last if day < 31]
    past += [(2010, 13, 1), (2010, 16, 31), (1581, 12, 31), (1000, 1, 1)]
    rows = [("Date", f"{y:04}-{m:02}-{d:02}", _date(y, m, d)) for y, m, d in last]
    refused = [one for day in past for one in _reads("Date", _date(*day))]
    # PER has no spelling of these, and the struct has them all.
    none = [(2010, 0, 1), (2010, 1, 0), (2010, 1, 32), (2010, 99, 1), (2010, 1, 99), (10000, 1, 1)]
    rows += [("Date", f"{y:04}-{m:02}-{d:02}", dict.fromkeys(_RULES)) for y, m, d in past + none]
    for month, day in ((0, 1), (1, 0), (1, 32), (0x81, 1), (1, 0xFF)):
        refused.append(("Date", "coer", b"\x02\x07\xda" + bytes([month, day])))
        digits = b"\x1f\x1f\x08" + f"2010{month % 100:02}{day % 100:02}".encode()
        refused += _reads("Date", {"der": digits})
    by_hand(_TYPES, rows, refused=refused, **_how())


def test_a_year_has_one_alternative_and_four_digits():
    """One in `remainder` that another alternative has (X.691 32.2.3), below 0 or past 9999, also one that is 1700 in 16
    bits and one past what a C integer has, and one in more octets than it needs (11.8, X.696 10.4)."""
    fields = [f"00000010 {year:016b}" for year in (1749, 2004, 2005, 2020, 2021, 2276, 10000)]
    fields += ["00000001 10000000", "00000001 11111111", "00000000"]
    fields += [f"00000011 {year:024b}" for year in (1748, 10000, 0x0106A4, 0xFF06A4)]
    fields += [f"00001000 {1 << 63:064b}", f"00001001 {1 << 64:072b}"]
    refused = [one for year in fields for one in _reads("Date", _per(f"11 | {year} 0000 00000"))]
    octets = "00 0180 01ff 022710 030006d4 03002710 030106a4 03ff06a4 088000000000000000 09010000000000000000"
    refused += [("Date", "coer", bytes.fromhex(year) + b"\1\1") for year in octets.split()]
    by_hand(_TYPES, [], refused=refused, **_how())


# --- a TIME-OF-DAY, and a DATE-TIME -------------------------------------------------------------------


def _clock(hours: int, minutes: int, seconds: int) -> dict:
    return _each(
        b"\x1f\x20\x06" + f"{hours:02}{minutes:02}{seconds:02}".encode(),
        bytes([hours, minutes, seconds]),
        f"{hours:05b} {minutes:06b} {seconds:06b}",
    )


#: 24 hours are the midnight that a day ends with and nothing else, and a 60th second is a leap second's.
_CLOCKS = [(0, 0, 0), (23, 59, 59), (24, 0, 0), (23, 59, 60), (12, 0, 60), (7, 30, 5)]
_NO_CLOCKS = [
    (24, 0, 1),
    (24, 1, 0),
    (24, 59, 60),
    (25, 0, 0),
    (31, 0, 0),
    (0, 60, 0),
    (0, 63, 0),
    (0, 0, 61),
    (0, 0, 63),
]


def test_a_time_of_day_is_a_time_of_the_clock():
    """X.680 38.4.2, X.691 32.3.7, X.696 29.3.5."""
    rows = [("Clock", "{:02}:{:02}:{:02}".format(*at), _clock(*at)) for at in _CLOCKS]
    refused = [one for at in _NO_CLOCKS for one in _reads("Clock", _clock(*at))]
    past = [*_NO_CLOCKS, (99, 0, 0), (0, 99, 0), (0, 0, 99)]
    rows += [("Clock", "{:02}:{:02}:{:02}".format(*at), dict.fromkeys(_RULES)) for at in past]
    refused += [
        ("Clock", "coer", bytes(at)) for at in ((255, 0, 0), (0, 255, 0), (0, 0, 255), (128, 0, 0))
    ]
    by_hand(_TYPES, rows, refused=refused, **_how())


def test_a_date_time_is_the_one_and_then_the_other():
    """X.691 32.4.1, X.696 29.1.5: neither is aligned behind the other, and both are held."""
    rows, refused = [], []
    for day in ((2010, 3, 17), (2300, 12, 31), (1999, 2, 28), (2010, 2, 30), (1600, 4, 31)):
        for at in ((0, 0, 0), (24, 0, 0), (24, 0, 1), (23, 59, 60), (12, 60, 0)):
            date, clock = _date(*day), _clock(*at)
            one = {
                "der": b"\x1f\x21\x0e" + date["der"][3:] + clock["der"][3:],
                "coer": date["coer"] + clock["coer"],
            }
            year = f"00 {day[0] - 2005:04b}" if day[0] == 2010 else f"11 | 00000010 {day[0]:016b}"
            year = f"10 | {day[0] - 1749:08b}" if day[0] == 1999 else year
            one |= _per(
                f"{year} {day[1] - 1:04b} {day[2] - 1:05b} {at[0]:05b} {at[1]:06b} {at[2]:06b}"
            )
            if day in ((2010, 2, 30), (1600, 4, 31)) or at in ((24, 0, 1), (12, 60, 0)):
                refused += _reads("Moment", one)
                one = dict.fromkeys(_RULES)
            text = "{:04}-{:02}-{:02}".format(*day) + "T{:02}:{:02}:{:02}".format(*at)
            rows.append(("Moment", text, one))
    by_hand(_TYPES, rows, refused=refused, **_how())
    assert len(refused) > 100 and sum(None in one.values() for _, _, one in rows) == 16


def test_the_octets_of_x690_are_the_digits_and_nothing_else():
    """X.690 8.26.2 to 8.26.4: as many as there are, primitive, and none of what stands between them in the notation."""
    refused = []
    for root, tag, digits in (
        ("Date", 0x1F, "20100317"),
        ("Clock", 0x20, "123456"),
        ("Moment", 0x21, "20100317123456"),
    ):
        for text in (
            digits[:-1],
            digits + "0",
            "",
            digits[:-1] + " ",
            "+" + digits[1:],
            digits[:3] + "a" + digits[4:],
        ):
            refused.append((root, bytes([0x1F, tag, len(text)]) + text.encode()))
        refused.append(
            (root, bytes([0x3F, tag, len(digits) + 2, 0x04, len(digits)]) + digits.encode())
        )
        refused.append((root, bytes([0x1F, tag, len(digits)]) + b"\xb2" + digits[1:].encode()))
    refused += [("Date", b"\x1f\x1f\x0a2010-03-17"), ("Clock", b"\x1f\x20\x0812:34:56")]
    refused.append(("Moment", b"\x1f\x21\x132010-03-17T12:34:56"))
    by_hand(
        _TYPES,
        [],
        refused=[(root, rule, one) for root, one in refused for rule in ("der", "der!")],
        **_how(),
    )


# --- wherever they stand ----------------------------------------------------------------------------


def test_a_time_stands_wherever_a_type_does():
    """As a component that may be left out or is at its DEFAULT, in a list and in a set, which is in the order of the
    encodings, and behind an extension marker: what the C writes and reads is what the oracle does."""
    rng, own = random.Random(38), {"der": b"\x85\x0820100317", "coer": b"\x02\x07\xda\x03\x11"}
    nothing = {"d": "2024-02-29", "c": "24:00:00", "m": "1999-12-31T23:59:60", "z": True}
    rows = [
        ("Own", "2010-03-17", own),
        ("Left", nothing, {"der": b"\x30\x03\x82\x01\xff", "coer": b"\0\xff", "uper": b"\x10", "aper": b"\x10"}),
    ]  # fmt: skip
    by_hand(_TYPES, rows, **_how())
    # Each differs from the DEFAULT in one of its numbers, and the last of them not by its last.
    but = [{"d": "2024-02-28"}, {"d": "2020-02-29"}, {"c": "00:00:00"}, {"m": "1999-12-31T23:59:59"}, {"m": "1998-12-31T23:59:60"}]  # fmt: skip
    values = {
        "Left": [nothing, *(nothing | one for one in but)],
        "Set": [["2010-03-17", "1600-01-01", "2010-03-17", "2300-01-01", "1582-01-01"]],
    }
    for root in ("Date", "Clock", "Moment", "Set", "In", "Left", "Pick"):
        many = [random_value(_TYPES[root], rng) for _ in range(40 if _THOROUGH else 8)]
        values.setdefault(root, []).extend(many)
    # What is at its DEFAULT and there all the same is read by BASIC-PER alone (X.691 19.5).
    there = [("Left", rule, one) for rule, one in _per("0 1 0 01 | 00000011 0001 11100 1").items()]
    there += [("Left", rule, one) for rule, one in _per("0 0 1 11000 000000 000000 1").items()]
    seen = held(_TYPES, _RULES, values, copies=40 if _THOROUGH else 8, extra=there, **_how())
    assert all(seen[rule, "wrote"] > 50 for rule in _RULES), seen
    assert all(seen[rule, "ERR"] > 100 and seen[rule, "OK"] > 50 for rule in _READS), seen


#: The shortest of each type, in OER and in PER.
_SHORTEST = (
    ("Dates", "2005-01-01", "0207d50101", "00 0000 0000 00000"),
    ("Clocks", "00:00:00", "000000", "00000 000000 000000"),
    (
        "Moments",
        "2005-01-01T00:00:00",
        "0207d50101000000",
        "00 0000 0000 00000 00000 000000 000000",
    ),
)


def test_a_list_of_the_shortest_is_read():
    """What a count may be is held to the octets behind it. The first count of a list in fragments (X.691 11.9.3.8) is
    held by the fewest bits that one of its elements takes."""
    rows = [
        (root, 100 * [one], {"coer": b"\1\x64" + 100 * bytes.fromhex(octets), **_per("01100100" + f" {fields}" * 100)})
        for root, one, octets, fields in _SHORTEST
    ]  # fmt: skip
    by_hand(_TYPES, rows, **_how())
    if _CC is None:
        return
    asks = [
        ("dec", rule, root, octets)
        for root, _one, _octets, fields in _SHORTEST
        for rule, octets in _per("11000001" + f" {fields}" * 16384 + " | 00000000").items()
    ]
    codecs = Codecs(_TYPES, [root for root, *_ in _SHORTEST], ["uper", "aper"], **_how())
    for (_dec, rule, root, octets), got in zip(asks, codecs.ask(asks)):
        assert got == f"OK {octets.hex()}", (rule, root, got[:80])
