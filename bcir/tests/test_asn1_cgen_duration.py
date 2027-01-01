"""A DURATION in the generated C: a struct of the elements that it has, and one encoding for each value.

X.680 38.4.4 has weeks alone, or some of years, months, days, hours, minutes and seconds, and behind the last of them
the digits of a fraction. X.690 8.26.5 sends the notation in 11.9.1's canonical form; X.691 32.6 and X.696 29.4 send a
SEQUENCE of the numbers. The encodings of the rows below are worked out by hand from those clauses, and the oracle and
the C are held to them alike, writing and reading, by every rule.
"""

from __future__ import annotations

import os
import random
import re

from bcir.asn1 import tool
from bcir.asn1.generate import random_value
from bcir.asn1.values import DURATION_ELEMENTS, duration_parts
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import Codecs, Given, by_hand, held, in_octets, refuses, sanitized
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_RULES = ("der", "coer", "uper", "aper")
#: The rules that a reader has, and which of the four its octets are of.
_READS = {rule: rule for rule in _RULES} | {"der!": "der", "buper": "uper", "baper": "aper"}

_TYPES = compile_module(
    """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
    Dur ::= DURATION     Set ::= SET OF DURATION     Durs ::= SEQUENCE OF DURATION
    In ::= SEQUENCE { a BOOLEAN, d DURATION, o DURATION OPTIONAL, z BOOLEAN }
    Left ::= SEQUENCE { d DURATION DEFAULT "P1Y2M", z BOOLEAN, ..., x DURATION DEFAULT "PT0H0,50S", l SEQUENCE OF DURATION }
    Pick ::= CHOICE { d DURATION, b BOOLEAN, ..., l SEQUENCE OF DURATION }
    END""",
    "t",
).module.types


#: What each rule has of a `Left` whose components are at their DEFAULTs, `z` TRUE.
_NOTHING = {"der": b"\x30\x03\x81\x01\xff", "coer": b"\0\xff", "uper": b"\x20", "aper": b"\x20"}


def _how() -> dict:
    return sanitized() if _THOROUGH and _CC else {"level": "-O0"}


def _der(text: str) -> bytes:
    """`text` as the contents octets behind the tag of UNIVERSAL 34 and their number."""
    n = len(text)
    long = bytes([0x81 + (n > 255)]) + n.to_bytes(1 + (n > 255), "big")
    return b"\x1f\x22" + (bytes([n]) if n < 128 else long) + text.encode()


def _per(fields: str) -> dict:
    """The octets of both variants. `<n>` is a fraction of at most three digits: ten bits, or two octets (X.691 11.5.7)."""

    def octets(form: str, aligned: bool) -> bytes:
        return in_octets(re.sub(r"<(\d+)>", lambda n: form.format(int(n[1])), fields), aligned)

    return {"uper": octets("{:010b}", False), "aper": octets("| {:016b}", True)}


def _each(octets: str, fields: str) -> dict:
    """The octets of OER, given in hexadecimal, and those of both variants of PER."""
    return {"coer": bytes.fromhex(octets), **_per(fields)}


def _reads(each: dict) -> list:
    """The octets of each rule in `each`, for every reader of them."""
    return [("Dur", reads, each[rule]) for reads, rule in _READS.items() if rule in each]


def _given(members: str) -> Given:
    """A `Dur` with these members and 0 in all others, which may be a value of no type."""
    return Given(f"{{.value = {{{members or 0}}}}}")


def _members(text: str) -> str:
    """The members for each element that the notation has, a zero in front of the last one among them."""
    parts = duration_parts(text)
    out = [f".has_{name} = 1, .{name} = {digits}u" for name, digits, _fraction in parts]
    fraction = parts[-1][2]
    if fraction:
        out.append(f".number_of_digits = {len(fraction)}u, .fractional_value = {int(fraction)}u")
    return ", ".join(out)


def _answers(asks, values=(), root="Dur", **more) -> None:
    """What the C answers to each of `asks`, of `values` of the type `root`, held to what stands beside it."""
    if _CC is None:
        return
    values = [(root, value) for value in values]
    codecs = Codecs(_TYPES, [root], _RULES, values, basic=True, **more, **_how())
    for (ask, want), got in zip(asks, codecs.ask([ask for ask, _want in asks])):
        assert got == want, (*ask[:2], str(ask[2:])[:200], "C", got[:200], "and not", want[:200])


# --- what each rule writes ----------------------------------------------------------------------------

#: A notation; the octets of OER; and the fields of PER: which elements there are and whether there is a fraction, and
#: then the number of each behind a bit that says whether it is a small one, or a length and its octets.
_ROWS = [
    ("P3W", "20 0103", "00100000 0 000011"),
    ("P1Y", "80 0101", "10000000 0 00001"),
    ("PT0S", "02 0100", "00000010 0 000000"),
    ("P1Y0M", "c0 0101 0100", "11000000 0 00001 0 0000"),
    ("P1Y2M3DT4H5M6S", "de 0101 0102 0103 0104 0105 0106", "11011110 0 00001 0 0010 0 00011 0 00100 0 000101 0 000110"),
    ("PT1.500S", "03 0101 0103 0201f4", "00000011 0 000001 0 10 0 <500>"),
    ("P0.5W", "21 0100 0101 0105", "00100001 0 000000 0 00 0 <5>"),
    ("P2.00M", "41 0102 0102 0100", "01000001 0 0010 0 01 0 <0>"),
    ("PT0.0001H", "09 0100 0104 0101", "00001001 0 00000 1 | 00000001 00000100 0 <1>"),
    ("P1.1000D", "11 0101 0104 0203e8", "00010001 0 00001 1 | 00000001 00000100 1 | 00000010 00000011 11101000"),
    # each number at both ends of what is small (X.691 32.6.1)
    ("P31Y15M31DT31H63M63S", "de 011f 010f 011f 011f 013f 013f", "11011110 0 11111 0 1111 0 11111 0 11111 0 111111 0 111111"),
    ("P32Y", "80 0120", "10000000 1 | 00000001 00100000"),
    ("P16M", "40 0110", "01000000 1 | 00000001 00010000"),
    ("P63W", "20 013f", "00100000 0 111111"),
    ("P64W", "20 0140", "00100000 1 | 00000001 01000000"),
    ("P32D", "10 0120", "00010000 1 | 00000001 00100000"),
    ("PT32H", "08 0120", "00001000 1 | 00000001 00100000"),
    ("PT64M", "04 0140", "00000100 1 | 00000001 01000000"),
    ("PT64S", "02 0140", "00000010 1 | 00000001 01000000"),
    ("PT0.999S", "03 0100 0103 0203e7", "00000011 0 000000 0 10 0 <999>"),
    ("P200Y", "80 01c8", "10000000 1 | 00000010 00000000 11001000"),
    # the greatest number that the C has
    ("P9223372036854775807W", "20 087fffffffffffffff", "00100000 1 | 00001000 01111111" + " 11111111" * 7),
]  # fmt: skip


def test_a_duration_is_the_numbers_of_its_elements():
    """X.690 8.26.5, X.691 32.6.1 and 32.6.5, X.696 29.4.1 and 29.4.5."""
    rows = [
        ("Dur", text, {"der": _der(text[1:]), **_each(octets, fields)})
        for text, octets, fields in _ROWS
    ]
    by_hand(_TYPES, rows, **_how())


def test_the_struct_has_a_1_for_each_element_that_is_there_and_0_in_all_others():
    """The digits of a number that says which elements there are, and then each member, the last one lowest."""
    members = [f"has_{name}" for name in DURATION_ELEMENTS] + list(DURATION_ELEMENTS)
    members += ["number_of_digits", "fractional_value"]
    probe = " + ".join(f"{10**i}ull * v->value.{name}" for i, name in enumerate(reversed(members)))
    wants = {
        "P1Y2M3DT4H5M6S": "1101111 1203456 00", "P7W": "0010000 0070000 00", "PT0S": "0000001 0000000 00",
        "PT8.9S": "0000001 0000008 19", "P1Y0M": "1100000 1000000 00", "PT0.0H": "0000100 0000000 10",
    }  # fmt: skip
    asks = []
    for text, want in wants.items():
        for reads, rule in _READS.items():
            octets = tool.encode(_TYPES["Dur"], text, rule)
            asks.append(
                (("dec", reads, "Dur", octets), f"OK {octets.hex()} {int(want.replace(' ', ''))}")
            )
    _answers(asks, probes={"Dur": probe})
    # So does the one that a component has at its DEFAULT, whichever notation that is given in.
    asks = [
        (("dec", rule, "Left", octets), f"OK {octets.hex()} 1") for rule, octets in _NOTHING.items()
    ]
    _answers(asks, root="Left", probes={"Left": "v->x.has_hours * 10 + v->x.has_seconds"})


def test_a_zero_element_is_there_only_where_it_is_the_last():
    """X.690 11.9.1 d), X.691 32.6.3, X.696 29.4.4: one that stands before another is not written, and what has it is no
    encoding, but for BER's (8.26.5.2), which has a comma for the stop as well."""
    each = {
        "P0Y1M": "P1M", "P0Y0M0DT0H0M0S": "PT0S", "P1Y0M2D": "P1Y2D", "P0DT5M": "PT5M", "P0MT0.5S": "PT0.5S",
        "P1,5Y": "P1.5Y", "PT0H0,00S": "PT0.00S", "P0Y0M": "P0M", "P0Y0,0D": "P0.0D", "PT0H0M7S": "PT7S",
    }  # fmt: skip
    kind, asks = _TYPES["Dur"], []
    for at, (given, canonical) in enumerate(each.items()):
        for rule in _RULES:
            want = tool.encode(kind, canonical, rule)
            assert tool.encode(kind, given, rule) == want, (given, rule)
            asks.append((("enc", rule, at), f"OK {want.hex()}"))
        octets, own = _der(given[1:]), _der(canonical[1:])
        assert tool.decode(kind, octets, "ber") == canonical and refuses(kind, octets, "der"), given
        asks.append((("dec", "der", "Dur", octets), f"OK {own.hex()}"))
        asks.append((("dec", "der!", "Dur", octets), "ERR 3"))
    _answers(asks, [_given(_members(given)) for given in each])
    zeros = [
        ("c0 0100 0101", "11000000 0 00000 0 0001"), ("0a 0100 0100", "00001010 0 00000 0 000000"),
        ("90 0100 0100", "10010000 0 00000 0 00000"), ("06 0100 0107", "00000110 0 000000 0 000111"),
        ("d0 0101 0100 0101", "11010000 0 00001 0 0000 0 00001"), ("18 0100 0100", "00011000 0 00000 0 00000"),
        ("0b 0100 0100 0101 0105", "00001011 0 00000 0 000000 0 00 0 <5>"),
    ]  # fmt: skip
    by_hand(_TYPES, [], refused=[one for row in zeros for one in _reads(_each(*row))], **_how())


# --- what is none -------------------------------------------------------------------------------------


def test_weeks_stand_alone_and_something_is_there():
    """X.680 38.4.4, X.691 32.6.2, X.696 29.4.3."""
    refused = _reads(_each("00", "00000000")) + _reads(_each("01 0101 0105", "00000001 0 00 0 <5>"))
    none = ["", ".number_of_digits = 1u, .fractional_value = 5u", ".years = 1u"]
    for at, name in enumerate(DURATION_ELEMENTS):
        if name == "weeks":
            continue
        width = {"months": 4, "minutes": 6, "seconds": 6}.get(name, 5)
        for n in (0, 1):
            numbers = [(f"01{n:02x}", f"0 {n:0{width}b}"), ("0101", "0 000001")]
            octets, fields = zip(*numbers[:: 1 if at < 2 else -1])
            there = 0x20 | 0x80 >> at
            refused += _reads(
                _each(f"{there:02x}{''.join(octets)}", f"{there:08b} {' '.join(fields)}")
            )
            none.append(f".has_weeks = 1, .weeks = 1u, .has_{name} = 1, .{name} = {n}u")
    by_hand(_TYPES, [], refused=refused, **_how())
    asks = [(("enc", rule, at), "ERR 4") for at in range(len(none)) for rule in _RULES]
    _answers(asks, [_given(members) for members in none])


def test_no_element_is_negative():
    """X.691 32.6.1: PER's INTEGERs begin at 0, and go on past the small numbers with greater ones."""
    fields = [f"{0x80 >> at:08b} 1 | 00000001 {n:08b}" for at in range(7) for n in (255, 128)]
    by_hand(_TYPES, [], refused=[one for each in fields for one in _reads(_per(each))], **_how())


def test_a_fraction_has_as_many_digits_as_it_says():
    """X.691 32.6.5, X.696 29.4.5: a number below that power of ten, and one digit at the least."""
    fields = [
        "0 00 0 <10>", "0 01 0 <100>", "0 10 1 | 00000010 00000011 11101000",  # 10 of one digit, 100 of two, 1000
        "1 | 00000001 00000100 1 | 00000010 00100111 00010000",  # 10000 of four
        "0 11 0 <1>", "1 | 00000001 00000011 0 <1>",  # four digits among the few, three among the many
        "1 | 00000001 00000000 0 <0>", "1 | 00000001 11111111 0 <0>",  # none, and one less than none
        "0 10 0 <1000>", "0 10 1 | 00000010 00000011 11100111", "0 10 1 | 00000001 11111111",  # 1000, 999 and -1
    ]  # fmt: skip
    octets = (
        "0101010a 01020164 01030203e8 0104022710 01000100 01000101 0200010101 0101020001".split()
    )
    refused = [one for each in fields for one in _reads(_per(f"00000011 0 000001 {each}"))]
    refused += [("Dur", "coer", bytes.fromhex(f"030101{each}")) for each in octets]
    by_hand(_TYPES, [], refused=refused, **_how())
    none = [(0, 1), (1, 10), (2, 100), (3, 1000), (18, 10**18), (1, 2**64 - 1)]
    asks = [(("enc", rule, at), "ERR 4") for at in range(len(none)) for rule in _RULES]
    given = ".has_years = 1, .number_of_digits = {}u, .fractional_value = {}u"
    _answers(asks, [_given(given.format(*each)) for each in none])


def test_the_notation_of_ber_is_that_of_x680():
    """X.680 38.3.6 with X.690 8.26.5: the elements in their order, those of a clock behind a `T`, each a number with no
    zero in front, and the last alone with a fraction."""
    none = (
        "|T|1YT|P1Y|01Y|00Y|1.5Y2M|1,5YT1H|1W2D|1Y2W|1W1W|-1Y|+1Y|1.Y|1,Y|.5Y|T.5S|1S|1H|T1Y|T1D|T1W|1M2Y|1D1M|1Y1Y|T1M1H|"
        "T1S1M|TT1S|T1HT1M|1Y |1 Y| 1Y|1y|1|1.5|T1|T1.5|1Y2|1Y.5M|1YY|1..5Y|1.5.5Y|1Y5|1X|T1.55|1.5YT|:Y|/Y|1/Y"
    ).split("|")  # fmt: skip
    octets = [_der(text) for text in none] + [b"\x3f\x22\x04\x04\x021Y", b"\x1f\x22\x03\xd9\xa1Y"]
    refused = [("Dur", reads, each) for each in octets for reads in ("der", "der!")]
    by_hand(_TYPES, [], refused=refused, **_how())


# --- where the C ends -----------------------------------------------------------------------------------


def test_what_the_c_has_no_number_for_is_past_the_limit():
    """The C's numbers go to 2^63 - 1, by every rule alike, and a notation has at most as many characters as on the
    oracle, which has greater numbers."""
    kind, asks, values = _TYPES["Dur"], [], []
    for text in ("P@W", "P@Y1M", "P1Y@M", "PT@S", "PT@.5S", "PT1.@S"):
        for number in (2**63 - 1, 2**63, 2**64 - 1, 2**64, 10**40):
            value, held = text.replace("@", str(number)), number < 2**63
            if number < 2**64:
                values.append(_given(_members(value)))
            for reads, rule in _READS.items():
                octets = tool.encode(kind, value, rule)
                want = f"OK {octets.hex()}" if held else "ERR 5"
                asks.append((("dec", reads, "Dur", octets), want))
                if number < 2**64:
                    asks.append((("enc", rule, len(values) - 1), want))
    # With `PT0.` in front and the `S` behind them, 4,300 characters, and one more.
    for digits, held in ((4295, True), (4296, False)):
        value, n = f"PT0.{1:0{digits}}S", digits.to_bytes(2, "big")
        each = {
            "der": _der(value[1:]),
            **_each(
                f"03 0100 02{n.hex()} 0101", f"00000011 0 000000 1 | 00000010 {digits:016b} 0 <1>"
            ),
        }
        values.append(_given(_members(value)))
        for reads, rule in _READS.items():
            assert refuses(kind, each[rule], rule) != held, (digits, rule)
            want = f"OK {each[rule].hex()}" if held else "ERR 5"
            asks.append((("dec", reads, "Dur", each[rule]), want))
            asks.append((("enc", rule, len(values) - 1), want))
    values.append(_given(".has_years = 1, .number_of_digits = 18446744073709551615u"))
    asks += [(("enc", rule, len(values) - 1), "ERR 5") for rule in _RULES]
    _answers(asks, values)


# --- wherever it stands ---------------------------------------------------------------------------------


def test_a_duration_stands_wherever_a_type_does():
    """As a component that may be left out or is at its DEFAULT, which is by its value and not by its notation, in a list
    and in a set, which is in the order of the encodings, and behind an extension marker."""
    rng = random.Random(34)
    nothing = {"d": "P1Y2M", "x": "PT0M0.50S", "z": True}
    by_hand(_TYPES, [("Left", nothing, _NOTHING)], **_how())
    asks = [(("enc", rule, 0), f"OK {octets.hex()}") for rule, octets in _NOTHING.items()]
    given = f"{{.d = {{{_members('P1Y2M')}}}, .x = {{{_members('P0DT0M0.50S')}}}, .z = 1}}"
    _answers(asks, [Given(given)], root="Left")
    values = {"Left": [nothing], "Set": [["P2W", "P1Y", "PT1S", "P1Y", "P200Y", "PT0.5S"]]}
    for root in ("Dur", "Set", "In", "Left", "Pick"):
        many = [random_value(_TYPES[root], rng) for _ in range(60 if _THOROUGH else 10)]
        values.setdefault(root, []).extend(many)
    # What is at its DEFAULT and there all the same is read by BASIC-PER alone (X.691 19.5), and a number past those of
    # the C by the oracle alone.
    there = [("Left", rule, one) for rule, one in _per("0 1 11000000 0 00001 0 0010 1").items()]
    there.append(("Dur", "coer", b"\x20\x08\x80" + bytes(7)))
    seen = held(_TYPES, _RULES, values, copies=60 if _THOROUGH else 12, extra=there, **_how())
    assert all(seen[rule, "wrote"] > 40 for rule in _RULES), seen
    assert all(seen[rule, "ERR"] > 100 and seen[rule, "OK"] > 50 for rule in _READS), seen


def test_a_list_of_the_shortest_is_read():
    """What a count may be is held to the octets behind it. The first count of a list in fragments (X.691 11.9.3.8) is
    held by the fewest bits that one of its elements takes."""
    shortest = " 01000000 0 0001"
    each = {"coer": b"\1\x64" + 100 * b"\x40\1\1", **_per("01100100" + 100 * shortest)}
    by_hand(_TYPES, [("Durs", 100 * ["P1M"], each)], **_how())
    long = _per("11000001" + 16384 * shortest + " | 00000000")
    asks = [(("dec", rule, "Durs", octets), f"OK {octets.hex()}") for rule, octets in long.items()]
    _answers(asks, root="Durs")
