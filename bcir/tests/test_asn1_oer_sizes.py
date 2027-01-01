"""What OER sees of a SIZE (X.696 8.2), and what follows from it.

The effective size constraint of X.696 is ONE range, from the shortest length that a string may have to the longest
(8.2.8), of the constraints that are OER-visible, and a constraint with an extension marker is not one of them
(8.2.2 g). Where its two ends are the same number a string has no length determinant (13.2, 14.1, 27.2). It is also the
range that CANONICAL-OER sends the value of a BIT STRING with a NamedBitList in the fewest bits of (31.6). X.691 has
another one under the same name, a set of sizes with a marker of its own, so the two rules send the same named bits in
different numbers of them.

Each octet string here is written by hand from the clauses, for the oracle and for the generated C.
"""

from __future__ import annotations

import os
import random

from bcir.asn1 import tool
from bcir.asn1.tags import Asn1Error
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import Codecs, by_hand, held, sanitized
from bcir.tests.test_asn1_x682_codecs import bits_of
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"

_HEAD = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Two ::= OCTET STRING (SIZE (2))  Grows ::= OCTET STRING (SIZE (2, ...))  Pair ::= IA5String (SIZE (2, ...))
"""


def _types(rows, of: str = "{}") -> tuple[dict, dict]:
    """The types that `rows` begin with, compiled as T0, T1, ...; and their names."""
    names = {text: f"T{at}" for at, text in enumerate(dict.fromkeys(row[0] for row in rows))}
    lines = "\n".join(f"{name} ::= {of.format(text)}" for text, name in names.items())
    return compile_module(f"{_HEAD}{lines} END", "t").module.types, names


def _how() -> dict:
    return sanitized() if _THOROUGH and _CC else {}


#: The clause of X.696, a type of two octets, characters or bits, and whether every value of it has two.
_OF_TWO = (
    ("13.2", "BIT STRING (SIZE (2))", True),
    ("13.3", "BIT STRING (SIZE (1..2))", False),
    ("14.1", "OCTET STRING (SIZE (2))", True),
    ("14.2", "OCTET STRING (SIZE (1..2))", False),
    ("27.2", "IA5String (SIZE (2))", True),
    ("27.4", "UTF8String (SIZE (2))", False),
    # A marker makes a constraint one that is not seen ...
    ("8.2.2 g", "OCTET STRING (SIZE (2, ...))", False),
    ("8.2.2 g", "OCTET STRING (SIZE (2), ...)", False),
    ("8.2.2 g", "BIT STRING (SIZE (2, ..., 3))", False),
    ("8.2.2 g", "IA5String (SIZE (2), ...)", False),
    # ... and only the last of a series keeps the one that it has (X.680 50.11); one before it is seen as it was.
    ("8.2.3", "OCTET STRING (SIZE (2, ...)) (SIZE (1..3))", True),
    ("8.2.3", "OCTET STRING (SIZE (2), ...) (SIZE (1..3))", True),
    ("8.2.3", "OCTET STRING (SIZE (2)) (SIZE (2, ...))", True),
    ("8.2.3", "OCTET STRING (SIZE (1..3)) (SIZE (2, ...))", False),
    ("8.2.3", "BIT STRING (SIZE (2)) (SIZE (1..2), ...)", True),
    ("8.2.3", 'IA5String (SIZE (2)) (FROM ("KL"), ...)', True),
    # An intersection is what is seen of its parts.
    ("8.2.4", "OCTET STRING (SIZE (1..2) ^ SIZE (2..3))", True),
    ("8.2.4", "OCTET STRING (SIZE (2) ^ SIZE (2, ...))", True),
    ("8.2.4", "OCTET STRING (SIZE (1..2) ^ '4B4C'H)", False),
    ("8.2.4", "OCTET STRING (SIZE (2) ^ '4B4C'H)", True),
    ("8.2.4", 'IA5String (SIZE (2) ^ FROM ("KL"))', True),
    ("8.2.4", 'IA5String (SIZE (1..2) ^ "KL")', False),
    # A union with a part that is not seen is not seen at all.
    ("8.2.5", "OCTET STRING (SIZE (2) | SIZE (2))", True),
    ("8.2.5", "OCTET STRING (SIZE (2) | SIZE (1..2))", False),
    ("8.2.5", "OCTET STRING (SIZE (2) | SIZE (2, ...))", False),
    ("8.2.5", "OCTET STRING (SIZE (2) | '4B4C'H)", False),
    ("8.2.5", 'IA5String (SIZE (2) | FROM ("KL"))', False),
    ("8.2.5", 'IA5String (SIZE (2) | "KL")', False),
    ("8.2.5", "BIT STRING (SIZE (2) | '01'B)", False),
    # What stands behind EXCEPT counts for nothing, so that ALL EXCEPT is all.
    ("8.2.6", "OCTET STRING (SIZE (2) EXCEPT '4B4D'H)", True),
    ("8.2.6", "OCTET STRING (SIZE (2) EXCEPT SIZE (3, ...))", True),
    ("8.2.6", "OCTET STRING (SIZE (1..2) EXCEPT SIZE (1))", False),
    ("8.2.6", "OCTET STRING (SIZE (1..2 EXCEPT 1))", False),
    ("8.2.6", "OCTET STRING (ALL EXCEPT SIZE (1))", False),
    # 8.2.2: single values, alphabets and user-defined constraints.
    ("8.2.2", "OCTET STRING ('4B4C'H)", False),
    ("8.2.2 i", 'IA5String ("KL")', False),
    ("8.2.2 j", 'IA5String (FROM ("KL"))', False),
    ("8.2.2 c", "OCTET STRING (SIZE (2)) (CONSTRAINED BY {})", True),
    # A contained subtype is one without a marker, whatever its type has (X.680 51.3.3, 52.4).
    ("8.2.1 g", "OCTET STRING (Two)", True),
    ("8.2.1 g", "OCTET STRING (Grows)", True),
    ("8.2.1 g", "OCTET STRING (Grows, ...)", False),
    ("8.2.1 g", "IA5String (Pair)", True),
    ("8.2.1 g", "OCTET STRING (SIZE (1..2) ^ Grows)", True),
)  # fmt: skip


def test_a_string_has_no_length_where_the_range_that_oer_sees_is_one_number():
    """X.696 8.2, 13.2, 13.3, 14.1, 14.2, 27.2 and 27.4: the octets of each under CANONICAL-OER, on the oracle and in the
    C, and under BASIC-OER."""
    of_two = {"BIT": (BitString(b"\x40", 6), "40", "020640"), "OCT": (b"KL", "4b4c", "024b4c")}
    types, names = _types([row[1:] for row in _OF_TWO])
    rows = []
    for clause, text, fixed in _OF_TWO:
        value, bare, counted = of_two.get(text[:3], ("KL", "4b4c", "024b4c"))
        want = bytes.fromhex(bare if fixed else counted)
        rows.append((names[text], value, {"coer": want}))
        kind = types[names[text]]
        assert tool.encode(kind, value, "boer") == want, (clause, text)
        assert tool.decode(kind, want, "boer") == value, (clause, text)
    by_hand(types, rows, **_how())


#: Strings outside of the range that OER sees, and the octets of one written without a look at it.
_OUTSIDE = (
    ("14", "OCTET STRING (SIZE (2..4))", b"K", "014b"),
    ("14", "OCTET STRING (SIZE (2..4))", b"KLMNO", "054b4c4d4e4f"),
    ("14", "OCTET STRING (SIZE (1..MAX))", b"", "00"),
    ("14", "OCTET STRING (SIZE (0..2)) (SIZE (1, ...))", b"KLM", "034b4c4d"),
    ("13", "BIT STRING (SIZE (2..4))", bits_of("1"), "020780"),
    ("13", "BIT STRING (SIZE (2..4))", bits_of("11111"), "0203f8"),
    ("13", "BIT STRING (SIZE (1..MAX))", bits_of(""), "0100"),
    ("13", "BIT STRING { a(0), e(4) } (SIZE (2..4))", bits_of("00001"), "020308"),
    ("27", "IA5String (SIZE (2..4))", "K", "014b"),
    ("27", "VisibleString (SIZE (2..4))", "KLMNO", "054b4c4d4e4f"),
    ("27", "PrintableString (SIZE (1..MAX))", "", "00"),
    ("27", "NumericString (SIZE (2..4))", "12345", "053132333435"),
    ("27", "BMPString (SIZE (2..4))", "K", "02004b"),  # of characters, not of octets
    ("27", "BMPString (SIZE (2..4))", "KLMNO", "0a004b004c004d004e004f"),
    ("27", "UniversalString (SIZE (2..4))", "K", "040000004b"),
)
#: Of one size, whose octets have no length: too few of them, or one too many, are damage of another kind.
_OUTSIDE_ONE = (
    ("14.1", "OCTET STRING (SIZE (2))", b"KLM"),
    ("13.2", "BIT STRING (SIZE (2))", bits_of("1")),
    ("27.2", "IA5String (SIZE (2))", "K"),
)


def test_a_string_outside_of_the_range_that_oer_sees_is_neither_written_nor_read():
    """X.696 8.2.8, 13, 14 and 27, on the oracle and in the C, as an INTEGER outside of its bounds is not. (Of one size
    a string in the C is an array of it, which has no other.)"""
    types, names = _types([row[1:] for row in (*_OUTSIDE, *_OUTSIDE_ONE)])
    rows = [(names[text], value, {"coer": None}) for _, text, value, _ in _OUTSIDE]
    refused = [(names[text], "coer", bytes.fromhex(octets)) for _, text, _, octets in _OUTSIDE]
    by_hand(types, rows, refused=refused, **_how())
    why = "and the effective size constraint is SIZE"
    for clause, text, value, *_ in (*_OUTSIDE, *_OUTSIDE_ONE):
        for rule in ("coer", "boer"):
            told = _told(tool.encode, types[names[text]], value, rule)
            assert why in told and f"X.696 {clause[:2]}" in told, (text, rule, told)
    for _, text, _, octets in _OUTSIDE:
        told = _told(tool.decode, types[names[text]], bytes.fromhex(octets), "boer")
        assert why in told and "(at octet 0)" in told, (text, octets, told)


def _told(action, kind, given, rule: str) -> str:
    try:
        action(kind, given, rule)
    except Asn1Error as refused:
        return str(refused)
    return ""


#: A SIZE of named bits: the range that OER sees of it, and the sizes of the type, up to 40.
_NAMED = (
    ("", (0, None), range(41)),
    ("(SIZE (4..8))", (4, 8), range(4, 9)),
    ("(SIZE (2 | 5))", (2, 5), (2, 5)),
    ("(SIZE (1..3 | 17..20 | 40))", (1, 40), (1, 2, 3, 17, 18, 19, 20, 40)),
    ("(SIZE (3..MAX))", (3, None), range(3, 41)),
    ("(SIZE (8, ...))", (0, None), (*range(8, 41),)),
    ("(SIZE (2..4, ..., 9))", (0, None), (2, 3, 4, *range(9, 41))),
    ("(SIZE (2..9)) (SIZE (4..5, ...))", (2, 9), (4, 5)),
    ("(SIZE (5))", (5, 5), (5,)),
)
#: A SIZE, a value of three named bits, its octets by hand, and the bits that a reader has.
_BY_HAND = (
    ("(SIZE (2 | 5))", "001", "020520", "00100"),
    ("(SIZE (2 | 5))", "1", "020680", "10"),
    ("(SIZE (2 | 5))", "", "020600", "00"),
    ("(SIZE (8, ...))", "1", "020780", "10000000"),
    ("(SIZE (8, ...))", "0", "0100", "00000000"),
    ("(SIZE (2..4, ..., 9))", "0000001", "020102", "000000100"),
    ("(SIZE (2..4, ..., 9))", "0000000001", "03060040", "0000000001"),
    ("(SIZE (1..3 | 17..20 | 40))", "00001", "020308", "00001000000000000"),
    ("(SIZE (4..8))", "1", "020480", "1000"),
    ("(SIZE (5))", "1", "80", "10000"),
    ("", "10000", "020780", "1"),
)


def _sent(bits: str, seen: tuple) -> bytes | None:
    """31.6: the fewest bits, and no fewer than the range has; None for more than it has."""
    low, high = seen
    bits = bits.rstrip("0").ljust(low, "0")
    if high is not None and len(bits) > high:
        return None
    octets = bits_of(bits).octets
    return octets if low == high else bytes([1 + len(octets), -len(bits) % 8]) + octets


def _had(bits: str, sizes) -> str:
    """What a reader has of them: the fewest bits that a value of the type has."""
    bits = bits.rstrip("0")
    return bits.ljust(next((size for size in sizes if size >= len(bits)), 0), "0")


def _random_bits(rng: random.Random, seen: tuple) -> str:
    """Of any number of bits about the ends of `seen`."""
    n = rng.choice((0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 16, 17, 18, 21, 33, 40, seen[0], seen[1] or 12))
    return "".join(rng.choices("01", (3, 1), k=rng.randint(0, n))).ljust(n, "0")


def _of_the_type(rng: random.Random, seen: tuple) -> str:
    while _sent(bits := _random_bits(rng, seen), seen) is None:
        pass
    return bits


def test_named_bits_are_sent_in_the_fewest_that_the_range_of_oer_has():
    """X.696 13.2.4, 13.3 and 31.6; and a reader's value is one of the type (X.680 22.7)."""
    types, names = _types(_NAMED, "BIT STRING {{ a(0), b(1), c(2) }} {}")
    seen, sizes = ({row[0]: row[at] for row in _NAMED} for at in (1, 2))
    for text, bits, octets, had in _BY_HAND:
        by_rule = _sent(bits, seen[text]).hex(), _had(bits, sizes[text])
        assert by_rule == (octets, had), (text, bits)
    rng = random.Random(31)
    rows = [(text, bits) for text, bits, *_ in _BY_HAND]
    rows += [(text, _random_bits(rng, seen[text])) for text in names for _ in range(12)]
    wants = [(text, bits, _sent(bits, seen[text]), _had(bits, sizes[text])) for text, bits in rows]
    for text, bits, octets, had in wants:
        if octets is None:
            for rule in ("coer", "boer"):
                assert _told(tool.encode, types[names[text]], bits_of(bits), rule), (
                    text,
                    bits,
                    rule,
                )
            continue
        for rule in ("coer", "boer"):
            said = tool.encode(types[names[text]], bits_of(bits), rule)
            assert said == octets, (text, bits, rule, said.hex(), octets.hex())
            back = tool.decode(types[names[text]], octets, rule)
            assert back == bits_of(had), (text, bits, rule, back, had)
    assert sum(octets is None for *_, octets, _ in wants) > 3
    if _CC is None:
        return
    values = [(names[text], bits_of(bits)) for text, bits in rows]
    roots = list(names.values())
    probes = dict.fromkeys(roots, "v->value.n")
    codecs = Codecs(types, roots, ("coer",), values, probes=probes, **_how())
    said = codecs.ask([("enc", "coer", at) for at in range(len(rows))])
    for (text, bits, octets, _), got in zip(wants, said):
        want = "ERR 4" if octets is None else f"OK {octets.hex()}"
        assert got == want, (text, bits, got, want)
    read = [(names[text], octets, had) for text, _, octets, had in wants if octets is not None]
    said = codecs.ask([("dec", "coer", root, octets) for root, octets, _ in read])
    for (root, octets, had), got in zip(read, said):
        assert got == f"OK {octets.hex()} {len(had)}", (root, octets.hex(), had, got)


def test_only_basic_oer_reads_named_bits_with_more_0_bits_behind_them():
    """31.6 is of CANONICAL-OER alone: BASIC-OER's reader has the same value of the bits and of any more 0 bits that
    the range allows, and CANONICAL-OER's, the oracle's and the C's, takes none of these."""
    types, names = _types(_NAMED, "BIT STRING {{ a(0), b(1), c(2) }} {}")
    others = (
        ("(SIZE (2 | 5))", "001", ("020420", "020320")),
        ("(SIZE (2 | 5))", "1", ("020580", "020380")),
        ("(SIZE (8, ...))", "1", ("020680", "020080", "03078000", "0400800000")),
        ("(SIZE (2..4, ..., 9))", "0000001", ("020002", "03070200")),
        ("(SIZE (4..8))", "1", ("020380", "020080")),
        ("", "1", ("020680", "03078000")),
        ("", "", ("020700", "03000000")),
    )
    sizes, refused = {row[0]: row[2] for row in _NAMED}, []
    for text, bits, each in others:
        kind = types[names[text]]
        for octets in map(bytes.fromhex, each):
            read, had = tool.decode(kind, octets, "boer"), bits_of(_had(bits, sizes[text]))
            assert read == had, (text, octets.hex(), read, had)
            refused.append((names[text], "coer", octets))
    by_hand(types, [], refused=refused, **_how())


def test_the_c_reads_and_refuses_named_bits_as_the_oracle_does():
    """Values of a SEQUENCE with such components, and damaged copies of what they are written as."""
    named = "BIT STRING { a(0), b(1), c(2) }"
    ranges, lines = {}, []
    for at, (size, seen, _) in enumerate(_NAMED):
        name = chr(ord("a") + at)
        ranges[name] = seen
        lines.append(f"{name} {named} {size} {'OPTIONAL' * (at % 3 == 1)}")
    lines.append(f"z {named} (SIZE (3, ...)) DEFAULT {{b}}")
    whole = f"{_HEAD} S ::= SEQUENCE {{ {', '.join(lines)} }} END"
    types, rng, values = {"S": compile_module(whole, "t").module.types["S"]}, random.Random(5), []
    for _ in range(24):
        value = {name: bits_of(_of_the_type(rng, seen)) for name, seen in ranges.items()}
        values.append(value | {"z": bits_of(rng.choice(("01", "010", "01000", "1", "")))})
    seen = held(types, ("coer",), {"S": values}, copies=30, **_how())
    wrote, read, not_read = (seen["coer", what] for what in ("wrote", "OK", "ERR"))
    assert wrote == 24 and read > 30 and not_read > 100, seen
