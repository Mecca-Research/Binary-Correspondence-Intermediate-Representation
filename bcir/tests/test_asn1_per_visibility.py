"""What of a constraint PER sees (X.691 10.3 and Annex B), and the octets that follow from it.

`asn1_per_reference` works both out from the clauses alone. Here constraints of every kind of set arithmetic, one
applied after another, are made at random as X.680 allows them, and the oracle and the generated C write and read what
the reference puts together, in both variants. Encodings written by hand hold the reference itself: the cases that
Annex B.3 works, with types of our own, and the lengths at which a string stands at the start of an octet (16, 17,
30.5.6, 30.5.7). What PER does not see changes no octet of a type.
"""

from __future__ import annotations

import collections
import os
import random

from bcir.asn1 import tool
from bcir.asn1.cgen import CModel, ValueWriter
from bcir.asn1.codec import NULL, RelativeOid
from bcir.asn1.tags import Asn1Error
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests import asn1_per_reference as reference
from bcir.tests.asn1_c_codecs import Codecs, by_hand, damaged, in_octets, oracles, sanitized
from bcir.tests.asn1_constraint_maker import CHARACTERS, LISTS, Maker
from bcir.tests.asn1_per_reference import Fields, Line, Refused, Spec, Strings
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_RULES = ("uper", "aper")
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"


def _types(text: str) -> dict:
    return compile_module(f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN {text} END", "t").module.types


def _how() -> dict:
    return (sanitized() if _THOROUGH and _CC else {}) | {"level": "-O0"}


# --- the reference ------------------------------------------------------------------------------


def _named(types, specs, inner: str | None = None) -> set:
    """The numbers that `specs` and the types that they contain name, in their SIZEs or FROMs where `inner` says."""
    found: set = set()

    def look(tree, within) -> None:
        if tree is None:
            return
        what, *of = tree
        if what == "in":
            found.update(_named(types, types[of[0]], inner))
        elif what in ("size", "from"):
            look(of[0].root, what)
            look(of[0].added, what)
        elif what in ("is", "to"):
            if within == inner:
                found.update(reference.named(tree))
        elif what != "value":
            for one in of:
                look(one, within)

    for spec in specs:
        look(spec.root, None)
        look(spec.added, None)
    return found


class _Expected:
    """What the reference has for values of the built-in type `base` with `specs` applied to it."""

    def __init__(self, base: str, specs, types) -> None:
        self.base = base
        if base == "INTEGER":
            line = Line([(None, None)], _named(types, specs))
            root, self.grows = reference.numbers(specs, line, types)
            self.ends = line.ends(root)
            return
        sizes = Line([(0, None)], _named(types, specs, "size"))
        self.line = Line(CHARACTERS.get(base, [(0, 0)]), _named(types, specs, "from"))
        seen = Strings(sizes, self.line, types).seen(specs)
        self.ends, self.grows, self.alphabet = sizes.ends(seen.sizes), seen.grows, seen.characters

    def put(self, fields: Fields, value) -> None:
        if self.base == "INTEGER":
            reference.integer(fields, value, self.ends, self.grows)
        elif self.base == "BIT STRING":
            reference.bit_string(fields, "".join(map(str, value)), self.ends, self.grows)
        elif self.base == "OCTET STRING":
            reference.octet_string(fields, bytes(value), self.ends, self.grows)
        elif self.base in CHARACTERS:
            of = self.line, self.alphabet
            reference.characters(fields, list(value), self.ends, self.grows, *of)
        else:
            items = [f"{n:03b}" for n in sorted(value)]  # those of a set in CANONICAL-PER's order
            if self.base == "SEQUENCE OF BOOLEAN":
                items = [str(n & 1) for n in value]
            elif self.base == "SEQUENCE OF INTEGER (3)":
                items = [""] * len(value)
            reference.list_of(fields, items, self.ends, self.grows)

    def octets(self, value, rule: str, between: bool = False) -> str | None:
        """The complete encoding of `value`, alone or `between` two BOOLEANs that are true; None where it has none."""
        fields = Fields(rule == "aper")
        try:
            if between:
                fields.field(1, 1)
            self.put(fields, value)
            if between:
                fields.field(1, 1)
        except Refused:
            return None
        return fields.octets().hex()


def _value(base: str, value):
    """`value`, a number or a string's codes, as the oracle has it."""
    if base == "INTEGER":
        return value
    if base == "OCTET STRING":
        return bytes(value)
    if base == "BIT STRING":
        whole = -(-len(value) // 8)
        octets = int("".join(map(str, value)).ljust(8 * whole, "0") or "0", 2)
        return BitString(octets.to_bytes(whole, "big"), -len(value) % 8)
    if base in CHARACTERS:
        return "".join(map(chr, value))
    if base == "SEQUENCE OF BOOLEAN":
        return [bool(n & 1) for n in value]
    return [3] * len(value) if base == "SEQUENCE OF INTEGER (3)" else sorted(value)


def _codes(base: str, value):
    """The reverse of `_value`."""
    if base == "INTEGER":
        return value
    if base == "BIT STRING":
        return [value[at] for at in range(value.bit_length)]
    return list(map(ord, value)) if base in CHARACTERS else list(map(int, value))


def _ever(specs) -> list:
    """`specs` with everything in the place of what has a marker, which is within the last alone (X.680 50.11): what no
    later version can add to."""

    def put(tree):
        if tree[0] == "size" and tree[1].marker:
            return ("size", Spec(("to", None, False, None, False)))
        if tree[0] in ("or", "and", "but", "all but"):
            return (tree[0], *map(put, tree[1:]))
        return tree

    last = [Spec(put(spec.root)) for spec in specs[-1:] if not spec.marker]
    return [Spec(spec.root) for spec in specs[:-1]] + last


_AROUND = "SEQUENCE {{ a BOOLEAN, b {}, c BOOLEAN }}"


def _root(name: str, within: bool) -> str:
    return name.replace("T", "In") if within else name


def _within(value, within: bool):
    return {"a": True, "b": value, "c": True} if within else value


class _Types:
    """`many` types of a `Maker` with the built-in one `base`, `T<n>`, compiled, each in an `In<n>` between two BOOLEANs
    too; what the reference has for each; and `cases`: (the type's name, whether it is within `In<n>`, a value)."""

    def __init__(self, base: str, seed: int, many: int) -> None:
        maker, self.base, self.cases = Maker(base, seed), base, []
        self.lines, self.expected, self._held = {}, {}, {}
        for at in range(many):
            specs, near = maker.make()
            name = f"T{at}"
            self.lines[name] = maker.assignment(name, specs)
            if at % 12 == 0:
                maker.types[name] = specs
            self.expected[name] = _Expected(base, specs, maker.types)
            self._held[name] = _Expected(base, _ever(specs), maker.types).ends or (0, -1)
            held = [value for value in near if maker.has(specs, value)]
            for value in maker.rng.sample(held, min(4, len(held))) + maker.rng.sample(near, 5):
                self.cases += ((name, False, value), (name, True, value))
        lines = [f"{_root(name, True)} ::= {_AROUND.format(name)}" for name in self.lines]
        self.types = _types("\n".join([*self.lines.values(), *lines]))
        self.roots = [root for root in self.types if "-" not in root]

    def beyond(self, name: str, value) -> bool:
        """Whether a number or a size is of no version of the type. PER has a field for it where the constraint has a
        marker, or is `loose`. The oracle writes it there and leaves it to `admit`; the C has no value for it."""
        low, high = self._held[name]
        n = value if self.base == "INTEGER" else len(value)
        return low is not None and n < low or high is not None and n > high

    def loose(self, name: str) -> bool:
        """Whether numbers have a greatest and no least, without a marker: that gives a field no width (13.2.4)."""
        expected = self.expected[name]
        ends = None if self.base != "INTEGER" or expected.grows else expected.ends
        return ends is not None and ends[0] is None

    def written(self, name: str, within: bool, code, rule: str) -> str | None:
        """What the oracle writes of a value, in hexadecimal digits, None for nothing: it is what the reference has."""
        value = _within(_value(self.base, code), within)
        try:
            said = tool.encode(self.types[_root(name, within)], value, rule).hex()
        except Asn1Error:
            said = None
        want = self.expected[name].octets(code, rule, within)
        assert said == want, (rule, self.lines[name][:600], str(value)[:300], said, "and not", want)
        return said

    def read(self, name: str, within: bool, octets: bytes, rule: str) -> tuple[bool, tuple]:
        """Whether the oracle reads `octets`, which are what the reference writes then for the value that it has; and
        what the C may answer to them."""
        root, expected = _root(name, within), self.expected[name]
        answers = oracles(self.types[root], octets, rule)
        try:
            value = tool.decode(self.types[root], octets, rule)
        except Asn1Error:
            return False, answers
        code = _codes(self.base, value["b"] if within else value)
        if self.beyond(name, code):
            answers = ("ERR",)
        if not self.beyond(name, code) or not self.loose(name):
            fields = Fields(rule == "aper")
            fields.field(int(value["a"]), int(within)) if within else None
            expected.put(fields, code)
            fields.field(int(value["c"]), int(within)) if within else None
            where = (rule, self.lines[name][:600], octets.hex(), str(code)[:300])
            assert fields.octets() == octets, (*where, "is", fields.octets().hex())
        return True, answers


def _agree(*bases: str, seeds: int = 1) -> None:
    """The oracle and the C against the reference, over types made of `bases`; in the thorough tier with these under the
    sanitizers, and with more types."""
    for base in bases:
        for seed in range(seeds):
            _agreed(base, seed, 12, _how())
        if _THOROUGH:
            _agreed(base, 100, 24, {"level": "-O0"})


def _agreed(base: str, seed: int, many: int, how: dict) -> None:
    """What the oracle and the C write of a value is what the reference has, and of the octets that each reads, its own
    and damaged copies of them, all are what the reference writes for the value that was read."""
    made = _Types(base, seed, many)
    writer = ValueWriter(CModel(made.types, made.roots, "t_"), "uper")
    rng, seen = random.Random(seed), collections.Counter()
    values, asks, wants = [], [], []
    for name, within, code in made.cases:
        root, beyond = _root(name, within), made.beyond(name, code)
        if beyond and made.loose(name):
            continue
        value = _within(_value(base, code), within)
        try:
            writer.define(f"v{len(values)}", root, value)
            values.append((root, value))
            in_c = True
        except Asn1Error:  # the C type of a number is no wider than the numbers of its type need
            in_c = False
        for rule in _RULES:
            octets = made.written(name, within, code, rule)
            assert in_c or beyond or octets is None, (made.lines[name][:600], str(value)[:300])
            if in_c:
                asks.append(("enc", rule, len(values) - 1))
                wants.append(("ERR 4",) if octets is None or beyond else ("OK " + octets,))
            seen["refused" if octets is None else "wrote"] += 1
            own = [] if octets is None else [bytes.fromhex(octets)]
            for one in own + [damaged(one, rng) for one in own * 2]:
                read, answers = made.read(name, within, one, rule)
                assert read or one not in own, (rule, made.lines[name][:600], one.hex())
                seen["read" if read else "unread"] += 1
                asks.append(("dec", rule, root, one))
                wants.append(answers)
    assert seen["wrote"] > 6 * many and seen["refused"] > many // 2, (base, seen)
    assert seen["unread"] > many and wants.count(("ERR 4",)) > many // 4, (base, seen)
    if _CC is None:
        return
    codecs = Codecs(made.types, made.roots, _RULES, values, **how)
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        if not any(got == one or " " not in one and got.startswith(one + " ") for one in want):
            root = values[ask[2]][0] if ask[0] == "enc" else ask[2]
            line = made.lines[root.replace("In", "T")]
            raise AssertionError((*ask[:3], str(ask[-1])[:200], got[:200], str(want)[:200], line))


def test_what_per_sees_of_random_ranges_of_numbers():
    """X.691 10.3.18 to 10.3.21 and 13."""
    _agree("INTEGER", seeds=4)


def test_what_per_sees_of_random_sizes_and_alphabets():
    """X.691 10.3.9 to 10.3.12, 10.3.17, B.2.3 and 30.5: characters that are all there."""
    _agree("IA5String", "VisibleString")


def test_what_per_sees_of_random_alphabets_with_gaps():
    """X.691 30.5.4: characters that are a few of a wider set."""
    _agree("NumericString", "PrintableString")


def test_what_per_sees_of_random_alphabets_of_two_and_four_octets():
    _agree("BMPString", "UniversalString")


def test_what_per_sees_of_random_sizes_of_strings_of_octets_and_bits():
    """X.691 10.3.9, 10.3.18, 16 and 17."""
    _agree("OCTET STRING", "BIT STRING")


def test_what_per_sees_of_random_sizes_of_lists():
    """X.691 10.3.9, 20 and 22, of elements of one bit, of three and of none."""
    _agree(*LISTS)


# --- encodings written by hand ------------------------------------------------------------------

#: "KLM" in seven bits a character, and in eight.
_KLM = "1001011 1001100 1001101", "01001011 01001100 01001101"
#: A type, a value, and its fields: a `|` is where ALIGNED PER goes on at the start of an octet, and a second text is
#: ALIGNED PER's where the fields are of another width there. None is a refusal.
_WORKED = (
    # B.3 A to A7: the root alone has bounds, and a constraint that has no marker takes that of the one before it.
    ("INTEGER (MIN..MAX, ..., 1..9)", 5, "0 | 00000001 00000101"),
    ("INTEGER (1..40, ..., 41..200)", 3, "0 000010"),
    ("INTEGER (1..40, ..., 41..200)", 41, "1 | 00000001 00101001"),
    ("INTEGER (1..40) (MIN..9)", 3, "0010"),
    ("INTEGER ((1..40) ^ (MIN..63))", 3, "000010"),
    ("INTEGER ((1..40) ^ (MIN..63))", 41, None),
    ("INTEGER (1..40, ..., 41..200) (2..9)", 3, "001"),
    # 10.4.3, and what 10.3.21 passes over.
    ("INTEGER (0..12, ..., 7)", 7, "0 0111"),
    ("INTEGER (0..15 EXCEPT 15)", 15, "1111"),
    ("INTEGER (ALL EXCEPT 3)", 3, "| 00000001 00000011"),
    ("INTEGER (0..3 | 8..15)", 5, "0101"),
    # A number past the root is one of the type that the constraint with the marker is applied to (X.680 50.7).
    ("INTEGER (0..255) (3, ...)", 255, "1 | 00000010 00000000 11111111"),
    ("INTEGER (MIN..255) (3, ...)", -1, "1 | 00000001 11111111"),
    ("INTEGER (MIN..255, ...)", 255, "0 | 00000010 00000000 11111111"),
    ("INTEGER (MIN..255, ...)", 256, "1 | 00000010 00000001 00000000"),
    # B.3 A8: a length is between the least size and the greatest.
    ("IA5String (SIZE (3..4) | SIZE (9..10))", "KLM", f"000 {_KLM[0]}", f"000 | {_KLM[1]}"),
    ("IA5String (SIZE (3..4) | SIZE (9..10))", "KKKKK", "010" + " 1001011" * 5, "010 |" + " 01001011" * 5),
    ("IA5String (SIZE (3..4) | SIZE (9..10))", "KK", None),
    # A9: the characters of every part, in the order of their codes.
    (
        'IA5String (FROM ("KL") ^ SIZE (1..2) | FROM ("NO") ^ SIZE (3) | FROM ("KXO") ^ SIZE (1..5))', "KXO",
        "010 000 100 011", "010 | 0000 0100 0011",
    ),
    # A10, A11: a part without an alphabet has every character, and one without a SIZE every size.
    ('IA5String (SIZE (1..3) | SIZE (4..8) ^ FROM ("KLMN") | SIZE (5..8))', "KLM", f"010 {_KLM[0]}", f"010 | {_KLM[1]}"),
    ('IA5String (SIZE (1..8) | FROM ("K".."N"))', "KLM", f"00000011 {_KLM[0]}", f"00000011 {_KLM[1]}"),
    # B.2.2.13: an alphabet with a marker hides no SIZE. B.2.2.10: additions that are not seen hide the root.
    ('IA5String (SIZE (1..8, ...) | FROM ("KLMN", ...))', "KLM", f"0 | 00000011 {_KLM[0]}", f"0 | 00000011 {_KLM[1]}"),
    ('IA5String (SIZE (1..4), ..., "KLMNO")', "KLM", f"00000011 {_KLM[0]}", f"00000011 {_KLM[1]}"),
    # A12 and A16: a marker behind both leaves the alphabet out. A13: one within SIZE does not.
    ('IA5String (SIZE (1..8) ^ FROM ("K".."N"), ...)', "KLM", f"0 010 {_KLM[0]}", f"0 010 | {_KLM[1]}"),
    ('IA5String (FROM ("K".."N") ^ SIZE (1..2), ...)', "KLM", f"1 00000011 {_KLM[0]}", f"1 | 00000011 {_KLM[1]}"),
    ('IA5String (SIZE (1..8, ...) ^ FROM ("K".."N"))', "KLMN", "0 011 | 00 01 10 11"),
    ('IA5String (SIZE (1..8, ...) ^ FROM ("K".."N"))', "KLMNKLMNK", "1 | 00001001 0001101100011011 00"),
    ('IA5String (SIZE (1..8, ...) ^ FROM ("K".."N"))', "O", None),
    # A14 and A17: the last constraint has no marker, so there is none, and the alphabet before it is seen.
    ('IA5String (SIZE (1..8, ..., 29)) (FROM ("K".."N"))', "KLM", "010 | 00 01 10"),
    ('IA5String (SIZE (1..8, ..., 29)) (FROM ("K".."N"))', "K" * 29, None),
    ('IA5String (FROM ("K".."N"), ...) (SIZE (1..8))', "KLM", "010 | 00 01 10"),
    # A15: the root has every size, and the bit in front is always 0.
    ('IA5String (SIZE (1..8, ...) | FROM ("K".."N"), ...)', "KLM", f"0 00000011 {_KLM[0]}", f"0 | 00000011 {_KLM[1]}"),
    ('IA5String (SIZE (1..8, ...) | FROM ("K".."N"), ...)', "", "0 | 00000000"),
    # The notes of 10.3.20 and 10.3.21: an alphabet with a marker is not seen, and has no bit in front.
    ('IA5String (SIZE (1..4)) (FROM ("KLMN", ...))', "KLM", f"10 {_KLM[0]}", f"10 | {_KLM[1]}"),
    ('IA5String (SIZE (1..4) INTERSECTION FROM ("KLMN", ...))', "KLM", f"10 {_KLM[0]}", f"10 | {_KLM[1]}"),
    ('IA5String (FROM ("KLMN", ...))', "KLM", f"00000011 {_KLM[0]}", f"00000011 {_KLM[1]}"),
    # Of a type that is contained the marker goes first (X.680 51.3.3, 52.4), and its alphabet is seen then.
    ("IA5String (Marked)", "KLM", "10 00 01 10"),
    # 10.3.17: a single value of a string is not seen. A union with it is not either, and an intersection is without it.
    ('IA5String ("KL" | SIZE (1..4))', "KLM", f"00000011 {_KLM[0]}", f"00000011 {_KLM[1]}"),
    ('IA5String ("KLM" ^ SIZE (1..4))', "KLM", f"10 {_KLM[0]}", f"10 | {_KLM[1]}"),
    ("OCTET STRING ('4B'H | SIZE (1..4))", b"\x4b", "00000001 01001011"),
    ("OCTET STRING ('4B'H ^ SIZE (1..4))", b"\x4b", "00 | 01001011"),
    # 10.3.20's NOTE 1: a last constraint that is not seen takes away the marker of the one before it.
    ('IA5String (SIZE (1..4, ...)) (PATTERN "K+")', "K", "00 1001011", "00 | 01001011"),
    ('IA5String (SIZE (1..4, ...)) ("K" | "KL")', "K", "00 1001011", "00 | 01001011"),
    # What stands behind EXCEPT is passed over, a SIZE as well as a character.
    ("IA5String (SIZE (1..8) EXCEPT SIZE (8))", "K" * 8, "111" + " 1001011" * 8, "111 |" + " 01001011" * 8),
    ('IA5String (FROM ("K".."N") EXCEPT FROM ("N"))', "N", "00000001 11"),
    ('IA5String (ALL EXCEPT FROM ("K"))', "K", "00000001 1001011", "00000001 01001011"),
    ("SEQUENCE (SIZE (1 | 5..8 EXCEPT 8)) OF BOOLEAN", [True] * 8, "111 11111111"),
    # B.2.3.5: each part alone, and then their union.
    ('VisibleString (SIZE (3) ^ FROM ("K") | SIZE (5) ^ FROM ("L"))', "KLKL", "01 0 1 0 1"),
    # Sizes past the root of a list and of strings of octets and of bits.
    ("SEQUENCE (SIZE (1..2, ..., 3)) OF BOOLEAN", [True] * 3, "1 | 00000011 111"),
    ("OCTET STRING (SIZE (2, ...))", b"\x4b\x4c", "0 01001011 01001100"),
    ("OCTET STRING (SIZE (2, ...))", b"\x4b", "1 | 00000001 01001011"),
    ("OCTET STRING (SIZE (2)) (SIZE (2, ...))", b"\x4b\x4c", "0 01001011 01001100"),
    ("OCTET STRING (SIZE (3) ^ SIZE (1..3, ...))", b"\x4b\x4c\x4d", "0 | 01001011 01001100 01001101"),
    ("BIT STRING (SIZE (4, ...))", BitString(b"\xa0", 4), "0 1010"),
    ("BIT STRING (SIZE (4, ...))", BitString(b"\xa0", 5), "1 | 00000011 101"),
    # 11.1.3: what has no field at all is one octet of zeros.
    ("INTEGER (5)", 5, ""),
    ("NULL", NULL, ""),
    ("SEQUENCE { a NULL, b INTEGER (3), c IA5String (SIZE (0)) }", {"a": NULL, "b": 3, "c": ""}, ""),
    ("SEQUENCE (SIZE (2)) OF NULL", [NULL] * 2, ""),
)  # fmt: skip


#: The same of strings and lists that stand behind one bit, and have one behind them.
_BEHIND_A_BIT = (
    # 30.5.6: the characters of one size are at the start of an octet if they are of more than 16 bits.
    ("IA5String (SIZE (2))", "KL", "1001011 1001100", "01001011 01001100"),
    ("IA5String (SIZE (3))", "KLM", _KLM[0], f"| {_KLM[1]}"),
    ("NumericString (SIZE (4))", "0129", "0001 0010 0011 1010"),
    ("NumericString (SIZE (5))", "0129 ", "| 0001 0010 0011 1010 0000"),
    ("BMPString (SIZE (1))", "K", "0000000001001011"),
    ("BMPString (SIZE (2))", "KL", "| 0000000001001011 0000000001001100"),
    ("UniversalString (SIZE (1))", "K", "| 00000000000000000000000001001011"),
    ('IA5String (FROM ("KL")) (SIZE (16))', "KL" * 8, "0101010101010101"),
    ('IA5String (FROM ("KL")) (SIZE (17))', "KL" * 8 + "K", "| 01010101010101010"),
    # 30.5.7: those of several sizes if the most they can be are 16 bits or more.
    ("IA5String (SIZE (0..1))", "K", "1 1001011", "1 01001011"),
    ("IA5String (SIZE (1..2))", "K", "0 1001011", "0 | 01001011"),
    ("NumericString (SIZE (0..3))", "012", "11 0001 0010 0011"),
    ("NumericString (SIZE (0..4))", "012", "011 | 0001 0010 0011"),
    ("PrintableString (SIZE (0..1))", "K", "1 1001011", "1 01001011"),
    ('IA5String (FROM ("KL")) (SIZE (0..15))', "KLK", "0011 010"),
    ('IA5String (FROM ("KL")) (SIZE (0..16))', "KLK", "00011 | 010"),
    ('IA5String (FROM ("KL")) (SIZE (2..65535))', "KLK", "0000000000000001 010", "| 0000000000000001 010"),
    ('IA5String (FROM ("KL")) (SIZE (2..65536))', "KLK", "| 00000011 010"),
    ('IA5String (FROM ("KL"))', "KLK", "| 00000011 010"),
    # 30.5.2: a character of an alphabet of one has no bits, but in ALIGNED PER one; 30.5.4 a): U+0001 has a 1 there.
    ('IA5String (FROM ("K"))', "KKK", "00000011", "| 00000011 000"),
    ('IA5String (FROM ("K")) (SIZE (16))', "K" * 16, "", "0000000000000000"),
    ('IA5String (FROM ("K")) (SIZE (17))', "K" * 17, "", "| 00000000000000000"),
    ('IA5String (FROM ("K")) (SIZE (0..15))', "KKK", "0011", "0011 000"),
    ('IA5String (FROM ("K")) (SIZE (0..16))', "KKK", "00011", "00011 | 000"),
    ('BMPString (FROM ("K")) (SIZE (1..2, ...))', "KKK", "1 00000011", "1 | 00000011 000"),
    ("IA5String (FROM ({0, 1})) (SIZE (3))", "\1\1\1", "", "111"),
    ("IA5String (FROM ({0, 0})) (SIZE (3))", "\0\0\0", "", "000"),
    # 11.5.7: a length in one of 255 sizes is in place, and one of 256 is an octet.
    ("IA5String (SIZE (0..254))", "K", "00000001 1001011", "00000001 | 01001011"),
    ("IA5String (SIZE (0..255))", "K", "00000001 1001011", "| 00000001 01001011"),
    ("IA5String (SIZE (0..256))", "K", "000000001 1001011", "| 0000000000000001 01001011"),
    # 16.8 to 16.11 and 17.5 to 17.8: of one size, 16 bits and two octets in place; of several, none.
    ("BIT STRING (SIZE (16))", BitString(b"\x4b\x4c", 0), "0100101101001100"),
    ("BIT STRING (SIZE (17))", BitString(b"\x4b\x4c\x80", 7), "| 01001011010011001"),
    ("BIT STRING (SIZE (0..1))", BitString(b"\x80", 7), "1 | 1"),
    ("BIT STRING (SIZE (1..2))", BitString(b"\x80", 7), "0 | 1"),
    ("OCTET STRING (SIZE (2))", b"\x4b\x4c", "01001011 01001100"),
    ("OCTET STRING (SIZE (3))", b"\x4b\x4c\x4d", "| 01001011 01001100 01001101"),
    ("OCTET STRING (SIZE (0..1))", b"\x4b", "1 | 01001011"),
    # 20: the elements of a list have their own places.
    ("SEQUENCE (SIZE (0..3)) OF BOOLEAN", [True, False], "10 10"),
    ("SEQUENCE OF BOOLEAN", [True, False], "| 00000010 10"),
    ("SEQUENCE (SIZE (0..3)) OF OCTET STRING (SIZE (3))", [b"KLM"] * 2, "10" + " | 010010110100110001001101" * 2),
    # 11.9.3.3's NOTE 2: a string of no length is at the start of no octet; its length is, where it is an octet.
    ("IA5String (SIZE (0..8))", "", "0000"),
    ("BIT STRING (SIZE (0..8))", BitString(b"", 0), "0000"),
    ("OCTET STRING (SIZE (0..8))", b"", "0000"),
    ("OCTET STRING (SIZE (0..8, ...))", b"", "0 0000"),
    ("OCTET STRING (SIZE (0))", b"", ""),
    ("BIT STRING (SIZE (0))", BitString(b"", 0), ""),
    ("IA5String (SIZE (0))", "", ""),
    ("IA5String", "", "| 00000000"),
    ("OCTET STRING", b"", "| 00000000"),
)  # fmt: skip


def _worked(rows, more: str = "", within: bool = False) -> None:
    """Rows as `_WORKED` has them, each a type of its own, or `within` one behind a bit and before one."""
    names = {text: f"W{at}" for at, text in enumerate(dict.fromkeys(row[0] for row in rows))}
    around = _AROUND if within else "{}"
    lines = [f"{name} ::= {around.format(text)}" for text, name in names.items()]
    each = []
    for text, value, *fields in rows:
        octets = {}
        for rule, of in zip(_RULES, fields * 2):
            of = f"1 {of} 1" if within else of
            octets[rule] = None if of is None else in_octets(of, rule == "aper")
        each.append((names[text], _within(value, within), octets))
    by_hand(_types(more + "\n".join(lines)), each, **_how())


def test_annex_bs_examples_have_the_fields_that_it_says():
    """X.691 10.3.11, 10.3.17 to 10.3.21, 10.4.3, B.2.3 and B.3; 11.1.3 and 11.1.4 for how the fields end."""
    _worked(_WORKED, 'Marked ::= IA5String (SIZE (1..4)) (FROM ("KLMN", ...))\n')


def test_a_string_is_at_the_start_of_an_octet_where_its_greatest_size_says():
    """X.691 11.5.7, 11.9.3.3, 16.8 to 16.11, 17.5 to 17.8, 20, 30.5.6 and 30.5.7."""
    _worked(_BEHIND_A_BIT, within=True)


#: Fields that are of no value of the type.
_NO_ENCODING = (
    # A field has room for more than its range (11.5.3), and an alphabet for more characters than it has.
    ("INTEGER (0..4)", "101"),
    ("INTEGER (0..4)", "111"),
    ("OCTET STRING (SIZE (1..3))", "11 | 01001011 01001100 01001101 01001110"),
    ("SEQUENCE (SIZE (1..3)) OF BOOLEAN", "11 1111"),
    ('IA5String (FROM ("KLM"))', "00000001 11"),
    ('IA5String (SIZE (1..5) ^ FROM ("KLM"))', "101 000000000000"),
    # Nor has a root, where the bit in front says that the value is one of its own.
    ("INTEGER (0..4, ...)", "0 101"),
    ("OCTET STRING (SIZE (1..3, ...))", "0 11 | 01001011 01001100 01001101 01001110"),
    ("BIT STRING (SIZE (1..3, ...))", "0 11 | 1111"),
    ("SEQUENCE (SIZE (1..3, ...)) OF BOOLEAN", "0 11 1111"),
    ('IA5String (SIZE (1..5, ...) ^ FROM ("KLM"))', "0 101 | 000000000000"),
)  # fmt: skip


def test_what_is_outside_of_the_effective_constraint_has_no_encoding():
    """X.691 11.5.3 and 30.5: neither the oracle nor the C reads one, in either variant, nor by BASIC-PER. (What the bit
    in front of a value says when it is not so, `test_asn1_per_roots` has.)"""
    names = [f"N{at}" for at in range(len(_NO_ENCODING))]
    types = _types("\n".join(f"{name} ::= {row[0]}" for name, row in zip(names, _NO_ENCODING)))
    refused = []
    for name, (_, *fields) in zip(names, _NO_ENCODING):
        for reads, aligned in (("uper", False), ("aper", True), ("buper", False), ("baper", True)):
            refused.append((name, reads, in_octets(fields[-1 if aligned else 0], aligned)))
    by_hand(types, [], refused=refused, **_how())


# --- what is not seen ---------------------------------------------------------------------------

_KINDS = """
C ::= CLASS { &id INTEGER UNIQUE, &Type }
Set C ::= { {&id 1, &Type BOOLEAN} | {&id 2, &Type INTEGER (0..3)}, ... }
Numbers ::= SEQUENCE OF INTEGER
Pair ::= SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL, ... }
Pick ::= CHOICE { a NULL, b INTEGER }
"""
#: A type with a constraint that PER does not see, the one that it sees, and a value of both.
_UNSEEN = (
    # 10.3.14, 10.3.16, 10.3.18: of a type that is no INTEGER and no string of a known multiplier, but for a SIZE.
    ("REAL (0..10)", "REAL", 2.5),
    ("REAL (WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) }, ...)", "REAL", 2.5),
    ("BOOLEAN (TRUE)", "BOOLEAN", True),
    ("NULL (NULL)", "NULL", NULL),
    ("ENUMERATED { a, b, c, d } (b | c)", "ENUMERATED { a, b, c, d }", 2),
    ("ENUMERATED { a, b, c, d } (b, ...)", "ENUMERATED { a, b, c, d }", 1),
    ("OBJECT IDENTIFIER ({1 2 3})", "OBJECT IDENTIFIER", (1, 2, 3)),
    ("RELATIVE-OID ({3 4}, ...)", "RELATIVE-OID", RelativeOid((3, 4))),
    ('GeneralizedTime ("20261228000000Z")', "GeneralizedTime", "20261228000000Z"),
    ('UTCTime ("261228000000Z", ...)', "UTCTime", "261228000000Z"),
    ("OCTET STRING ('4B'H, ...)", "OCTET STRING", b"\x4b"),
    ("BIT STRING ('01'B | '10'B)", "BIT STRING", BitString(b"\x40", 6)),
    # 10.3.7: a string whose characters are of no one width, its SIZE too.
    ("UTF8String (SIZE (1..4))", "UTF8String", "KLM"),
    ('UTF8String (FROM ("K".."N"), ...)', "UTF8String", "KLM"),
    ("GeneralString (SIZE (1..4, ...))", "GeneralString", "KLM"),
    ("GraphicString (SIZE (3))", "GraphicString", "KLM"),
    ("TeletexString (SIZE (3))", "TeletexString", "KLM"),
    ("VideotexString (SIZE (3))", "VideotexString", "KLM"),
    ("ObjectDescriptor (SIZE (3))", "ObjectDescriptor", "KLM"),
    # 10.3.8, 10.3.11, 10.3.17: of one whose characters are.
    ('IA5String (PATTERN "K.*")', "IA5String", "KLM"),
    ('VisibleString ("KLM", ...)', "VisibleString", "KLM"),
    ('PrintableString (FROM ("K".."N"), ...)', "PrintableString", "KLM"),
    ('BMPString (SIZE (1..4)) (FROM ("K".."N", ...))', "BMPString (SIZE (1..4))", "KLM"),
    # 10.3.3: a comment, which is no subtype constraint and leaves the marker before it (X.680 50.11's NOTE).
    ("INTEGER (CONSTRAINED BY { -- a prime -- })", "INTEGER", 5),
    ("INTEGER (0..7, ...) (CONSTRAINED BY {})", "INTEGER (0..7, ...)", 5),
    ("OCTET STRING (SIZE (1..4, ...)) (CONSTRAINED BY {})", "OCTET STRING (SIZE (1..4, ...))", b"\x4b"),
    # 10.3.4 to 10.3.6: a table's, and one that depends on it.
    ("SEQUENCE { id C.&id ({Set}) }", "SEQUENCE { id INTEGER }", {"id": 1}),
    ("SEQUENCE { id C.&id ({Set}), v C.&Type ({Set}{@id}) }", "SEQUENCE { id INTEGER, v C.&Type }", {"id": 1, "v": b"\x80"}),
    # 10.3.18: one within a type that is made of others.
    ("Pair (WITH COMPONENTS { a (0..3), b ABSENT })", "Pair", {"a": 2}),
    ("Pick (WITH COMPONENTS { b (0..3) })", "Pick", ("b", 2)),
    ("Numbers (WITH COMPONENT (0..3))", "Numbers", [2, 3]),
    ("Numbers (SIZE (1..4)) (WITH COMPONENT (0..3))", "Numbers (SIZE (1..4))", [2, 3]),
    ("Numbers (SIZE (1..4, ...)) (WITH COMPONENT (0..3))", "Numbers (SIZE (1..4))", [2, 3]),
)  # fmt: skip


def test_a_constraint_that_per_does_not_see_changes_no_octet():
    """X.691 10.3.1 to 10.3.8, 10.3.11 and 10.3.14 to 10.3.18. After one a marker is gone (10.3.20's NOTE 1), but for
    a user-defined constraint."""
    names = [(f"With{at}", f"Seen{at}") for at in range(len(_UNSEEN))]
    lines = [f"{w} ::= {with_}  {s} ::= {seen}" for (w, s), (with_, seen, _) in zip(names, _UNSEEN)]
    types = _types(_KINDS + "\n".join(lines))
    rows = []
    for (name, seen), (_, _, value) in zip(names, _UNSEEN):
        rows.append((name, value, {rule: tool.encode(types[seen], value, rule) for rule in _RULES}))
    by_hand(types, rows, **_how())
