"""X.692 value by value: the encodings that objects say, written and read, and what a damaged one is.

The rows are in `asn1_x692_bits` and `asn1_x692_maps`; `test_asn1_x692` has the notation, the names and the transforms."""

from __future__ import annotations

import contextlib
import functools
import os
import re

from bcir.asn1 import ecn_codec, ecn_plan, ecn_spec, schema
from bcir.asn1.codec import NULL
from bcir.asn1.ecn_codec import Codec
from bcir.asn1.ecn_plan import Planner
from bcir.asn1.ecn_spec import link
from bcir.asn1.schema import Contained
from bcir.asn1.tlv import Asn1Error
from bcir.asn1.values import value_shown
from bcir.frontends.asn1 import compile_module
from bcir.tests import asn1_x692_bits as rows
from bcir.tests import asn1_x692_maps as maps

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_TABLES = (
    rows.SCALARS,
    rows.PLACES,
    rows.PARTS,
    rows.HANDLES,
    rows.LISTS,
    rows.STRINGS,
    rows.WHOLES,
    rows.TYPES,
    rows.OPENED,
    rows.TOLD,
    rows.CONTENTS,
    rows.OPTIONS,
    rows.POINTERS,
    rows.SWAPS,
    maps.MAPPED,
    maps.FIELDS,
)


def _planned(text: str, types: str = "") -> tuple[Planner, Codec]:
    """The codec for #Load by the set Dock of a module with this body, which imports what it names of the types, and the
    planner that has made it."""
    imports, modules = "", ()
    if types:
        module = compile_module(f"Harbour DEFINITIONS AUTOMATIC TAGS ::= BEGIN {types} END")
        named = {"Load", *re.findall(r"#([A-Z][A-Za-z]*)", text)} & set(module.module.types)
        imports = f"IMPORTS {', '.join(f'#{name}' for name in sorted(named))} FROM Harbour;"
        modules = (module,)
    spec = link(f"Yard ENCODING-DEFINITIONS ::= BEGIN {imports} {text} END", modules)
    planner = Planner(spec)
    return planner, planner.codec(spec.structure("Yard", "#Load"), spec.set("Yard", "Dock"))


@functools.cache
def _codec(text: str, types: str = "") -> Codec:
    return _planned(text, types)[1]


def _bits(row: rows.Coded, text: str) -> str:
    """The bits of a row, filled up to an octet as #OUTER does without an object of its own (25.1.8)."""
    bits = text.replace(" ", "")
    return bits if row.clause.startswith("25.2") else bits + "0" * (-len(bits) % 8)


def _refusal(fn, *args) -> str:
    try:
        got = fn(*args)
    except Asn1Error as refusal:
        return str(refusal)
    return f"taken: {value_shown(got, 100_000)}"


def test_each_object_gives_the_bits_of_its_clause_and_takes_them_back():
    for table in _TABLES:
        for row in table:
            codec = _codec(row.text, row.types)
            for value, text, *read in row.bits:
                bits = _bits(row, text)
                assert codec.bits(value) == bits, (row.clause, row.text, value)
                got = codec.read(bits)
                assert got == (read[0] if read else value, len(bits)), (row.clause, row.text, got)
            for text, value in row.read:
                got = codec.read(_bits(row, text))[0]
                assert got == value, (row.clause, row.text, text, got)


@contextlib.contextmanager
def _measuring(cls):
    """Each operation that a `Writer` asked for bits, and how many it has got."""
    was, sizes = cls.element, []

    def element(self, op, *args, **more):
        bits = was(self, op, *args, **more)
        sizes.append((op, len(bits)))
        return bits

    cls.element = element
    try:
        yield sizes
    finally:
        cls.element = was


def _sizes_that_are_known(planner: Planner, codec: Codec, value) -> set[str]:
    """How many bits each element has is what the plan says of it, if that says a number. This gives the kinds of
    operations that it was said of."""
    with _measuring(ecn_codec.Writer) as sizes:
        codec.bits(value)
    ends = [i for i, (op, _) in enumerate(sizes) if op is codec.whole.op]
    known = set()
    for op, size in sizes[ends[-2] + 1 if len(ends) > 1 else 0 :]:  # the last time over the value
        said = planner._sized(op).bits
        assert said in (None, size), (op.name, said, size, value)
        if said is not None:
            known.add(type(op).__name__)
    return known


def test_what_a_plan_says_of_sizes_is_what_the_encodings_have():
    """How many bits a value always has tells a decoder where a space ends (21.4.6, 22.12.4.1), so a plan that is wrong
    about it reads other values."""
    known = set()
    for table in _TABLES:
        for row in table:
            made = _planned(row.text, row.types)
            for value, *_ in row.bits:
                known |= _sizes_that_are_known(*made, value)
    kinds = (
        "Alternatives Blank Both Concatenation Held Mapping Number PerChoice PerLeaf PerList PerParts "
        "Repetition Replaced String Symbol Tag Tagged Truth"
    )
    assert known == set(kinds.split()), known


def test_what_a_plan_says_of_the_sizes_of_pers_constructors():
    """X.691 11.5.7, 20.5, 23.5: an index and the elements of a list have bits of their own, and a length some more."""
    for item, types, bits, bare in rows.SIZED:
        planner, codec = _planned(*rows.by_parts(item, types))
        said = planner._sized(codec.whole.op)
        assert said == (bits, bare), (item, types, said)


def test_what_is_made_of_itself_is_asked_again_when_more_is_known_of_it():
    """`inner` holds `outer`, which holds `inner` or nothing but what is optional, whichever of them is asked first."""
    may = ecn_codec.Concatenation("may")
    optional = ecn_codec.Presence("there", ecn_codec.Told("container"))
    may.members = (ecn_codec.Member("b", ecn_codec.Blank("b", pattern="1"), optional),)
    inner, outer = ecn_codec.Concatenation("inner"), ecn_codec.Alternatives("outer")
    inner.members = (ecn_codec.Member("o", outer),)
    outer.members = (ecn_codec.Member("i", inner), ecn_codec.Member("m", may))
    boxed = ecn_codec.Repetition("boxed", fixed=16, count=1, op=ecn_codec.Concatenation("in it"))
    boxed.op.members = (ecn_codec.Member("o", boxed),)
    planner = _planned(rows.plain("#BOOLEAN"))[0]

    def asked(*parts) -> tuple:
        around = ecn_codec.Concatenation("around")
        around.members = tuple(ecn_codec.Member(op.name, op) for op in parts)
        return planner._sized(around)

    for questions in (
        ((outer,), (inner,)),
        ((inner,), (outer,)),
        ((inner, outer),),
        ((outer, inner),),
    ):
        planner._sizing.clear()
        planner._users.clear()
        for parts in questions:  # what was found in passing holds for what is asked next
            assert asked(*parts) == (None, True), [op.name for op in parts]
    for one, other in ((boxed, boxed.op), (boxed.op, boxed)):
        planner._sizing.clear()
        planner._users.clear()
        assert asked(one) == asked(other) == (16, False), one.name


def test_a_condition_holds_for_the_bounds_that_its_clause_names():
    for clause, condition, all_bounds, met in rows.CONDITIONS:
        for bounds in all_bounds:
            sizes = all_bounds is rows.SIZES
            codec = _codec(rows.conditional(condition, bounds, sizes))
            holds = bounds in met.split("|")
            if sizes:
                value = [False] * int(bounds.strip("()").split("..")[0] or 0)
                bits = "0" * len(value) + ("1" if holds else "11")
            else:
                value, bits = 5, f"{5:0{9 if holds else 11}b}"
            bits += "0" * (-len(bits) % 8)
            assert codec.bits(value) == bits, (clause, condition, bounds, codec.bits(value))


def _named(said: str) -> bool:
    """That a refusal names its element, once: all do but one with a class of its own, on a value of another syntax."""
    place, _, what = said.partition(": ")
    once = place.startswith("#") and not what.startswith("#")
    return once or "is sent on in the transfer syntax it came in" in said


def test_a_value_without_an_encoding_is_refused():
    for table in _TABLES:
        for row in table:
            for value, part in row.unwritten:
                said = _refusal(_codec(row.text, row.types).bits, value)
                assert part in said and _named(said), (row.clause, row.text, value, said)


#: Nothing that a class has for a value, and what a few have: some are no keys of a table, and some no pairs.
_JUNK = (
    [1],
    {},
    ([1], 2),
    None,
    1.5,
    object(),
    (2, [1]),
    b"",
    "\u00e9",
    ("a",),
    -1,
    1 << 70,
    Contained([1]),
    [[]],
    True,
)
_JUNK += ((), {1: 2}, (("a",), 2), ("a", [1]), NULL, "", b"\xff" * 3, {"a": [1]}, float("nan"))  # fmt: skip


def _with_junk(value, junk):
    """The value with `junk` in the place of it, and of each part of it."""
    yield junk
    if isinstance(value, dict):
        parts = [(name, lambda new, name=name: {**value, name: new}) for name in value]
    elif isinstance(value, list):
        parts = [
            (i, lambda new, i=i: value[:i] + [new] + value[i + 1 :]) for i in range(len(value))
        ]
    elif isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
        yield junk, value[1]
        parts = [(1, lambda new: (value[0], new))]
    else:
        return
    for at, made in parts:
        for new in _with_junk(value[at], junk):
            yield made(new)


def test_what_is_no_value_is_refused_whatever_it_is():
    """Another thing in the place of a value, or of a part of one, has an encoding or is refused: no other error comes."""
    tried = 0
    for table in _TABLES:
        for row in table:
            for value, *_ in row.bits[:1]:
                for i in range(tried % 5, len(_JUNK), 1 if _THOROUGH else 5):
                    for given in _with_junk(value, _JUNK[i]):
                        _refusal(_codec(row.text, row.types).bits, given)
                        tried += 1
    assert tried > 5000, tried


def test_bits_that_are_no_encoding_are_refused():
    for table in _TABLES:
        for row in table:
            for text, part in row.unread:
                said = _refusal(_codec(row.text, row.types).read, text.replace(" ", ""))
                assert part in said and _named(said), (row.clause, row.text, text, said)


def test_an_encoder_checks_what_it_wrote_by_its_own_side():
    """17.6: a decoder may take what an encoder writes for something else, or refuse it. That is no fault of the value."""
    for row in rows.SIDED:
        codec, bits = _codec(row.text), row.bits.replace(" ", "")
        assert codec.bits(row.value) == bits, (row.clause, row.text)
        if isinstance(row.read, str):
            said = _refusal(codec.read, bits)
            assert row.read in said, (row.clause, row.text, said)
        else:
            assert codec.read(bits) == row.read, (row.clause, row.text)


def test_a_refusal_shows_a_number_of_any_length():
    """Python writes no number of more than 4300 digits, and what refuses one is a refusal all the same (laws.md L1)."""
    for row in (*rows.LONG, *maps.LONG):
        codec = _codec(row.text)
        said = _refusal(
            *((codec.read,) if isinstance(row.value, str) else (codec.bits,)), row.value
        )
        assert row.said in said, (row.clause, row.text, said)


def test_a_specification_that_no_value_could_be_encoded_by_is_refused():
    for row in (*rows.UNPLANNED, *maps.UNPLANNED):
        said = _refusal(_codec, row.text, row.types)
        assert row.refused in said, (row.clause, row.text, said)


def test_definitions_lead_to_one_another_on_a_way_of_any_length():
    """What a name stands for is found at the end of the way, however long that is; a way without an end is a circle."""
    for way in (*rows.WAYS, *maps.WAYS):
        codec = _codec.__wrapped__(way.text(1100))
        assert codec.bits(way.value) == way.bits, (way.clause, way.before, codec.bits(way.value))
        assert codec.read(way.bits) == (way.value, len(way.bits)), (way.clause, way.before)
        for long in (0, 1, 2, 5):
            said = _refusal(_codec, way.text(long, circle=True))
            assert way.refused in said, (way.clause, way.before, long, said)


def test_a_planner_that_has_refused_something_has_nothing_left_of_it():
    """The next structure has its codec, and the one that is refused is refused again."""
    text = f"#Load ::= #CONCATENATION {{ a #Other, b #INT }} #Other ::= #CONCATENATION {{ a #BOOL }} {rows._LINE} a #BOOL ::= {{ "
    text += "ENCODING-SPACE } Dock #ENCODINGS ::= { line | a }"
    spec = link(f"Yard ENCODING-DEFINITIONS ::= BEGIN {text} END")
    planner, dock = Planner(spec), spec.set("Yard", "Dock")
    for _ in range(2):
        said = _refusal(planner.codec, spec.structure("Yard", "#Load"), dock)
        assert "#Load.b: the set has no encoding object for #INT" in said, said
        assert planner.codec(spec.structure("Yard", "#Other"), dock).bits({"a": True}) == "10000000"


def test_a_damaged_encoding_is_that_of_another_value_or_refused():
    """Each bit turned over, each end cut off and a bit more: an error of the codec's own, or a value that comes back
    from an encoding of it. Three things a decoder takes that no encoder writes: a pointer that leads further than it has
    to (22.3.4.5), a handle that is none of the object's values where nothing is told by it (22.9.4.1), and a null with
    other bits than its pattern (23.8.4.2), which may be all that tells it from something else. And the decoder of an
    ENCODE-DECODE may take what the encoder has nothing for (17.6)."""

    def again(codec: Codec, value):
        return codec.read(codec.bits(value))[0]

    for table in _TABLES:
        for row in table:
            codec = _codec(row.text, row.types)
            for _, text, *_ in row.bits:
                bits = _bits(row, text)
                damaged = [bits[:i] + "10"[int(bits[i])] + bits[i + 1 :] for i in range(len(bits))]
                damaged += [bits[:i] for i in range(len(bits))] + [bits + "0", bits + "1" * 8]
                for one in damaged:
                    try:
                        value = codec.read(one)[0]
                    except Asn1Error:
                        continue
                    said = _refusal(again, codec, value)
                    free = "and what it tells is" in said or "none of its values" in said
                    free |= "NULL-PATTERN" in row.text and "from another one" in said
                    free |= "DECODE AS IF" in row.text and (
                        "no option of" in said or "in its order" in said
                    )
                    assert free or said == f"taken: {value!r}", (row.clause, row.text, one, said)


@contextlib.contextmanager
def _at_most(module, bound: str, limit: int):
    """A bound of the module as `limit`. The one that it has takes long to reach."""
    before = getattr(module, bound)
    setattr(module, bound, limit)
    try:
        yield
    finally:
        setattr(module, bound, before)


def test_octets_are_whole_and_what_stands_behind_them_is_refused():
    """25.3.5: a decoder of octets gives a value alone, so that only what is ignored in silence may follow it."""

    def codec(outer: str) -> Codec:
        objects = "load #Load ::= { ENCODING { ENCODING-SPACE SIZE 4 ENCODING positive-int } }"
        text = f"#Load ::= #INT (0..15) {objects} outer #OUTER ::= {{ {outer} }}"
        return _codec(rows.dock(text, "load | outer"))

    assert codec("PADDING MULTIPLE OF nibble").bits(5) == "0101"
    said = _refusal(codec("PADDING MULTIPLE OF nibble").encode, 5)
    assert "the encoding has 4 bits, which are no whole octets" in said, said
    for added in ("", "ADDED BITS DECODING signal-application", "ADDED BITS DECODING next-value"):
        one = codec(f"PADDING MULTIPLE OF octet {added}")
        assert one.encode(5) == b"\x50" and one.decode(b"\x50") == 5
        assert one.read("0101" + "0" * 12) == (5, 8)
        said = _refusal(one.decode, b"\x50\x00")
        assert "8 bits stand behind the encoding (X.692 25.3.5)" in said, (added, said)
    ignored = codec("PADDING MULTIPLE OF octet ADDED BITS DECODING silently-ignore")
    assert ignored.decode(b"\x50\xff") == 5
    said = _refusal(ignored.decode, b"")
    assert "ends" in said or "longer than" in said, said


@contextlib.contextmanager
def _counting(cls):
    """How many elements a `Reader` or a `Writer` goes through."""
    was, count = cls.element, []

    def element(self, *args, **more):
        count.append(1)
        return was(self, *args, **more)

    cls.element = element
    try:
        yield count
    finally:
        cls.element = was


def test_each_level_of_what_a_value_contains_costs_the_same():
    """An encoding within another one is gone over once, in a string and in an open type, whose type is told late. One that
    is within itself too deep is refused as every rail refuses it, or as the interpreter's stack has no room for it."""
    numbered = rows._CARGO.replace("NUMBER 5 HOLDS INTEGER (0..65535)", "NUMBER 6 HOLDS Load")
    opened = f"{numbered} SEQUENCE {{ {rows._ID}, v {rows._ANY} }}"
    string = "Load ::= SEQUENCE { a BOOLEAN, v OCTET STRING (CONTAINING Load) OPTIONAL }"
    for types, last, around in (
        (opened, {"id": 1, "v": Contained(True)}, {"id": 6}),
        (string, {"a": True}, {"a": True}),
    ):
        codec, value, costs = _codec(rows.dock(rows._TWO, "two"), types), last, []
        for level in range(1, 21):
            value = {**around, "v": Contained(value)}
            if level % 5:
                continue
            with _counting(ecn_codec.Writer) as wrote:
                bits = codec.bits(value)
            with _counting(ecn_codec.Reader) as read:
                codec.read(bits)
            costs.append((len(wrote), len(read)))
        steps = {(b[0] - a[0], b[1] - a[1]) for a, b in zip(costs, costs[1:])}
        assert len(costs) == 4 and steps == {(15, 15)}, (types, costs)
        for _ in range(60):
            value = {**around, "v": Contained(value)}
        said = _refusal(codec.bits, value)
        assert "deeper than" in said, said
    said = _refusal(
        _codec(rows.dock(rows._TWO, "two"), opened).read, rows.nested(80).replace(" ", "")
    )
    assert "deeper than" in said, said


def _bound(fn, *args) -> str:
    """The refusal of `fn` by a bound of BCIR's own."""
    try:
        got = fn(*args)
    except schema.BoundReached as refusal:
        return str(refusal)
    raise AssertionError(f"taken: {got!r}")


def test_a_bound_that_is_reached_is_an_answer_to_nothing():
    """What nests deeper than every rail has it is refused for that, wherever it stands: no other option is taken for it,
    and nothing in its place counts as absent, as another value or as octets that nobody knows."""
    itself = "Deep ::= SEQUENCE { f BOOLEAN, n Deep OPTIONAL }"
    held = f"SEQUENCE {{ {rows._ID}, v {rows._ANY} }} {itself}"
    deep = rows.chained(12, True)
    values = (
        (f"Load ::= Deep {itself}", deep),
        (f"Load ::= OCTET STRING (CONTAINING Deep) {itself}", Contained(deep)),
        (rows._CARGO.replace("INTEGER (0..65535)", "Deep") + held, {"id": 5, "v": Contained(deep)}),
    )
    parts, whole = rows.dock(rows._TWO, "two"), "Dock #ENCODINGS ::= PER-BASIC-UNALIGNED"
    cases = [(text, types, value) for text in (parts, whole) for types, value in values]
    cases.append((rows._EITHER, rows._NESTED, rows.linked(12, 1)))
    for text, types, value in cases:
        codec = _codec(text, types)
        bits = codec.bits(value)
        with _at_most(schema, "MAX_RECURSION", 8), _at_most(ecn_codec, "MAX_RECURSION", 8):
            for fn, given in ((codec.bits, value), (codec.read, bits)):
                said = _bound(fn, given)
                assert "deeper than 8 levels" in said, (types, said)
    with _at_most(schema, "MAX_RECURSION", 8), _at_most(ecn_codec, "MAX_RECURSION", 8):
        codec = _codec(rows._ONWARD)  # whose encoder reads the padding as more levels
        assert codec.bits(rows.chained(7, True)) == "1" * 8
        said = _bound(codec.bits, rows.chained(8, True))
        assert "deeper than 8 levels" in said, said


def test_what_a_pointer_can_say_is_looked_for_once():
    """An element is where its pointer can say, and a field that cannot say yet what it is told has another value until the
    next time over the message (22.2.3.2, 22.3.3.2). Both are looked for up to a bound, and not again in vain."""
    leading = (
        "ALIGNED TO ANY bit START-POINTER r ENCODER-TRANSFORMS {{ {{ INT-TO-INT decrement:{} }} }}"
    )
    parts = "n #INT (0..15), a #INT (0..15), v #Item"
    many = "#Load ::= #CONCATENATION { n #INT (0..15), l #List } #List ::= #SEQUENCE-OF { i #Item } (SIZE (0..99)) "
    many += "list {< REFERENCE:r >} #List ::= { ENCODE STRUCTURE { i item {< r >} } WITH PER-BASIC-UNALIGNED } "
    many += "load #Load ::= { ENCODE STRUCTURE { l list {< n >} } WITH PER-BASIC-UNALIGNED } "
    tried, was = [], ecn_codec._said

    def counted(*args):
        tried.append(1)
        return was(*args)

    with _at_most(ecn_codec, "MAX_LOOKED", 16), _at_most(ecn_codec, "_said", counted):
        codec = _codec(rows.row(parts, rows.pointed(leading.format(23)), "", "v item {< n >}"))
        assert codec.bits({"a": 1, "v": 9}) == "00000001" + "0" * 15 + "1001" + "0" * 5
        codec = _codec(rows.row(parts, rows.pointed(leading.format(24)), "", "v item {< n >}"))
        said = _refusal(codec.bits, {"a": 1, "v": 9})
        assert "-16 outside the constrained range 0..15" in said, said
        codec, costs = _codec(rows.dock(many + rows.pointed(leading.format(999)), "load")), []
        for elements in (1, 9, 99):
            tried.clear()
            said = _refusal(codec.bits, {"l": [9] * elements})
            assert "outside the constrained range 0..15" in said, said
            costs.append(len(tried))
        assert costs[0] == costs[1] == costs[2], costs


def test_a_field_asks_for_no_more_of_a_space_than_a_bound():
    """22.4.3.4: a field that a decoder uses says to the encoder how many units its option is to have, and no clause says
    how many are too many. What the value itself needs is taken, whatever that is."""
    most = rows._MOST.replace("USING", "DETERMINED BY field-to-be-used USING")
    syntax = f"ENCODING {{ ENCODING-SPACE {most} ENCODING positive-int }}"
    codec = _codec(rows.after("#INT (0..99)", syntax, "#INT (0..255)"))
    with _at_most(ecn_codec, "MAX_BITS", 40):
        assert codec.bits({"n": 10, "v": 5}) == "00001010" + "101".rjust(40, "0")
        for units in (11, 255):
            said = _bound(codec.bits, {"n": units, "v": 5})
            assert f"{units} units of its space" in said and "more than 40 bits" in said, said
    with _at_most(ecn_codec, "MAX_BITS", 4):
        assert codec.bits({"n": 2, "v": 99}) == "0000001001100011"


def test_what_a_message_and_a_specification_cost_has_bounds():
    """Elements that take no bits, options that are given up, structures that are put in the place of others and what the
    names of a specification stand for are counted, the elements for the whole message."""
    listed = "#Load ::= #CONCATENATION { n #INT (0..255), l #SEQUENCE-OF { #NUL } } line #CONCATENATION ::= { ENCODING-SPACE } "
    listed += "l {< REFERENCE:r >} #SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant "
    listed += "MULTIPLE OF repetitions DETERMINED BY field-to-be-set USING r } } load #Load ::= { ENCODE STRUCTURE { l { ENCODE "
    listed += "STRUCTURE { STRUCTURED WITH l {< n >} } WITH PER-BASIC-UNALIGNED } STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }"
    codec = _codec(rows.dock(listed, "load"))
    with _at_most(schema, "MAX_EMPTY_ELEMENTS", 100):  # the list takes no bits either
        value = {"n": 99, "l": [NULL] * 99}
        assert codec.bits(value) == "01100011" and codec.read("01100011") == (value, 8)
        said = _bound(codec.read, "01100100")
        assert "more than 100 list elements" in said, said
    codec = _codec(rows.options())
    with _at_most(ecn_codec, "MAX_CHOICES", 0):
        assert codec.bits(3) == "01100000"
        said = _refusal(codec.bits, 4)
        assert "options are given up for others more than 0 times" in said, said
    marked = f"load #BOOL ::= {{ {rows._MARKED} }}"
    text = rows.swapped(f"#Load ::= #CONCATENATION {{ a #BOOL, b #BOOL }} {marked}")
    for bound, enough, words in (
        ("MAX_SWAPS", 2, "structures are put in the place of others"),
        ("MAX_WALK", 4, "has more than 3 parts"),
    ):
        with _at_most(ecn_plan, bound, enough):
            assert _codec.__wrapped__(text).bits({"a": True, "b": False}) == "10110000"
        with _at_most(ecn_plan, bound, enough - 1):
            said = _refusal(_codec.__wrapped__, text)
            assert words in said and "a bound of BCIR's own" in said, (bound, said)
    text = "#Two {< #X >} ::= #CONCATENATION { a #X, b #X } #Load ::= #Two {< #BOOL >} #Next ::= #Two {< #Load >} load"
    text = rows.dock(f"{text} #Load ::= {{ ENCODE WITH PER-BASIC-UNALIGNED }}", "load")
    with _at_most(ecn_spec, "MAX_MADE", 7):  # five names, of which one has two more meanings
        assert _codec.__wrapped__(text).bits({"a": True, "b": False}) == "10000000"
    with _at_most(ecn_spec, "MAX_MADE", 6):
        said = _refusal(_codec.__wrapped__, text)
        assert "the names stand for more than 6 classes, objects and sets" in said, said


def test_a_caller_keeps_a_message_to_fewer_elements_without_bits():
    """`Bounds`: a message with more elements that take no bits than a caller lets it have is refused as one beyond the
    bound that every message has. A bound is made tighter and never wider, and it is the bound of one message."""
    listed = "#Load ::= #CONCATENATION { n #INT (0..255), l #SEQUENCE-OF { #NUL } } line #CONCATENATION ::= { ENCODING-SPACE } "
    listed += "l {< REFERENCE:r >} #SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant "
    listed += "MULTIPLE OF repetitions DETERMINED BY field-to-be-set USING r } } load #Load ::= { ENCODE STRUCTURE { l { ENCODE "
    listed += "STRUCTURE { STRUCTURED WITH l {< n >} } WITH PER-BASIC-UNALIGNED } STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }"
    codec = _codec(rows.dock(listed, "load"))
    value = {"n": 9, "l": [NULL] * 9}  # nine elements, and the list, which takes no bits either
    bits, octets = "00001001", b"\x09"
    assert codec.bits(value) == bits
    for most in (10, 11, 1 << 20, 1 << 40):
        assert codec.read(bits, ecn_codec.Bounds(most)) == (value, 8)
        assert codec.decode(octets, ecn_codec.Bounds(empty=most)) == value
    for most in (9, 1, 0, -5):
        said = _bound(codec.read, bits, ecn_codec.Bounds(most))
        assert f"more than {max(most, 0)} list elements" in said, said
        said = _bound(codec.decode, octets, ecn_codec.Bounds(most))
        assert f"more than {max(most, 0)} list elements" in said, said
        assert (
            codec.read(bits) == (value, 8) and codec.decode(octets) == value
        )  # the next message has its own bound
    assert ecn_codec.Bounds().empty == schema.MAX_EMPTY_ELEMENTS
    with _at_most(
        schema, "MAX_EMPTY_ELEMENTS", 9
    ):  # the bound that every message has is below the caller's
        said = _bound(codec.read, bits, ecn_codec.Bounds(1000))
        assert "more than 9 list elements" in said, said
    # the rails that count for themselves hold to the caller's bound within the message as well
    types = "Load ::= SEQUENCE OF SEQUENCE OF NULL"
    per = _codec("Dock #ENCODINGS ::= PER-BASIC-UNALIGNED", types)
    bits = per.bits([[NULL] * 3, [NULL] * 2, []])
    assert per.read(bits, ecn_codec.Bounds(5))[0] == [[NULL] * 3, [NULL] * 2, []]
    said = _bound(per.read, bits, ecn_codec.Bounds(4))
    assert said.startswith("PER: ") and "more than 4 list elements" in said, said
