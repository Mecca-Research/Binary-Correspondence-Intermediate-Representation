"""X.692's codecs as tables, `cgen_ecn_codec` over `bcir_ecn_codec`: all that they answer is what the oracle answers.

- **The rows** of `asn1_x692_bits`, `asn1_x692_maps` and the checksum: each value, each encoding, what is refused, and
  which of them have no tables, by the name of what they need.
- **Random specifications** (`asn1_x692_peer`) and **random types** (`asn1_x692_types`) under PER-BASIC-UNALIGNED, as
  one, part by part and mapped onto a structure, with damaged encodings of theirs, under ASan and UBSan where a compiler
  here has them.
- **What a decoder marks** (`marked`): just what nobody gave, and without it the same octets are written again.
- **The runtime's own**: an output or a scratch memory that is too small by anything, how deep a message goes, and what
  one may announce.
- **The fixtures** whose tables are in the repository, and the harness in C that has them, `test_ecn_codec.c`.

Skips where there is no C compiler, as in the quick tier. `BCIR_THOROUGH=1` takes more seeds and each bit of a row."""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from random import Random

from bcir.asn1 import cgen_ecn_codec as cgen
from bcir.asn1.cgen_ecn_codec import NotGenerated, Shapes
from bcir.asn1.codec import NULL
from bcir.asn1.ecn_codec import Codec
from bcir.asn1.ecn_plan import Planner
from bcir.asn1.generate import Budget, GenerationRefused, random_value
from bcir.asn1.schema import TEXT, as_octets
from bcir.asn1.tlv import Asn1Error
from bcir.frontends.asn1 import compile_module
from bcir.tests import asn1_x692_types
from bcir.tests import ecn_codec_fixtures as fixtures
from bcir.tests import test_asn1_ecn_checksum as checksum
from bcir.tests import test_asn1_x692_bits as bits
from bcir.tests import test_asn1_x692_sets as sets
from bcir.tests.asn1_x692_bits import _CHAR, _ENDED, _FIXED, dock, text
from bcir.tests.asn1_x692_maps import onto
from bcir.tests.asn1_x692_peer import drawn
from bcir.tests.ecn_codec_rail import (
    FORMS,
    RUNTIME,
    STATUSES,
    WARNINGS,
    Answer,
    Question,
    Rail,
    answered,
    differences,
    marked,
    specification,
    told,
)
from bcir.tests.test_gen_c import _ASAN, _SANITIZE
from bcir.toolchain import host_c_compiler

#: None in the quick tier, which hides the host's compilers, and where the package stands without the runtime.
_CC = host_c_compiler() if os.path.exists(os.path.join(RUNTIME, "bcir_ecn_codec.c")) else None
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_PER = "PER-BASIC-UNALIGNED"


class _Pair:
    """The codec of the oracle for a specification, and that whose tables are written, which has PER's constructors
    part by part."""

    def __init__(self, name: str, spec, structure: str = "#Load"):
        self.name = name
        asked = spec.structure("Yard", structure), spec.set("Yard", "Dock")
        self.oracle: Codec = Planner(spec).codec(*asked)
        self.tables: Codec = cgen.plan(spec, *asked)

    @functools.cached_property
    def shape(self):
        return Shapes().of(self.tables.whole.op)


def _missing(pair: _Pair) -> str | None:
    """Why there are no tables for a codec, without the name of the place."""
    try:
        cgen.generate({"c": pair.tables}, prefix="t_")
    except NotGenerated as refusal:
        return str(refusal).split(": ", 1)[-1]
    return None


def _hold(pairs: list[_Pair], questions: list[Question], compiler=None, flags=("-O0",)) -> Counter:
    rail = Rail([pair.tables for pair in pairs], compiler or _CC, flags)
    counts, differ = differences(rail, [pair.oracle for pair in pairs], questions)
    assert not differ, (len(differ), len(questions), pairs[differ[0][0]].name, *differ[0])
    return counts


def _asked(
    i: int, pair: _Pair, values, r: Random | None = None, times: int = 0, marks: bool = False
) -> list[Question]:
    """Each value, and its encoding to read and to write again, and `times` encodings near it. With `marks` the values
    have nothing that an encoder sets, and what a decoder marks is just that."""
    out = []
    for value in values:
        try:
            pair.shape.tree(value)
        except Asn1Error:
            continue  # the oracle takes values that the runtime has no form for, and refuses what is of no form
        out.append(Question(i, "e", value))
        verdict, said = told(pair.oracle, "e", value)
        if verdict != "OK":
            continue
        verdict, back = told(pair.oracle, "d", said)
        if marks and verdict == "OK" and back[1] == len(said):  # and none of the zeros behind it
            shape = pair.shape
            text = marked(shape.tree(value), shape.tree(back[0]), shape)
            out.append(Question(i, "d", said, text))
        out += _read(i, said, r, times)
    return out


def _read(i: int, encoding: str, r: Random | None = None, times: int = 0) -> list[Question]:
    near = [encoding]
    for _ in range(times if encoding else 0):
        at = r.randrange(len(encoding))
        ways = (
            encoding[:at],
            encoding[:at] + "10"[int(encoding[at])] + encoding[at + 1 :],
            encoding + "1" * r.randrange(1, 9),
            encoding[:at] + format(r.getrandbits(8), "08b") + encoding[at + 8 :],
        )
        near.append(r.choice(ways))
    return [Question(i, way, one) for one in near for way in "dag"]


# --- the rows --------------------------------------------------------------------------------------------------------


@functools.cache
def _rows() -> tuple[list, Counter]:
    """(row, pair) of each row of X.692's tables and of the checksum that has tables, and why the others have none."""
    kept, missing = [], Counter()
    every = [(row.clause, row, ()) for table in bits._TABLES for row in table]
    every += [(row.what, row, ("checksum",)) for row in checksum.ROWS]
    for name, row, extensions in every:
        pair = _Pair(f"{name}: {row.text}", specification(row.text, row.types, extensions))
        why = _missing(pair)
        if why is None:
            kept.append((row, pair))
        else:
            missing[why] += 1
    return kept, missing


def _values_and_bits(row) -> tuple[list, list]:
    """What a row has to be written, and what to be read beside that."""
    if hasattr(row, "octets"):
        values = [one[0] for one in (*row.octets, *row.unwritten)]
        return values, ["".join(f"{o:08b}" for o in bytes.fromhex(one[0])) for one in row.unread]
    values = [one[0] for one in (*row.bits, *row.unwritten)]
    return values, [one[0].replace(" ", "") for one in (*row.unread, *row.read)]


def test_the_rows_of_the_oracle_by_compiled_tables():
    if _CC is None:
        return
    r, questions = Random(1), []
    kept, _ = _rows()
    for i, (row, pair) in enumerate(kept):
        values, read = _values_and_bits(row)
        questions += _asked(i, pair, values, r, 3)
        for one in read:
            questions += _read(i, one)
    counts = _hold([pair for _, pair in kept], questions)
    assert counts["e", "OK"] > 700 and counts["e", "REFUSED"] > 200, counts
    assert counts["d", "OK"] > 1200 and counts["d", "REFUSED"] > 500, counts
    assert counts["e", "BOUND"] and counts["d", "BOUND"], counts


#: What the rows need that has no table, and what it says: all that is refused by name for what a specification has.
_NO_TABLES = {
    "BCIR writes no tables for open types (X.692 23.10)",
    "BCIR writes no tables for BER, DER and CER (X.692 18.2)",
    "BCIR writes no tables for the options of an encoder (X.692 17.7)",
    "BCIR writes no tables for an order that is random (X.692 22.10.4)",
    "BCIR writes no tables for PER-BASIC-ALIGNED (X.692 18.2)",
    "BCIR writes no tables for PER-CANONICAL-UNALIGNED (X.692 18.2)",
    "BCIR writes no tables for a structure that has an extension marker (X.691 19.1)",
    "BCIR writes no tables for a choice that has an extension marker (X.691 23.5)",
    "BCIR writes no tables for an enumeration that has an extension marker (X.691 14.3)",
    "BCIR writes no tables for a size that has an extension marker (X.691 20.4)",
    "BCIR writes no tables for contents by the rules after ENCODED BY (X.692 22.11.2.2)",
    "the runtime has no values of the category real",
    "the runtime has no values of the category objectidentifier",
    "the runtime has no values of the category time",
}


def test_what_the_rows_need_that_has_no_table_is_refused_by_name():
    _, missing = _rows()
    assert set(missing) == _NO_TABLES, set(missing) ^ _NO_TABLES


_BY_PER = f"Dock #ENCODINGS ::= {_PER}"
_FAR, _LONG = "1180591620717411303424", "1" * 70  # beyond 64 bits
_CHOICE = "#CHOICE { small #INT (0..63), large #INTEGER }"

#: (what is said, the set and what it needs, the type) of what else has no table: numbers and codes that are too long,
#: and what PER alone encodes.
_TOO_FAR = (
    ("no numbers beyond 64 bits, and a bound has one", _BY_PER, f"INTEGER (0..{_FAR})"),
    ("no numbers beyond 64 bits, and a bound has one", _BY_PER, f"INTEGER (-{_FAR}..0)"),
    ("no numbers beyond 64 bits, and an enumeration has one", _BY_PER, f"ENUMERATED {{ a, b({_FAR}) }}"),
    ("no numbers beyond 64 bits, and a transform has one",
     onto("#INT (0..9)", f"TRANSFORMS {{ {{ INT-TO-INT increment:{_FAR} }}, {{ INT-TO-INT decrement:{_FAR} }} }}"),
     "INTEGER (0..9)"),
    ("no numbers beyond 64 bits, and an order has one", onto("#INT (0..63)", "ORDERED VALUES"),
     "INTEGER (2..9223372036854775808)"),
    ("no numbers beyond 64 bits, and an order has one", onto("#INT (0..63)", "ORDERED VALUES"), f"INTEGER (5 | {_FAR})"),
    ("no numbers beyond 64 bits, and a value has one", onto("#INT (0..63)", f"VALUES {{ {_FAR} TO 1 }}"), "INTEGER"),
    ("no numbers beyond 64 bits, and a range has one",
     onto(_CHOICE, f"DISTRIBUTION {{ 0..{_FAR} TO small, REMAINDER TO large }}"), "INTEGER"),
    ("no order of 2**63 values or more (X.692 19.5)", onto("#INT (0..9223372036854775807)", "ORDERED VALUES"),
     "INTEGER (0..9223372036854775807)"),
    ("64 bits or characters for a transform, and 80 are needed",
     onto("#BITS (SIZE (80))", "TRANSFORMS { { INT-TO-BITS AS positive-int SIZE 80 } }"), "INTEGER (0..15)"),
    ("63 bits for what a list is of, and 64 for what it is to",
     onto("#BITS (SIZE (1))", f"TRANSFORMS {{ {{ BITS-TO-BITS SOURCE-LIST {{ '{_LONG}'B, '{'0' * 70}'B }} "
                             "RESULT-LIST { '1'B, '0'B } } }"), "BIT STRING (SIZE (70))"),
    ("the runtime has no characters of the type GeneralString",
     dock(f"load #GeneralString ::= {{ TRANSFORMS {{ {_CHAR} }} REPETITION-ENCODING {{ {_ENDED} container USING OUTER }} }}",
          "load"), "GeneralString"),
    ("BCIR writes no tables for the type REAL by PER", _BY_PER, "SEQUENCE { a REAL }"),
    ("BCIR writes no tables for the type OBJECT IDENTIFIER by PER", _BY_PER, "OBJECT IDENTIFIER"),
    ("BCIR writes no tables for the type TeletexString by PER", _BY_PER, "TeletexString"),
    ("BCIR writes no tables for the type UTCTime by PER", _BY_PER, "UTCTime"),
    ("BCIR writes no tables for named bits (X.691 16.2)", _BY_PER, "BIT STRING { a(1) }"),
    ("a DEFAULT of a type in which there is a SET OF, or named bits", _BY_PER, "SEQUENCE { a SET OF NULL DEFAULT {NULL} }"),
    ("a DEFAULT of a type in which there is a SET OF, or named bits", _BY_PER,
     "SEQUENCE { a SEQUENCE { b SEQUENCE OF BIT STRING { x(1) } } DEFAULT { b { {x} } } }"),
    ("an integer's constraint that has an extension marker (X.691 13.1)", _BY_PER, "INTEGER (0..5, ...)"),
    ("a size that has an extension marker (X.691 16.6, 17.3, 30.4)", _BY_PER, "OCTET STRING (SIZE (0..5, ...))"),
    ("a size that has an extension marker (X.691 16.6, 17.3, 30.4)", _BY_PER, "IA5String (SIZE (0..5, ...))"),
)  # fmt: skip

#: The same of strings that need no type of ASN.1.
_TOO_LONG = (
    (
        "64 bits for an element of a string",
        "#BITS",
        f"{{ BIT-TO-BITS ZERO-PATTERN bits:'0{_LONG}'B ONE-PATTERN bits:'1{_LONG}'B }}",
    ),
    (
        "64 bits for an element of a string",
        "#CHARS",
        f"{{ CHAR-TO-BITS AS mapped CHAR-LIST {{ \"a\", \"b\" }} BITS-LIST {{ '0{_LONG}'B, '1{_LONG}'B }} }}",
    ),
)


def test_what_is_too_long_for_the_runtime_is_refused_by_name():
    made = [
        (said, _Pair(said, specification(body, f"Load ::= {kind}")))
        for said, body, kind in _TOO_FAR
    ]
    made += [
        (said, _Pair(said, specification(text(cls, _FIXED, how, "(SIZE (3))"))))
        for said, cls, how in _TOO_LONG
    ]
    for said, pair in made:
        assert said in str(_missing(pair)), (said, _missing(pair))
    two = "{ CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"b\" } BITS-LIST { '0'B, '1'B } }"
    codes = _Pair("codes", specification(text("#CHARS", _FIXED, two, "(SIZE (3))")))
    bitmap = _Pair(
        "bitmap", specification(_BY_PER, "Load ::= SEQUENCE { a NULL OPTIONAL, b NULL }")
    )
    assert _missing(codes) is None and _missing(bitmap) is None
    for name, most, pair, said in (
        ("MAX_CODES", 1, codes, "BCIR writes no tables of more than 1 codes"),
        (
            "MAX_BITMAP",
            1,
            bitmap,
            "BCIR writes no tables for a bitmap in more than 1 components (X.691 19.3)",
        ),
    ):
        with bits._at_most(cgen, name, most):
            assert _missing(pair) == said, _missing(pair)


def test_a_value_of_no_form_that_the_runtime_has_is_none():
    shape = _Pair(
        "", specification(_BY_PER, "Load ::= SEQUENCE { a INTEGER, b CHOICE { c NULL } }")
    ).shape
    shape.tree({"a": 1, "b": ("c", NULL)})
    for value, said in (
        ({"a": 1.5, "b": ("c", NULL)}, "no form for a value of the type float"),
        ({"a": int(_FAR), "b": ("c", NULL)}, "no numbers beyond 64 bits, and a value has one"),
        ({"a": 1, "b": ("c", NULL), "z": 1}, "no components but those of the structure"),
    ):
        try:
            shape.tree(value)
        except NotGenerated as refusal:
            assert said in str(refusal), refusal
        else:
            raise AssertionError(value)


def test_the_names_of_what_is_generated():
    codec = _Pair("", specification(_BY_PER, "Load ::= NULL")).tables
    made = cgen.generate({"one": codec, "an-other": codec}, prefix="net_")
    assert made.entry_points == ("net_one", "net_an_other"), made.entry_points
    assert made.header_name == "net_codec.h" and made.links == ("bcir_ecn_codec.c",)
    assert cgen.generate({"one": codec, "an-other": codec}, prefix="net_") == made
    for codecs, prefix in (
        ({"one": codec}, "9_"),
        ({"one": codec}, "a b"),
        ({"a-b": codec, "a_b": codec}, "net_"),
    ):
        try:
            cgen.generate(codecs, prefix=prefix)
        except ValueError:
            continue
        raise AssertionError((list(codecs), prefix))


# --- random specifications -------------------------------------------------------------------------------------------


def _drawn(seeds, depth: int = 2, values: int = 4, times: int = 6) -> tuple[list, list]:
    """Random specifications, each with some values of its own, their encodings and damaged ones."""
    pairs, questions = [], []
    for i, seed in enumerate(seeds):
        r = Random(seed)
        text, value = drawn(r, depth)
        pairs.append(_Pair(f"seed {seed}: {text}", specification(text)))
        assert _missing(pairs[-1]) is None, (pairs[-1].name, _missing(pairs[-1]))
        given = [value()[0] for _ in range(values)]
        questions += _asked(i, pairs[-1], given, r, times, marks=True)
    return pairs, questions


def _some(few: int, many: int, first: int = 0) -> range:
    return range(first, first + (many if _THOROUGH else few))


def test_random_specifications_by_compiled_tables():
    if _CC is None:
        return
    pairs, questions = _drawn(_some(60, 1200, 5000))
    counts = _hold(pairs, questions)
    assert min(counts["e", "OK"], counts["d", "OK"], counts["d", "REFUSED"]) > 200, counts


def test_deeper_ones_and_damaged_bits_of_theirs_under_sanitizers():
    if _CC is None or not _ASAN:
        return
    pairs, questions = _drawn(_some(24, 400, 9000), 4, times=10)
    counts = _hold(pairs, questions, _ASAN.compiler(), _SANITIZE)
    assert min(counts["e", "OK"], counts["d", "OK"], counts["d", "REFUSED"]) > 90, counts


# --- random types ----------------------------------------------------------------------------------------------------


def _typed(seed: int):
    """The specifications that have a random type encoded: as one, part by part, and mapped onto a structure that is
    written like it; and some values of the type."""
    r = Random(seed)
    types = asn1_x692_types.drawn(r)
    kind = _harbour(types).module.types["Load"]
    values = []
    for length, items in ((4, 2), (30, 3), (200, 5), (20, 1)):
        budget = Budget(length=length, bits=9 * length, depth=4, items=items)
        value = random_value(kind, r, budget=budget, octets=None)
        values.append(as_octets(kind, value, TEXT))
    texts = [f"Dock #ENCODINGS ::= {_PER}", sets._parted(_PER)]
    mapped = sets._mapped_alike(_harbour(types), "Load", set())
    for own in (_PER, f"{{ flag }} COMPLETED BY {_PER}") if mapped else ():
        more = f"In #ENCODINGS ::= {own} Dock #ENCODINGS ::= {{ mapped }} COMPLETED BY {_PER}"
        texts.append(f"{mapped} {sets._SAME} {more}")
    pairs = [_Pair(f"seed {seed}: {text} {types}", specification(text, types)) for text in texts]
    return r, pairs, values


def _harbour(types: str):
    return compile_module(f"Harbour DEFINITIONS AUTOMATIC TAGS ::= BEGIN {types} END")


def test_random_types_by_compiled_tables():
    if _CC is None:
        return
    pairs, questions = [], []
    for seed in _some(30, 500):
        r, some, values = _typed(seed)
        for pair in some:
            assert _missing(pair) is None, (pair.name, _missing(pair))
            questions += _asked(len(pairs), pair, values, r, 5, marks=True)
            pairs.append(pair)
    counts = _hold(pairs, questions)
    assert min(counts["e", "OK"], counts["d", "OK"], counts["d", "REFUSED"]) > 150, counts


# --- what is the runtime's own ---------------------------------------------------------------------------------------


def _few() -> tuple[list, list]:
    """Some of the rows and some random specifications, each with a value to write, its encoding, and one near it."""
    pairs, questions = _drawn(_some(12, 60, 7000), 3, values=1, times=1)
    for row, pair in _rows()[0][:: 3 if _THOROUGH else 12]:
        questions += _asked(len(pairs), pair, _values_and_bits(row)[0][:2], Random(2), 1)
        pairs.append(pair)
    return pairs, questions


def test_room_that_is_too_small_is_said_and_no_other_answer_given():
    """With fewer octets for the encoding, how many bits it has; with less scratch memory than some least size, that.
    The memory for both is of just that size, under a sanitizer where there is one."""
    if _CC is None:
        return
    pairs, questions = _few()
    how = (_ASAN.compiler(), _SANITIZE) if _ASAN else (_CC, ("-O0",))
    rail = Rail([pair.tables for pair in pairs], *how)
    full = rail.ask(questions)
    short, wanted = [], []
    for question, got in zip(questions, full):
        if question.way != "d" and got.status == "OK":
            octets = len(got.body) // 2
            for capacity in {0, 1, octets // 2, octets - 1, octets} - {-1}:
                short.append(question._replace(capacity=capacity))
                wanted.append(got if capacity >= octets else ("CAPACITY", got.bits))
    for question, got, said in zip(short, rail.ask(short), wanted):
        assert got[: len(said)] == said, (pairs[question.codec].name, question, got, said)
    assert len(short) > 100, len(short)
    low, high = [0] * len(questions), [1 << 22] * len(questions)
    while any(b - a > 8 for a, b in zip(low, high)):
        tried = [(a + b) // 16 * 8 for a, b in zip(low, high)]
        for i, got in enumerate(
            rail.ask([q._replace(scratch=t) for q, t in zip(questions, tried)])
        ):
            assert got.status == "SCRATCH" or got == full[i], (questions[i], tried[i], got, full[i])
            if got.status == "SCRATCH":
                low[i] = tried[i]
            else:
                high[i] = tried[i]
    r = Random(3)
    less = [
        q._replace(scratch=r.randrange(a + 8)) for q, a in zip(questions, low) for _ in "abcdef"
    ]
    for question, got in zip(less, rail.ask(less)):
        assert got.status == "SCRATCH", (pairs[question.codec].name, question, got)


#: Types that stand within themselves, what is a level around a value, the innermost value, and the bits of both by PER.
#: The last one has two structures on each level, more than the interpreter has room for part by part.
_WITHIN = (
    ("Load ::= SEQUENCE { n Load OPTIONAL }", lambda n: {"n": n}, {}, "1", "0"),
    ("Load ::= CHOICE { n Load, b BOOLEAN }", lambda n: ("n", n), ("b", True), "0", "11"),
    ("Load ::= SEQUENCE (SIZE (0..1)) OF Load", lambda n: [n], [], "1", "0"),
    (
        "Load ::= SEQUENCE { b BOOLEAN, n Two OPTIONAL } Two ::= SET { m Load }",
        lambda n: {"b": True, "n": {"m": n}},
        {"b": False},
        "11",
        "00",
    ),
)


def test_a_message_goes_as_deep_as_the_oracle_lets_it():
    """64 levels within one another are taken and written, and 65 are not, however the type is encoded."""
    if _CC is None:
        return
    pairs, questions = [], []
    for types, around, value, more, last in _WITHIN:
        for objects in (f"Dock #ENCODINGS ::= {_PER}", sets._parted(_PER)):
            if "Two" in types and pairs[-1].name == types:
                continue
            deep = value
            for level in range(1, 67):
                deep = around(deep)
                if level in (1, 33) or level > 62:
                    questions.append(Question(len(pairs), "e", deep))
                    questions += _read(len(pairs), more * level + last)
            pairs.append(_Pair(types, specification(objects, types)))
    counts = _hold(pairs, questions)
    each = {"OK": 4 * len(pairs), "BOUND": 2 * len(pairs)}
    assert counts == {(way, said): many for way in "edag" for said, many in each.items()}, counts


def test_what_a_message_announces_costs_what_the_header_says():
    """Elements without bits are counted for the whole message, and stand in the scratch memory."""
    if _CC is None:
        return
    types = "Load ::= SEQUENCE OF SEQUENCE OF NULL"
    pair = _Pair(types, specification(f"Dock #ENCODINGS ::= {_PER}", types))
    block, end = "11000100", "00000000"  # 64K elements, and none
    said = (
        "00000010" + (block * 8 + end) * 2 + end
    )  # two lists of 2**19, with a third one behind them
    rail = Rail([pair.tables], _CC, ("-O1",))
    got = rail.ask(
        [
            Question(0, "d", said, scratch=1 << 27),
            Question(
                0, "d", said.replace("00000010", "00000011", 1)[:-8] + "00000001", scratch=1 << 27
            ),
            Question(0, "d", said, scratch=1 << 20),
        ]
    )
    assert [one.status for one in got] == ["OK", "BOUND", "SCRATCH"], [one[:2] for one in got]


# --- the fixtures ----------------------------------------------------------------------------------------------------


def test_the_files_of_the_fixtures_are_as_they_would_be_written():
    if not os.path.exists(RUNTIME):
        return  # the package without the runtime
    assert not fixtures.stale(), "python3 -m bcir.tests.ecn_codec_fixtures --write"


#: What of the header no table has a word for: what the functions answer, what they are asked, and what is there unless
#: something else is said.
_NOT_IN_TABLES = {
    "CODEC_H",
    *STATUSES,
    "BY_DEFAULT",
    "SET_BY_ENCODER",
    "CHOSEN",
    "NO_REVERSAL",
    "BOTH_SIDES",
}


def test_the_fixtures_have_all_that_a_table_can_have():
    """Each word of the header, and each member that a table of the rows gives a value."""
    if not os.path.exists(RUNTIME):
        return
    source = fixtures.files()[f"{fixtures.PREFIX}codec.c"]
    words = set(re.findall(r"\bBCIR_ECN_(\w+)", _header()))
    used = set(re.findall(r"\bBCIR_ECN_(\w+)", source))
    assert words - used == _NOT_IN_TABLES, (words - used) ^ _NOT_IN_TABLES
    rows = {f"c{i}": pair.tables for i, (_, pair) in enumerate(_rows()[0])}
    member = re.compile(r"\.(\w+) = ")
    more = {*member.findall(cgen.generate(rows, prefix="t_").source)} - {*member.findall(source)}
    assert not more, more


def _harness(compiler: str, flags: tuple[str, ...]) -> list[str]:
    """What the harness says, and its answers to all that is near the encodings that it has."""
    sources = ("test_ecn_codec.c", f"{fixtures.PREFIX}codec.c", "bcir_ecn_codec.c")
    with tempfile.TemporaryDirectory(prefix="bcir-ecn-") as place:
        program = os.path.join(place, "test_ecn_codec")
        command = [compiler, "-std=c11", *WARNINGS, *flags, f"-I{RUNTIME}", "-o", program]
        command += [os.path.join(RUNTIME, one) for one in sources]
        done = subprocess.run(command, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[:4000]
        said = []
        for arguments in ([], ["--answers"]):
            done = subprocess.run(
                [program, *arguments], capture_output=True, text=True, timeout=900
            )
            assert done.returncode == 0 and not done.stderr, done.stderr[:4000]
            said += done.stdout.splitlines()
    return said


def test_the_harness_in_c_says_that_all_holds_and_answers_as_the_oracle():
    """Each encoding of the fixtures cut at each octet, and with each one bit turned."""
    if _CC is None:
        return
    ok, *lines = _harness(_CC, ("-O0",))
    assert ok == "test_ecn_codec: OK", ok
    if _ASAN:
        assert _harness(_ASAN.compiler(), _SANITIZE) == [ok, *lines]
    codecs = fixtures.codecs()
    shapes = {name: Shapes().of(tables.whole.op) for name, (_, tables) in codecs.items()}
    counts = Counter()
    for line in lines:
        name, octets, status, used, body = line.split(" ", 4)
        question = Question(0, "d", "".join(f"{o:08b}" for o in bytes.fromhex(octets)))
        got = Answer(STATUSES[int(status)], int(used), body, "", "")
        fine, said = answered(shapes[name], codecs[name][0], question, got)
        assert fine, (line, said)
        counts[got.status] += 1
    assert counts["OK"] > 500 and counts["REFUSED"] > 800, counts


# --- the header and the text -----------------------------------------------------------------------------------------


def _header() -> str:
    """The header without its comments."""
    with open(os.path.join(RUNTIME, "bcir_ecn_codec.h"), encoding="utf-8") as file:
        return re.sub(r"/\*.*?\*/", "", file.read(), flags=re.S)


def test_the_generator_knows_the_numbers_and_the_widths_of_the_header():
    if not os.path.exists(RUNTIME):
        return  # the package without the runtime
    header = _header()
    for names, first in ((FORMS, "NOTHING"), (STATUSES, "OK")):
        body = header.split(f"BCIR_ECN_{first} = 0", 1)[1].split("}", 1)[0]
        found = {name: int(number) for name, number in re.findall(r"BCIR_ECN_(\w+) = (\d+)", body)}
        assert found == {name: i for i, name in enumerate(names) if i}, found
    found = {}
    for name, body in re.findall(r"struct bcir_ecn_(\w+) \{(.*?)\n\}", header, re.S):
        for width, members in re.findall(r"\buint(8|16|32)_t ([\w, ]+);", body):
            found |= {f"{name}.{member}": int(width) for member in members.split(", ")}
    assert found == cgen._BITS, set(found.items()) ^ set(cgen._BITS.items())


def _compilers() -> list[str]:
    beside = os.path.join(os.environ.get("LLVM_BIN", ""), "clang")
    names = ("gcc", "clang", *((beside,) if os.path.isabs(beside) else ()))
    return [one for one in names if shutil.which(one)]


def test_no_compiler_has_a_word_to_say_about_the_tables_or_the_runtime():
    if _CC is None:
        return
    rows = [pair.tables for _, pair in _rows()[0]]
    for compiler in _compilers():
        for standard in ("-std=c11", "-std=c2x")[: 2 if _THOROUGH else 1]:
            Rail(rows, compiler, (standard, "-O2", "-Wcast-qual", "-Wmissing-prototypes"))
