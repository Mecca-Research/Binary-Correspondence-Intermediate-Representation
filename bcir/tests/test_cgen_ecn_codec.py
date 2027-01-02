"""X.692's codecs as tables, `cgen_ecn_codec` over `bcir_ecn_codec`: all that they answer is what the oracle answers.

- **The rows** of `asn1_x692_bits`, `asn1_x692_maps` and the checksum: each value, each encoding, what is refused, and
  which of them have no tables, by the name of what they need.
- **Rows of its own** (`cgen_ecn_codec_rows`), for what those do not ask of tables, with all encodings of few bits; and
  the numbers beyond 64 bits, which the runtime has none of.
- **The four sets of PER**: each of those rows that names PER-BASIC-UNALIGNED by each of the three others; what the
  ALIGNED variant fills up to an octet, behind a bit; what CANONICAL-PER leaves no choice of, a DEFAULT and the order
  of a SET OF, said when the oracle says it; and what the oracle does not plan.
- **Random specifications** (`asn1_x692_peer`) and **random types** (`asn1_x692_types`) under each set of PER, as one,
  part by part and mapped onto a structure, with damaged encodings of theirs, under ASan and UBSan where a compiler
  here has them.
- **What a decoder marks** (`marked`): just what nobody gave, and without it the same octets are written again.
- **The runtime's own**: an output or a scratch memory that is too small by anything, how deep a message goes, and what
  one may announce.
- **The fixtures** whose tables are in the repository, and the harness in C that has them, `test_ecn_codec.c`.

Skips where there is no C compiler, as in the quick tier. `BCIR_THOROUGH=1` takes more seeds and each bit of a row."""

from __future__ import annotations

import functools
import importlib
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
from bcir.asn1.ecn_builtin import PER, PerChoice, PerList, PerParts
from bcir.asn1.ecn_codec import Codec
from bcir.asn1.ecn_defined import MAX_BITS
from bcir.asn1.ecn_plan import Planner
from bcir.asn1.ecn_transforms import Step
from bcir.asn1.generate import Budget, GenerationRefused, random_value
from bcir.asn1 import per
from bcir.asn1.schema import (
    TEXT,
    Choice,
    Contained,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    as_octets,
    holds_default,
    resolve,
)
from bcir.asn1.tlv import Asn1Error
from bcir.frontends.asn1 import compile_module
from bcir.tests import asn1_x692_types
from bcir.tests import cgen_ecn_codec_rows as own_rows
from bcir.tests import ecn_codec_fixtures as fixtures
from bcir.tests import test_asn1_ecn_checksum as checksum
from bcir.tests import test_asn1_x692_bits as bits
from bcir.tests import test_asn1_x692_sets as sets
from bcir.tests.asn1_x692_bits import _CHAR, _ENDED, _FIXED, after, dock, text
from bcir.tests.asn1_x692_maps import _ALONE, onto
from bcir.tests.asn1_x692_peer import drawn
from bcir.tests.ecn_codec_rail import (
    FORMS,
    RUNTIME,
    STATUSES,
    TOLD,
    WARNINGS,
    Answer,
    Question,
    Rail,
    answered,
    contents_as_one,
    differences,
    marked,
    specification,
    told,
)
from bcir.tests.test_gen_c import _ASAN, _SANITIZE
from bcir.toolchain import build_units, host_c_compiler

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


def _hold(
    pairs: list[_Pair], questions: list[Question], compiler=None, flags=("-O0",), damaged=False
) -> Counter:
    rail = Rail([pair.tables for pair in pairs], compiler or _CC, flags)
    counts, differ = differences(rail, [pair.oracle for pair in pairs], questions, damaged)
    assert not differ, (len(differ), len(questions), pairs[differ[0][0]].name, *differ[0])
    return counts


def _asked(
    i: int,
    pair: _Pair,
    values,
    r: Random | None = None,
    times: int = 0,
    marks: bool = False,
    sent=lambda value: value,
) -> list[Question]:
    """Each value, and its encoding to read and to write again, and `times` encodings near it. With `marks` the values
    have nothing that an encoder sets, and what a decoder marks is just that: what nobody gave, and what `sent` says
    that an encoder leaves out of what it is given."""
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
            text = marked(shape.tree(sent(value)), shape.tree(back[0]), shape)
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
    counts = _hold([pair for _, pair in kept], questions, *_watched())
    assert counts["e", "OK"] > 700 and counts["e", "REFUSED"] > 200, counts
    assert counts["d", "OK"] > 1200 and counts["d", "REFUSED"] > 500, counts
    assert counts["e", "BOUND"] and counts["d", "BOUND"], counts


@functools.cache
def _own(name: str) -> tuple[list[_Pair], list[Question]]:
    """What a table of `cgen_ecn_codec_rows` asks: its values, their encodings and some near them, the bits that it has,
    and of the encodings of up to nine bits, as many bits as one of its values has, all or some."""
    pairs, questions, r = [], [], Random(11)
    for i, row in enumerate(own_rows.EVERY[name]):
        pair = _Pair(row.what, specification(row.text, row.types, row.extensions))
        assert _missing(pair) is None, (row.what, _missing(pair))
        asked = _asked(i, pair, row.values, r, 9 if _THOROUGH else 2)
        lengths = {len(one.given) for one in asked if one.way == "d"}
        assert row.none == (not lengths), row.what
        for one in row.read:
            asked += _read(i, one.replace(" ", ""))
        for length in sorted(one for one in lengths if 0 < one < 10):
            every = range(1 << length)
            for number in every if _THOROUGH or length < 4 else r.sample(every, 10):
                asked += _read(i, format(number, f"0{length}b"))
        pairs.append(pair)
        questions += [one._replace(scratch=row.scratch) for one in asked]
    return pairs, questions


def _watched() -> tuple:
    """A compiler with sanitizers, where there is one."""
    return (_ASAN.compiler(), _SANITIZE) if _ASAN else (_CC, ("-O0",))


def _hold_own(name: str) -> None:
    if _CC is None:
        return
    counts = _hold(*_own(name), *_watched())
    assert min(counts[way, said] for way in "edag" for said in ("OK", "REFUSED")) > 4, counts


def _hold_under(by: str) -> None:
    """Each row that names PER-BASIC-UNALIGNED, by another set of PER."""
    if _CC is None:
        return
    counts: Counter = Counter()
    for name in own_rows.UNDER[by]:
        counts += _hold(*_own(name), *_watched())
    assert min(counts[way, said] for way in "edag" for said in ("OK", "REFUSED")) > 400, counts


def test_what_per_writes_itself_by_compiled_tables():
    _hold_own("by PER")


def test_what_the_aligned_variant_aligns_by_compiled_tables():
    _hold_own("aligned")


def test_what_canonical_per_leaves_no_choice_of_by_compiled_tables():
    _hold_own("canonical")


def test_each_row_by_per_basic_aligned():
    _hold_under("PER-BASIC-ALIGNED")


def test_each_row_by_per_canonical_aligned():
    _hold_under("PER-CANONICAL-ALIGNED")


def test_each_row_by_per_canonical_unaligned():
    _hold_under("PER-CANONICAL-UNALIGNED")


def test_transforms_by_compiled_tables():
    _hold_own("by steps")


def test_values_that_others_stand_for_by_compiled_tables():
    _hold_own("mapped")


def test_what_tells_something_by_compiled_tables():
    _hold_own("telling")


def test_strings_and_lists_by_compiled_tables():
    _hold_own("strings")


def test_places_by_compiled_tables():
    _hold_own("places")


def test_spaces_by_compiled_tables():
    _hold_own("spaces")


def test_what_is_read_back_by_compiled_tables():
    _hold_own("read back")


def test_a_number_beyond_64_bits_is_said_to_be_one_and_the_one_before_it_taken():
    if _CC is None:
        return
    pairs, asked = [], []
    for i, row in enumerate(own_rows.FAR):
        pairs.append(_Pair(str(row), specification(row.text, row.types)))
        asked.append((Question(i, row.way, row.beyond), "RANGE"))
        if row.next_to is not None:
            asked.append((Question(i, row.way, row.next_to), "OK"))
    rail = Rail([pair.tables for pair in pairs], *_watched())
    for (question, status), got in zip(asked, rail.ask([one for one, _ in asked])):
        i = question.codec
        assert got.status == status, (pairs[i].name, question, got)
        if status == "OK":
            fine, said = answered(rail.shapes[i], pairs[i].oracle, question, got)
            assert fine, (pairs[i].name, question, got, said)


#: What the rows need that has no table, and what it says: all that is refused by name for what a specification has.
_NO_TABLES = {
    "BCIR writes no tables for open types (X.692 23.10)",
    "BCIR writes no tables for BER, DER and CER (X.692 18.2)",
    "BCIR writes no tables for the options of an encoder (X.692 17.7)",
    "BCIR writes no tables for an order that is random (X.692 22.10.4)",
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
    ("the runtime maps integers to 64 bits at most", onto("#BITS", f"TO BITS {{ 0 TO '{_LONG}'B }}", _ALONE, encoded="alone"),
     "INTEGER (0..5)"),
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
    ("a DEFAULT of a type in which there is a SET OF, or named bits", _BY_PER,
     "SEQUENCE { a CHOICE { b INTEGER, c SET OF NULL } DEFAULT b : 1 }"),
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
        ("MAX_CODES", 2, codes, None),
        ("MAX_CODES", 1, codes, "BCIR writes no tables of more than 1 codes"),
        ("MAX_BITMAP", 2, bitmap, None),
        (
            "MAX_BITMAP",
            1,
            bitmap,
            "BCIR writes no tables for a bitmap in more than 1 components (X.691 19.3)",
        ),
    ):
        with bits._at_most(cgen, name, most):
            assert _missing(pair) == said, (name, most, _missing(pair))


def test_the_text_of_a_table():
    """What no specification brings about: other characters in a name than those of a name, a number too wide for its
    member, and a list of character strings within a list of transforms (X.692 24.7.5)."""
    assert cgen._quoted('#a"b\\c?\n~\u00e9') == '"#a\\042b\\134c\\077\\012~\\303\\251"'
    assert (
        cgen._struct("bits", octets="o", size=(1 << 32) - 1)
        == "{.octets = o, .size = INT64_C(4294967295)}"
    )
    step = Step("int-to-chars", each=True)
    for fn, said in (
        (
            lambda: cgen._struct("bits", size=1 << 32),
            "has 32 bits for `size` of a bits, and 4294967296 stands here",
        ),
        (
            lambda: cgen._Tables._step(None, step, True, "#A"),
            "#A: the runtime has no composites of character strings",
        ),
    ):
        try:
            fn()
        except NotGenerated as refusal:
            assert said in str(refusal), refusal
        else:
            raise AssertionError(said)


def test_what_is_kept_of_an_element_is_said_of_all_that_it_stands_in():
    """A field that something is told has a place among what the runtime keeps, and so has each structure around it."""
    said = "a field in a structure that is absent and tells a size, set"
    row = next(row for row in own_rows.TELLING if row.what == said)
    made = cgen.generate({"c": _Pair(said, specification(row.text)).tables}, prefix="t_").source
    ops = re.findall(r"^\{\.kind = ([^\"]*)\.name = \"([^\"]+)\"", made, re.M)
    kept = [name for members, name in ops if ".noted = 1" in members]
    assert kept == ["#Load", "#Load.a", "#Load.s", "#Load.s.n"] and len(ops) == 6, ops


def test_a_value_of_no_form_that_the_runtime_has_is_none():
    shape = _Pair(
        "", specification(_BY_PER, "Load ::= SEQUENCE { a INTEGER, b CHOICE { c NULL } }")
    ).shape
    for number in (1, -1 << 63, (1 << 63) - 1):
        assert shape.tree({"a": number, "b": ("c", NULL)}).content[0].content == number
    for value, said in (
        ({"a": 1.5, "b": ("c", NULL)}, "no form for a value of the type float"),
        ({"a": {}, "b": ("c", NULL)}, "no form for a value of the type dict"),
        (("a", 1), "no form for a value of the type tuple"),
        ({"a": 1, "b": ("d", NULL)}, "no form for a value of the type tuple"),
        ({"a": int(_FAR), "b": ("c", NULL)}, "no numbers beyond 64 bits, and a value has one"),
        ({"a": 1 << 63}, "no numbers beyond 64 bits, and a value has one"),
        ({"a": (-1 << 63) - 1}, "no numbers beyond 64 bits, and a value has one"),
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
    # what a component is called may be the name of another codec, of one of its components or of a table
    first = "Load ::= SEQUENCE { op NULL, member-1 BOOLEAN, b SEQUENCE { c NULL, d NULL } }"
    second = "Load ::= SEQUENCE { c NULL, d NULL }"
    both = {
        name: _Pair("", specification(_BY_PER, types)).tables
        for name, types in (("a", first), ("a-b", second))
    }
    made = cgen.generate(both, prefix="t_")
    numbers = " ".join(re.findall(r"enum \{(.*?)\};", made.header, re.S))
    names = re.findall(r"(\w+) = \d+", numbers)
    assert names == "t_a_op t_a_member_1 t_a_b_ t_a_b_c t_a_b_d t_a_b_c_ t_a_b_d_".split(), names
    tables = {*re.findall(r"^static const \w+ (\w+)", made.source, re.M)}
    assert tables > {"t_a_op_", "t_a_member_1_"} and not tables & {*names, *made.entry_points}, (
        tables
    )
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
    counts = _hold(pairs, questions, damaged=True)
    assert min(counts["e", "OK"], counts["d", "OK"], counts["d", "REFUSED"]) > 200, counts


def test_deeper_ones_and_damaged_bits_of_theirs_under_sanitizers():
    if _CC is None or not _ASAN:
        return
    pairs, questions = _drawn(_some(24, 400, 9000), 4, times=10)
    counts = _hold(pairs, questions, _ASAN.compiler(), _SANITIZE, damaged=True)
    assert min(counts["e", "OK"], counts["d", "OK"], counts["d", "REFUSED"]) > 90, counts


# --- random types ----------------------------------------------------------------------------------------------------


def _as_sent(kind, value, canonical: bool):
    """A value without the components that PER leaves out at their DEFAULT, which a decoder marks: each of them by
    CANONICAL-PER, and those of a simple type by BASIC-PER (X.691 19.5)."""
    kind = resolve(kind)
    if isinstance(kind, (Sequence, Set)) and isinstance(value, dict):
        out = {}
        for part in kind.components:
            if part.name not in value:
                continue
            left_out = part.has_default and (canonical or not per._is_composite(part.type))
            if not (left_out and holds_default(part, value[part.name], TEXT)):
                out[part.name] = _as_sent(part.type, value[part.name], canonical)
        return out
    if isinstance(kind, (SequenceOf, SetOf)) and isinstance(value, list):
        return [_as_sent(kind.element, one, canonical) for one in value]
    if isinstance(kind, Choice) and isinstance(value, tuple):
        inner = next(one.type for one in kind.alternatives if one.name == value[0])
        return value[0], _as_sent(inner, value[1], canonical)
    return value


def _typed(seed: int, by: str = _PER, defaults: bool = False):
    """The specifications that have a random type encoded by a set of PER: as one, part by part, and mapped onto a
    structure that is written like it; some values of the type; and the type. What the oracle does not plan has no
    tables either, and the same words say so."""
    r = Random(seed)
    types = asn1_x692_types.drawn(r, defaults)
    kind = _harbour(types).module.types["Load"]
    values = []
    for length, items in ((4, 2), (30, 3), (200, 5), (20, 1)):
        budget = Budget(length=length, bits=9 * length, depth=4, items=items)
        value = random_value(kind, r, budget=budget, octets=None)
        values.append(as_octets(kind, value, TEXT))
    texts = [f"Dock #ENCODINGS ::= {by}", sets._parted(by)]
    mapped = sets._mapped_alike(_harbour(types), "Load", set())
    for own in (by, f"{{ flag }} COMPLETED BY {by}") if mapped else ():
        more = f"In #ENCODINGS ::= {own} Dock #ENCODINGS ::= {{ mapped }} COMPLETED BY {by}"
        texts.append(f"{mapped} {sets._SAME} {more}")
    pairs = []
    for objects in texts:
        spec = specification(objects, types)
        said = _unplanned(spec)
        if said is None:
            pairs.append(_Pair(f"seed {seed}: {objects} {types}", spec))
        else:
            assert "CANONICAL" in by and "elements of a #SET-OF" in said, (seed, objects, said)
    return r, pairs, values, kind


def _unplanned(spec, structure: str = "#Load") -> str | None:
    """What the oracle says of a specification that it does not plan, which is what is said of its tables; None of one
    that it plans."""
    asked = spec.structure("Yard", structure), spec.set("Yard", "Dock")
    try:
        Planner(spec).codec(*asked)
    except Asn1Error as refusal:
        try:
            cgen.plan(spec, *asked)
        except Asn1Error as mine:
            assert str(mine) == str(refusal), (str(mine), str(refusal))
            return str(refusal)
        raise AssertionError(f"tables are planned for what the oracle refuses: {refusal}") from None
    return None


def _harbour(types: str):
    return compile_module(f"Harbour DEFINITIONS AUTOMATIC TAGS ::= BEGIN {types} END")


def test_random_types_by_compiled_tables():
    if _CC is None:
        return
    pairs, questions = [], []
    for seed in _some(30, 500):
        r, some, values, _ = _typed(seed)
        for pair in some:
            assert _missing(pair) is None, (pair.name, _missing(pair))
            asked = _asked(len(pairs), pair, values, r, 5, marks=True)
            questions += [one._replace(scratch=1 << 22) for one in asked]  # elements without bits
            pairs.append(pair)
    counts = _hold(pairs, questions, damaged=True)
    assert min(counts["e", "OK"], counts["d", "OK"], counts["d", "REFUSED"]) > 150, counts


def test_random_types_by_each_set_of_per():
    """The other three sets, and each of the four with components that have a DEFAULT."""
    if _CC is None:
        return
    for by, defaults in (
        *((by, False) for by in own_rows.OTHERS),
        *((by, True) for by in (_PER, *own_rows.OTHERS)),
    ):
        pairs, questions = [], []
        for seed in _some(16, 300, 100):
            r, some, values, kind = _typed(seed, by, defaults)
            for pair in some:
                assert _missing(pair) is None, (pair.name, _missing(pair))
                sent = functools.partial(_as_sent, kind, canonical="CANONICAL" in by)
                asked = _asked(len(pairs), pair, values, r, 5, marks=True, sent=sent)
                questions += [one._replace(scratch=1 << 22) for one in asked]
                pairs.append(pair)
        counts = _hold(pairs, questions, damaged=True)
        assert min(counts["e", "OK"], counts["d", "OK"], counts["d", "REFUSED"]) > 100, (by, counts)


def test_a_set_in_order_is_told_in_the_order_of_its_elements_encodings():
    """What a decoder marks in the elements of a set it says of them as they were read, whatever order they were given
    in: of a set, of one that the elements of a list stand for, and of one that a string contains."""
    if _CC is None:
        return
    pair = "Pair ::= SEQUENCE { x INTEGER (0..3) DEFAULT 1, y INTEGER (0..7) }"
    some = [{"y": 5}, {"x": 2, "y": 0}, {"y": 1}, {"x": 0, "y": 7}, {"y": 0}]
    pairs, questions, r = [], [], Random(5)
    for by in own_rows.OTHERS[1:]:
        mapped = dock(
            "load #Load ::= { USE #Other MAPPING FIELDS WITH In } #Other ::= #SET-OF { #SEQUENCE { v #Pair } } "
            f"In #ENCODINGS ::= {by}",
            "load",
            f" COMPLETED BY {by}",
        )
        for objects, types, values in (
            (f"Dock #ENCODINGS ::= {by}", f"Load ::= SET OF Pair {pair}", (some, some[::-1])),
            (mapped, f"Load ::= SET OF v Pair {pair}", (some, some[::-1])),
            (
                f"Dock #ENCODINGS ::= {by}",
                f"Load ::= OCTET STRING (CONTAINING SET OF Pair) {pair}",
                (Contained(some), Contained(some[::-1])),
            ),
        ):
            made = _Pair(f"{by}: {types}", specification(objects, types))
            assert _missing(made) is None, (made.name, _missing(made))
            questions += _asked(len(pairs), made, values, r, 3, marks=True)
            pairs.append(made)
    counts = _hold(pairs, questions)
    assert counts["d", "OK"] >= 2 * len(pairs), counts


def test_a_set_in_order_where_another_object_has_its_elements_is_not_planned():
    """X.691 22.1: the oracle has no encoding for it, and says so of the tables' plan as of its own."""
    for said, objects, types in own_rows.UNORDERED:
        refusal = _unplanned(specification(objects, types))
        assert refusal is not None and said in refusal, (objects, types, refusal)


def _constructors(op, found: dict) -> dict:
    """The constructors of PER in a plan, by their names."""
    waiting, seen = [op], set()
    for one in waiting:
        if id(one) in seen:
            continue
        seen.add(id(one))
        if isinstance(one, (PerParts, PerChoice, PerList)):
            found.setdefault(one.name, []).append(one)
        waiting += cgen._parts_of(one)
        waiting += [inner for inner in (getattr(one, "opened", None),) if inner is not None]
    return found


_S = "Load ::= SEQUENCE { s S, v Item } S ::= SEQUENCE { d INTEGER (0..3) DEFAULT 2, n INTEGER (0..7) } Item ::= INTEGER (0..MAX)"


def _as_one(by: str) -> tuple:
    """(the objects, the types, whether each structure is one operation of the oracle): a type that PER has as one, one
    with a part that an object encodes, in itself or in what is around it, and one that a reference leads beneath."""
    used = own_rows._NUMBER.replace("USING r", own_rows._USED)
    beneath = (
        f"item {{< REFERENCE:r >}} #Item ::= {{ {used} }} load #Load ::= {{ ENCODE STRUCTURE {{ v item {{< s.n >}} }} "
        f"WITH {by} }}"
    )
    return (
        (f"Dock #ENCODINGS ::= {by}", _S, {"#Load": True, "#Load.s": True}),
        (sets._parted(by), _S.replace("n INTEGER (0..7)", "n INTEGER (0..7), f BOOLEAN"), {"#Load": False, "#Load.s": False}),
        (sets._parted(by), _S.replace("v Item", "v Item, f BOOLEAN"), {"#Load": False, "#Load.s": True}),
        (dock(beneath, "load", f" COMPLETED BY {by}"), _S, {"#Load": False, "#Load.s": False}),
    )  # fmt: skip


def test_a_constructor_is_as_one_where_the_oracle_has_one_operation_for_it():
    """What CANONICAL-PER says of a DEFAULT when all components are read, and not at once, goes by that (X.691 19.5)."""
    for by in (_PER, *own_rows.OTHERS):
        for objects, types, wanted in _as_one(by):
            pair = _Pair(objects, specification(objects, types))
            mine = _constructors(pair.tables.whole.op, {})
            theirs = _constructors(pair.oracle.whole.op, {})
            got = {name: all(one.as_one for one in ops) for name, ops in mine.items()}
            assert got == wanted, (objects, got)
            assert {name for name, one in got.items() if not one} == set(theirs), (objects, theirs)
            made = cgen.generate({"c": pair.tables}, prefix="t_").source
            ones = sum(wanted.values()) if "CANONICAL" in by else 0
            others = len(wanted) - sum(wanted.values()) if "CANONICAL" in by else 0
            found = [made.count(f".canonical = BCIR_ECN_{w}") for w in ("AT_THE_END", "AT_ONCE")]
            assert found == [ones, others], (objects, found)


# --- what is the runtime's own ---------------------------------------------------------------------------------------


def _few() -> tuple[list, list]:
    """Some of the rows and some random specifications, each with a value to write, its encoding, and one near it."""
    pairs, questions = _drawn(_some(12, 60, 7000), 3, values=1, times=1)
    rows = [(pair, _values_and_bits(row)[0][:2]) for row, pair in _rows()[0]]
    some = rows[:: 3 if _THOROUGH else 12]
    for name, table in own_rows.EVERY.items():
        rows = [(pair, row.values[:2]) for row, pair in zip(table, _own(name)[0])]
        some += rows[:: 1 if _THOROUGH else 6 if name in own_rows.TABLES else 24]
    for pair, values in some:
        questions += _asked(len(pairs), pair, values, Random(2), 1)
        pairs.append(pair)
    return pairs, questions


def test_room_that_is_too_small_is_said_and_no_other_answer_given():
    """With fewer octets for the encoding, how many bits it has; with less scratch memory than some least size, that.
    The memory for both is of just that size, under a sanitizer where there is one."""
    if _CC is None:
        return
    pairs, questions = _few()
    rail = Rail([pair.tables for pair in pairs], *_watched())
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
    low, high = [0] * len(questions), [one.scratch for one in questions]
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
#: Those with `Two` have two structures on each level, more than the interpreter has room for part by part. In the last
#: two another value of the type stands on each level beside the next one, and is left again.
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
    (
        "Load ::= SEQUENCE { a Load OPTIONAL, n Load OPTIONAL }",
        lambda n: {"a": {}, "n": n},
        {},
        "1100",
        "00",
    ),
    (
        "Load ::= CHOICE { t Two, e NULL } Two ::= SEQUENCE { a Load, b Load }",
        lambda n: ("t", {"a": ("e", NULL), "b": n}),
        ("e", NULL),
        "01",
        "1",
    ),
)


def test_a_message_goes_as_deep_as_the_oracle_lets_it():
    """64 levels within one another are taken and written, and 65 are not, however the type is encoded: by each set of
    PER, none of which has another bit for these types than the others."""
    if _CC is None:
        return
    pairs, questions = [], []
    for by in (_PER, *own_rows.OTHERS):
        for types, around, value, more, last in _WITHIN:
            for objects in (f"Dock #ENCODINGS ::= {by}", sets._parted(by)):
                if "Two" in types and pairs[-1].name == types:
                    continue
                deep = value
                for level in range(1, 67):
                    deep = around(deep)
                    if level in (1, 33) or level > 62:
                        questions.append(Question(len(pairs), "e", deep))
                        questions += _read(len(pairs), more * level + last)
                pairs.append(_Pair(types, specification(objects, types)))
    counts = _hold(pairs, [one._replace(scratch=1 << 18) for one in questions])
    each = {"OK": 4 * len(pairs), "BOUND": 2 * len(pairs)}
    assert counts == {(way, said): many for way in "edag" for said, many in each.items()}, counts


def test_what_a_message_announces_costs_what_the_header_says():
    """Elements without bits are counted for the whole message, and stand in the scratch memory."""
    if _CC is None:
        return
    block, end = "11000100", "00000000"  # 64K elements, and none
    said = (
        "00000010" + (block * 8 + end) * 2 + end
    )  # two lists of 2**19, with a third one behind them
    ask = [
        Question(0, "d", said, scratch=1 << 27),
        Question(
            0, "d", said.replace("00000010", "00000011", 1)[:-8] + "00000001", scratch=1 << 27
        ),
        Question(0, "d", said, scratch=1 << 20),
    ]
    # A set in the order of its elements' encodings costs the same to read: none of them is kept to be compared.
    for types, by in (
        ("Load ::= SEQUENCE OF SEQUENCE OF NULL", _PER),
        ("Load ::= SEQUENCE OF SEQUENCE OF NULL", "PER-BASIC-ALIGNED"),
        ("Load ::= SET OF SET OF NULL", "PER-CANONICAL-ALIGNED"),
        ("Load ::= SET OF SET OF NULL", "PER-CANONICAL-UNALIGNED"),
    ):
        pair = _Pair(types, specification(f"Dock #ENCODINGS ::= {by}", types))
        got = Rail([pair.tables], _CC, ("-O1",)).ask(ask)
        assert [one.status for one in got] == ["OK", "BOUND", "SCRATCH"], (
            by,
            [one[:2] for one in got],
        )
    how = f"TRANSFORMS {{ {own_rows._NO_BITS} }} REPETITION-ENCODING {{ REPETITION-SPACE {own_rows._BY_NUMBER} }}"
    pair = _Pair(
        "characters without bits", specification(after("#CHARS", how, "#INT (0..2097151)"))
    )
    most = (1 << 20) - 1  # the string itself has no bits either
    ask = [Question(0, "d", format(n, "021b"), scratch=1 << 27) for n in (most, most + 1)]
    got = Rail([pair.tables], _CC, ("-O1",)).ask(ask)
    assert [one.status for one in got] == ["OK", "BOUND"], [one[:2] for one in got]
    types = 'Load ::= IA5String (FROM ("a"))'
    pair = _Pair(types, specification(f"Dock #ENCODINGS ::= {_PER}", types))
    ask = [Question(0, "d", block * 16 + more, scratch=1 << 27) for more in (end, "00000001")]
    got = Rail([pair.tables], _CC, ("-O1",)).ask(ask)
    assert [one.status for one in got] == ["OK", "BOUND"], [one[:2] for one in got]


def test_a_field_asks_for_no_more_of_a_space_than_a_bound():
    """22.4.3.4: how many units an encoder's option is to have, a field says that a decoder uses."""
    if _CC is None:
        return
    space = "SIZE encoder-option-with-determinant MULTIPLE OF nibble DETERMINED BY field-to-be-used USING r"
    text = after("#INT", f"ENCODING {{ ENCODING-SPACE {space} }}", "#INT (0..1099511627775)")
    pair = _Pair("units", specification(text))
    most = MAX_BITS // 4
    ask = [
        Question(0, "e", {"n": n, "v": -2}, capacity=1 << 22) for n in (2, most, most + 1, 1 << 39)
    ]
    got = Rail([pair.tables], _CC, ("-O1",)).ask(ask)
    assert [one[:2] for one in got[:2]] == [("OK", 48), ("OK", 40 + MAX_BITS)], [
        one[:2] for one in got
    ]
    assert got[1].body == f"{most:010x}" + "f" * (most - 1) + "e", got[1].body[-20:]
    assert [one.status for one in got[2:]] == ["BOUND"] * 2, [one[:2] for one in got]


# --- how much scratch memory is enough -------------------------------------------------------------------------------


def _told(questions: list[Question]) -> list[Question]:
    """The same questions, each with as much scratch memory as the runtime tells ahead of the call."""
    return [one._replace(scratch=TOLD) for one in questions]


def _of_fixtures() -> tuple[list[_Pair], list[Question]]:
    """Each fixture with its values, what it refuses and the encodings that it has, and bits near these."""
    pairs, questions, r = [], [], Random(13)
    for one in fixtures.FIXTURES:
        pair = _Pair(one.name, specification(one.text, one.types, one.extensions))
        questions += _asked(len(pairs), pair, (*one.values, *one.unwritten), r, 6)
        for octets in one.unread:
            questions += _read(
                len(pairs), "".join(f"{octet:08b}" for octet in bytes.fromhex(octets)), r, 6
            )
        pairs.append(pair)
    return pairs, questions


#: Small plans, and what the generator counts for each, worked by hand from the rules that `cgen_ecn_codec._Needs` has
#: in words: (deep, again, lap, read, read_each, read_empty, write, write_each, write_octet). A frame has 456 octets, a
#: value 32, what is kept of a run 336, of an element 184 and of a component that is asked for 96, what leads to one
#: 24, a pointer 8, any other record 96, and the characters of a field 256. What has no parts is at work with 1184
#: octets: two frames, two values, a record, two ways and 64 to spare. A constructor is at work with 1896, and 41 for
#: each component. A whole is 856.
_P, _C = "Dock #ENCODINGS ::= PER-BASIC-UNALIGNED", "Dock #ENCODINGS ::= PER-CANONICAL-UNALIGNED"
_COUNTED = (
    # one operation without parts: nothing lasts but the value that is told, and an octet of a string for each octet
    (_P, "Load ::= BOOLEAN", (2040, 0, 0, 128, 1, 0, 128, 0, 3)),
    # a structure: four values and a record last, and two components are at work with 82 octets more
    (_P, "Load ::= SEQUENCE { a BOOLEAN, b INTEGER (0..255) OPTIONAL }", (4242, 0, 0, 352, 1, 0, 448, 0, 3)),
    # a list: an element of 8 bits takes a value, which is 4 octets for each bit; an encoder keeps nothing of it
    (_P, "Load ::= SEQUENCE OF INTEGER (0..255)", (4096, 0, 0, 288, 33, 0, 384, 0, 3)),
    # elements without bits: a value for each bit that another one has, and for each that has none
    (_P, "Load ::= SEQUENCE OF NULL", (4096, 0, 0, 288, 257, 32, 384, 0, 3)),
    # a structure within itself by a bit: each time around is a bit, and takes what the structure takes
    (_P, "Load ::= SEQUENCE { n Load OPTIONAL }", (5114, 1937, 1, 512, 1793, 0, 704, 96, 3)),
    # and without one: as deep as it may be for any message, 66 times for a bit, and counted where it is empty
    (_P, "Load ::= SEQUENCE { a Load }", (5114, 1937, 0, 512, 118273, 224, 704, 96, 3)),
    # two structures, each within the other: twice around for a level, by the bit of the one that has one
    (_P, "Load ::= SEQUENCE { a Two } Two ::= SEQUENCE { b Load OPTIONAL }", (5114, 3874, 1, 512, 120065, 224, 704, 96, 3)),
    # alternatives: the one that takes most, and not all of them
    (_P, "Load ::= CHOICE { a SEQUENCE { x BOOLEAN }, b SEQUENCE { y BOOLEAN, z BOOLEAN } }",
     (6444, 0, 0, 576, 1, 0, 768, 0, 3)),
    # a string: eight octets for where its own end; characters of one bit take four octets each, which is 32 for an
    # octet of the message; and those of no bit four for each
    (_P, 'Load ::= IA5String (FROM ("ab"))', (2048, 0, 0, 136, 32, 0, 136, 0, 34)),
    (_P, 'Load ::= IA5String (FROM ("a"))', (2048, 0, 0, 136, 32, 4, 136, 0, 34)),
    # what contains an encoding: a run more at work, what is kept of the element, its octets as a string and as what
    # they contain, and the encoding that an encoder keeps
    (_P, "Load ::= OCTET STRING (CONTAINING BOOLEAN)", (5088, 0, 0, 296, 2, 0, 576, 0, 5)),
    # a set in order is the same, and a record for each element that an encoder has by itself
    (_C, "Load ::= SET OF BOOLEAN", (5080, 0, 0, 288, 257, 0, 568, 96, 4)),
    # elements of a bit or more: an alternative by its number, a list by its length, a structure by what is always there
    (_P, "Load ::= SEQUENCE OF CHOICE { a BOOLEAN, b NULL }", (6138, 0, 0, 288, 2049, 0, 384, 96, 3)),
    (_P, "Load ::= SEQUENCE OF SEQUENCE (SIZE (0..3)) OF BOOLEAN", (5992, 0, 0, 288, 769, 0, 384, 96, 3)),
    (_P, "Load ::= SEQUENCE OF SEQUENCE { a BOOLEAN, b INTEGER (0..3) OPTIONAL }", (6138, 0, 0, 288, 1025, 0, 384, 96, 3)),
    # a list of two has no bits of its own, and is never empty
    (_P, "Load ::= SEQUENCE OF SEQUENCE (SIZE (2)) OF BOOLEAN", (5992, 0, 0, 288, 1793, 0, 384, 96, 3)),
    # a set in order within itself: its encodings are kept as deep as it goes, 66 times and once
    (_C, "Load ::= SET OF Load", (6776, 2880, 8, 288, 193, 0, 568, 376, 70)),
    # a field that tells a size: a structure that is asked for, with a slot; what the field is told; two elements
    # kept; and a value for each that an encoder may read back
    (after("#INT", f"ENCODING {{ ENCODING-SPACE {own_rows._VARIES} USING r ENCODING positive-int }}", "#INT (0..15)"), "",
     (4586, 0, 0, 864, 1, 0, 1776, 32, 3)),
    # values for others: eight values and the characters of a list of transforms, at work and kept
    (own_rows.STEPS[0].text, own_rows.STEPS[0].types, (5192, 0, 0, 800, 1, 0, 896, 96, 3)),
)  # fmt: skip


def test_what_the_generator_counts_for_small_plans_is_what_its_rules_say():
    """Each number of `bcir_ecn_needs`, for plans that are small enough to count by hand."""
    names = ("deep", "again", "lap", "read", "read_each", "read_empty", "write", "write_each")
    for objects, types, wanted in _COUNTED:
        pair = _Pair(types or objects, specification(objects, types))
        made = cgen.generate({"c": pair.tables}, prefix="t_").source
        needs = re.search(r"bcir_ecn_needs \w+ = \{([^}]*)\}", made)
        assert needs is not None, pair.name
        found = dict(re.findall(r"\.(\w+) = (\d+)", needs.group(1)))
        got = tuple(int(found.get(name, 0)) for name in (*names, "write_octet"))
        assert got == wanted, (pair.name, got, wanted)
        assert ".needs = &" in made, pair.name


def test_the_scratch_memory_that_is_told_is_enough_for_the_fixtures():
    """With the amount that the runtime tells ahead of a call, the answer is the oracle's, and never that the memory is
    too small: for each value and encoding of the fixtures, and for bits near these."""
    if _CC is None:
        return
    pairs, questions = _of_fixtures()
    counts = _hold(pairs, _told(questions), *_watched())
    assert min(counts[way, said] for way in "edag" for said in ("OK", "REFUSED")) > 20, counts
    got = Rail([pair.tables for pair in pairs], _CC).ask(_told(questions))
    assert all(one.told > 0 for one in got), [one for one in got if not one.told][:3]


def test_the_scratch_memory_that_is_told_is_enough_for_each_row():
    """The same over the rows of the oracle and over those of this module, by each set of PER."""
    if _CC is None:
        return
    rows, _ = _rows()
    pairs, questions, r = [pair for _, pair in rows], [], Random(7)
    for i, (row, pair) in enumerate(rows):
        values, bits = _values_and_bits(row)
        questions += _asked(i, pair, values, r, 2)
        for said in bits:
            questions += _read(i, said, r, 2)
    counts = _hold(pairs, _told(questions), *_watched())
    for name in own_rows.EVERY if _THOROUGH else (*own_rows.TABLES, "aligned", "canonical"):
        pairs, questions = _own(name)
        counts += _hold(pairs, _told(questions), *_watched())
    assert min(counts[way, said] for way in "edag" for said in ("OK", "REFUSED")) > 1000, counts


def test_the_scratch_memory_that_is_told_is_enough_for_random_specifications():
    """And over random specifications and random types by each set of PER, with damaged encodings of theirs."""
    if _CC is None:
        return
    pairs, questions = _drawn(_some(60, 1200, 5000))
    counts = _hold(pairs, _told(questions), damaged=True)
    pairs, questions = _drawn(_some(24, 400, 9000), 4, times=10)
    counts += _hold(pairs, _told(questions), damaged=True)
    for by, defaults in ((_PER, False), *((by, True) for by in own_rows.OTHERS)):
        pairs, questions = [], []
        for seed in _some(12, 200, 500):
            r, some, values, kind = _typed(seed, by, defaults)
            for pair in some:
                sent = functools.partial(_as_sent, kind, canonical="CANONICAL" in by)
                questions += _asked(len(pairs), pair, values, r, 5, marks=True, sent=sent)
                pairs.append(pair)
        counts += _hold(pairs, _told(questions), damaged=True)
    assert min(counts["e", "OK"], counts["d", "OK"], counts["d", "REFUSED"]) > 400, counts


def test_the_scratch_memory_that_is_told_is_enough_as_deep_and_as_empty_as_a_message_may_be():
    """64 levels within one another, and one more than there may be, also where a level takes no bit; 2^20 elements
    without bits, and one more; and the least that there is, one bit."""
    if _CC is None:
        return
    least = _Pair("a bit", specification(_P, "Load ::= BOOLEAN"))
    endless = _Pair("no end", specification(_P, "Load ::= SEQUENCE { a Load }"))
    ask = [
        Question(0, "e", True),
        *_read(0, "1"),
        *(q for bits in ("", "0" * 8) for q in _read(1, bits)),
    ]
    counts = _hold([least, endless], _told(ask))
    assert counts["e", "OK"] == counts["d", "OK"] == 1 and counts["d", "BOUND"] == 2, counts
    pairs, questions = [], []
    for types, around, value, more, last in _WITHIN:
        for by in (_PER, "PER-CANONICAL-ALIGNED"):
            deep = value
            for level in range(1, 67):
                deep = around(deep)
                if level in (1, 33) or level > 62:
                    questions.append(Question(len(pairs), "e", deep))
                    questions += _read(len(pairs), more * level + last)
            pairs.append(_Pair(types, specification(f"Dock #ENCODINGS ::= {by}", types)))
    counts = _hold(pairs, _told(questions))
    each = {"OK": 4 * len(pairs), "BOUND": 2 * len(pairs)}
    assert counts == {(way, said): many for way in "edag" for said, many in each.items()}, counts
    types = "Load ::= SEQUENCE OF SEQUENCE OF NULL"
    pair = _Pair(types, specification(f"Dock #ENCODINGS ::= {_PER}", types))
    block, end = "11000100", "00000000"
    said = "00000010" + (block * 8 + end) * 2 + end
    ask = [
        Question(0, "d", said, scratch=TOLD),
        Question(0, "d", said.replace("00000010", "00000011", 1)[:-8] + "00000001", scratch=TOLD),
    ]
    got = Rail([pair.tables], _CC, ("-O1",)).ask(ask)
    assert [one.status for one in got] == ["OK", "BOUND"], [one[:2] for one in got]
    assert got[0].told > (1 << 20) * 32, got[0].told


#: Elements that take few bits, and values of them: a list of many is where each octet that an element takes counts.
_SMALL = (
    ("BOOLEAN", True),
    ("INTEGER (0..1)", 1),
    ("NULL", NULL),
    ("BIT STRING (SIZE (1))", own_rows.bits("1")),
    ("BIT STRING (SIZE (7..8))", own_rows.bits("1010101")),
    ("OCTET STRING (SIZE (1))", b"x"),
    ("IA5String (SIZE (1))", "a"),
    ('IA5String (FROM ("ab")) (SIZE (1))', "b"),
    ('IA5String (FROM ("a")) (SIZE (0..3))', "aaa"),
    ("UTF8String", "a"),
    ("SEQUENCE { x BOOLEAN }", {"x": True}),
    (
        "SEQUENCE { s BIT STRING (SIZE (1)), t IA5String (SIZE (1)) OPTIONAL }",
        {"s": own_rows.bits("0")},
    ),
    ("CHOICE { a NULL, b BOOLEAN, c BIT STRING (SIZE (1)) }", ("c", own_rows.bits("1"))),
    ("SEQUENCE (SIZE (2)) OF BOOLEAN", [True, False]),
    ("SEQUENCE OF BIT STRING (SIZE (1))", [own_rows.bits("1")]),
    ("OCTET STRING (CONTAINING BOOLEAN)", Contained(True)),
)


def test_the_scratch_memory_that_is_told_is_enough_for_long_lists_of_small_elements():
    """Thousands of elements of a bit or a few, as a list by each variant and as a set in order: what each element takes
    is counted to the octet, so that no number of them is too many."""
    if _CC is None:
        return
    pairs, questions = [], []
    many = 12000 if _THOROUGH else 6000
    for by, list_of in (
        (_PER, "SEQUENCE"),
        ("PER-BASIC-ALIGNED", "SEQUENCE"),
        ("PER-CANONICAL-ALIGNED", "SET"),
    ):
        for kind, value in _SMALL:
            types = f"Load ::= {list_of} OF {kind}"
            pair = _Pair(f"{by}: {types}", specification(f"Dock #ENCODINGS ::= {by}", types))
            data = pair.oracle.encode([value] * many)
            bits = "".join(f"{octet:08b}" for octet in data)
            questions.append(Question(len(pairs), "e", [value] * many, capacity=len(data)))
            questions.append(Question(len(pairs), "d", bits))
            pairs.append(pair)
    counts = _hold(pairs, _told(questions), _CC, ("-O1",))
    assert counts == {("e", "OK"): len(pairs), ("d", "OK"): len(pairs)}, counts


#: Structures within themselves behind which something always stands: of the bits that a level has, a decoder has read
#: only those before the next level when it is within that.
_BEHIND = (
    "Load ::= SEQUENCE { within Load OPTIONAL, x INTEGER (0..255) }",
    "Load ::= SEQUENCE { a BOOLEAN, within Load OPTIONAL, x INTEGER (0..4294967295) }",
    "Load ::= CHOICE { deeper SEQUENCE { within Load, x INTEGER (0..65535) }, end NULL }",
    "Load ::= SEQUENCE { within SEQUENCE (SIZE (0..1)) OF Load, x OCTET STRING (SIZE (4)) }",
    'Load ::= SEQUENCE { within Load OPTIONAL, nulls SEQUENCE OF NULL, ones IA5String (FROM ("a")) (SIZE (0..7)) }',
    "Load ::= SEQUENCE { o INTEGER (0..65535) OPTIONAL, within Load OPTIONAL, x INTEGER (0..255) }",
    "Load ::= SEQUENCE { within Load OPTIONAL, x INTEGER (0..255), again Load OPTIONAL }",
)


def test_the_scratch_memory_that_is_told_is_enough_for_a_message_that_is_cut_within_itself():
    """A decoder is within a structure as often as the bits that it has read pay for, and a message that is cut has
    nothing of what stands behind: ones alone lead as deep as there are bits, or as every rail lets them. What is told
    once counted a level by all the bits that it has, which was too little for such a message: the runtime said that,
    where the oracle refuses the message. The bits that stand before the next level count (`_Needs._lap`)."""
    if _CC is None:
        return
    pairs, questions = [], []
    for by in (_PER, "PER-BASIC-ALIGNED"):
        for types in _BEHIND:
            for octets in (1, 2, 3, 5, 8, 9, 12, 40):
                for cut in (
                    "1" * (8 * octets),
                    "1" * (8 * octets - 3) + "011",
                    "10" * (4 * octets),
                    "01" * (4 * octets),
                ):
                    questions += _read(len(pairs), cut)
            pairs.append(_Pair(f"{by}: {types}", specification(f"Dock #ENCODINGS ::= {by}", types)))
    counts = _hold(pairs, _told(questions))
    assert counts["d", "REFUSED"] > 100 and counts["d", "BOUND"] > 20, counts
    # a caller's bound on what takes no bits takes nothing from what a structure within itself needs
    counts = _hold(pairs, _within(questions, Random(5)))
    assert counts["d", "REFUSED"] > 100 and counts["d", "BOUND"] > 20, counts
    laps = [cgen._Needs(cgen._Plan(pair.tables.whole), pair.tables.whole).lap for pair in pairs]
    assert laps == [1, 2, 1, 1, 1, 2, 2] * 2, laps


# --- the bounds that a caller sets ------------------------------------------------------------------------------------

#: Some bounds on what takes no bits, below what the messages of these tests have of it and above.
_BOUNDS = (0, 1, 2, 3, 5, 8, 21)


def _within(questions: list[Question], r: Random) -> list[Question]:
    """Each question that reads, under three of `_BOUNDS` and with as much scratch memory as the runtime tells for the
    bound. All that is asked of one encoding under one bound stands together, the reading first."""
    drawn: dict[tuple, list[int]] = {}
    asked: dict[tuple, list[Question]] = {}
    for one in questions:
        if one.way == "e":
            continue
        if (one.codec, one.given) not in drawn:
            drawn[one.codec, one.given] = r.sample(_BOUNDS, 3)
        for empty in drawn[one.codec, one.given]:
            bounded = one._replace(scratch=TOLD, empty=empty)
            asked.setdefault((one.codec, one.given, empty), []).append(bounded)
    return [
        one for some in asked.values() for one in sorted(some, key=lambda q: "dag".index(q.way))
    ]


def test_a_callers_bound_on_what_takes_no_bits_is_the_oracles_for_random_specifications():
    """`bcir_ecn_decode_within`: a message is read as it is without the bound, or refused for the bound, just where the
    oracle does either with the same bound, and the scratch memory that is told for the bound is enough: over random
    specifications, and damaged encodings of theirs."""
    if _CC is None:
        return
    r = Random(20270102)
    pairs, questions = _drawn(_some(40, 400, 5000))
    counts = _hold(pairs, _within(questions, r), damaged=True)
    pairs, questions = _drawn(_some(16, 150, 9000), 4, times=10)
    counts += _hold(pairs, _within(questions, r), damaged=True)
    assert min(counts["d", "OK"], counts["d", "BOUND"], counts["d", "REFUSED"]) > 40, counts


def test_a_callers_bound_on_what_takes_no_bits_is_the_oracles_for_random_types():
    """And over random types by each set of PER, which counts the elements of lists and the characters of strings that
    take no bits, and no component, no alternative and not what a string contains (`bcir_ecn_parts.as_one`)."""
    if _CC is None:
        return
    r = Random(20270102)
    for by, defaults in ((_PER, False), (_PER, True), *((by, True) for by in own_rows.OTHERS)):
        pairs, questions = [], []
        for seed in _some(12, 100, 1000):
            rr, some, values, kind = _typed(seed, by, defaults)
            for pair in some:
                sent = functools.partial(_as_sent, kind, canonical="CANONICAL" in by)
                questions += _asked(len(pairs), pair, values, rr, 5, marks=True, sent=sent)
                pairs.append(pair)
        counts = _hold(pairs, _within(questions, r), damaged=True)
        assert min(counts["d", "OK"], counts["d", "BOUND"], counts["d", "REFUSED"]) > 40, (
            by,
            counts,
        )


#: What is counted of a type that PER encodes as one: the elements of its lists and the characters of its strings that
#: take no bits, and the message where it takes none. No component, no alternative, and not what a string contains. A
#: type, a value of it, and how many of these the value has under UNALIGNED PER and under ALIGNED PER, which gives a
#: character of an alphabet of one an octet.
_WITHOUT_BITS = (
    ("SEQUENCE OF SEQUENCE { a NULL, b BOOLEAN }", [{"a": NULL, "b": True}] * 5, 0, 0),
    ("SEQUENCE OF SEQUENCE { a NULL }", [{"a": NULL}] * 4, 4, 4),
    (
        "SEQUENCE { a NULL, b SEQUENCE { }, c CHOICE { x NULL, y BOOLEAN }, d NULL OPTIONAL }",
        {"a": NULL, "b": {}, "c": ("x", NULL), "d": NULL},
        0,
        0,
    ),
    (
        "SEQUENCE { a OCTET STRING (CONTAINING SEQUENCE { }), b BIT STRING (CONTAINING SEQUENCE OF NULL) }",
        {"a": Contained({}), "b": Contained([NULL] * 3)},
        3,
        3,
    ),
    (
        'SEQUENCE { a IA5String (FROM ("a")) (SIZE (0..7)), b SEQUENCE OF NULL }',
        {"a": "aaa", "b": [NULL] * 2},
        5,
        2,
    ),
    ("SEQUENCE OF SEQUENCE OF NULL", [[NULL] * 3, [NULL] * 2, []], 5, 5),
    ("NULL", NULL, 1, 1),
    ("SEQUENCE { a BOOLEAN }", {"a": True}, 0, 0),
)


def test_what_takes_no_bits_is_counted_as_the_oracle_counts_it():
    """A message is within a bound exactly where it has no more of what the oracle counts. The runtime once counted each
    component that takes no bits as well, and refused for its own bound a list of more than 2^20 structures with a bit
    and a NULL in each, which the oracle reads."""
    if _CC is None:
        return
    for by in (_PER, *own_rows.OTHERS):
        pairs, questions, wanted = [], [], []
        for types, value, loose, lined in _WITHOUT_BITS:
            counted = loose if "UNALIGNED" in by else lined
            pair = _Pair(
                f"{by}: {types}", specification(f"Dock #ENCODINGS ::= {by}", f"Load ::= {types}")
            )
            encoding = pair.oracle.bits(value)
            for empty in (None, counted, 1 << 20, (1 << 32) - 1, *range(counted)):
                wanted.append("OK" if empty is None or empty >= counted else "BOUND")
                questions += [
                    Question(len(pairs), way, encoding, scratch=TOLD, empty=empty) for way in "dag"
                ]
            pairs.append(pair)
        rail = Rail([pair.tables for pair in pairs], _CC, ("-O1",))
        got = [one.status for one in rail.ask(questions)]
        assert got[::3] == got[1::3] == got[2::3] == wanted, (by, got, wanted)
        counts, differ = differences(rail, [pair.oracle for pair in pairs], questions)
        assert not differ, (by, pairs[differ[0][0]].name, *differ[0])
    # Where an object of the specification encodes a part, each element that is read in no bits counts: here each
    # character, and the string that they are, which has no bits either.
    how = f"TRANSFORMS {{ {own_rows._NO_BITS} }} REPETITION-ENCODING {{ REPETITION-SPACE {own_rows._BY_NUMBER} }}"
    pair = _Pair(
        "characters without bits", specification(after("#CHARS", how, "#INT (0..2097151)"))
    )
    rail = Rail([pair.tables], _CC, ("-O1",))
    ask = [Question(0, "d", format(3, "021b"), scratch=TOLD, empty=empty) for empty in (3, 4, None)]
    assert [one.status for one in rail.ask(ask)] == ["BOUND", "OK", "OK"]
    counts, differ = differences(rail, [pair.oracle], ask)
    assert not differ, differ[0]
    if (
        _THOROUGH
    ):  # at the bound that every message has: more than 2^20 structures, a bit and a NULL in each
        types = "Load ::= SEQUENCE OF SEQUENCE { a NULL, b BOOLEAN }"
        pair = _Pair(types, specification(_P, types))
        encoding = pair.oracle.bits([{"a": NULL, "b": True}] * ((1 << 20) + 1))
        got = Rail([pair.tables], _CC, ("-O1",)).ask([Question(0, "d", encoding, scratch=TOLD)])[0]
        assert (got.status, got.bits) == ("OK", len(encoding)), got[:2]


def test_the_scratch_memory_that_is_told_within_a_bound_is_small_and_enough():
    """`bcir_ecn_decode_scratch_within`: for each element without bits more that a caller lets a message have, what one
    such element takes, up to the bound that every message has and no further; and nothing more for tables that have no
    such element. With what is told a message is read, or refused for the bound, and never for the memory."""
    if _CC is None:
        return
    types = "Load ::= SEQUENCE OF SEQUENCE OF NULL"
    lists = _Pair(types, specification(_P, types))
    plain = _Pair("a bit", specification(_P, "Load ::= SEQUENCE { a BOOLEAN }"))
    encoding = lists.oracle.bits([[NULL] * 3, [NULL] * 2, []])  # five elements without bits
    bounds = (None, *range(12), 1000, (1 << 20) - 1, 1 << 20, (1 << 20) + 1, (1 << 32) - 1)
    ask = [
        Question(i, "d", given, scratch=TOLD, empty=empty)
        for i, given in ((0, encoding), (1, "1"))
        for empty in bounds
    ]
    rail = Rail([lists.tables, plain.tables], _CC, ("-O1",))
    got = rail.ask(ask)
    many, none = got[: len(bounds)], got[len(bounds) :]
    assert [one.status for one in many] == ["OK"] + ["BOUND"] * 5 + ["OK"] * 12, many
    told_ = [one.told for one in many]
    each = told_[2] - told_[1]
    assert each > 0 and all(b - a == each for a, b in zip(told_[1:12], told_[2:13])), told_
    assert told_[13] == told_[1] + 1000 * each and told_[14] == told_[1] + ((1 << 20) - 1) * each
    # no bound of the caller's, the runtime's own, and any greater one, which is the runtime's
    assert told_[0] == told_[15] == told_[16] == told_[17] == told_[1] + (1 << 20) * each, told_
    # megabytes for any message of these tables, and kilobytes for the messages with five such elements at the most
    assert told_[0] > (1 << 20) * 32 and told_[6] < 1 << 14, told_
    assert len({one.told for one in none}) == 1 and {one.status for one in none} == {"OK"}, none
    counts, differ = differences(rail, [lists.oracle, plain.oracle], ask)
    assert not differ, differ[0]


def test_a_message_beyond_a_bound_and_refused_besides_is_refused_by_both_rails():
    """Where PER encodes a string as one with what it contains, the Python rail reads what the string contains once it
    has read what stands around it (`PerLeaf._read`), and the runtime where the string stands. Both count the same, so
    a message is within a bound for both or for neither. Of one that is beyond it and refused besides each says what it
    meets first: here the oracle the bound, for the list behind the string, and the runtime what is wrong in the
    string. The rail takes either there (`contents_as_one`), and nothing else."""
    if _CC is None:
        return
    types = "Load ::= SET { a BIT STRING (CONTAINING Three), b SEQUENCE (SIZE (2..3)) OF SEQUENCE { } } "
    types += "Three ::= SEQUENCE OF UTF8String"
    pair = _Pair(types, specification(_P, types))
    rail = Rail([pair.tables], _CC, ("-O1",))
    assert rail.later == [True] and not contents_as_one(
        _Pair("a bit", specification(_P, "Load ::= BOOLEAN")).tables
    )
    good = pair.oracle.bits({"a": Contained(["x"]), "b": [{}, {}]})
    cut = "000010000000110111110000"  # the string's contents end within a length, and three structures stand behind it
    ask = [Question(0, "d", good, scratch=TOLD, empty=empty) for empty in (1, 2, None)]
    ask += [Question(0, "d", cut, scratch=TOLD, empty=empty) for empty in (2, 3, None)]
    got = [one.status for one in rail.ask(ask)]
    assert got == ["BOUND", "OK", "OK", "REFUSED", "REFUSED", "REFUSED"], got
    said = [told(pair.oracle, "d", one.given, one.empty)[0] for one in ask]
    assert said == ["BOUND", "OK", "OK", "BOUND", "REFUSED", "REFUSED"], said
    counts, differ = differences(rail, [pair.oracle], ask)
    assert not differ, differ[0]


def test_a_default_that_leaves_a_component_to_its_own_default_is_matched_in_a_set_in_order():
    """A component that is absent is read as its DEFAULT as that is written: where the DEFAULT leaves a component of
    its own to a DEFAULT, that one is read as nothing. By that the rail matches the elements of a set in order with
    what is read of them. It once took the DEFAULT in full, found no element for what was read, and went past the end
    of a list. Random types found it in the thorough tier alone, one seed in two hundred."""
    if _CC is None:
        return
    types = (
        "Load ::= SET OF SEQUENCE { c SEQUENCE { x BOOLEAN, y INTEGER (0..3) DEFAULT 1 } DEFAULT { x TRUE }, "
        "d SET OF OCTET STRING (SIZE (1)) }"
    )
    values = [
        [{"c": {"x": False, "y": 3}, "d": [b"a"]}, {"d": [b"b", b"c", b"d"]}],
        [{"d": [b"z"]}, {"c": {"x": True}, "d": [b"y", b"x"]}, {"c": {"x": True, "y": 1}, "d": []}],
    ]
    kind = _harbour(types).module.types["Load"]
    for by in PER:
        pair = _Pair(f"{by}: {types}", specification(f"Dock #ENCODINGS ::= {by}", types))
        sent = functools.partial(_as_sent, kind, canonical="CANONICAL" in by)
        questions = _asked(0, pair, values, None, 0, marks=True, sent=sent)
        counts = _hold([pair], questions + _told(questions))
        assert counts == {("e", "OK"): 4, ("d", "OK"): 8, ("a", "OK"): 4, ("g", "OK"): 4}, (
            by,
            counts,
        )


def test_a_null_whose_space_the_whole_encoding_ends_has_no_bits_to_spare():
    """With an octet behind its encoding the space of such a NULL has six bits that belong to nothing. #OUTER adds
    fewer bits than its unit has (X.692 25.3.4): the six and the two that are left of the last unit are a whole
    octet. The runtime gave the six to #OUTER once the two were taken for it, and read the value of the octets
    before them, where the oracle refuses. Random specifications three deep found it, one in four hundred."""
    if _CC is None:
        return
    # The fixture `last`: a NULL of three bits whose space the end of the whole encoding ends, in units of three. The
    # component before it may be absent, so that nothing but the encoding says where the structure ends.
    text = next(one.text for one in fixtures.FIXTURES if one.name == "last")
    pair = _Pair("a NULL that the whole encoding ends", specification(text))
    whole, tails = (
        "000000000001000010111111",
        ("11111110", "11111111", "00000000", "1", "111", "1" * 16),
    )
    assert told(pair.oracle, "e", {"m": NULL, "z": NULL}) == ("OK", whole)
    behind = told(pair.oracle, "d", whole + tails[0])
    assert behind == ("REFUSED", "#Load.z: 6 bits of its space belong to nothing in it"), behind
    questions = []
    for value in ({"m": NULL, "z": NULL}, {"z": NULL}):
        bits = told(pair.oracle, "e", value)[1]
        questions += [Question(0, "e", value), Question(0, "d", bits)]
        questions += [Question(0, way, bits + tail) for way in "dag" for tail in tails]
    counts = _hold([pair], questions + _told(questions))
    assert counts["d", "OK"] == 4 and counts["d", "REFUSED"] == 4 * len(tails), counts


def test_a_type_that_contains_itself_by_compiled_tables():
    """A type that contains itself through a structure, a list or a choice has tables, and as much scratch memory as is
    told is enough for them. A string that contains itself and nothing else has no value (X.680 3.8.61), so that its
    values have no shape: no tables are written for it, and the words say why."""
    if _CC is None:
        return
    r, pairs, questions, refused = Random(8), [], [], 0
    for types, valued in sets.WITHIN_ITSELF:
        kind = _harbour(types).module.types["Load"]
        for by in PER:
            for objects in (f"Dock #ENCODINGS ::= {by}", sets._parted(by)):
                spec = specification(objects, types)
                if valued:
                    pairs.append(_Pair(f"{by}: {types}", spec))
                    continue
                asked = spec.structure("Yard", "#Load"), spec.set("Yard", "Dock")
                Planner(spec).codec(*asked)
                try:
                    cgen.generate({"c0": cgen.plan(spec, *asked)}, prefix="t_")
                except NotGenerated as refusal:
                    assert "contains itself and nothing else" in str(refusal), str(refusal)
                    refused += 1
                else:
                    raise AssertionError((types, by, "has tables"))
        if not valued:
            continue
        for length in (4, 40, 200):
            budget = Budget(length=length, bits=9 * length, depth=4, items=3)
            value = as_octets(kind, random_value(kind, r, budget=budget, octets=None), TEXT)
            for at in range(len(pairs) - 2 * len(PER), len(pairs)):
                data = pairs[at].oracle.encode(value)
                bits = "".join(f"{octet:08b}" for octet in data)
                questions += [Question(at, "e", value), Question(at, "d", bits)]
                questions += [Question(at, "a", bits), Question(at, "g", bits)]
                questions += [Question(at, "d", bits[:-8]), Question(at, "d", bits + "0" * 8)]
    counts = _hold(pairs, questions + _told(questions), _CC, ("-O1",))
    assert refused == 2 * len(PER) * sum(not valued for _types, valued in sets.WITHIN_ITSELF)
    assert min(counts[way, "OK"] for way in "edag") >= len(questions) // 6, counts
    assert counts["d", "REFUSED"] >= len(questions) // 6, counts


def _least(rail: Rail, questions: list[Question], full: list[Answer]) -> list[int]:
    """The least scratch memory, to eight octets, with which each question has the answer that it has with plenty."""
    low, high = [0] * len(questions), [one.scratch for one in questions]
    while any(b - a > 8 for a, b in zip(low, high)):
        tried = [(a + b) // 16 * 8 for a, b in zip(low, high)]
        got = rail.ask([q._replace(scratch=t) for q, t in zip(questions, tried)])
        for i, one in enumerate(got):
            if one.status == "SCRATCH":
                low[i] = tried[i]
            else:
                assert one == full[i], (questions[i], tried[i], one, full[i])
                high[i] = tried[i]
    return high


def told_and_taken() -> list[tuple[str, str, int, int]]:
    """For each value and encoding of the fixtures, the octets of scratch memory that the runtime tells and the least
    that are enough: (the fixture, "e" or "d", told, enough). An encoder has an output of just the size of the encoding."""
    pairs, questions = [], []
    for one in fixtures.FIXTURES:
        pair = _Pair(one.name, specification(one.text, one.types, one.extensions))
        for value in one.values:
            data = pair.oracle.encode(value)
            bits = "".join(f"{octet:08b}" for octet in data)
            questions.append(Question(len(pairs), "e", value, capacity=len(data), scratch=1 << 20))
            questions.append(Question(len(pairs), "d", bits, scratch=1 << 20))
        pairs.append(pair)
    rail = Rail([pair.tables for pair in pairs], _CC)
    full = rail.ask(questions)
    assert all(one.status == "OK" for one in full), [one for one in full if one.status != "OK"][:2]
    least = _least(rail, questions, full)
    return [
        (pairs[q.codec].name, q.way, got.told, enough)
        for q, got, enough in zip(questions, rail.ask(_told(questions)), least)
    ]


def test_what_is_told_is_a_few_times_what_a_call_takes():
    """For the values of the fixtures, whose sizes are fixed or bounded: no less than a call takes, and no more than a
    few times that. Where a structure stands within itself it is counted as deep as the bits may let it go, which is
    more; and where elements take no bits, a decoder is told what 2^20 of them take."""
    if _CC is None:
        return
    rows = told_and_taken()
    assert all(said >= enough for _, _, said, enough in rows), [r for r in rows if r[2] < r[3]][:3]
    for way, most, within in (("d", 6, 16), ("e", 8, 32)):
        times = {
            deep: sorted(
                said / enough
                for name, w, said, enough in rows
                if w == way and (name in names) == deep
            )
            for deep, names in ((False, ("tree", "nest")), (True, ("tree", "nest")))
        }
        flat, deep = times[False], times[True]
        assert len(flat) > 40 and flat[-1] < most and flat[len(flat) // 2] < 3.5, (way, flat[-3:])
        assert deep[-1] < within or way == "d", (way, deep)
    empty = [said for name, w, said, _ in rows if (name, w) == ("nest", "d")]
    assert empty and min(empty) > 32 << 20, empty
    deep = [said / enough for name, w, said, enough in rows if (name, w) == ("tree", "d")]
    assert deep and max(deep) < 16, deep


def test_an_output_that_is_too_small_takes_no_more_scratch_memory_than_is_told_for_it():
    """An encoder that is given fewer octets than the encoding has says how many bits there are, or that the memory is
    too small for one that long, and nothing else; with octets enough, it has the encoding."""
    if _CC is None:
        return
    pairs, questions = _of_fixtures()
    rail = Rail([pair.tables for pair in pairs], _CC)
    written = [
        (q, got)
        for q, got in zip(questions, rail.ask(questions))
        if q.way == "e" and got.status == "OK"
    ]
    ask, wanted = [], []
    for q, got in written:
        octets = len(got.body) // 2
        for capacity in sorted({0, octets // 2, max(octets - 1, 0), octets}):
            ask.append(q._replace(capacity=capacity, scratch=TOLD))
            wanted.append(got[:3] if capacity >= octets else None)
    assert len(ask) > 150, len(ask)
    for q, got, fits in zip(ask, rail.ask(ask), wanted):
        if fits is None:
            assert got.status in ("CAPACITY", "SCRATCH"), (pairs[q.codec].name, q, got)
        else:
            assert got[:3] == fits, (pairs[q.codec].name, q, got)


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
    pairs = [pair for _, pair in _rows()[0]] + [
        one for name in own_rows.EVERY for one in _own(name)[0]
    ]
    rows = {f"c{i}": pair.tables for i, pair in enumerate(pairs)}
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
        build_units(command, "the build of the harness of X.692's tables", timeout=900)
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
    with open(os.path.join(RUNTIME, "bcir_ecn_codec.c"), encoding="utf-8") as file:
        bounds = re.findall(r"#define (\w+) (.+?) +/\* `(\w+)\.(\w+)` \*/", file.read())
    assert len(bounds) == 5, bounds
    for name, number, module, known in bounds:
        low, _, shift = re.sub(r"\(\w+\)|[()u]", "", number).partition("<<")
        wanted = getattr(importlib.import_module(f"bcir.asn1.{module}"), known)
        assert int(low) << int(shift or 0) == wanted, (name, number, wanted)


def _compilers() -> list[str]:
    beside = os.path.join(os.environ.get("LLVM_BIN", ""), "clang")
    names = ("gcc", "clang", *((beside,) if os.path.isabs(beside) else ()))
    return [one for one in names if shutil.which(one)]


def test_no_compiler_has_a_word_to_say_about_the_tables_or_the_runtime():
    if _CC is None:
        return
    rows = [pair.tables for _, pair in _rows()[0]]
    rows += [pair.tables for name in own_rows.EVERY for pair in _own(name)[0]]
    for compiler in _compilers():
        for standard in ("-std=c11", "-std=c2x")[: 2 if _THOROUGH else 1]:
            Rail(rows, compiler, (standard, "-O2", "-Wcast-qual", "-Wmissing-prototypes"))
