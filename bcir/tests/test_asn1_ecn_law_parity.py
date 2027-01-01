"""Python ↔ MLIR parity for the X.692 ECN law rail (law R25).

`docs/PARITY.md` makes enum integer values normative: the oracle and the law must agree on
them, or an attribute means one thing in the IR and another in the encoder. This gate reads
the ODS source directly rather than a transcription of it, so the two cannot drift without
the test noticing — the same discipline `test_asn1_law_parity.py` applies to R24.

The oracle here is X.692's codec: `bcir.asn1.ecn_defined` reads a definition from the
notation and holds the values of clause 21 in its syntaxes, `ecn_spec` links a specification
and `ecn_plan` plans it. Each rule of R25 is paired with the fixture that trips it **and**
with a text in the notation that the codec refuses for the same reason. A law with no
witness is a claim rather than a check, and a law that the oracle does not hold is a rule
of one rail alone. Where the notation cannot write what the IR can (an attribute is a list
where the notation has a set), the pair says so and shows the nearest text being read.

Five places where the rail before the codec (`ecn_user`, `ecn_syntax`) and this law read
X.692 otherwise were settled against the text when R25 moved here; each has a test below:
the range of `test-range` (E.12), what `REPLACE STRUCTURE` alone excludes (23.1.2.2 and its
kin), a set as the scope of 9.5.2 and 18.1.7, the governor of a value dummy (C.1 a, 17.2.4),
and a reversal over repetitions (22.12.2.2, 22.12.2.3).
"""

from __future__ import annotations

import os
import re
from typing import NamedTuple

from bcir.asn1 import ecn_defined as defined
from bcir.asn1 import module_source
from bcir.asn1.codec import Asn1Error
from bcir.asn1.ecn_plan import FRAME_HEADER, Planner
from bcir.asn1.ecn_spec import link
from bcir.tests.asn1_x692_rules import on, times, whole

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_ATTRS_TD = os.path.join(_ROOT, "mlir", "include", "BCIR", "BCIRAttrs.td")
_ECN_TD = os.path.join(_ROOT, "mlir", "include", "BCIR", "BCIREcnOps.td")
_FIXTURE = os.path.join(_ROOT, "mlir", "test", "passes", "verify_ecn.mlir")
_VERIFY_PASS = os.path.join(_ROOT, "mlir", "lib", "passes", "BCIRVerifyPass.cpp")


def _cases(name: str) -> dict[str, int]:
    """The `(spelling, value)` pairs of one ODS enum, read from the TableGen source."""
    text = open(_ATTRS_TD, encoding="utf-8").read()
    match = re.search(rf"def BCIR_{name}\s*:\s*BCIR_Enum<.*?\]>;", text, re.S)
    assert match, f"BCIR_{name} not found in {_ATTRS_TD}"
    return {
        m.group(3): int(m.group(2))
        for m in re.finditer(r'I32EnumAttrCase<"(\w+)",\s*(\d+),\s*"([\w.]+)">', match.group(0))
    }


def _oracle(words) -> dict[str, int]:
    """The oracle's words, spelled the way ODS mnemonics are (hyphens become underscores).

    The two rails cannot share a spelling: X.692 writes `field-to-be-set`, and an MLIR
    attribute mnemonic cannot contain a hyphen. So the *order* is what has to match, and the
    mapping between spellings is stated here once rather than assumed at each call.
    """
    return {word.replace("-", "_"): index for index, word in enumerate(words)}


def _said(body: str, planned: bool = False) -> str:
    """What X.692's codec says of a definition module with this body: its refusal, or nothing.

    `planned` asks for more than the definitions: the codec of `#Load` by the set `Dock`,
    which is where a rule about two objects at two places is decided.
    """
    try:
        spec = link(f"Yard ENCODING-DEFINITIONS ::= BEGIN {body} END")
        if planned:
            Planner(spec).codec(spec.structure("Yard", "#Load"), spec.set("Yard", "Dock"))
    except Asn1Error as refusal:
        return str(refusal)
    return ""


# --- the enums -------------------------------------------------------------------------


def test_padding_values_match_the_clause_order_on_both_rails():
    """§21.9.1's `ENUMERATED {zero, one, pattern, encoder-option}`, in that order.

    §21.9.2 makes `zero` the default, so it takes 0 — which means an attribute that is absent
    and one that is present with the clause's default agree numerically, rather than needing a
    reader to know which is which.
    """
    expected = {"zero": 0, "one": 1, "pattern": 2, "encoder_option": 3}
    assert _cases("EcnPadding") == expected
    assert _oracle(defined.PADDINGS) == expected
    assert "is no padding" in _said(on("#OUTER", "PADDING POST-PADDING two"))


def test_reversal_values_match_the_enumerations_own_order_not_the_prose():
    """§21.14.1's order, which §21.14.6's prose contradicts while claiming to follow it.

    §21.14.1 lists `{no-reversal, reverse-bits-in-units, reverse-half-units,
    reverse-bits-in-half-units}`. §21.14.6 then describes four actions "in the order of
    enumerations listed above" and gives a different order. §22.12.3.2 agrees with §21.14.1
    and with what the names say, so that is what both rails encode — and this test exists so
    that a future reader who finds §21.14.6 first cannot quietly renumber one rail.
    """
    expected = {
        "no_reversal": 0,
        "reverse_bits_in_units": 1,
        "reverse_half_units": 2,
        "reverse_bits_in_half_units": 3,
    }
    assert _cases("EcnReversal") == expected
    for syntax in ("boolean", "concatenation", "#CONDITIONAL-INT", "#CONDITIONAL-REPETITION"):
        assert _oracle(defined.enumerated(syntax, "reversal")) == expected, syntax
    assert _oracle(defined.enumerated("#OUTER", "reversal")) == expected


def test_the_two_determination_enums_are_separate_because_their_third_values_differ():
    """§21.3.1 and §21.4 share two values and differ in the third, which is what each is for.

    An encoding space can be bounded by a `container`; an unused-bit count can be
    `not-needed`. Neither statement makes sense about the other, so one enum with five values
    would let an object say a thing the notation cannot express — and the law would have to
    reject it afterwards rather than the IR being unable to hold it.
    """
    space = {"field_to_be_set": 0, "field_to_be_used": 1, "container": 2}
    unused = {"field_to_be_set": 0, "field_to_be_used": 1, "not_needed": 2}
    assert _cases("EcnSpaceDetermination") == space
    assert _oracle(defined.enumerated("boolean", "by")) == space
    assert _cases("EcnUnusedBits") == unused
    assert _oracle(defined.enumerated("boolean", "unused")) == unused
    assert space != unused


def test_range_condition_values_match_and_the_first_five_still_partition():
    """§21.11.1's eight values, and §21.11.4's NOTE that the first five partition.

    "For any given set of bounds, exactly one predicate will be satisfied." The ordering
    matters to the law rail, which switches on the five that guarantee a lower bound for
    §23.7.2.7; the partition matters to the oracle, which selects an encoding by them. Both
    are checked, because a renumbering breaks the first and a mis-written predicate breaks
    the second, and neither shows up as the other.
    """
    expected = {
        "unbounded_or_no_lower_bound": 0,
        "semi_bounded_with_negatives": 1,
        "bounded_with_negatives": 2,
        "semi_bounded_without_negatives": 3,
        "bounded_without_negatives": 4,
        "test_lower_bound": 5,
        "test_upper_bound": 6,
        "test_range": 7,
    }
    assert _cases("EcnRangeCondition") == expected
    assert _oracle(defined.RANGE_CONDITIONS) == expected

    shapes = defined.RANGE_CONDITIONS[:5]
    for low, high in ((None, None), (None, 9), (-1, None), (-1, 9), (0, None), (0, 9)):
        held = [test for test in shapes if defined._holds(test, "", 0, low, high)]
        assert len(held) == 1, (low, high, held)


def test_a_range_is_the_upper_bound_less_the_lower_one():
    """`test-range` compares the range, and E.12 is the one place where X.692 says what that is.

    "The range (upper bound minus lower bound)". 21.11 names the test and gives no other
    arithmetic, so the values of `(0..256)` have a range of 256 and not of 257. The rail
    before the codec counted the values; `test_asn1_ecn_user` holds the two rails together on
    the boundary. The law has nothing to compute here: its condition carries the comparison
    and the number, and no bounds.
    """
    assert defined._holds("test-range", "less-than-or-equal-to", 256, 0, 256)
    assert not defined._holds("test-range", "less-than-or-equal-to", 255, 0, 256)
    assert defined._holds("test-range", "equal-to", 0, 7, 7)
    assert defined._holds("test-range", "equal-to", 9, -4, 5)
    assert not defined._holds("test-range", "equal-to", 256, 0, None)


def test_comparison_values_match_and_the_type_has_no_default():
    """§21.12.1's six, and §21.12.2's unusual property: "There is no default value".

    Every other clause 21 type names one. The law rail records that by leaving the attribute
    optional and never treating absence as a value, which is checked here by the absence of a
    `DEFAULT` marker in the ODS comment block that documents the enum. The oracle records it
    by refusing a test that compares and names no comparison.
    """
    expected = {
        "equal_to": 0,
        "not_equal_to": 1,
        "greater_than": 2,
        "less_than": 3,
        "greater_than_or_equal_to": 4,
        "less_than_or_equal_to": 5,
    }
    assert _cases("EcnComparison") == expected
    assert _oracle(defined.COMPARISONS) == expected

    text = open(_ATTRS_TD, encoding="utf-8").read()
    assert "21.12.2 is the one clause 21 type with NO default value" in text
    assert "has a comparison" in _said(whole("IF test-range ENCODING-SPACE SIZE 8"))
    assert "is no comparison" in _said(whole("IF test-range below 256 ENCODING-SPACE SIZE 8"))


def test_replace_has_four_actions_because_component_is_a_synonym():
    """§22.1.1.7 lists five spellings; §22.1.1.8 makes two of them one action.

    "`REPLACE COMPONENT` is a synonym for `REPLACE ALL COMPONENTS`." Two enum cases would let
    a law be written that treated them differently, which the clause forbids — so the synonym
    is collapsed where it cannot be un-collapsed, rather than checked afterwards. The oracle
    names what is replaced by the words of its own syntax; the law by the notation's.
    """
    expected = {"structure": 0, "all_components": 1, "optionals": 2, "non_optionals": 3}
    in_the_law = {"components": "all_components", "others": "non_optionals"}
    assert _cases("EcnReplace") == expected
    assert _oracle(in_the_law.get(word, word) for word in defined.REPLACED) == expected


def test_the_constructor_determinations_are_five_and_three_for_the_same_reason():
    """§21.5.1 and §21.6.1 share their first two values and diverge after, like §21.3/§21.4.

    An optional component can be absent because a container ran out (§21.5.6) or because a
    pointer is zero (§21.5.9). A CHOICE alternative can be neither: exactly one alternative is
    always encoded, so there is no "ran out" and no "not there". §21.6.1 lists three values
    where §21.5.1 lists five, and one shared enum would let an object state something the
    notation cannot express.
    """
    optionality = {
        "field_to_be_set": 0,
        "field_to_be_used": 1,
        "container": 2,
        "handle": 3,
        "pointer": 4,
    }
    alternative = {"field_to_be_set": 0, "field_to_be_used": 1, "handle": 2}
    assert _cases("EcnOptionalityDetermination") == optionality
    assert _oracle(defined.enumerated("optionality", "by")) == optionality
    assert _cases("EcnAlternativeDetermination") == alternative
    assert _oracle(defined.enumerated("alternatives", "by")) == alternative


def test_component_order_is_one_enum_whose_third_value_two_clauses_disagree_about():
    """§22.10.1.1 declares `{textual, tag, random}`; §22.6.1.1 declares `{textual, tag}`.

    Two enums here would be the safer-looking choice and the wrong one: §22.6.3.4 and
    §22.10.3.1–§22.10.3.3 define `textual` and `tag` in identical words, so two types would
    assert a difference that the text does not make. The real difference is *admissibility*,
    which is a law — and R25 carries it, with a fixture. The oracle has it in its two
    syntaxes, each with the words of its clause.
    """
    expected = {"textual": 0, "tag": 1, "random": 2}
    assert _cases("EcnComponentOrder") == expected
    assert _oracle(defined.enumerated("concatenation", "order")) == expected
    assert defined.enumerated("alternatives", "order") == ("textual", "tag")
    verify = open(_VERIFY_PASS, encoding="utf-8").read()
    assert "ENUMERATED {textual, tag}" in verify


def test_the_handle_value_set_alternatives_match_the_choice_they_come_from():
    """§21.16.1's CHOICE, in its own order. `tag` is the DEFAULT of §22.9.1.1's property, and
    it is the only one that carries no value of its own — §21.16.5 makes it "determined by the
    number specified in an ECN encoding structure for a class in the tag category"."""
    expected = {"bits": 0, "octets": 1, "number": 2, "tag": 3, "range": 4, "ranges": 5}
    assert _cases("EcnHandleValueKind") == expected
    assert _oracle(defined.HANDLE_VALUES) == expected
    handle = 'ENCODING-SPACE SIZE 8 EXHIBITS HANDLE "Kind" AT { 0..7 } AS '
    assert "is no kind of a handle's values" in _said(on("#BOOL", handle + "digits:5"))
    for kind in ("bits:'10100000'B", "octets:'A0'H", "number:5", "range:{ low 1, high 5 }"):
        assert _said(on("#BOOL", handle + kind)) == "", kind
    assert _said(on("#BOOL", handle + "ranges:{ { low 1, high 2 }, { low 4, high 5 } }")) == ""
    assert _said(on("#TAG", handle + "tag:any")) == ""


# --- the ops and the laws ---------------------------------------------------------------


def test_law_rail_declares_every_op_the_oracle_module_needs():
    """The parts of a definition module must all be nameable in the IR, or the projection has a hole."""
    text = open(_ECN_TD, encoding="utf-8").read()
    for mnemonic in (
        "ecn.module",
        "ecn.class",
        "ecn.structure",
        "ecn.field",
        "ecn.object",
        "ecn.condition",
        "ecn.parameterized",
    ):
        assert f'BCIR_Op<"{mnemonic}"' in text, mnemonic


def test_no_ods_attribute_is_named_class():
    """`class` is a C++ keyword, and ODS turns an attribute name into an accessor.

    Written as a test rather than left to the compiler because the failure it prevents is a
    build break in the MLIR job only — the Python rail would stay green, which is exactly the
    kind of drift this file exists to catch early.
    """
    text = open(_ECN_TD, encoding="utf-8").read()
    assert "$class" not in text
    assert "$encoding_class" in text


class Said(NamedTuple):
    """A text that X.692's codec refuses, and words of its refusal."""

    body: str
    refused: str
    planned: bool = False


class Unsayable(NamedTuple):
    """Why the notation cannot write what the law refuses, and the nearest text, which is read."""

    why: str
    body: str


_BOX = (
    "#Box {< #E >} ::= #CONCATENATION { pad #PAD, e #E } #Head ::= #INT "
    "box {< #E >} #Box {< #E >} ::= { ENCODE STRUCTURE { STRUCTURED WITH c } WITH PER-BASIC-UNALIGNED } "
    "led {< #E, REFERENCE:h, #ENCODINGS:S >} #Box {< #E >} ::= "
    "{ ENCODE STRUCTURE { STRUCTURED WITH d {< h >} } WITH S } c #CONCATENATION ::= { ENCODING-SPACE } "
    "d {< REFERENCE:h >} #CONCATENATION ::= "
    "{ ENCODING-SPACE SIZE variable-with-determinant DETERMINED BY field-to-be-set USING h }"
)
_VARIES = "ENCODING-SPACE SIZE variable-with-determinant"
_STEP = "{ { INT-TO-INT increment:1 } }"


def _handles(second: str) -> str:
    """Two numbers of one structure that both exhibit the handle `kind`, the second as it is given."""
    return (
        "#Load ::= #CONCATENATION { a #A, d #D } #A ::= #INT (0..255) #D ::= #INT (0..255) "
        'a #A ::= { ENCODING { ENCODING-SPACE SIZE 8 EXHIBITS HANDLE "kind" AT { 0..1 } AS number:1 } } '
        f"d #D ::= {{ ENCODING {{ {second} }} }} Dock #ENCODINGS ::= {{ a | d }} COMPLETED BY PER-BASIC-UNALIGNED"
    )


#: Each rule of R25: where X.692 has it, words of the law's diagnostic, and the oracle's witness.
_LAWS = (
    (
        "9.5.2",
        "both realize",
        Said(
            "a #INT ::= { ENCODING { ENCODING-SPACE SIZE 8 } } b #INT ::= { ENCODING { ENCODING-SPACE SIZE 8 } } "
            "Set #ENCODINGS ::= { a | b }",
            "two objects of the class #INT are in a set",
        ),
    ),
    (
        "class assignment",
        "is circular",
        Said("#Beam ::= #Bar #Bar ::= #Beam", "defined by names alone"),
    ),
    (
        "16.3.1",
        "twice",
        Said("#A ::= #ALTERNATIVES { x #INT, x #BOOL }", "two components are called 'x'"),
    ),
    (
        "22.2.2.2",
        "ALIGNED TO ANY without a START-POINTER",
        Said(
            on("#BOOL", "ALIGNED TO ANY octet ENCODING-SPACE"),
            "ALIGNED TO ANY needs a START-POINTER",
        ),
    ),
    (
        "21.3.4",
        "states an encoding-space determination",
        Said(on("#BOOL", _VARIES), "field-to-be-set has no USING"),
    ),
    (
        "22.8.2.2",
        "sets UNUSED BITS DETERMINED BY",
        Said(
            on(
                "#BOOL",
                "ENCODING-SPACE SIZE 8 VALUE-PADDING UNUSED BITS DETERMINED BY not-needed USING f",
            ),
            "not-needed takes no USING",
        ),
    ),
    (
        "22.8.2.5",
        "gives UNUSED BITS DECODER-TRANSFORMS",
        Said(
            on(
                "#BOOL",
                f"ENCODING-SPACE SIZE 8 VALUE-PADDING UNUSED BITS USING f DECODER-TRANSFORMS {_STEP}",
            ),
            "field-to-be-set takes no DECODER-TRANSFORMS",
        ),
    ),
    (
        "22.12.2.3",
        "sets BIT-REVERSAL over a",
        Said(
            on("#BOOL", "ENCODING-SPACE SIZE 8 BIT-REVERSAL reverse-bits-in-units"),
            "BIT-REVERSAL needs a unit of more than one bit",
        ),
    ),
    (
        "21.14.5",
        "over an odd",
        Said(
            on("#BOOL", "ENCODING-SPACE SIZE 1 MULTIPLE OF 7 BIT-REVERSAL reverse-half-units"),
            "needs a unit of an even number of bits",
        ),
    ),
    (
        "22.12.2.2",
        "over repetitions",
        Said(
            times(
                "REPETITION-SPACE SIZE 3 MULTIPLE OF repetitions BIT-REVERSAL reverse-bits-in-half-units"
            ),
            "needs a unit of an even number of bits",
        ),
    ),
    (
        "23.13",
        "gives MULTIPLE OF both a number of bits and",
        Said(
            times("REPETITION-SPACE SIZE 3 MULTIPLE OF repetitions MULTIPLE OF bit"),
            "'MULTIPLE' stands after",
        ),
    ),
    (
        "22.1.2.8",
        "both REPLACE STRUCTURE and INSERT AT HEAD",
        Said(
            on(
                "#CONCATENATION",
                "REPLACE STRUCTURE WITH #Box ENCODED BY led INSERT AT HEAD #Head",
                _BOX,
            ),
            "REPLACE STRUCTURE has no INSERT AT HEAD",
        ),
    ),
    (
        "23.3.2.2",
        "sets REPLACE STRUCTURE and another encoding property",
        Said(
            on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY box ENCODING-SPACE", _BOX),
            "nothing else is set where the structure is replaced",
        ),
    ),
    (
        "23.7.2.4",
        "both a condition and ELSE",
        Said(
            whole("IF bounded-with-negatives ELSE ENCODING-SPACE SIZE 8"),
            "IF, IF-ALL and ELSE exclude one another",
        ),
    ),
    (
        "23.7.2.7",
        "applies the INT-TO-INT transform",
        Said(
            whole(
                "ENCODING-SPACE SIZE 8 TRANSFORMS { { INT-TO-INT increment:1 }, { INT-TO-INT subtract:lower-bound } }"
            ),
            "subtract:lower-bound is the first transform",
        ),
    ),
    (
        "21.11.5",
        "requires a Comparison",
        Said(whole("IF test-range ENCODING-SPACE SIZE 8"), "has a comparison"),
    ),
    (
        "21.11.5",
        "does not admit a Comparison or a comparator",
        Said(
            whole("IF bounded-with-negatives equal-to 3 ENCODING-SPACE SIZE 8"),
            "and no other, has a comparison",
        ),
    ),
    (
        "22.9.1.6",
        "repeats a handle position",
        Unsayable(
            "AT takes a set of positions, and a set has a value once: the IR's list can say it twice",
            on("#TAG", 'ENCODING-SPACE SIZE 8 EXHIBITS HANDLE "Kind" AT { 0 | 0 }'),
        ),
    ),
    (
        "22.9.1.9",
        "encoding object of the #TAG class",
        Said(
            on("#BOOL", 'ENCODING-SPACE SIZE 8 EXHIBITS HANDLE "Kind" AT { 0..7 }'),
            "only an object for a tag has a handle of tag:any",
        ),
    ),
    (
        "22.9.2.1",
        "different bit positions",
        Said(
            _handles('ENCODING-SPACE SIZE 8 EXHIBITS HANDLE "kind" AT { 0..2 } AS number:1'),
            "has other bits, or another alignment, than elsewhere",
            planned=True,
        ),
    ),
    (
        "22.9.2.3",
        "requires one pre-alignment unit per handle",
        Said(
            _handles(
                'ALIGNED TO NEXT octet ENCODING-SPACE SIZE 8 EXHIBITS HANDLE "kind" AT { 0..1 } AS number:2'
            ),
            "has other bits, or another alignment, than elsewhere",
            planned=True,
        ),
    ),
    (
        "22.5.2.3",
        "forbids USING for `handle` and `pointer`",
        Said(on("#OPTIONAL", "PRESENCE DETERMINED BY handle USING f"), "handle takes no USING"),
    ),
    (
        "22.5.2.4",
        "requires one in the same encoding object",
        Said(
            on("#OPTIONAL", "PRESENCE DETERMINED BY pointer"),
            "told by a pointer needs a START-POINTER",
        ),
    ),
    (
        "22.5.2.6",
        "22.5.2.6 admits them only for",
        Said(
            on(
                "#OPTIONAL",
                "PRESENCE DETERMINED BY field-to-be-used USING f ENCODER-TRANSFORMS { { INT-TO-BOOL } }",
            ),
            "field-to-be-used takes no ENCODER-TRANSFORMS",
        ),
    ),
    (
        "22.6.2.2",
        "admits HANDLE only for `handle`",
        Said(
            on("#ALTERNATIVES", 'ALTERNATIVE DETERMINED BY field-to-be-set HANDLE "Kind" USING f'),
            "field-to-be-set takes no HANDLE",
        ),
    ),
    (
        "22.6.1.1",
        "22.6.1.1 declares",
        Said(
            on("#ALTERNATIVES", "ALTERNATIVE DETERMINED BY field-to-be-set USING f ORDER random"),
            "'random' stands where one of textual, tag is needed",
        ),
    ),
    (
        "22.10.2.1",
        "22.10.2.1 requires the encoding objects applied to all",
        Said(
            "#Load ::= #CONCATENATION { a #INT (0..255), b #BOOL } "
            "load #CONCATENATION ::= { ENCODING-SPACE CONCATENATION ORDER random } "
            "Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED",
            "does not exhibit the handle",
            planned=True,
        ),
    ),
    (
        "22.11.1.2",
        "22.11.1.2 brackets both inside it",
        Said(
            on(
                "#OCTETS",
                "REPETITION-ENCODING { REPETITION-SPACE } COMPLETED BY PER-BASIC-UNALIGNED",
            ),
            "'COMPLETED' stands after the definition",
        ),
    ),
    (
        "22.4.2.3",
        "22.4.2.3/22.4.2.4 admit them only for `field-to-be-set`",
        Said(
            on(
                "#BOOL",
                f"{_VARIES} DETERMINED BY field-to-be-used USING f ENCODER-TRANSFORMS {_STEP}",
            ),
            "field-to-be-used takes no ENCODER-TRANSFORMS",
        ),
    ),
)


def test_every_r25_law_has_a_fixture_that_trips_it():
    """A law with no witness is a claim, not a check.

    Each entry is a rule the verify pass enforces and a fragment of the diagnostic the
    fixture expects. The pairs are checked in both files, so a law deleted from the pass or a
    case deleted from the fixture fails here rather than silently reducing coverage.
    """
    fixture = open(_FIXTURE, encoding="utf-8").read()
    verify = open(_VERIFY_PASS, encoding="utf-8").read()
    for citation, needle, _ in _LAWS:
        assert needle in verify, f"R25 does not enforce {citation}: {needle!r}"
        assert needle in fixture, f"no fixture witnesses {citation}: {needle!r}"
    errors = len(re.findall(r"expected-error", fixture))
    assert errors >= len(_LAWS), (errors, len(_LAWS))


def test_the_oracle_refuses_what_each_r25_law_refuses():
    """A rule that only one rail holds is that rail's own, and not X.692's.

    For each law a definition in the notation that breaks the same rule, which X.692's codec
    refuses in words that name it. A rule that the notation cannot break, because it has one
    place where the IR has a list, is shown by the nearest text being read.
    """
    for citation, needle, witness in _LAWS:
        got = _said(witness.body, getattr(witness, "planned", False))
        if isinstance(witness, Unsayable):
            assert got == "", (citation, needle, got)
        else:
            assert witness.refused in got, (citation, needle, got)


def test_what_r25_no_longer_refuses_the_oracle_reads():
    """The other half of a rule that was narrowed: what it must let through, on both rails.

    * Another group beside a replacement of components. The clauses of 23 exclude other groups
      where the whole structure is replaced (23.1.2.2, 23.5.2.2, 23.12.2.3 and their kin; 23.3.2.2
      and 23.7.2.5 of their one REPLACE, which is that). A structure whose components are
      replaced keeps its own encoding space.
    * A reversal over the repetitions of a repetition space (22.12.2.3: "unless MULTIPLE OF is
      repetitions or is greater than one bit").
    * An object of a class in each of two sets of one module (9.5.2 and 18.1.7 are of a set).
    """
    fixture = open(_FIXTURE, encoding="utf-8").read()
    ecn_td = open(_ECN_TD, encoding="utf-8").read()

    assert (
        _said(
            on("#CONCATENATION", "REPLACE COMPONENT WITH #Box ENCODED BY box ENCODING-SPACE", _BOX)
        )
        == ""
    )
    assert _positive(fixture, "@ReplaceComponentsAndMore")

    assert (
        _said(
            times(
                "REPETITION-SPACE SIZE 3 MULTIPLE OF repetitions BIT-REVERSAL reverse-bits-in-units"
            )
        )
        == ""
    )
    assert _positive(fixture, "@ReversalOverRepetitions")
    assert "$space_unit_repetitions" in ecn_td

    two = "a #INT ::= { ENCODING { ENCODING-SPACE SIZE 8 } } b #INT ::= { ENCODING { ENCODING-SPACE SIZE 4 } } "
    assert _said(two + "One #ENCODINGS ::= { a } Two #ENCODINGS ::= { b }") == ""
    assert "one encoding object set" in ecn_td


def _positive(fixture: str, module: str) -> bool:
    """Whether the fixture has this module in a part that expects no error."""
    parts = [part for part in fixture.split("// -----") if f"bcir.ecn.module {module} " in part]
    return len(parts) == 1 and "expected-error" not in parts[0]


def test_every_attribute_and_enum_the_fixture_uses_is_declared_in_the_ods():
    """A fixture that names an attribute the dialect does not declare fails at PARSE time.

    Which is a worse failure than it sounds, and it is here because it has already happened
    once: a `-verify-diagnostics` run that cannot parse its input reports "expected error not
    produced" for every case in the file, so one typo looks like the whole law regressing, and
    the real cause is a line the diagnostic never mentions. The MLIR job is the only place
    that catches it, and it is the slowest job in CI.

    So this reads the fixture and the ODS and checks the two agree about names — the part of
    that failure that is decidable without a build.
    """
    ecn_td = open(_ECN_TD, encoding="utf-8").read()
    attrs_td = open(_ATTRS_TD, encoding="utf-8").read()
    body = "\n".join(
        line
        for line in open(_FIXTURE, encoding="utf-8").read().split("\n")
        if not line.lstrip().startswith("//")
    )

    declared = set(re.findall(r"\$(\w+)", ecn_td))
    for used in sorted(set(re.findall(r"[{,]\s*(\w+)\s*=", body))):
        assert used in declared, f"{used!r} is not an argument of any bcir.ecn.* op"

    # `#bcir.<mnemonic><case>` — the attribute mnemonic and one of its enum's spellings.
    enums = {
        mnemonic: enum
        for enum, mnemonic in re.findall(
            r"def BCIR_\w+Attr\s*:\s*BCIR_EnumAttr<BCIR_(\w+),\s*\"(\w+)\">", attrs_td
        )
    }
    for mnemonic, case in re.findall(r"#bcir\.(\w+)<(\w+)>", body):
        assert mnemonic in enums, f"#bcir.{mnemonic} is not a declared attribute mnemonic"
        assert case in _cases(enums[mnemonic]), f"{case!r} is not a case of BCIR_{enums[mnemonic]}"


def test_the_fixture_carries_the_positive_cases_too():
    """A fixture of only failures cannot tell "rejected wrongly" from "rejected rightly".

    The frame header and the determinant module are both well-formed specifications that R25
    must accept, and the frame header is the one the oracle encodes through
    (`test_asn1_ecn_frame`) — so a law that over-fires shows up here rather than in a user's
    module.
    """
    fixture = open(_FIXTURE, encoding="utf-8").read()
    assert "bcir.ecn.module @FrameEncodings" in fixture
    assert "bcir.ecn.module @Determinants" in fixture
    positive_block = fixture.split("// -----")[0] + fixture.split("// -----")[1]
    assert "expected-error" not in positive_block


def test_the_laws_first_fixture_is_this_module():
    """R25's positive fixture names the classes of the module, its fields in their order, and the size of each
    field's space."""
    fixture = open(_FIXTURE, encoding="utf-8").read().split("// -----")[0]
    text = "\n".join(
        line
        for line in module_source(FRAME_HEADER[0]).split("\n")
        if not line.strip().startswith("--")
    )
    assert f"bcir.ecn.module @{FRAME_HEADER[1]} " in fixture

    classes = dict(re.findall(r"(#[A-Z][\w-]*)\s+::= (#[A-Z]+)", text))
    in_law = dict(
        re.findall(r'bcir\.ecn\.class @(\w+)\s+attributes \{ base = "(#[A-Z]+)" \}', fixture)
    )
    assert {name[1:].replace("-", "_"): base for name, base in classes.items()} == in_law, (
        classes,
        in_law,
    )

    body = text[text.index("#Frame-header ::= #CONCATENATION {") :]
    fields = re.findall(r"^\s+(\w+)\s+(#[\w-]+),?$", body[: body.index("}")], re.M)
    in_law = re.findall(
        r'bcir\.ecn\.field \{ name = "(\w+)",\s+encoding_class = @(\w+) \}', fixture
    )
    assert [(name, cls[1:].replace("-", "_")) for name, cls in fields] == in_law, (fields, in_law)

    sizes = dict(
        re.findall(
            r"(\w+) attributes \{\s+encoding_class = @\w+, space_size = (\d+) : i64", fixture
        )
    )
    assert sizes == {
        "lengthField": "4",
        "versionField": "3",
        "urgentFlag": "1",
        "reservedBits": "2",
    }, sizes
    for name, size in sizes.items():
        defined = text[text.index(f"{name} #") :]
        assert f"ENCODING-SPACE SIZE {size} MULTIPLE OF bit" in _object_of(text, defined), name


def _object_of(text: str, defined: str) -> str:
    """The text of an object with what it names for its encoding: a number's space is in its conditional object."""
    own = defined[: defined.index("}") + 1]
    named = re.search(r"\{ ENCODING (\w+) \}", own)
    if named is None:
        return own
    there = text[text.index(f"{named.group(1)} #CONDITIONAL-INT") :]
    return there[: there.index("}") + 1]


def test_both_rails_agree_that_r25_is_vacuous_without_ecn_operations():
    """Non-disturbance: a law rail that changed IR it does not describe would be a hazard.

    R24 states the invariant and R25 inherits it, so this checks the pass says so rather than
    trusting that the walks happen to be empty.
    """
    verify = open(_VERIFY_PASS, encoding="utf-8").read()
    assert "Vacuous for IR with no bcir.ecn.* operation." in verify


#: What governs a dummy parameter (Annex C.1 a to d), as the law names it, with a definition in
#: the notation that has such a dummy, uses it as what it is, and is instantiated where it can be.
_GOVERNED = {
    "": "a {< #X >} #X ::= { ENCODE WITH PER-BASIC-UNALIGNED } b #INT ::= a {< #INT >}",
    "EncodingClassFieldType": (
        "a {< #CONDITIONAL-INT.&encoding-space-size:n >} #INT ::= { ENCODING { ENCODING-SPACE SIZE n } } "
        "b #INT ::= a {< 8 >}"
    ),
    "REFERENCE": "a {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE USING r }",
    "DefinedOrBuiltinEncodingClass": (
        "a {< #TRANSFORM:t >} #INT ::= { ENCODING { ENCODING-SPACE SIZE 8 TRANSFORMS { t } } } "
        "u #TRANSFORM ::= { INT-TO-INT negate:value } b #INT ::= a {< u >}"
    ),
    "#ENCODINGS": "a {< #ENCODINGS:X >} #INT ::= { ENCODE WITH X } b #INT ::= a {< PER-BASIC-UNALIGNED >}",
}
#: A dummy under a governor that is not its own, and words of what the oracle says of it.
_MISGOVERNED = (
    (
        "a {< INTEGER:n >} #INT ::= { ENCODING { ENCODING-SPACE SIZE n } }",
        "the type INTEGER governs no dummy",
    ),
    (
        "a {< #INT:#X >} #X ::= { ENCODE WITH PER-BASIC-UNALIGNED }",
        "is no dummy parameter of its governor",
    ),
    (
        "a {< n >} #INT ::= { ENCODING { ENCODING-SPACE SIZE n } }",
        "is no dummy parameter of its governor",
    ),
    ("a {< #INT:r >} #OPTIONAL ::= { PRESENCE USING r }", "r is no reference to a component"),
    ("a {< #INT:X >} #INT ::= { ENCODE WITH X }", "X is no set of encoding objects"),
)


def test_r25_governs_dummies_the_way_annex_c_does_in_the_oracle():
    """The law rail's Annex C.1 table and the oracle's reading of a parameter list agree.

    C.1's production has `Type` among the governors. Its rules a) to d) give each kind of
    dummy one governor and name no use for a type alone, and 17.2.4 says that the governor of
    a value "shall be" the type of an encoding class's field. Both rails take the rules: the
    law has four governors and none, and the oracle refuses a type that governs a dummy.

    The law's table is read out of the C++ source rather than mirrored here, so the assertion
    fails when either side moves rather than when someone remembers to update a third list.
    """
    text = open(_VERIFY_PASS, encoding="utf-8").read()
    block = text[text.index('{"encoding-class", ""}') :]
    block = block[: block.index("};")]
    in_rule = dict(re.findall(r'\{"([a-z-]+)",\s*"([A-Za-z#]*)"\}', block))

    assert set(in_rule.values()) == set(_GOVERNED), in_rule
    assert in_rule["encoding-class"] == "" and in_rule["identifier"] == "REFERENCE"
    assert in_rule["encoding-object-set"] == "#ENCODINGS"
    for kind in ("value", "value-set", "ordered-value-list"):
        assert in_rule[kind] == "EncodingClassFieldType", kind
    for kind in ("encoding-object", "ordered-encoding-object-list"):
        assert in_rule[kind] == "DefinedOrBuiltinEncodingClass", kind

    for governor, body in _GOVERNED.items():
        assert _said(body) == "", (governor, _said(body))
    for body, refused in _MISGOVERNED:
        assert refused in _said(body), (body, _said(body))
