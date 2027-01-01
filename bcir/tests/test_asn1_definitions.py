"""When two definitions are one (X.680 Annex C), so that a value of either is a value of the other.

`asn1_x680_rules.DEFINITIONS` has a row for each transformation that C.3.2 makes of a notation before it compares two, and
for each thing that keeps two apart; the C++ twin is held to the same rows. Here the front end is held to
`asn1_definition_gen`, which works the standard's normal form out from the notation alone, over random definitions and what
was made of them by writing them in another way or by a change.
"""

from __future__ import annotations

import collections
import os

from bcir.asn1 import tool
from bcir.frontends.asn1 import compile_module, corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError, _Definitions
from bcir.tests import asn1_x680_rules as x680
from bcir.tests.asn1_definition_gen import definition_pairs

_MANY = 8 if os.environ.get("BCIR_THOROUGH") == "1" else 1

#: Where a value of the one definition is asked for as one of the other, and the clause that forbids it.
_USES = {
    "T ::= SEQUENCE { x B DEFAULT one }": "(X.680 C.6.1)",
    "U ::= B (A)": "(X.680 51.3",
    "V ::= A (B)": "(X.680 51.3",
}


def _refusal(text: str) -> str | None:
    try:
        compile_module(text, "x")
    except (Asn1SyntaxError, Asn1SemanticError) as refusal:
        return str(refusal)
    return None


def test_a_definition_is_another_where_the_two_read_alike():
    """What the standard takes for identical is taken for it, and what is taken besides is what LangRef 17.3 declares. A
    value has the same octets in two that are identical by the letter, but where C.3.2.2 changes what is encoded."""
    seen, compared = collections.Counter(), 0
    for pair in definition_pairs(300 * _MANY, 81):
        refusal = _refusal(pair.module())
        if refusal is not None:  # no two definitions, for a reason of one of them
            assert not refusal.startswith("one"), (pair.module(), refusal)
            seen["no pair"] += 1
            continue
        seen[pair.letter, pair.alike] += 1
        if not pair.alike:
            for use, clause in _USES.items():
                refusal = _refusal(pair.module(use))
                assert refusal is not None and clause in refusal, (pair.module(use), refusal)
                assert "is a value of " in refusal or "contained subtype " in refusal, refusal
            continue
        types = compile_module(pair.module(*_USES), "x").module.types
        if pair.letter and pair.rules:
            compared += 1
            value = types["T"].components[0].default
            for rule in pair.rules:
                one, other = (tool.encode(types[name], value, rule) for name in "AB")
                assert one == other, (pair.module(), rule, value)
    assert seen[True, False] == 0, seen
    assert min(seen[True, True], seen[False, False]) >= 60 * _MANY, seen
    assert min(seen[False, True], compared) >= 15 * _MANY, (seen, compared)


def _doubled(name: str, depth: int) -> str:
    """Types of `depth` levels, each with two of the next in it: as many as 2 ** depth in all, by `depth` definitions."""
    lines = [f"{name}{k} ::= SEQUENCE {{ a {name}{k + 1}, b {name}{k + 1} }}" for k in range(depth)]
    return "\n".join((*lines, f"{name}{depth} ::= SEQUENCE {{ i INTEGER }}"))


def test_two_definitions_are_compared_once_however_often_they_are_met():
    """And what leads back to itself is no more than what it is: a ring of three types and one of five are one definition."""
    both = f"{_doubled('A', 100)}\n{_doubled('B', 100)}\n"
    assert _refusal(x680.module(both + "T ::= B0 (A0)")) is None
    other = both.replace("B100 ::= SEQUENCE { i INTEGER }", "B100 ::= SEQUENCE { i INTEGER (5) }")
    assert other != both
    way = ".".join("a" * 100)
    refusal = _refusal(x680.module(other + "T ::= B0 (A0)"))
    assert refusal is not None and refusal.endswith(f"are apart at {way}.i (X.680 51.3, C.3)"), (
        refusal
    )

    def ring(name: str, many: int, last: str = "NULL") -> str:
        inner = ["NULL"] * (many - 1) + [last]
        return "\n".join(
            f"{name}{k} ::= SEQUENCE {{ n {inner[k]}, r {name}{(k + 1) % many} OPTIONAL }}"
            for k in range(many)
        )

    assert _refusal(x680.module(f"{ring('A', 3)}\n{ring('B', 5)}\nT ::= B0 (A0)")) is None
    refusal = _refusal(x680.module(f"{ring('A', 3)}\n{ring('B', 5, 'BOOLEAN')}\nT ::= B0 (A0)"))
    assert refusal is not None and "are apart at r.r.r.r.n " in refusal, refusal


def test_what_is_taken_for_alike_on_the_way_to_a_difference_is_not_known_to_be():
    """Two are alike while what is in them is compared. Once a difference is found nothing stays of that; where none is,
    what is alike to one of them is alike to the other, and nothing else is."""
    one, other = "i INTEGER, n NULL", "i INTEGER, n BOOLEAN"
    text = f"""X1 ::= SEQUENCE {{ {one} }}
X2 ::= SEQUENCE {{ {other} }}
X3 ::= SEQUENCE {{ {one} }}
X4 ::= SEQUENCE {{ {one} }}
X5 ::= SEQUENCE {{ {one} }}
Y1 ::= SEQUENCE {{ x X1 }}
Y2 ::= SEQUENCE {{ x X2 }}"""
    types = compile_module(x680.module(text), "x").module.types
    known = _Definitions()
    assert known.apart(types["Y1"], types["Y2"]) == "x.n"
    assert known.apart(types["X1"], types["X2"]) == "n"
    for a, b in (("X1", "X3"), ("X4", "X5"), ("X3", "X5"), ("X1", "X4")):
        assert known.apart(types[a], types[b]) is None, (a, b)
    assert known.apart(types["X5"], types["X2"]) == "n"
    for a, b in (("X1", "X3"), ("X2", "X4")):
        assert known.apart(types[a], types[b]) == (None if b == "X3" else "n"), (a, b)


#: Two modules that import from one another, each with a value of another definition, and what each is refused for.
BOTH_WRONG = (
    (
        "Mine",
        """Mine DEFINITIONS AUTOMATIC TAGS ::= BEGIN
IMPORTS Few FROM Their;
X1 ::= SEQUENCE { i Few, n NULL }
X2 ::= SEQUENCE { i Few, n BOOLEAN }
A ::= SEQUENCE { x X1 }
B ::= SEQUENCE { x X2 }
a A ::= { x { i 1, n NULL } }
T ::= SEQUENCE { e B DEFAULT a }
END""",
        "T.e: 'a' is a value of A, which is none of B: the two definitions are apart at x.n (X.680 C.6.1)",
    ),
    (
        "Their",
        """Their DEFINITIONS AUTOMATIC TAGS ::= BEGIN
IMPORTS X1, X2 FROM Mine;
Few ::= INTEGER (0..7)
x X1 ::= { i 1, n NULL }
U ::= SEQUENCE { e X2 DEFAULT x }
END""",
        "U.e: 'x' is a value of X1, which is none of X2: the two definitions are apart at n (X.680 C.6.1)",
    ),
)


def test_a_module_is_refused_for_its_own_value_whatever_another_was_refused_for():
    """The module read last has its own words for it, and the other that it imports from a refused one."""
    for order in (BOTH_WRONG, BOTH_WRONG[::-1]):
        given = [corpus.Module("s", name, text) for name, text, _ in order]
        rows = corpus.census(given, [f"s/{name}" for name, _, _ in order])
        (first, _, _), (last, _, words) = order
        assert rows[f"s/{last}"]["message"] == words, rows
        assert f"imports {last} (s/{last}), which is refused" in rows[f"s/{first}"]["message"], rows
