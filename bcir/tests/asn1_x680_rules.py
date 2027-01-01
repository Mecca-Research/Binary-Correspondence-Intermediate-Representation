"""X.680 (02/2021) clause by clause: a module for each rule of the notation, and what the rule says of it.

A row is a clause, a module body and the words of its refusal, or None where the module is legal. `test_asn1_x680`
holds the oracle to every row, and `test_cpp_asn1_front` and `test_cpp_asn1_lower` hold the C++ twin to the oracle over
the same modules. Two short lists say where the front end knowingly leaves the standard, so that either stops being
true only by a change to its row:

* `UNREAD`: legal notation it refuses by name;
* `TOLERATED`: notation the standard forbids and it takes, for a reason its row gives.
"""

from __future__ import annotations


def module(body: str, tags: str = "AUTOMATIC TAGS") -> str:
    """`body` in a module M of the tag default `tags`; a body that is a whole module already is that module."""
    if " DEFINITIONS " in body:
        return body
    return f"M DEFINITIONS {tags} ::= BEGIN\n{body}\nEND"


_BRACKET = (
    "a version bracket holds extension additions, which come after the first extension marker"
)
_LISTED = "lists strings, characters by their cells and value references (X.680 41.8)"
_CELLS = "a UniversalString, UTF8String or BMPString one is {group, plane, row, cell} and an IA5String one"
_LATER = (
    "can each begin with a tag this version does not name, so nothing tells them apart (X.680 52.7)"
)
_NOTHING_SHARED = "shares no value with the type that governs it (X.680 C.6.2)"
_NOT_IN_PARENT = "which the type it is applied to does not have"

#: The notation's items and the module's own forms (X.680 12 to 16).
NOTATION = (
    # NON-BREAKING HYPHEN is a hyphen
    ("11.8", "a-b INTEGER ::= 5\nT ::= INTEGER (a\u2011b)", None),
    ("12.1.6", "T\u00a0::=\u00a0INTEGER", None),  # NO-BREAK SPACE is white space
    ("12.1.6", "T ::= -- ended by a vertical tab \x0b INTEGER", None),
    ("12.1.6", "T ::= -- ended by a form feed \x0c INTEGER", None),
    ("12.2", "T_x ::= INTEGER", "a name holds letters, digits and hyphens, and no '_'"),
    ("12.3", "aB- INTEGER ::= 5", "expected a type, found '-'"),
    # `--` begins a comment
    ("12.3", "a--b INTEGER ::= 5\nT ::= REAL", "expected a value, found 'REAL'"),
    (
        "12.5",
        "ABSTRACT-SYNTAX DEFINITIONS ::= BEGIN END",
        "expected typereference, found 'ABSTRACT-SYNTAX'",
    ),
    (
        "12.5",
        "M DEFINITIONS ::= BEGIN IMPORTS A FROM TYPE-IDENTIFIER; END",
        "expected typereference, found 'TYPE-IDENTIFIER'",
    ),
    ("12.6.4", "T ::= /* a /* nested */ b */ INTEGER", None),
    ("12.6.4", "T ::= /* open INTEGER", "unterminated /* comment"),
    ("12.8", "v INTEGER ::= 007", "number '007' has a leading zero (X.680 12.8)"),
    (
        "12.9",
        "v REAL ::= 1.\nw REAL ::= 1.e5\nx REAL ::= 1.5E-3\ny REAL ::= 0.5\nz REAL ::= 0",
        None,
    ),
    ("12.9", "v REAL ::= 0.0", "realnumber '0.0' starts with a zero that no fractional part"),
    ("12.9", "v REAL ::= 00.5", "realnumber '00.5' starts with a zero that no fractional part"),
    ("12.9", "v REAL ::= 0e5", "realnumber '0e5' starts with a zero that no fractional part"),
    ("12.10", "v BIT STRING ::= '0 1\n 1'B", None),
    ("12.10", "v BIT STRING ::= '012'B", "bstring must contain only 0 and 1"),
    ("12.12", "v OCTET STRING ::= 'A B\n C'H", None),
    (
        "12.12",
        "v OCTET STRING ::= 'ab'H",
        "hstring must contain only 0 to 9 and A to F (X.680 12.12)",
    ),
    ("12.14", 'v IA5String ::= "a""b"\nw IA5String ::= "a  \n   b"', None),
    (
        "12.14.1",
        'v IA5String ::= "a\x01"',
        "a cstring holds no control character, '\\x01' (X.680 12.14.1)",
    ),
    ("12.38", "SEQUENCE ::= INTEGER", "expected an assignment, found 'SEQUENCE'"),
    ("12.38", "T ::= SEQUENCE { a DATE, b TIME-OF-DAY, c OID-IRI }", None),
    ("13.2", 'M {iso(1) 2 3} "/ISO/2/3" DEFINITIONS ::= BEGIN T ::= INTEGER END', None),
    (
        "13.4",
        "M DEFINITIONS AUTOMATIC TAGS EXTENSIBILITY IMPLIED ::= BEGIN T ::= SEQUENCE {} U ::= CHOICE { a NULL } "
        "V ::= ENUMERATED { a } W ::= SET { a NULL } END",
        None,
    ),
    (
        "13.16 f",
        "M DEFINITIONS ::= BEGIN IMPORTS A FROM N {1 2 3} WITH SUCCESSORS; T ::= INTEGER END",
        None,
    ),
    (
        "13.16 f",
        "M DEFINITIONS ::= BEGIN IMPORTS A FROM N {1 2 3} WITH DESCENDANTS B FROM O {1 2 4}; T ::= INTEGER END",
        None,
    ),
    (
        "14.6",
        "T ::= INTEGER\nU ::= M.T",
        "M.T names this module, and an external reference names another",
    ),
    (
        "16.2",
        "a INTEGER ::= b\nb INTEGER ::= a",
        "value 'a' is defined in terms of itself (X.680 16.2)",
    ),
    ("16.7", "T INTEGER ::= { }", "expected a subtype element, found '}'"),
    ("16.7", "T INTEGER ::= { 0..7, ..., 8..15 }\nU ::= INTEGER (T)", None),
    # one unknown is passed by
    ("54", "M DEFINITIONS ::= BEGIN T ::= INTEGER ENCODING-CONTROL ABC x y z END", None),
    # and so are XER's, for which there is no rule here that has a use (X.693 8, 9)
    ("31.3", 'T ::= [XER: NAME AS "x"] INTEGER', None),
    ("54", "M DEFINITIONS ::= BEGIN T ::= INTEGER ENCODING-CONTROL XER [LIST] ALL END", None),
)

#: The simple types and tags (X.680 19 to 24, 31).
SIMPLE = (
    ("19.1", "n INTEGER ::= 5\nT ::= INTEGER { a(n), b(-1) }\nv T ::= a", None),
    ("19.1", "T ::= INTEGER { }", "expected identifier, found '}'"),
    ("19.2", "T ::= INTEGER { a(-0) }", "-0 is no SignedNumber (X.680 19.2)"),
    (
        "19.5",
        "T ::= INTEGER { a(1), b(1) }",
        "INTEGER gives 'a' and 'b' the one value 1 (X.680 19)",
    ),
    ("19.6", "T ::= INTEGER { a(1), a(2) }", "INTEGER names 'a' twice (X.680 19)"),
    # the type's name, not a's 9
    ("19.12", "a INTEGER ::= 9\nT ::= SEQUENCE { x INTEGER { a(1) } DEFAULT a }", None),
    ("20.1", "n INTEGER ::= 5\nT ::= ENUMERATED { a(n), b }", None),
    ("20.1", "T ::= ENUMERATED { a, ... ! 5, b }", None),
    ("20.1", "T ::= ENUMERATED { a, ..., b, ..., c }", "expected identifier, found '...'"),
    ("20.1", "T ::= ENUMERATED { ... }", "expected identifier, found '...'"),
    ("20.1", "T ::= ENUMERATED { ..., a }", "expected identifier, found '...'"),
    ("20.1", "T ::= ENUMERATED { }", "expected identifier, found '}'"),
    ("20.2", "T ::= ENUMERATED { a, a }", "ENUMERATED names 'a' twice (X.680 20)"),
    (
        "20.2",
        "T ::= ENUMERATED { a, b(0), b2(0) }",
        "ENUMERATED gives 'b' and 'b2' the one value 0 (X.680 20)",
    ),
    (
        "20.4",
        "T ::= ENUMERATED { a, ..., b(5), c(4) }",
        "addition 'c' has the value 4, below the 5 of 'b' before it (X.680 20",
    ),
    (
        "20.5",
        "T ::= ENUMERATED { a, b, ..., c, d(2) }",
        "ENUMERATED gives 'c' and 'd' the one value 2 (X.680 20)",
    ),
    (
        "20.5",
        "T ::= ENUMERATED { a, b, ..., c(0) }",
        "ENUMERATED gives 'a' and 'c' the one value 0 (X.680 20)",
    ),
    ("20.5", "T ::= ENUMERATED { a, b(3), ..., c(1) }\nU ::= ENUMERATED { a, b, ..., c(2) }", None),
    (
        "20.6",
        "T ::= ENUMERATED { a, b, c(0), ..., d }\nU ::= ENUMERATED { a, z(25), ..., d }",
        None,
    ),
    (
        "20.8",
        "v T ::= 1\nT ::= ENUMERATED { a, b }",
        "v: a value of ENUMERATED is one of its identifiers, not the number 1 (X.680 20)",
    ),
    (
        "22.1",
        "n INTEGER ::= 5\nT ::= BIT STRING { a(n) }\nU ::= BIT STRING { a(0), b(5) }\nv U ::= {a, b}",
        None,
    ),
    ("22.1", "T ::= BIT STRING { }", "expected identifier, found '}'"),
    ("22.3", "T ::= BIT STRING { a(-1) }", "expected number, found '-'"),
    (
        "22.3",
        "x INTEGER ::= -1\nT ::= BIT STRING { a(x) }",
        "T: x is no non-negative INTEGER value (X.680 22.3)",
    ),
    (
        "22.4",
        "T ::= BIT STRING { a(1), b(1) }",
        "BIT STRING gives 'a' and 'b' the one value 1 (X.680 22)",
    ),
    ("22.5", "T ::= BIT STRING { a(1), a(2) }", "BIT STRING names 'a' twice (X.680 22)"),
    ("22.9", "T ::= SEQUENCE { e BIT STRING { a(1) } DEFAULT a }", "T.e: 'a' is neither"),
    ("22.9", "a BIT STRING ::= '01'B\nT ::= BIT STRING { a(1) } (a)", None),
    ("22.12", "v BIT STRING ::= 'AB'H", None),
    (
        "22.13",
        "v T ::= {b}\nT ::= BIT STRING { a(0) }",
        "v: 'b' is no named bit of BIT STRING (X.680 22)",
    ),
    # both are filled out with zero bits
    ("23.6", "v OCTET STRING ::= '101'B\nw OCTET STRING ::= 'ABC'H", None),
    ("31.2.1", "n INTEGER ::= 5\nT ::= [n] INTEGER\nU ::= [PRIVATE 5] EXPLICIT INTEGER", None),
    ("31.2.2", "T ::= [TAG: 5] INTEGER", None),
    ("31.2.3", "T ::= [-1] INTEGER", "expected number, found '-'"),
    (
        "31.2.3",
        "x INTEGER ::= -1\nT ::= [x] INTEGER",
        "T: x is no non-negative INTEGER value (X.680 31.2.3)",
    ),
    (
        "31.2.3",
        "x BOOLEAN ::= TRUE\nT ::= [x] INTEGER",
        "'x' is a value of BOOLEAN, which is none of INTEGER (X.680 C.6.1)",
    ),
    (
        "31.2.9",
        "T ::= [0] IMPLICIT CHOICE { a NULL }",
        "IMPLICIT cannot tag a CHOICE or an open type",
    ),
    (
        "31.2.9",
        "P {T} ::= SEQUENCE { a [0] IMPLICIT T }\nQ ::= P {INTEGER}",
        "IMPLICIT cannot tag a dummy reference",
    ),
)

#: SEQUENCE, SET, CHOICE and the lists (X.680 25 to 30) under AUTOMATIC TAGS.
LISTS = (
    (
        "25.1",
        "T ::= SEQUENCE { a NULL, ..., b NULL, ..., c NULL, ..., d NULL }",
        "a component list has two extension markers at most (X.680 25.1)",
    ),
    ("25.1", "T ::= SEQUENCE { a NULL, [[ b NULL ]] }", _BRACKET),
    ("25.1", "T ::= SEQUENCE { a NULL, ..., ..., [[ b NULL ]] }", _BRACKET),
    ("25.1", "T ::= SEQUENCE { a NULL, ..., [[ ]] }", "expected identifier, found ']]'"),
    ("25.1", "T ::= SEQUENCE { a NULL, ..., [[ b NULL, ]] }", "expected identifier, found ']]'"),
    (
        "25.1",
        "T ::= SEQUENCE { a NULL, ..., [[ COMPONENTS OF U ]] }\nU ::= SEQUENCE { z NULL }",
        None,
    ),
    ("25.1", "T ::= SEQUENCE { a NULL, ..., ... ! 5 }", "expected '}', found '!'"),
    ("25.1", "T ::= SEQUENCE { a NULL, ... ! 5, ... }", None),
    ("25.1", "T ::= SEQUENCE { a NULL, }", "expected identifier, found '}'"),
    ("25.1", "T ::= SEQUENCE { , a NULL }", "expected identifier, found ','"),
    ("25.1", "T ::= SEQUENCE { ... , ..., a NULL }", None),
    (
        "25.5",
        "U ::= SEQUENCE { }\nT ::= SEQUENCE { a NULL, COMPONENTS OF U }",
        "has no component to include",
    ),
    (
        "25.5",
        "U ::= SET { x NULL }\nT ::= SEQUENCE { a NULL, COMPONENTS OF U }",
        "needs a SEQUENCE type (X.680 25.5)",
    ),
    (
        "25.9",
        "T ::= SEQUENCE { a INTEGER, ..., b [5] INTEGER }",
        "extension addition 'b' has a tag, and automatic tagging numbers the root, which has none (X.680 25.9)",
    ),
    (
        "25.9",
        "T ::= SEQUENCE { a INTEGER, ..., [[ b [5] INTEGER ]] }",
        "extension addition 'b' has a tag",
    ),
    ("25.9", "T ::= SEQUENCE { a [5] INTEGER, ..., b INTEGER }", None),
    ("25.10", "U ::= SEQUENCE { x [7] INTEGER }\nT ::= SEQUENCE { a NULL, COMPONENTS OF U }", None),
    ("25.14", "T ::= SEQUENCE { a NULL, a NULL }", "'a' names two components (X.680 25.14)"),
    (
        "25.14",
        "T ::= SEQUENCE { a NULL, COMPONENTS OF U }\nU ::= SEQUENCE { a NULL }",
        "'a' names two components (X.680 25.14)",
    ),
    ("25.16", "T ::= SEQUENCE { a NULL, ..., [[ 2: b NULL ]], [[ 4: c NULL ]] }", None),
    ("25.16", "T ::= SEQUENCE { a NULL, ..., [[ 1: b NULL ]] }", "version number 1 is not above 1"),
    (
        "25.16",
        "T ::= SEQUENCE { a NULL, ..., [[ 3: b NULL ]], [[ 2: c NULL ]] }",
        "version number 2 is not above 3",
    ),
    (
        "25.16",
        "T ::= SEQUENCE { a NULL, ..., [[ 2: b NULL ]], c NULL }",
        "gives every one of its extension additions a version number, or none of them (X.680 25.16)",
    ),
    (
        "25.18",
        "T ::= SEQUENCE { a INTEGER, b INTEGER }\nv T ::= {b 1, a 2}",
        "'a' is out of the SEQUENCE's order",
    ),
    ("25.18", "T ::= SEQUENCE { a INTEGER, b INTEGER }\nv T ::= {a 1}", "T value lacks b"),
    (
        "25.18",
        "T ::= SEQUENCE { a INTEGER, b INTEGER OPTIONAL }\nv T ::= {a 1, a 2}",
        "v: component 'a' is given twice",
    ),
    ("25.18", "T ::= SEQUENCE { a INTEGER OPTIONAL }\nv T ::= {}", None),
    (
        "25.13",
        "T ::= SEQUENCE { a INTEGER, ..., [[ b BOOLEAN, c INTEGER OPTIONAL ]] }\n"
        "v T ::= {a 1, c 2}",
        "present without its mandatory component 'b' (X.680 25.13)",
    ),
    (
        "25.13",
        "T ::= SET { a INTEGER, ..., [[ b BOOLEAN, c NULL ]] }\nv T ::= {a 1, b TRUE}",
        "present without its mandatory component 'c' (X.680 25.13)",
    ),
    (
        "25.13",
        "T ::= SEQUENCE { a INTEGER, ..., [[ b BOOLEAN, c INTEGER OPTIONAL ]] }\n"
        "v T ::= {a 1}\nw T ::= {a 1, b TRUE}",
        None,
    ),
    (
        "25.15",
        "T ::= SEQUENCE { a INTEGER, ..., b INTEGER, c INTEGER }\nv T ::= {a 1, c 2}",
        "extension addition 'c' is present without 'b', a mandatory one before it (X.680 25.15)",
    ),
    (
        "25.15",
        "T ::= SEQUENCE { a INTEGER, ..., b INTEGER, c INTEGER }\nv T ::= {a 1}\nw T ::= {a 1, b 2}",
        None,
    ),
    (
        "25.15",
        "T ::= SEQUENCE { a INTEGER, ..., b INTEGER OPTIONAL, c INTEGER }\nv T ::= {a 1, c 2}",
        None,
    ),
    # an addition with its DEFAULT is not there, and -128 is not 128 though a sign octet alone tells their DER apart
    *(
        (
            "25.15",
            "T ::= SEQUENCE { a INTEGER, ..., b INTEGER, c SEQUENCE { n INTEGER } DEFAULT {n 128} }\n"
            f"v T ::= {{a 1, c {{n {n}}}}}",
            words,
        )
        for n, words in ((128, None), (-128, "extension addition 'c' is present without 'b'"))
    ),
    (
        "26.1",
        "T ::= SEQUENCE OF n INTEGER\nv T ::= {n 1, n 2}\nU ::= SET (SIZE (1..2)) OF n INTEGER",
        None,
    ),
    (
        "26.11",
        "T ::= SEQUENCE OF INTEGER\nv T ::= {n 1}",
        "needs a value list, { value, ... } (X.680 26.11)",
    ),
    (
        "26.12",
        "T ::= SEQUENCE OF n INTEGER\nv T ::= {1, 2}",
        "needs a value { n value, ... } (X.680 26.12)",
    ),
    # a SET's value comes in any order
    ("27.9", "T ::= SET { a INTEGER, b INTEGER }\nv T ::= {b 1, a 2}", None),
    ("29.1", "T ::= CHOICE { a NULL, ..., b NULL, ..., c NULL }", "expected '}', found ','"),
    ("29.1", "T ::= CHOICE { ... }", "expected identifier, found '...'"),
    ("29.1", "T ::= CHOICE { ..., a NULL }", "expected identifier, found '...'"),
    ("29.1", "T ::= CHOICE { [[ a NULL ]], b NULL }", _BRACKET),
    ("29.1", "T ::= CHOICE { a NULL, ..., ... }", None),
    ("29.1", "T ::= CHOICE { a NULL, ..., [[ b NULL ]] }", None),
    (
        "29.1",
        "T ::= CHOICE { a NULL, ..., [[ COMPONENTS OF U ]] }\nU ::= SEQUENCE { z NULL }",
        "COMPONENTS OF has no place in a CHOICE (X.680 29.1)",
    ),
    ("29.1", "T ::= CHOICE { }", "expected identifier, found '}'"),
    ("29.1", "T ::= CHOICE { a NULL OPTIONAL }", "expected '}', found 'OPTIONAL'"),
    (
        "29.4",
        "T ::= CHOICE { a INTEGER, ..., b [5] INTEGER }",
        "extension addition 'b' has a tag, and automatic tagging numbers the root, which has none (X.680 29.4)",
    ),
    ("30.2", "C ::= CHOICE { a INTEGER, b NULL }\nT ::= a < C (WITH COMPONENTS {a ABSENT})", None),
    # what has no end, by either notation or by both
    (
        "25.5",
        "T ::= SEQUENCE { a INTEGER, COMPONENTS OF T }",
        "T: COMPONENTS OF T includes itself",
    ),
    (
        "25.5",
        "T ::= SEQUENCE { a SEQUENCE { COMPONENTS OF T } }",
        "T.a.a: COMPONENTS OF T includes itself",
    ),
    (
        "25.5",
        "T ::= SEQUENCE { COMPONENTS OF U }\nU ::= V\nV ::= U",
        "T: U is defined only as a reference to itself, so it is not a SEQUENCE or SET type",
    ),
    (
        "25.5",
        "T ::= SEQUENCE { COMPONENTS OF b < C }\nC ::= CHOICE { a NULL, b SET { i INTEGER } }",
        "T: COMPONENTS OF b < C needs a SEQUENCE type (X.680 25.5)",
    ),
    # the type that is included is one by itself, held to the rules of its own tags and additions, whatever it is written as
    (
        "25.5",
        "T ::= SEQUENCE { x NULL, COMPONENTS OF SEQUENCE { a INTEGER OPTIONAL, b INTEGER OPTIONAL, c [2] NULL } }",
        "T.(inline): 'a' and 'b' share the tag INTEGER (X.680 25.6)",
    ),
    (
        "25.5",
        "T ::= SEQUENCE { x NULL, COMPONENTS OF a < CHOICE { a SEQUENCE { a INTEGER OPTIONAL, b INTEGER, c [2] NULL } } }",
        "'a' and 'b' share the tag INTEGER (X.680 25.6)",
    ),
    (
        "25.5",
        "T ::= SEQUENCE { x NULL, COMPONENTS OF SEQUENCE { a INTEGER, ..., b Gone } }",
        "type 'Gone' is referenced but never assigned",
    ),
    (
        "25.5",
        "T ::= SEQUENCE { x NULL, COMPONENTS OF P {INTEGER} }\nP {X} ::= SEQUENCE { a X OPTIONAL, b INTEGER OPTIONAL, c [2] NULL }",
        "T[P]: 'a' and 'b' share the tag INTEGER (X.680 25.6)",
    ),
    (
        "25.5",
        "T ::= SEQUENCE { x NULL, COMPONENTS OF P {BOOLEAN} }\nP {X} ::= SEQUENCE { a X OPTIONAL, b INTEGER OPTIONAL, c [2] NULL }",
        None,
    ),
    (
        "27.2",
        "T ::= SET { x NULL, COMPONENTS OF SET { a INTEGER, b INTEGER, c [2] NULL } }",
        "T.(inline): 'a' and 'b' share the tag INTEGER (X.680 27.3)",
    ),
    (
        "25.5",
        "T ::= SEQUENCE { a SEQUENCE { COMPONENTS OF b < C } }\nC ::= CHOICE { b SEQUENCE { c b < C } }",
        "b < C selects itself (X.680 30)",
    ),
    # by way of a constraint, whether what is in that can be read at once or only once the type is there
    (
        "25.5",
        "T ::= SEQUENCE { s S (WITH COMPONENTS {o (CONTAINING SEQUENCE { COMPONENTS OF T })}) }\nS ::= SEQUENCE { o OCTET STRING }",
        "T.s.o CONTAINING.s.o CONTAINING: COMPONENTS OF T includes itself",
    ),
    (
        "25.5",
        "T ::= SEQUENCE { s S (WITH COMPONENTS {n (v), o (CONTAINING SEQUENCE { COMPONENTS OF T })}) }\n"
        "S ::= SEQUENCE { n INTEGER, o OCTET STRING }\nU ::= SEQUENCE { t T OPTIONAL }\n"
        "v INTEGER ::= p.&n\nKLS ::= CLASS { &n INTEGER, &u U }\np KLS ::= {&n 5, &u {}}",
        "T.s.o CONTAINING.s.o CONTAINING: COMPONENTS OF T includes itself",
    ),
    (
        "30.1",
        "T ::= CHOICE { a S (WITH COMPONENTS {o (CONTAINING a < T)}), n NULL }\nS ::= SEQUENCE { o OCTET STRING }",
        "a < T selects itself (X.680 30)",
    ),
    ("30.1", "T ::= CHOICE { a a < T }", "T.a (a < T): a < T selects itself (X.680 30)"),
    ("30.1", "T ::= CHOICE { a A, b NULL }\nA ::= SEQUENCE OF a < T", None),
    (
        "30.1",
        "C ::= CHOICE { a SEQUENCE { y a < C } }\nT ::= a < C",
        "C.a.y (a < C).y: a < C selects itself (X.680 30)",
    ),
    (
        "30.1",
        "T ::= SEQUENCE { z b < a < C }\nC ::= CHOICE { a a < C }",
        "T.z: a < C is defined only as a reference to itself, so it is not a CHOICE type",
    ),
    (
        "30.1",
        "T ::= SEQUENCE { z b < a < C }\nC ::= CHOICE { a b < a < C }",
        "T.z: a < C is defined only as a reference to itself, so it is not a CHOICE type",
    ),
    ("30.1", "T ::= a < INTEGER", "T: a CHOICE type is needed here"),
    ("30.1", "T ::= a < N\nN ::= INTEGER", "T: a < N needs a CHOICE type (X.680 30.2)"),
    (  # the first of two alternatives of one name, which the CHOICE is refused for in its turn (29.10)
        "30.1",
        "T ::= a < C\nC ::= CHOICE { a Gone, a Missing }",
        "module M: type 'Gone' is referenced but never assigned",
    ),
    ("30.1", "T ::= a < ANY", "T: a CHOICE type is needed here"),
    (
        "30.2",
        "T ::= c < b < C\nC ::= CHOICE { b CHOICE { a NULL } }",
        "T: b < C has no alternative 'c' (X.680 30.2)",
    ),
)

_ITEM = "S ::= SEQUENCE { i INTEGER, j BOOLEAN OPTIONAL }\n"
#: The Type of a COMPONENTS OF (25.5, 27.2) and of a selection (30.1) is any that is a SEQUENCE, a SET or a CHOICE,
#: whichever way the notation refers to it (14.1, 16.3). Each module's T is the T of the one beside it, whatever the order
#: of the lines.
WRITTEN = (
    # a name alone is a reference where a BIT STRING's value is due: its bits are named in braces, and nowhere else
    ("22.9", "a BIT STRING ::= '01'B\nT ::= SEQUENCE { e BIT STRING { a(1), b(3) } DEFAULT a, f BIT STRING { a(1), b(3) } DEFAULT {b} }",
     "T ::= SEQUENCE { e BIT STRING { a(1), b(3) } DEFAULT '01'B, f BIT STRING { a(1), b(3) } DEFAULT '0001'B }"),
    ("25.5", _ITEM + "T ::= SEQUENCE { COMPONENTS OF [3] S (WITH COMPONENTS {i}), z NULL }",
     "T ::= SEQUENCE { i INTEGER, j BOOLEAN OPTIONAL, z NULL }"),
    ("25.5", "T ::= SEQUENCE { COMPONENTS OF a < C, z NULL }\nC ::= CHOICE { a [7] SEQUENCE { i INTEGER }, b NULL }",
     "T ::= SEQUENCE { i INTEGER, z NULL }"),
    # one inclusion beside another that has it within, and one selection within another: neither is inside itself
    ("25.5", _ITEM + "T ::= SEQUENCE { COMPONENTS OF A, COMPONENTS OF S }\nA ::= SEQUENCE { x SEQUENCE { COMPONENTS OF S } }",
     "T ::= SEQUENCE { x SEQUENCE { i INTEGER, j BOOLEAN OPTIONAL }, i INTEGER, j BOOLEAN OPTIONAL }"),
    ("25.5", "T ::= SEQUENCE { a INTEGER, b SEQUENCE { COMPONENTS OF U } }\nU ::= SEQUENCE { t T OPTIONAL }",
     "T ::= SEQUENCE { a INTEGER, b SEQUENCE { t T OPTIONAL } }"),
    ("27.2", "T ::= SET { COMPONENTS OF a < b < C }\nC ::= CHOICE { b CHOICE { a SET { i INTEGER } } }", "T ::= SET { i INTEGER }"),
    ("30.1", "T ::= SEQUENCE { x a < CHOICE { a a < CHOICE { a INTEGER } } }", "T ::= SEQUENCE { x INTEGER }"),
    ("30.1", "T ::= SEQUENCE { z b < a < C }\nC ::= CHOICE { a CHOICE { b [2] BOOLEAN }, b NULL }", "T ::= SEQUENCE { z [0] [2] BOOLEAN }"),
    ("30.1", "T ::= SEQUENCE { t a < C }\nC ::= CHOICE { a SEQUENCE { y N OPTIONAL } }\nN ::= SEQUENCE { z a < C }",
     "T ::= SEQUENCE { t SEQUENCE { y N OPTIONAL } }\nN ::= SEQUENCE { z SEQUENCE { y N OPTIONAL } }"),
    # a tag over a selection from a type that is still being built (31.2.7)
    ("31.2.7", "T ::= SEQUENCE { u U }\nU ::= x < D\nD ::= CHOICE { x CHOICE { y V, n NULL } }\nV ::= SEQUENCE { t [0] U OPTIONAL }",
     "T ::= SEQUENCE { u CHOICE { y V, n NULL } }\nV ::= SEQUENCE { t [0] EXPLICIT CHOICE { y V, n NULL } OPTIONAL }"),
    ("31.2.7", "T ::= SEQUENCE { u U }\nU ::= x < D\nD ::= CHOICE { x SEQUENCE { y V } }\nV ::= SEQUENCE { t [0] U OPTIONAL }",
     "T ::= SEQUENCE { u SEQUENCE { y V } }\nV ::= SEQUENCE { t [0] IMPLICIT SEQUENCE { y V } OPTIONAL }"),
    ("31.2.7", "T ::= SEQUENCE { u U }\nU ::= x < y < D\nD ::= CHOICE { y [4] CHOICE { x ANY, z V } }\nV ::= SEQUENCE { t [0] U OPTIONAL }",
     "T ::= SEQUENCE { u ANY }"),
    # of a class's field and of an object's (X.681 14, 15), and of an instance (X.683 9.2)
    ("X.681 14.1", "T ::= SEQUENCE { COMPONENTS OF KLS.&v, z a < KLS.&c }\nKLS ::= CLASS { &v SEQUENCE { i INTEGER }, &c CHOICE { a NULL } }",
     "T ::= SEQUENCE { i INTEGER, z NULL }"),
    ("X.681 15.1", "T ::= SEQUENCE { COMPONENTS OF ob.&T, z a < ob.&U }\nKLS ::= CLASS { &T, &U }\nob KLS ::= {&T SEQUENCE { i INTEGER }, &U C}\nC ::= CHOICE { a NULL }",
     "T ::= SEQUENCE { i INTEGER, z NULL }"),
    ("X.683 9.2", "T ::= SEQUENCE { COMPONENTS OF P {INTEGER}, z NULL }\nP {X} ::= SEQUENCE { a X, b NULL }",
     "T ::= SEQUENCE { a [0] EXPLICIT INTEGER, b [1] IMPLICIT NULL, z [2] IMPLICIT NULL }"),
    ("X.683 9.2", "T ::= SEQUENCE { COMPONENTS OF N, z a < P {INTEGER} }\nN ::= Q {BOOLEAN}\nP {X} ::= CHOICE { a X, b NULL }\nQ {X} ::= R {X}\nR {X} ::= SEQUENCE { a X }",
     "T ::= SEQUENCE { a [0] EXPLICIT BOOLEAN, z [1] IMPLICIT INTEGER }"),
)  # fmt: skip

_NO_TYPE = "is defined only as a reference to itself"

#: Which tags have to differ (X.680 25.6, 27.3, 29.3, 29.7, 52.7), under EXPLICIT TAGS.
DISTINCT = (
    # both mandatory: their order tells them apart
    ("25.6", "T ::= SEQUENCE { a INTEGER, b INTEGER }", None),
    (
        "25.6",
        "T ::= SEQUENCE { a INTEGER OPTIONAL, b INTEGER }",
        "'a' and 'b' share the tag INTEGER (X.680 25.6)",
    ),
    (
        "25.6",
        "T ::= SEQUENCE { a INTEGER OPTIONAL, b INTEGER OPTIONAL }",
        "'a' and 'b' share the tag INTEGER",
    ),
    (
        "25.6",
        "T ::= SEQUENCE { a INTEGER DEFAULT 5, b INTEGER }",
        "'a' and 'b' share the tag INTEGER",
    ),
    (
        "25.6",
        "T ::= SEQUENCE { a INTEGER OPTIONAL, b BOOLEAN OPTIONAL, c INTEGER }",
        "'a' and 'c' share the tag",
    ),
    ("25.6", "T ::= SEQUENCE { a INTEGER OPTIONAL, b BOOLEAN, c INTEGER }", None),  # b ends the run
    (
        "25.6",
        "T ::= SEQUENCE { a [0] INTEGER OPTIONAL, b [0] INTEGER }",
        "'a' and 'b' share the tag [CONTEXT 0]",
    ),
    (
        "25.6",
        "T ::= SEQUENCE { a INTEGER OPTIONAL, c CHOICE { x INTEGER, y BOOLEAN } }",
        "'a' and 'c' share the tag",
    ),
    (
        "25.6",
        "T ::= SEQUENCE { a INTEGER, ..., [[ b INTEGER OPTIONAL, c INTEGER ]] }",
        "'b' and 'c' share the tag",
    ),
    (
        "25.7",
        "T ::= SEQUENCE { a INTEGER OPTIONAL, ..., b BOOLEAN, ..., c INTEGER }",
        "'a' and 'c' share the tag",
    ),
    (
        "25.7",
        "T ::= SEQUENCE { a INTEGER, ..., b INTEGER, ..., c INTEGER }",
        "'b' and 'c' share the tag",
    ),
    ("25.7", "T ::= SEQUENCE { a INTEGER, ..., b BOOLEAN, ..., c INTEGER }", None),
    ("25.7", "T ::= SEQUENCE { a INTEGER, ..., ..., c INTEGER }", None),
    (
        "27.3",
        "T ::= SET { a INTEGER, b INTEGER }",
        "'a' and 'b' share the tag INTEGER (X.680 27.3)",
    ),
    (
        "27.3",
        "T ::= SET { a INTEGER, ..., b INTEGER }",
        "'a' and 'b' share the tag INTEGER (X.680 27.3)",
    ),
    (
        "27.3",
        "T ::= SET { a INTEGER, b CHOICE { c INTEGER, d NULL } }",
        "'a' and 'b' share the tag INTEGER",
    ),
    # a CHOICE has the tags of its alternatives, and under a tag that tag alone
    (
        "25.6",
        "C ::= CHOICE { a [0] NULL, b [1] NULL }\nT ::= SEQUENCE { x C OPTIONAL, y C, z NULL }",
        "'x' and 'y' share the tag [CONTEXT 0] (X.680 25.6)",
    ),
    (
        "25.6",
        "C ::= CHOICE { a [0] NULL, b [1] NULL }\nT ::= SEQUENCE { x C OPTIONAL, y [5] C OPTIONAL, z NULL }",
        None,
    ),
    (
        "25.6",
        "C ::= CHOICE { a [0] NULL, b [1] NULL }\nD ::= [5] C\nT ::= SEQUENCE { x C OPTIONAL, y D OPTIONAL, z NULL }",
        None,
    ),
    (
        "25.6",
        "C ::= CHOICE { a [0] NULL, b [1] NULL }\nD ::= [5] C\nT ::= SEQUENCE { x C OPTIONAL, y D OPTIONAL, z [5] NULL }",
        "'y' and 'z' share the tag [CONTEXT 5] (X.680 25.6)",
    ),
    (
        "27.3",
        "T ::= SET { a [0] NULL, ..., b [5] NULL, c [3] NULL }",
        "the tag of extension addition 'c' is below that of 'b', an addition before it (X.680 27.3)",
    ),
    (
        "29.3",
        "T ::= CHOICE { a INTEGER, b INTEGER }",
        "'a' and 'b' share the tag INTEGER (X.680 29.3)",
    ),
    (  # a type whose tags waited for another to be built, and what a constraint makes of it
        "29.3",
        "T ::= CHOICE { a BOOLEAN, b Y }  Y ::= CHOICE { c BOOLEAN, d [1] T }  Z ::= T (a : TRUE)",
        "'a' and 'b' share the tag BOOLEAN (X.680 29.3)",
    ),
    (
        "29.3",
        "T ::= CHOICE { a INTEGER, b CHOICE { c INTEGER, d NULL } }",
        "'a' and 'b' share the tag INTEGER",
    ),
    (
        "29.7",
        "T ::= CHOICE { a [0] NULL, ..., b [5] NULL, c [3] NULL }",
        "the tag of extension addition 'c' is below that of 'b', an addition before it (X.680 29.7)",
    ),
    # greater than each of the tags that the addition before it has
    *(
        (
            "29.7",
            f"C ::= CHOICE {{ x [{least}] NULL, y [3] NULL }}\nT ::= CHOICE {{ a [0] NULL, ..., b C, c [{after}] NULL }}",
            words,
        )
        for least, after, words in (
            (1, 2, "the tag of extension addition 'c' is below that of 'b', an addition before it"),
            (1, 4, None),
            (7, 5, "the tag of extension addition 'c' is below that of 'b', an addition before it"),
        )
    ),
    # and each of its own tags is
    *(
        (
            "29.7",
            f"C ::= CHOICE {{ x [{least}] NULL, y [5] NULL }}\nT ::= CHOICE {{ a [0] NULL, ..., b [2] NULL, c C }}",
            words,
        )
        for least, words in (
            (1, "the tag of extension addition 'c' is below that of 'b', an addition before it"),
            (3, None),
        )
    ),
    ("52.7", "T ::= SEQUENCE { a CHOICE { c NULL, ... }, ... }", None),
    ("52.7", "T ::= SEQUENCE { a CHOICE { c NULL, ... } OPTIONAL, ... }", _LATER),
    ("52.7", "T ::= SEQUENCE { a INTEGER, ..., b CHOICE { c NULL, ... } OPTIONAL }", _LATER),
    ("52.7", "T ::= CHOICE { a CHOICE { c NULL, ... }, ... }", _LATER),
    # between the two markers, before the second part of the root
    ("52.7", "T ::= SEQUENCE { a CHOICE { c NULL, ... } OPTIONAL, ..., ..., z BOOLEAN }", _LATER),
    ("52.7", "T ::= SEQUENCE { a BOOLEAN, ..., ..., z CHOICE { c NULL, ... } }", _LATER),
    # the examples 52.8 gives
    ("52.8.1", "T ::= SET { a INTEGER, b CHOICE { c NULL, d BOOLEAN, ... } }", None),
    ("52.8.2", "T ::= SET { a INTEGER, b CHOICE { c NULL, ... }, ..., d BOOLEAN }", _LATER),
    ("52.8.3", "T ::= SET { b CHOICE { c NULL, ... }, d CHOICE { e BOOLEAN, ... } }", _LATER),
    # the tag of a type under a constraint that still has to be read, for a value of a type being built
    (
        "3.8.61",
        "U ::= SEQUENCE { x A OPTIONAL, y INTEGER }\nA ::= [1] IMPLICIT B (WITH COMPONENTS {..., b (0..9)})\n"
        "B ::= [2] IMPLICIT T ({b 2} | {u {x {b 2}, y 1}, b 3})\nT ::= SEQUENCE { u U OPTIONAL, b INTEGER }",
        None,
    ),
    (
        "25.6",
        "U ::= SEQUENCE { x A OPTIONAL, y [1] INTEGER }\nA ::= [1] IMPLICIT B (WITH COMPONENTS {..., b (0..9)})\n"
        "B ::= [2] IMPLICIT T ({b 2} | {u {x {b 2}, y 1}, b 3})\nT ::= SEQUENCE { u U OPTIONAL, b INTEGER }",
        "'x' and 'y' share the tag [CONTEXT 1] (X.680 25.6)",
    ),
    # and where such a value waits for one of its parts, which is of the type that the contained one is in
    (
        "3.8.61",
        "A ::= SEQUENCE { s S (WITH COMPONENTS {..., o (CONTAINING T)}), k K OPTIONAL, b BOOLEAN OPTIONAL }\n"
        "S ::= SEQUENCE { o OCTET STRING }\nT ::= SEQUENCE { k K OPTIONAL, c [5] A DEFAULT {s {o ''H}} }\n"
        "K ::= CHOICE { t T, n NULL }",
        None,
    ),
    # a type that has to wait may first be read where its tags are asked for: of that, nothing is any of its own
    (
        "29.3",
        "A ::= CHOICE { b BOOLEAN, t T, c [1] SEQUENCE { b B } }\nB ::= CHOICE { a A, r REAL }\n"
        "D ::= CHOICE { b B, n NULL }\nT ::= SEQUENCE { x [v] NULL, f F }\nF ::= CHOICE { b B, o OCTET STRING }\n"
        "v INTEGER ::= o.&n\nKLS ::= CLASS { &n INTEGER, &a A }\no KLS ::= {&n 5, &a b : TRUE}",
        None,
    ),
    # a reference that leads to no type has no tag: what is wrong is the definition, whatever asks for its tag first
    *(
        ("3.8.61", f"T ::= SEQUENCE {{ a A OPTIONAL, b INTEGER }}\nA ::= {a}\nB ::= {b}", _NO_TYPE)
        for a, b in (
            ("B (0..5)", "A (0..5)"),
            ("[1] IMPLICIT B (WITH COMPONENTS {c})", "A (WITH COMPONENTS {c})"),
            ("[1] IMPLICIT B (0..5)", "[2] IMPLICIT A (0..5)"),
            ("[1] IMPLICIT B (0..5)", "[2] EXPLICIT A (0..5)"),
        )
    ),
    (
        "3.8.61",
        "T ::= CHOICE { a [0] IMPLICIT A, b NULL } (WITH COMPONENTS {a})\nA ::= [1] IMPLICIT B (WITH COMPONENTS {c})\n"
        "B ::= [2] IMPLICIT T (WITH COMPONENTS {a})",
        "IMPLICIT cannot tag a CHOICE or an open type",
    ),
)

_NO_END = "the DEFAULT is defined in terms of itself (X.680 3.8.61)"
_KLS = "KLS ::= CLASS { &T }\n"
_APART = "A ::= SEQUENCE { i INTEGER (0..7) }\nB ::= SEQUENCE { i INTEGER }\na A ::= {i 1}\n"

#: Definitions that lead back to themselves (X.680 3.8.61). They may, as long as the values that are used have an end.
RECURSIVE = (
    # a value in the constraint of its own type, and beside a name there
    ("16.2", "v INTEGER (0..v) ::= 5\nA ::= INTEGER (0..v)", None),
    ("16.2", "v INTEGER { a (v) } ::= 5\nA ::= INTEGER (0..v)", None),
    ("16.2", "N ::= INTEGER { a (v) }\nv N ::= 5\nM ::= INTEGER (0..v)", None),
    ("16.2", "N ::= INTEGER { a (v) }\nv INTEGER ::= w\nw N ::= x\nx INTEGER ::= 5", None),
    # the number of a name is known by the type alone, and w is a name of N before N has its own
    (
        "19.5",
        "N ::= INTEGER { a (5), b (w) }\nw N ::= a",
        "w: a value of N is needed for the definition of that type itself (X.680 3.8.61)",
    ),
    *(
        ("16.2", f"T ::= SEQUENCE {{ n INTEGER, m T ({held}) OPTIONAL }}\nv T ::= {value}", None)
        for held, value in (("{n 1} | {n 2, m v}", "{n 1}"), ("{n 1} | v", "{n 2, m {n 1}}"))
    ),
    # what a constraint makes of a type that has a tag beside that type's own has the tag, if the type is still to be read
    (
        "51.8",
        "T ::= SEQUENCE { l SEQUENCE OF U (WITH COMPONENTS {..., l ABSENT}) OPTIONAL }\nU ::= [5] T",
        None,
    ),
    # A component that is left out has its DEFAULT (25.12), so one that is left out of its own DEFAULT has no end: in what
    # is written there or in a value that is named, under a list, a choice or an open type, or by way of another type.
    *(
        ("3.8.61", body, _NO_END)
        for body in (
            "T ::= SEQUENCE { a T DEFAULT {} }",
            "T ::= SEQUENCE { n INTEGER, next T DEFAULT {n 0} }",
            "T ::= SEQUENCE { n INTEGER, next T DEFAULT v }\nv T ::= {n 0}",
            "T ::= SEQUENCE { n INTEGER, next T DEFAULT {n 0, next {n 1}} }",
            "T ::= SEQUENCE { n INTEGER, kids SEQUENCE OF T DEFAULT {{n 0}} }",
            "T ::= SET { n INTEGER, kids SET OF T DEFAULT {{n 0}} }",
            "T ::= SEQUENCE { n INTEGER, ..., next T DEFAULT {n 0} }",
            "T ::= SEQUENCE { n INTEGER, ..., [[ next T DEFAULT {n 0} ]] }",
            "E ::= CHOICE { leaf INTEGER, node SEQUENCE { l E DEFAULT node : {} } }",
            _KLS + "T ::= SEQUENCE { a KLS.&T DEFAULT T : {} }",
            _KLS + "T ::= SEQUENCE { a KLS.&T DEFAULT v }\nv KLS.&T ::= T : {}",
            _KLS + "T ::= SEQUENCE { a KLS.&T DEFAULT SEQUENCE { b T } : {b {}} }",
            "A ::= SEQUENCE { b B DEFAULT {} }\nB ::= SEQUENCE { a A DEFAULT {} }",
            "T ::= SEQUENCE { b B OPTIONAL }\nB ::= SEQUENCE { t T DEFAULT {b {}} }",
        )
    ),
    # Of two components of a DEFAULT that have none the one is named that is the last in the type, in whatever order the
    # value has them.
    (
        "3.8.61",
        "T ::= SEQUENCE { s S DEFAULT {b {}, a {}} }\nS ::= SET { a A, b B }\n"
        "A ::= SEQUENCE { x T DEFAULT {} }\nB ::= SEQUENCE { y T DEFAULT {} }",
        "T.s: " + _NO_END,
    ),
    # one that has no such component in it has an end
    *(
        ("3.8.61", body, None)
        for body in (
            "T ::= SEQUENCE { n INTEGER, kids SEQUENCE OF T DEFAULT {} }",
            "L ::= SEQUENCE OF R\nR ::= SEQUENCE { n INTEGER, kids L DEFAULT {} }",
            "E ::= CHOICE { leaf INTEGER, node SEQUENCE { l E DEFAULT leaf : 0 } }",
            "E ::= CHOICE { leaf INTEGER, node SEQUENCE { l E DEFAULT v } }\nv E ::= leaf : 0",
            "T ::= SEQUENCE { b B OPTIONAL }\nB ::= SEQUENCE { t T DEFAULT {} }",
            # the octets of a string are no component's value, whatever they are said to contain
            "T ::= SEQUENCE { n INTEGER, v OCTET STRING (CONTAINING T) DEFAULT '3003800100'H }",
        )
    ),
    (
        "25.5",
        _KLS + "T ::= SEQUENCE { a KLS.&T DEFAULT SEQUENCE { COMPONENTS OF T } : {} }",
        "COMPONENTS OF T includes itself",
    ),
    # a DEFAULT first read where a value of forty levels is held against another: it has not that value's levels too
    (
        "25.15",
        _KLS
        + "R ::= SEQUENCE { r R OPTIONAL, s S OPTIONAL }\nS ::= SEQUENCE { x KLS.&T DEFAULT v }\n"
        "E ::= SEQUENCE { ..., m INTEGER, n R DEFAULT {} }\nA ::= SEQUENCE { e E DEFAULT e }\n"
        f"e E ::= {{n {'{r ' * 40}{{s {{x R : {{}}}}}}{'}' * 40}}}\nv KLS.&T ::= R : {'{r ' * 40}{{}}{'}' * 40}",
        "e: E: extension addition 'n' is present without 'm', a mandatory one before it (X.680 25.15)",
    ),
)

#: Object identifiers, character strings and typed values (X.680 32 to 44).
VALUES = (
    (
        "32.3",
        "n INTEGER ::= 5\nv OBJECT IDENTIFIER ::= {1 2 n}\nw OBJECT IDENTIFIER ::= {1 2 x(n)}",
        None,
    ),
    (
        "32.3",
        "r RELATIVE-OID ::= {5 6}\nb OBJECT IDENTIFIER ::= {1 2}\nv OBJECT IDENTIFIER ::= {b r}",
        None,
    ),
    (
        "32.3",
        "v OBJECT IDENTIFIER ::= {iso standard 10646}\nw OBJECT IDENTIFIER ::= {itu-t recommendation q 1}",
        None,
    ),
    (
        "32.6",
        "x BOOLEAN ::= TRUE\nv OBJECT IDENTIFIER ::= {1 2 x}",
        "v: object identifier component 'x' is a BOOLEAN value, which has no place there (X.680 32.5, 32.6)",
    ),
    # X.660 calls 0.5 and 0.9 by a name, and has neither go by it alone (A.3.2): it is that name still, and no value's (32.8).
    (
        "32.7",
        "v OBJECT IDENTIFIER ::= {itu-t r-recommendation 1}",
        "v: object identifier arc 'r-recommendation' is written with its number, r-recommendation(5) (X.660 A.3.2)",
    ),
    (
        "32.8",
        "data INTEGER ::= 5\nv OBJECT IDENTIFIER ::= {itu-t data 1}",
        "v: object identifier arc 'data' is written with its number, data(9) (X.660 A.3.2)",
    ),
    (
        "32.8",
        "a INTEGER ::= 7\ndata INTEGER ::= 5\nv OBJECT IDENTIFIER ::= {itu-t recommendation a data}\n"
        "w OBJECT IDENTIFIER ::= {itu-t question a data}\nx OBJECT IDENTIFIER ::= {itu-t data(9) r-recommendation(5)}",
        None,
    ),
    # Nor does it say of those beneath 2 that they may stand alone (A.5.4, A.5.5).
    *(
        (
            clause,
            f"{value}v OBJECT IDENTIFIER ::= {{{above} {name} 840}}",
            f"v: object identifier arc '{name}' is written with its number, {name}({number}) (X.660 {of})",
        )
        for clause, value, above, name, number, of in (
            ("32.7", "", "joint-iso-itu-t", "country", 16, "A.5.5"),
            ("32.8", "country INTEGER ::= 17\n", "2", "country", 16, "A.5.5"),
            ("32.8", "", "joint-iso-ccitt", "registration-procedures", 17, "A.5.4"),
            ("32.8", "module INTEGER ::= 7\n", "2 17", "module", 1, "A.5.4"),
            ("32.7", "", "2 registration-procedures(17)", "document-types", 2, "A.5.4"),
            ("32.7", "", "2 17", "asn-1", 3, "A.5.4"),
            ("32.7", "", "2 17", "international-md", 5, "A.5.4"),
            ("32.7", "", "2 17", "international-organization", 6, "A.5.4"),
        )
    ),
    (
        "32.8",
        "country INTEGER ::= 7\nmodule INTEGER ::= 5\nv OBJECT IDENTIFIER ::= {2 country(16) 840 country}\n"
        "w OBJECT IDENTIFIER ::= {joint-iso-itu-t module}\nx OBJECT IDENTIFIER ::= {iso member-body country}\n"
        "y OBJECT IDENTIFIER ::= {2 16 module}\nz OBJECT IDENTIFIER ::= {2 17 module(1) module}",
        None,
    ),
    # A name that an arc of the root was given later (A.6.2) is before its number, and then each arc beneath it has its own.
    (
        "32.8",
        "v OBJECT IDENTIFIER ::= {itu-r(0) question 1}",
        "v: object identifier arc 'question' is written with its number, question(1), beneath 'itu-r', a name that arc of the "
        "root did not have at first (X.660 A.6.2)",
    ),
    (
        "32.8",
        "zero INTEGER ::= 0\nv OBJECT IDENTIFIER ::= {itu-r(zero) recommendation(0) a 1}",
        "v: object identifier arc 'a' is written with its number, a(1), beneath 'itu-r'",
    ),
    (
        "32.8",
        "v OBJECT IDENTIFIER ::= {iso(0) question 1}",
        "v: object identifier arc 'question' is written with its number, question(1), beneath 'iso'",
    ),
    (
        "32.8",
        "v OBJECT IDENTIFIER ::= {itu-r(0) question(1) a(1)}\nw OBJECT IDENTIFIER ::= {ccitt(0) recommendation a 1}\n"
        "x OBJECT IDENTIFIER ::= {0 recommendation a 1}\ny OBJECT IDENTIFIER ::= {country(2) 5}",
        None,
    ),
    ("32.7", "v OBJECT IDENTIFIER ::= {3 1}", "the first object identifier component is 0, 1 or 2"),
    ("32.7", "v OBJECT IDENTIFIER ::= {1 40}", "under arc 1 the second component is 0..39"),
    # The greatest subidentifier that BCIR writes and reads is 2^128, and the first two arcs are one.
    (
        "32.7",
        f"v OBJECT IDENTIFIER ::= {{2 5 {1 << 128}}}\nw OBJECT IDENTIFIER ::= {{2 {(1 << 128) - 80}}}",
        None,
    ),
    ("32.7", f"v OBJECT IDENTIFIER ::= {{2 5 {(1 << 128) + 1}}}", "is at most 2^128 here"),
    ("32.7", f"v OBJECT IDENTIFIER ::= {{2 {(1 << 128) - 79}}}", "is at most 2^128 here"),
    ("33.3", f"r RELATIVE-OID ::= {{{1 << 128}}}\nv OBJECT IDENTIFIER ::= {{2 5 r}}", None),
    ("33.3", f"v RELATIVE-OID ::= {{5 {(1 << 128) + 1}}}", "is at most 2^128 here"),
    ("33.3", "r RELATIVE-OID ::= {5 6}\nv RELATIVE-OID ::= {r 7}", None),
    # What a value is refused by shows 80 characters of it, on both rails alike.
    ("32.7", f"v OBJECT IDENTIFIER ::= {{1 {'9' * 200}}}", "NOTE), got " + "9" * 80),
    ("32.7", f"v OBJECT IDENTIFIER ::= {{{'9' * 200} 1}}", "NOTE), got " + "9" * 80),
    (
        "35.3",
        f'v OID-IRI ::= "/1/-{"a" * 200}"',
        "'/1/-" + "a" * 75 + ": the arc '-" + "a" * 78 + " is not a",
    ),
    (
        "35.3",
        f'v OID-IRI ::= "/{"9" * 200}/1"',
        "'/" + "9" * 78 + ": the arc of the root is 0, 1 or 2",
    ),
    (
        "35.3",
        f'v OID-IRI ::= "/1/\u00e9 {"a" * 200}"',
        "the arc '\\xe9 " + "a" * 74 + " is not a Unicode label",
    ),
    ("47.3", f'v UTCTime ::= "{"9" * 200}"', "'" + "9" * 79 + " is not YYMMDDhhmm[ss]"),
    ("46.3", f'v GeneralizedTime ::= "{"9" * 200}"', "'" + "9" * 79 + " is not X.680 46.3's"),
    ("38.4.1", f'v DATE ::= "{"9" * 200}"', "'" + "9" * 79 + " is not a DATE"),
    ("38.4.2", f'v TIME-OF-DAY ::= "{"9" * 200}"', "'" + "9" * 79 + " is not a TIME-OF-DAY"),
    # A label neither begins nor ends with a hyphen, nor has two as its third and fourth characters (X.660 7.5.4), and
    # the first arcs of an OID-IRI are arcs of the tree (7.6); where a RELATIVE-OID-IRI begins, nothing says.
    (
        "12.27",
        'v OID-IRI ::= "/a-b/a--b/abc--d/\u00e9--e/2"\nw RELATIVE-OID-IRI ::= "a--b/3/40"',
        None,
    ),
    (
        "12.27",
        'v OID-IRI ::= "/ISO/\u00e9\u65e5--x"',
        "the arc '\\xe9\\u65e5--x' is not a Unicode label: a hyphen begins it or ends it, or two are its third and fourth "
        "characters (X.660 7.5.4)",
    ),
    ("12.27", 'v OID-IRI ::= "/ISO/-a"', "the arc '-a' is not a Unicode label"),
    ("12.27", 'v RELATIVE-OID-IRI ::= "a/b-"', "the arc 'b-' is not a Unicode label"),
    ("12.27", 'v RELATIVE-OID-IRI ::= "-"', "the arc '-' is not a Unicode label"),
    (
        "34.4",
        'v OID-IRI ::= "/2/40"\nw OID-IRI ::= "/ISO/39/40"\nx OID-IRI ::= "/Country/40"',
        None,
    ),
    (
        "34.4",
        'v OID-IRI ::= "/3/1"',
        "'/3/1': the arc of the root is 0, 1 or 2, or a label (X.660 7.6)",
    ),
    (
        "34.4",
        'v OID-IRI ::= "/12"',
        "'/12': the arc of the root is 0, 1 or 2, or a label (X.660 7.6)",
    ),
    ("34.4", 'v OID-IRI ::= "/0/40"', "'/0/40': under arc '0' a number is 0..39 (X.660 7.6)"),
    ("34.4", 'v OID-IRI ::= "/1/100/2"', "'/1/100/2': under arc '1' a number is 0..39 (X.660 7.6)"),
    (
        "34.4",
        'v OID-IRI ::= "/ITU-T/41"',
        "'/ITU-T/41': under arc 'ITU-T' a number is 0..39 (X.660 7.6)",
    ),
    ("34.4", 'v OID-IRI ::= "/ISO/40"', "'/ISO/40': under arc 'ISO' a number is 0..39 (X.660 7.6)"),
    ("41.8", "v IA5String ::= {1, 15}\nw BMPString ::= {0, 0, 4, 1}", None),
    ("41.8", 'a IA5String ::= "x"\nv IA5String ::= {a, "bc", {1, 2}}', None),
    ("41.8", "v PrintableString ::= {4, 1}", _CELLS),
    ("41.8", "v IA5String ::= {0, 0, 0, 65}", _CELLS),
    *(
        ("41.8", f'v {kind} ::= {written}\nw {kind} ::= "w"', words)
        for kind, written, words in (
            ("IA5String", '{w, "bc", {1, 2}}', None),
            ("UTF8String", '{{0, 0, 0, 65}, w, "bc"}', None),
            ("IA5String", '{"a", 5}', _LISTED),
            ("IA5String", "{}", _LISTED),
            # a list is no part of a list
            ("UTF8String", '{"a", {"b"}}', _LISTED),
            ("UTF8String", "{{w}}", _LISTED),
            ("UTF8String", '{"a", {}}', _LISTED),
            ("IA5String", '{"a", {1, 2, w}}', _LISTED),
        )
    ),
    ("41.12", "v UniversalString ::= {128, 0, 0, 0}", _CELLS),
    ("41.14", "v IA5String ::= {8, 1}", _CELLS),
    ("41.15", "v BMPString ::= {0, 0, 255, 254}", "which is no character of BMPString (X.680 41)"),
    ("41.15", "v BMPString ::= {0, 0, 216, 0}", _CELLS),  # a cell of UTF-16's, no character
    ("51.10", 'T ::= TIME (SETTINGS "Basic=Date Date=YMD Year=Basic")\nU ::= TIME', None),
    (
        "17.7",
        "T ::= BOOLEAN\nU ::= SEQUENCE { a T DEFAULT 5 }",
        "an INTEGER value is not a value of BOOLEAN",
    ),
    # a value stands for the one its type maps it to (C.4 to C.6), and an INTEGER's for no enumeration item
    ("C.4.2", "X ::= [7] INTEGER\na X ::= 5\nb INTEGER { n(1) } ::= a", None),
    (
        "C.6.1",
        "E ::= ENUMERATED { x(1) }\na INTEGER ::= 1\nb E ::= a",
        "'a' is a value of INTEGER, which is none of ENUMERATED (X.680 C.6.1)",
    ),
    ("C.5.2", 'a NumericString ::= "1"\nb UTF8String ::= a\nc BMPString ::= b', None),
    # so where a constraint names one too
    (
        "C.6.1",
        "a BOOLEAN ::= TRUE\nT ::= INTEGER (0..a)",
        "T: 'a' is a value of BOOLEAN, which is none of INTEGER (X.680 C.6.1)",
    ),
    (
        "C.6.1",
        'a INTEGER ::= 5\nT ::= IA5String (FROM (a.."z"))',
        "T: 'a' is a value of INTEGER, which is none of IA5String (X.680 C.6.1)",
    ),
    (
        "C.5.3",
        'a GeneralString ::= "x"\nb GraphicString ::= a',
        "'a' is a value of GeneralString, which is none of GraphicString (X.680 C.6.1)",
    ),
    *(
        (
            "C.5.1",
            f'a {group_b} ::= "x"\nb IA5String ::= a',
            f"'a' is a value of {group_b}, which is none of IA5String (X.680 C.6.1)",
        )
        for group_b in ("TeletexString", "VideotexString", "GraphicString", "GeneralString")
    ),
    (
        "C.5.1",
        'a DATE ::= "2024-02-29"\nb IA5String ::= a',
        "'a' is a value of DATE, which is none of IA5String (X.680 C.6.1)",
    ),
    # the two times that are a VisibleString under a tag, and ObjectDescriptor, which is a GraphicString under one
    (
        "C.4.2",
        'a GeneralizedTime ::= "20260101120000Z"\nb IA5String ::= a\nc UTCTime ::= "260101120000Z"\nd VisibleString ::= c',
        None,
    ),
    (
        "C.6.1",
        'a IA5String ::= "x"\nb GeneralizedTime ::= a',
        "'x' is not X.680 46.3's YYYYMMDDhh[mm[ss]][.f][Z|+-hh[mm]]",
    ),
    ("C.4.2", 'a ObjectDescriptor ::= "x"\nb GraphicString ::= a\nc ObjectDescriptor ::= b', None),
    (
        "C.5.3",
        'a ObjectDescriptor ::= "x"\nb GeneralString ::= a',
        "'a' is a value of ObjectDescriptor, which is none of GeneralString (X.680 C.6.1)",
    ),
    # an open type has the values of its own field, and octets are none of them
    ("C.6.1", _KLS + "v KLS.&T ::= NULL : NULL\nT ::= SEQUENCE { a KLS.&T DEFAULT v }", None),
    (
        "C.6.1",
        _KLS + "v OCTET STRING ::= '0500'H\nT ::= SEQUENCE { a KLS.&T DEFAULT v }",
        "'v' is a value of OCTET STRING, which is none of KLS&T (X.680 C.6.1)",
    ),
    (
        "C.6.1",
        "KLT ::= CLASS { &T, &U }\nv KLT.&U ::= NULL : NULL\nT ::= SEQUENCE { a KLT.&T DEFAULT v }",
        "'v' is a value of KLT&U, which is none of KLT&T (X.680 C.6.1)",
    ),
    # what reads as the type that 36.5 associates with an EMBEDDED PDV is none
    (
        "C.6.1",
        """T ::= SEQUENCE { e EMBEDDED PDV DEFAULT s }
s S ::= {identification fixed:NULL, data-value '00'H}
S ::= SEQUENCE { identification [0] CHOICE {
  syntaxes SEQUENCE { abstract OBJECT IDENTIFIER, transfer OBJECT IDENTIFIER }, syntax OBJECT IDENTIFIER,
  presentation-context-id INTEGER,
  context-negotiation SEQUENCE { presentation-context-id INTEGER, transfer-syntax OBJECT IDENTIFIER },
  transfer-syntax OBJECT IDENTIFIER, fixed NULL }, data-value [2] OCTET STRING }""",
        "T.e: 's' is a value of S, which is none of EMBEDDED PDV (X.680 C.6.1)",
    ),
    # wherever a value of one definition is named, and what it is in
    *(
        ("C.6.1", _APART + body, f"{said}, which is none of B: the two definitions are apart at i")
        for body, said in (
            ("b B ::= a", "b: 'a' is a value of A"),
            (
                "T ::= SEQUENCE { x SEQUENCE OF B DEFAULT {b, a} }\nb B ::= {i 1}",
                "T.x: 'a' is a value of A",
            ),
            (
                "T ::= SEQUENCE { x C DEFAULT c:a }\nC ::= CHOICE { c B }",
                "T.x.c: 'a' is a value of A",
            ),
            ("T ::= B (a)", "T: 'a' is a value of A"),
            ("T ::= SEQUENCE (WITH COMPONENT (a)) OF B", "T element: 'a' is a value of A"),
            (
                "T ::= SEQUENCE { x B DEFAULT v {1} }\nv {INTEGER : n} A ::= {i n}",
                "T.x: 'v' is a value of A",
            ),
            (
                "T ::= SEQUENCE { x B DEFAULT o.&a }\nKLA ::= CLASS { &a A }\no KLA ::= {&a {i 1}}",
                "T.x: o.&a is a value of A",
            ),
            ("KLB ::= CLASS { &b B }\no KLB ::= {&b a}", "o.&b: 'a' is a value of A"),
        )
    ),
    # Year=Basic is 1582 to 9999 (Table 6), and a GeneralizedTime alone of the two older types has a leap second
    ("38.4.1", 'a DATE ::= "1582-01-01"\nb DATE ::= "9999-12-31"', None),
    ("38.4.1", 'a DATE ::= "1581-12-31"', "'1581-12-31' is not a DATE"),
    (
        "38.4.3",
        'a DATE-TIME ::= "1582-01-01T00:00:00"\nb DATE-TIME ::= "9999-12-31T24:00:00"',
        None,
    ),
    ("38.4.3", 'a DATE-TIME ::= "1581-12-31T24:00:00"', "'1581-12-31T24:00:00' is not a DATE-TIME"),
    (
        "46.3",
        'a GeneralizedTime ::= "20161231235960Z"\nb GeneralizedTime ::= "20260101120060.5+01"',
        None,
    ),
    (
        "46.3",
        'a GeneralizedTime ::= "20161231235961Z"',
        "names no instant of the calendar (X.680 46.3)",
    ),
    ("47.3", 'a UTCTime ::= "161231235959Z"', None),
    ("47.3", 'a UTCTime ::= "161231235960Z"', "names no instant of the calendar (X.680 47.3)"),
)

#: What a constraint names is a value of the type it is applied to, in its extension root (X.680 50.8, 50.10, 50.11): the
#: type, a constraint that names such values, one that does not, and the value its refusal names.
WITHIN = (
    ("50.8", "ENUMERATED { a, b, ..., c }", "a | b", "a | c", "2"),
    ("50.8", "ENUMERATED { a, b, ..., c }", "a, ..., b", "a, ..., c", "2"),
    ("50.8", "CHOICE { a NULL, ..., b INTEGER }", "a : NULL", "b : 5", "b : 5"),
    ("50.8", "CHOICE { a NULL, ..., [[ b INTEGER ]] }", "a : NULL", "a : NULL | b : 5", "b : 5"),
    (
        "50.8",
        "SEQUENCE { a INTEGER, ..., b INTEGER OPTIONAL, ..., c INTEGER }",
        "{a 1, c 2}",
        "{a 1, b 5, c 2}",
        "{a 1, b 5, c 2}",
    ),
    ("50.8", "SET { a INTEGER, ..., [[ b INTEGER ]] }", "{a 1}", "{b 5, a 1}", "{b 5, a 1}"),
    ("50.10", "BOOLEAN (TRUE)", "TRUE", "TRUE | FALSE", "FALSE"),
    ("50.10", "ENUMERATED { a, b, c } (a | b)", "b", "b | c", "2"),
    ("50.10", "REAL (0..5)", "3", "3 | 7", "{mantissa 7, base 10, exponent 0}"),
    ("50.10", "REAL (0..5)", "1..5", "0..10", "{mantissa 1, base 10, exponent 1}"),
    ("50.10", "REAL (0<..5)", "MIN..3", "0<..3", "0"),
    ("50.10", "OCTET STRING (SIZE (2))", "'0000'H", "'0000'H | '00'H", "'00'H"),
    ("50.10", "BIT STRING (SIZE (2))", "'10'B", "'10'B | '1'B", "'1'B"),
    ("50.10", "IA5String (SIZE (1..2))", '"a"', '"a" | "abc"', '"abc"'),
    ("50.10", 'IA5String (FROM ("ab"))', '"ba"', '"a" | "abc"', '"abc"'),
    ("50.10", 'IA5String (FROM ("a".."d" EXCEPT "b"))', '"ad"', '"ad" | "b"', '"b"'),
    # what is left has "aa", and so the character "a" (51.7)
    ("50.10", 'IA5String (FROM (ALL EXCEPT "a") ^ SIZE (1..2))', '"a"', '"a" | "bcd"', '"bcd"'),
    # 50.5: what is taken away is the root of what stands behind EXCEPT
    (
        "50.10",
        "IA5String (SIZE (1..5) EXCEPT SIZE (1..2, ..., 3))",
        '"abc"',
        '"abc" | "ab"',
        '"ab"',
    ),
    ("50.10", 'IA5String (FROM ("a" | SIZE (0, ...)))', '"aa"', '"aa" | "b"', '"b"'),
    # an end that is left out, and the parts of a union that are not lists of values
    ("50.10", 'IA5String (FROM ("a"<.."c"))', '"bc"', '"b" | "a"', '"a"'),
    ("50.10", 'IA5String (FROM ("a"..<"c"))', '"ab"', '"b" | "c"', '"c"'),
    ("50.10", 'IA5String (FROM ("b".."d")) (FROM (MIN<..<MAX))', '"c"', '"c" | "b"', '"b"'),
    ("50.10", 'IA5String (FROM ("b".."d")) (FROM (MIN..<MAX))', '"bc"', '"b" | "d"', '"d"'),
    ("50.10", "IA5String (FROM (MIN..MAX) ^ SIZE (1))", '"z"', '"z" | "ab"', '"ab"'),
    ("50.10", 'IA5String (FROM ("a" | IA5String) ^ SIZE (1))', '"z"', '"z" | "ab"', '"ab"'),
    ("50.10", 'IA5String (("a" | IA5String) ^ SIZE (1))', '"z"', '"z" | "ab"', '"ab"'),
    # the characters of what a contained subtype has, whatever its size
    (
        "50.10",
        'IA5String (FROM (IA5String (FROM ("a".."c")) (SIZE (1))))',
        '"ab"',
        '"ab" | "ad"',
        '"ad"',
    ),
    ("50.10", "INTEGER (1..9 ^ (5 | MIN..MAX))", "7", "7 | 10", "10"),
    ("50.10", "REAL (0..5 ^ (1 | REAL))", "2", "2 | 7", "{mantissa 7, base 10, exponent 0}"),
    ("50.10", "REAL (0..9 | 1..2)", "5", "5 | 10", "{mantissa 1, base 10, exponent 1}"),
    ("50.10", "REAL (1..2 | 0..9)", "5", "5 | 10", "{mantissa 1, base 10, exponent 1}"),
    ("50.10", "OBJECT IDENTIFIER ({1 2 3} | {1 2 4})", "{1 2 4}", "{1 2 5}", "{1 2 5}"),
    ("50.10", "RELATIVE-OID ({3} | {4})", "{4}", "{4} | {5}", "{5}"),
    # MIN and MAX are the least and the greatest value that the EXCEPT leaves (51.4.4)
    ("50.10", "INTEGER (0..9 EXCEPT 0) (MIN<..5)", "2", "2 | 1", "1"),
    ("50.10", "INTEGER (0..9 EXCEPT 9) (5..<MAX)", "7", "7 | 8", "8"),
    ("50.11", 'IA5String ("a", ..., "b")', '"a"', '"a" | "b"', '"b"'),
    ("50.11", 'IA5String (FROM ("a", ..., "b"))', '"aa"', '"ab"', '"ab"'),
    ("50.11", "REAL (0..1, ..., 2)", "0.5", "2", "{mantissa 2, base 10, exponent 0}"),
    ("50.11", "OCTET STRING (SIZE (1, ..., 2))", "'00'H", "'0000'H", "'0000'H"),
    ("50.11", "ENUMERATED { a, b } (a, ..., b)", "a", "b", "1"),
)

#: The types of C.6's examples.
_MAPPED = "V ::= [0] INTEGER (0..30)\nW ::= [1] INTEGER (25..35)\nY ::= [2] INTEGER (31..35)\nx V ::= 29\n"

#: Constraints (X.680 49 to 53).
CONSTRAINTS = (
    ("49.7", "T ::= INTEGER (1..5 ^ 7..9)", "permits no value at all (X.680 49)"),
    ("49.7", "T ::= INTEGER ((1..5 ^ 7..9) | 6)", None),  # a set within one may be empty (J.4.4)
    (
        "49.7",
        'T ::= IA5String (FROM ("a") ^ FROM ("b") ^ SIZE (1..2))',
        "permits no value at all (X.680 49)",
    ),
    ("50.1", "T ::= INTEGER (1..9 EXCEPT 2 EXCEPT 3)", "expected ')', found 'EXCEPT'"),
    ("50.1", "T ::= INTEGER (ALL EXCEPT 3)", None),
    (
        "50.1",
        "T ::= INTEGER (1 | ALL EXCEPT 3)",
        "ALL EXCEPT among other elements is written in parentheses",
    ),
    ("50.1", "T ::= INTEGER (1..5, ..., 7, ...)", "expected ')', found ','"),
    ("50.10", "T ::= INTEGER (1..10)(5..9)\nU ::= INTEGER (1..10)(MIN..5)", None),
    ("50.10", "T ::= INTEGER (1..10)(0..20)", _NOT_IN_PARENT),
    ("C.6.1", _MAPPED + "T ::= W (x | 30)", None),
    (
        "C.6.1",
        _MAPPED + "T ::= W (x | 20)",
        "names 20, which the type it is applied to does not have",
    ),
    ("C.6.2", _MAPPED + "T ::= V (W | 24)", None),
    ("C.6.2", _MAPPED + "T ::= V (Y | 24)", _NOTHING_SHARED),
    (
        "C.6.2",
        _MAPPED + "T ::= V (0..20)(W | 4)",
        _NOTHING_SHARED,
    ),  # what the first constraint left
    ("C.6.2", "N ::= INTEGER (-9..-1)\nT ::= OCTET STRING (SIZE (N | 4))", _NOTHING_SHARED),
    # a SIZE is of numbers (51.5.3), whatever was said of the string before it
    (
        "C.6.2",
        "N ::= INTEGER (-9..-1)\nT ::= OCTET STRING (SIZE (1..4)) (SIZE (N))",
        _NOTHING_SHARED,
    ),
    (
        "C.6.2",
        'A ::= IA5String (FROM ("a".."f") ^ SIZE (1..4))\nT ::= NumericString (FROM (A | "1"))',
        _NOTHING_SHARED,
    ),
    ("C.6.2", "A ::= IA5String (SIZE (1))\nT ::= IA5String (SIZE (4)) (FROM (A))", None),
    ("C.6.2", 'A ::= IA5String (FROM ("1".."f"))\nT ::= NumericString (FROM (A | "1"))', None),
    # two types that share no character share the empty string, if both have it
    ("C.6.2", 'B ::= IA5String (FROM ("b"))\nT ::= IA5String (FROM ("a")) (B | "a")', None),
    (
        "C.6.2",
        'B ::= IA5String (FROM ("b"))\nT ::= IA5String (FROM ("a") ^ SIZE (1..3)) (B | "a")',
        _NOTHING_SHARED,
    ),
    # X.680's own example
    ("50.11", "A ::= INTEGER (1..6, ..., 73..80)\nT ::= A (73)", _NOT_IN_PARENT),
    # ... of a value set, of a component of the type, of a value that an object has, and of one that stands for a dummy
    ("50.8", "E ::= ENUMERATED { a, ..., b }\nb1 E ::= b\nV E ::= {a | b1}", _NOT_IN_PARENT),
    (
        "50.8",
        "E ::= ENUMERATED { a, ..., b }\n"
        "T ::= SEQUENCE { e E OPTIONAL } (WITH COMPONENTS { ..., e (b) })",
        "T.e: constraint (1) names 1, " + _NOT_IN_PARENT,
    ),
    (
        "50.10",
        'KLS ::= CLASS { &v IA5String }\no KLS ::= { &v "ab" }\nT ::= IA5String (SIZE (1)) (o.&v)',
        _NOT_IN_PARENT,
    ),
    (
        "50.10",
        'KLS ::= CLASS { &V IA5String (SIZE (1)) }\no KLS ::= { &V {"a" | "ab"} }',
        "o.&V: constraint",
    ),
    (
        "50.10",
        'P {IA5String : s} ::= IA5String (SIZE (1)) (s)\nT ::= P {"a"}\nU ::= P {"ab"}',
        "U[P]: constraint",
    ),
    # a size, or a type, may hold more than the parent does (51.5.3, 51.3)
    (
        "50.10",
        'A ::= IA5String (SIZE (1..9))\nT ::= IA5String (SIZE (1..5)) (SIZE (1..6)) (A) ("abcde")',
        None,
    ),
    (
        "51.1",
        "T ::= BOOLEAN (SIZE (1))",
        "SIZE constrains a string, a SEQUENCE OF or a SET OF, not BOOLEAN",
    ),
    (
        "51.1",
        "T ::= OBJECT IDENTIFIER (SIZE (3))",
        "SIZE constrains a string, a SEQUENCE OF or a SET OF, not OBJECT",
    ),
    (
        "51.1",
        "T ::= UTCTime (SIZE (13))",
        "SIZE constrains a string, a SEQUENCE OF or a SET OF, not UTCTime",
    ),
    ("51.1", 'T ::= IA5String ("a".."z")', "a value range constrains an INTEGER, a REAL or a DATE"),
    (
        "51.1",
        "T ::= ENUMERATED { a, b } (a..b)",
        "a value range constrains an INTEGER, a REAL or a DATE",
    ),
    ("51.2", "T ::= ENUMERATED { a, b(4), ..., c } (a | b)", None),
    (
        "51.2",
        "T ::= ENUMERATED { a, b(4) } (1)",
        "1 is the number of no item of ENUMERATED (X.680 20)",
    ),
    (
        "X.682 11.3",
        "T ::= INTEGER (CONTAINING BOOLEAN)",
        "a contents constraint applies only to OCTET STRING and to BIT STRING without a NamedBitList",
    ),
    ("51.3.1", "T ::= NULL (INCLUDES NULL)", None),
    ("51.3.1", "T ::= NULL (NULL)", None),
    (
        "51.3",
        "T ::= INTEGER (T)",
        "T: T is used as a contained subtype of itself (X.680 51.3)",
    ),
    (
        "51.3",
        "T ::= INTEGER (0..5 | U)\nU ::= INTEGER (T)",
        "T: U is used as a contained subtype of itself (X.680 51.3)",
    ),
    (
        "51.3",
        "T ::= INTEGER (BOOLEAN)",
        "contained subtype BOOLEAN is of type BOOLEAN, not a subtype of INTEGER",
    ),
    (
        "51.4.4",
        'T ::= IA5String (FROM ("ab".."z"))',
        "by 'ab', not a string of one character (X.680 51.4.4)",
    ),
    # no size is below zero, in the root, among the additions or taken out again
    *(
        (
            "51.5.3",
            f"T ::= IA5String ({written})",
            f"names the size {size}, and a size is an INTEGER (0..MAX)",
        )
        for written, size in (
            ("SIZE (-1)", -1),
            ("SIZE (-1..3)", -1),
            ("SIZE (-3..-1)", -3),
            ("SIZE (MIN..-1)", -1),
            ("SIZE (3 | -1)", -1),
            ("SIZE (-1..3 ^ 2)", -1),
            ("SIZE (4 EXCEPT -1)", -1),
            ("SIZE (ALL EXCEPT -1)", -1),
            ("SIZE (3, ..., -1)", -1),
            ("SIZE (-2, ..., 3)", -2),
            ("SIZE (3, ..., -2..-1)", -2),
            ("SIZE (4) | SIZE (-1..3)", -1),
            ("SIZE (-2) | SIZE (-1)", -2),
            ("SIZE (-2) EXCEPT SIZE (-1)", -2),
            ("SIZE (-2), ..., SIZE (-1)", -2),
            ("SIZE (1..4) ^ SIZE (-1..3)", -1),
            ("SIZE (4) EXCEPT SIZE (-1)", -1),
            ("SIZE (4), ..., SIZE (-1)", -1),
            ("FROM (SIZE (-1..1))", -1),
        )
    ),
    (
        "51.4.4, 51.5.3",
        "T ::= IA5String (SIZE (MIN..<0))",
        "(SIZE (0..<0)) permits no value at all",
    ),
    ("51.4.4, 51.5.3", "T ::= IA5String (SIZE (3 | MIN..<0, ..., 5))", None),
    ("51.4.4", "T ::= INTEGER (MIN..<0)", None),
    # which leaves out no end of the type's, so nothing asks for its least value, known here or not
    (
        "51.4.4",
        "KLV ::= CLASS { &v INTEGER }\nS KLV ::= { {&v -1} | {&v 5}, ... }\nT ::= INTEGER (S.&v) (MIN..<0)",
        None,
    ),
    (
        "51.5.3",
        "T ::= SEQUENCE (SIZE (-1..3)) OF NULL",
        "T: constraint (SIZE (-1..3)) names the size -1",
    ),
    (
        "51.5.3",
        "S ::= SEQUENCE { a IA5String }\nT ::= S (WITH COMPONENTS {a (SIZE (-1..3))})",
        "T.a: constraint (SIZE (-1..3)) names the size -1",
    ),
    (
        "51.5.3",
        "T ::= SEQUENCE (WITH COMPONENT (SIZE (-1..3))) OF IA5String",
        "T element: constraint (SIZE (-1..3)) names the size -1",
    ),
    # what a contained subtype has below zero is not among those the two share
    (
        "51.5.3",
        "N ::= INTEGER (-5..-1)\nT ::= IA5String (SIZE (N))",
        "contained subtype N shares no value with the type that governs it (X.680 C.6.2)",
    ),
    # nor is it written there, on a component or the elements of a list
    *(
        ("51.5.3", f"N ::= INTEGER (-1..3)\n{held}\nU ::= T ({inner})", None)
        for held, inner in (
            ("T ::= SEQUENCE OF IA5String", "WITH COMPONENT (SIZE (N))"),
            ("T ::= SEQUENCE { a IA5String }", "WITH COMPONENTS {a (SIZE (N))}"),
            ("T ::= SEQUENCE { a SET OF NULL }\nS ::= T (WITH COMPONENTS {a (SIZE (N))})", "S"),
        )
    ),
    (
        "51.5.3",
        "least INTEGER ::= -1\nT ::= IA5String (SIZE (least..5))",
        "T: SIZE bound 'least' is -1, not a non-negative integer (X.680 51.5)",
    ),
    ("51.5.3", "T ::= IA5String (SIZE (5..1))", "permits no value at all (X.680 49)"),
    ("51.7", "T ::= IA5String (FROM (SIZE (1)))", None),
    (
        "51.7",
        'T ::= OCTET STRING (FROM ("a"))',
        "FROM constrains a restricted character string, not OCTET STRING",
    ),
    (
        "51.7.3",
        'T ::= NumericString (FROM ("0".."9" | "#"))',
        "which is no character of NumericString (X.680 41)",
    ),
    ("51.7.3", 'T ::= PrintableString (FROM ("0".."z"))', None),
    (
        "51.7.3",
        'T ::= PrintableString (FROM ("!".."z"))',
        "which is no character of PrintableString (X.680 41)",
    ),
    (
        "51.7.3",
        'x IA5String ::= "A"\nT ::= NumericString (FROM (x))',
        "which is no character of NumericString (X.680 41)",
    ),
    ("51.8.4", "T ::= SEQUENCE (WITH COMPONENT (1..5)) OF INTEGER", None),
    # on the type it stands in, which is not complete there
    (
        "51.8.6",
        "T ::= SEQUENCE { a INTEGER, b T (WITH COMPONENTS {..., b ABSENT}) OPTIONAL }",
        None,
    ),
    (
        "51.8.4",
        "T ::= SEQUENCE OF INTEGER (WITH COMPONENT (1..5))",
        "WITH COMPONENT constrains a SEQUENCE OF",
    ),
    (
        "51.8.5",
        "U ::= SEQUENCE { a INTEGER OPTIONAL }\nT ::= U (WITH COMPONENTS {a PRESENT})",
        None,
    ),
    (
        "51.8.5",
        "T ::= INTEGER (WITH COMPONENTS {mantissa (1..5), base (2)})",
        "WITH COMPONENTS constrains a type with components, not INTEGER (X.680 51.8.5)",
    ),
    (
        "51.8.5",
        "T ::= OCTET STRING (WITH COMPONENTS {..., base (2)})",
        "WITH COMPONENTS constrains a type with",
    ),
    ("51.9", 'T ::= IA5String (PATTERN "[a-z]#(1,5)")', None),
    (
        "51.9",
        'T ::= INTEGER (PATTERN "[a-z]")',
        "PATTERN constrains a restricted character string, not INTEGER",
    ),
    (
        "51.9",
        'T ::= ObjectDescriptor (PATTERN "a")',
        "PATTERN constrains a restricted character string, not Object",
    ),
    # which is wrong wherever the pattern comes from
    (
        "51.9",
        "T ::= INTEGER (PATTERN gone)",
        "PATTERN constrains a restricted character string, not INTEGER",
    ),
    # no string is of two characters and in a range of one character each, so EXCEPT takes the empty string alone
    ("51.7", 'T ::= IA5String (ALL EXCEPT FROM (SIZE (2) ^ ("a".."c"))) ("a")', None),
    ("53.4", "T ::= INTEGER (1..5, ... ! 7)\nU ::= INTEGER (1..5, ... ! BOOLEAN : TRUE)", None),
)

_NO_ELEMENT = "expected a subtype element, found "
_NO_BRACES = "a braced value needs a SEQUENCE OF / SET OF or OBJECT IDENTIFIER type, not "
_A_PATTERN = "PATTERN takes a character string, or a reference to one (X.680 51.9.2)"
_ALONE = "is written alone, without an extension marker or another element (X.680 51.8.3)"
_OPEN = "an open type takes a type as its constraint, and no value (X.680 51.1, 51.6)"
_ONLY_THESE = "FROM holds a value, a type, a range or a SIZE, and no other element (X.680 51.7.3)"
_ORDERED = "a range in a FROM is of the characters of a BMPString, IA5String, NumericString, "
_OF_ITSELF = "is used as a contained subtype of itself (X.680 51.3)"

#: Types with parts, for what a constraint says of those.
_S = "S ::= SEQUENCE { a INTEGER (1..5) OPTIONAL, b IA5String OPTIONAL, c NULL, d INTEGER DEFAULT 5 }\n"
_C = "C ::= CHOICE { a INTEGER, b SEQUENCE { x BOOLEAN OPTIONAL }, c NULL }\n"
_K = "K ::= CLASS { &T }\n"
_O = "O ::= SEQUENCE { o OCTET STRING, n INTEGER }\n"

#: What the elements of a constraint are written as (X.680 50.1, 51), and what those of a type with parts say of its
#: parts.
SUBTYPES = (
    *(
        ("50.1", f"T ::= INTEGER ({written})", words)
        for written, words in (
            ("", _NO_ELEMENT + "')'"),
            ("...", "a set of values has values before `...` (X.680 50.1)"),
            ("1 | ...", _NO_ELEMENT + "'...'"),
            ("1, ..., ...", _NO_ELEMENT + "'...'"),
            ("1, ..., ", _NO_ELEMENT + "')'"),
            ("1, 2", "expected '...', found '2'"),
            ("1 2", "expected ')', found '2'"),
            ("| 5", _NO_ELEMENT + "'|'"),
            ("5 |", _NO_ELEMENT + "')'"),
            ("5 ^ ^ 5", _NO_ELEMENT + "'^'"),
            ("5 EXCEPT", _NO_ELEMENT + "')'"),
            ("ALL", "expected 'EXCEPT', found ')'"),
            ("(5)", None),
            ("((1..9 EXCEPT (2 | 3)) | 11)", None),
        )
    ),
    ("50.1", "V INTEGER ::= {...}", "a set of values has values before `...` (X.680 50.1)"),
    *(
        ("51.1", f"T ::= INTEGER ({written})", _NO_ELEMENT + found)
        for written, found in (
            ("= 5", "'='"),
            ("< 5", "'<'"),
            (": 5", "':'"),
            (". 5", "'.'"),
            ("; 5", "';'"),
            ("] 5", "']'"),
            ("[[5]]", "'[['"),
            ("&a", "'&a'"),
            ("@a", "'@'"),
        )
    ),
    ("51.1", "T ::= INTEGER (5 :)", "expected ')', found ':'"),
    ("51.1", "T ::= INTEGER ([5])", "expected a type, found ')'"),
    ("51.1", "T ::= INTEGER ({ ; })", "brace content is neither a value list, a SEQUENCE value"),
    # a value of the type that the constraint is on
    ("51.2.2", "T ::= INTEGER ({5})", _NO_BRACES + "INTEGER"),
    ("51.2.2", "T ::= INTEGER ({})", "a SEQUENCE or SET value is not a value of INTEGER"),
    ("51.2.2", "T ::= NULL ({})", "a SEQUENCE or SET value is not a value of NULL"),
    ("51.2.2", "T ::= INTEGER (TRUE)", "a BOOLEAN value is not a value of INTEGER"),
    ("51.2.2", "V INTEGER ::= {{1}}", _NO_BRACES + "INTEGER"),
    ("51.2.2", "V INTEGER ::= {{{{1}}}}", _NO_BRACES + "INTEGER"),
    ("51.2.2", "T ::= INTEGER\nV T ::= {{&a 5}}", "brace content is neither a value list"),
    ("51.2.2", "T ::= BIT STRING ({} | '01'B)", None),
    ("51.2.2", "T ::= SEQUENCE ({1, 2} | {}) OF INTEGER", None),
    (
        "51.2.2",
        "T ::= SEQUENCE ({1, TRUE}) OF INTEGER",
        "a BOOLEAN value is not a value of INTEGER",
    ),
    ("51.2.2", _S + 'T ::= S ({a 1, c NULL} | {b "x", c NULL, d 6})', None),
    ("51.2.2", _S + "T ::= S ({a TRUE, c NULL})", "a BOOLEAN value is not a value of INTEGER"),
    ("51.2.2", _S + "T ::= S ({a 1})", "T: S value lacks c"),
    ("51.2.2", _S + "T ::= S ({c NULL, e 1})", "e"),
    ("51.2.2", _C + "T ::= C (a:5 | b:{x TRUE} | c:NULL)", None),
    ("51.2.2", _C + "T ::= C (e:5)", "e"),
    ("51.2.2", _C + "T ::= C ({a})", _NO_BRACES + "C"),
    ("51.3.1", "T ::= INTEGER (INCLUDES)", "expected a type, found ')'"),
    ("51.3.1", "T ::= INTEGER (INCLUDES 5)", "expected a type, found '5'"),
    ("51.3.2", _S + "U ::= S (WITH COMPONENTS {..., a PRESENT})\nT ::= S (U | {c NULL})", None),
    (
        "51.3.2",
        _S + "U ::= SEQUENCE { a INTEGER }\nT ::= S (U)",
        "are apart at a (X.680 51.3, C.3)",
    ),
    (
        "51.3.2",
        "T ::= ENUMERATED { a, b } (U)\nU ::= ENUMERATED { a, c }",
        "are apart at b (X.680 51.3)",
    ),
    ("51.3.2", "T ::= ENUMERATED { a, b } (U)\nU ::= ENUMERATED { a, b }", None),
    ("51.3.2", _S + "T ::= S (C)\n" + _C, "not a subtype of S (X.680 51.3)"),
    # a range is one of numbers or of times
    ("51.4.2", "T ::= BOOLEAN (MIN..MAX)", "a value range constrains an INTEGER, a REAL or a DATE"),
    ("51.4.2", _S + "T ::= S (MIN..MAX)", "a value range constrains an INTEGER, a REAL or a DATE"),
    ("51.4.3", "T ::= INTEGER (1..)", "expected a value, found ')'"),
    ("51.4.3", "T ::= INTEGER (..5)", _NO_ELEMENT + "'..'"),
    ("51.4.3", "T ::= INTEGER (0..X)\nX ::= INTEGER", "expected a value, found 'X'"),
    ("51.4.3", "T ::= INTEGER (MAX)", "MIN is a range's lower endpoint and MAX its upper one"),
    ("51.4.3", "T ::= INTEGER (MIN)", "is a subtype element only in a range (X.680 51.4)"),
    ("51.5.1", "T ::= IA5String (SIZE)", "expected '(', found ')'"),
    ("51.5.1", "T ::= IA5String (SIZE 5)", "expected '(', found '5'"),
    # a constraint on an INTEGER (0..MAX)
    ("51.5.3", "N ::= INTEGER (2..5)\nT ::= IA5String (SIZE (N ^ (1..3 | 7)))", None),
    *(
        ("51.5.3", f"N ::= INTEGER (-1..3)\nT ::= IA5String (SIZE ({written}))", None)
        for written in (
            "N",
            "INTEGER (-1..3)",
            "7 | N",
            "N, ..., 7",
            "7, ..., N",
            "N ^ (2 | 7)",
            "ALL EXCEPT N",
        )
    ),
    *(
        ("51.5.3", f"T ::= IA5String (SIZE ({written}))", said)
        for written, said in (
            ('"a"', '("a"): a character string is not a value of INTEGER'),
            ("1..5 | 1.5", "exponent -1}): a REAL value is not a value of INTEGER"),
            ("NULL", "(NULL): NULL is not a value of INTEGER"),
            (
                "SIZE (1)",
                "(SIZE (1)): SIZE constrains a string, a SEQUENCE OF or a SET OF, not INTEGER",
            ),
            (
                'FROM ("a")',
                '(FROM ("a")): FROM constrains a restricted character string, not INTEGER',
            ),
            (
                'PATTERN "a"',
                '(PATTERN "a"): PATTERN constrains a restricted character string, not INT',
            ),
            (
                "WITH COMPONENTS {a}",
                "(WITH COMPONENTS { a }): WITH COMPONENTS constrains a type with",
            ),
        )
    ),
    ("51.6.2", _K + "T ::= K.&T (INTEGER)\nU ::= K.&T (NULL)\nV ::= K.&T (INTEGER | T)", None),
    (
        "51.6.2",
        _K
        + "N ::= INTEGER\nT ::= K.&T (N)\nU ::= K.&T (N (CONSTRAINED BY {}))\nV ::= K.&T ([7] N | N)",
        None,
    ),
    *(
        ("51.6.2", _K + f"T ::= K.&T ({written})", _OPEN)
        for written in ("5", "TRUE", "{}", "{1, 2}", "a:5", "INTEGER : 5", "1..5", "MIN..MAX")
    ),
    ("51.6.2", _K + "T ::= K.&T (SIZE (1))", "SIZE constrains a string, a SEQUENCE OF or a SET OF"),
    ("51.6.2", _K + "T ::= K.&T (WITH COMPONENTS {a})", "constrains a type with components, not"),
    ("51.7.1", "T ::= IA5String (FROM)", "expected '(', found ')'"),
    ("51.7.1", 'T ::= IA5String (FROM "a")', "expected '(', found 'a'"),
    # values of the string type, in each of their notations (41.8)
    (
        "51.7.3",
        'lf IA5String ::= {0, 10}\nT ::= IA5String (FROM ({lf, "abc"} | {0, 9}))\n'
        'U ::= UTF8String (FROM ({0, 0, 0, 65}..{0, 0, 0, 90} | {"ab", {0, 0, 0, 133}}, ..., "z"))',
        None,
    ),
    ("51.7.3", "T ::= IA5String (FROM ({0, 0, 0, 65}))", _CELLS),
    ("51.7.3", "T ::= UTF8String (FROM ({4, 1}..{4, 2}))", _CELLS),
    ("51.7.3", 'T ::= IA5String (FROM ("a" | 5))', "an INTEGER value is not a value of IA5String"),
    # Table 11: a range is one of characters in an order, which seven of the string types have
    *(
        ("51.1", f"T ::= {string} (FROM ({written}))", None)
        for string in ("BMPString", "IA5String", "PrintableString", "UTF8String", "VisibleString")
        for written in ('"a".."z"', '"a"..MAX', "MIN..MAX")
    ),
    ("51.1", 'T ::= NumericString (FROM ("0".."4" | "8"..MAX))', None),
    ("51.1", 'T ::= UniversalString (FROM ("a".."z" | MIN.."Z"))', None),
    *(
        ("51.1", f"T ::= {string} (FROM ({written}))", _ORDERED)
        for string in ("TeletexString", "VideotexString", "GraphicString", "GeneralString")
        for written in ('"a".."z"', '"a" | "b"..MAX', "MIN..MAX")
    ),
    ("51.1", 'T ::= ObjectDescriptor (FROM ("a".."z"))', _ORDERED),
    ("51.1", 'T ::= GeneralString (FROM ("a" | "xyz"))\nU ::= ObjectDescriptor (FROM ("a"))', None),
    (
        "51.4.4",
        'T ::= UniversalString (FROM ("a"..MAX))',
        "is the last of 2^32 character values (X.691 30.5.3), which no character here has",
    ),
    (
        "51.7.3",
        "T ::= IA5String (FROM (TRUE..FALSE))",
        "a BOOLEAN value is not a value of IA5String",
    ),
    *(
        ("51.7.3", f"T ::= IA5String (FROM ({written}))", _ONLY_THESE)
        for written in ('FROM ("a")', '"a" | PATTERN "b"', "WITH COMPONENT (1)", 'SETTINGS "x"')
    ),
    # one with a contents, a table or a user-defined constraint in it has no other element beside it
    ("51.8.3", _O + "T ::= O (WITH COMPONENTS {o (CONTAINING INTEGER), n (1)})", None),
    (
        "51.8.3",
        _O + "T ::= O ((WITH COMPONENTS {..., o (CONSTRAINED BY {})})) ({o ''H, n 1})",
        None,
    ),
    *(
        ("51.8.3", _O + f"T ::= O ({written})", _ALONE)
        for written in (
            "WITH COMPONENTS {o (CONTAINING INTEGER)} | {o ''H, n 1}",
            "WITH COMPONENTS {o (CONTAINING INTEGER), n (1)} | {o ''H, n 1}",
            "{o ''H, n 1} | WITH COMPONENTS {o (CONTAINING INTEGER)}",
            "WITH COMPONENTS {o (CONTAINING INTEGER)} ^ WITH COMPONENTS {n (1)}",
            "WITH COMPONENTS {o (CONTAINING INTEGER)}, ...",
            "WITH COMPONENTS {n (1)}, ..., WITH COMPONENTS {o (CONTAINING INTEGER)}",
            "ALL EXCEPT WITH COMPONENTS {o (CONSTRAINED BY {})}",
            "WITH COMPONENTS {n (1)} EXCEPT (WITH COMPONENTS {o (CONSTRAINED BY {})})",
        )
    ),
    (
        "51.8.3",
        _O + "P ::= SEQUENCE { o O }\n"
        "T ::= P (WITH COMPONENTS {o (WITH COMPONENTS {o (CONTAINING INTEGER)})} | {o {o ''H, n 1}})",
        _ALONE,
    ),
    # what it leaves a component or the elements is held to what their own constraints leave
    *(
        (
            "51.8.9",
            f"T ::= SEQUENCE {{ a IA5String ({own}) }} (WITH COMPONENTS {{a ({inner})}})",
            words,
        )
        for own, inner, words in (
            ("SIZE (1..2)", "SIZE (2..3)", None),
            (
                "SIZE (1..2)",
                "SIZE (3)",
                "T.a: constraint (SIZE (1..2) ^ SIZE (3)) permits no value at all",
            ),
            ('FROM ("ab")', 'FROM ("bc")', None),
            ('FROM ("ab")', 'FROM ("cd")', "permits no character of"),
        )
    ),
    ("51.8.4", "T ::= SEQUENCE (WITH COMPONENT) OF INTEGER", "expected '(', found ')'"),
    ("51.8.4", "T ::= SEQUENCE (WITH COMPONENT 5) OF INTEGER", "expected '(', found '5'"),
    ("51.8.4", "T ::= SEQUENCE (WITH) OF INTEGER", "expected 'COMPONENTS', found ')'"),
    ("51.8.4", "T ::= SET (WITH COMPONENT (TRUE)) OF INTEGER", "a BOOLEAN value is not a value of"),
    ("51.8.4", "T ::= SET (WITH COMPONENT (6..9)) OF INTEGER (1..5)", _NOT_IN_PARENT),
    ("51.8.4", _S + "T ::= S (WITH COMPONENT (1))", "WITH COMPONENT constrains a SEQUENCE OF"),
    ("51.8.5", _S + "T ::= S (WITH COMPONENTS)", "expected '{', found ')'"),
    *(
        ("51.8.5", _S + f"T ::= S (WITH COMPONENTS {{{written}}})", words)
        for written, words in (
            ("", "expected identifier, found '}'"),
            ("...", "expected ',', found '}'"),
            ("..., ", "expected identifier, found '}'"),
            ("a, ...", "expected identifier, found '...'"),
            ("a PRESENT (1)", "expected '}', found '('"),
            ("a (1) (2)", "expected '}', found '('"),
            ("a PRESENT ABSENT", "expected '}', found 'ABSENT'"),
            ("A PRESENT", "expected identifier, found 'A'"),
            ("a b", "expected '}', found 'b'"),
        )
    ),
    (
        "51.8.5",
        "T ::= SEQUENCE (WITH COMPONENTS {a}) OF INTEGER",
        "constrains a type with components",
    ),
    ("51.8.5", "T ::= DATE (WITH COMPONENTS {years ABSENT})", "constrains a type with components"),
    (
        "51.8.5",
        "T ::= EXTERNAL (WITH COMPONENTS {..., data-value-descriptor ABSENT})\n"
        "U ::= DURATION (WITH COMPONENTS {..., years ABSENT})",
        None,
    ),
    # which components are listed, in what order
    ("51.8.6", _S + "T ::= S (WITH COMPONENTS {a, b ABSENT, c, d (5)})", None),
    ("51.8.6", _S + "T ::= S (WITH COMPONENTS {..., b PRESENT, d})", None),
    (
        "51.8.6",
        _S + "T ::= S (WITH COMPONENTS {b ABSENT, a PRESENT})",
        "WITH COMPONENTS names 'a' out of the order of S's components (X.680 51.8.6)",
    ),
    (
        "51.8.6",
        _S + "T ::= S (WITH COMPONENTS {e PRESENT})",
        "S has no such component (X.680 51.8.6)",
    ),
    ("51.8.6", _S + "T ::= S (WITH COMPONENTS {a, a})", "names 'a' twice (X.680 51.8.6)"),
    ("51.8.6", _C + "T ::= C (WITH COMPONENTS {c, a})", None),
    ("51.8.6", _C + "T ::= C (WITH COMPONENTS {c, a, c})", "names 'c' twice (X.680 51.8.6)"),
    (
        "51.8.6",
        _C + "T ::= C (WITH COMPONENTS {..., e})",
        "C has no such alternative (X.680 51.8.6)",
    ),
    (
        "51.8.6",
        "T ::= SET { a INTEGER OPTIONAL, b INTEGER OPTIONAL } (WITH COMPONENTS {b ABSENT, a PRESENT})",
        None,
    ),
    (
        "51.8.6",
        "T ::= SEQUENCE { a INTEGER, ..., [[ b INTEGER ]], c NULL } (WITH COMPONENTS {..., b (1), c})",
        None,
    ),
    # each constraint is one on the component's own type
    (
        "51.8.9",
        _S + "T ::= S (WITH COMPONENTS {..., a (TRUE)})",
        "a BOOLEAN value is not a value of",
    ),
    ("51.8.9", _S + "T ::= S (WITH COMPONENTS {..., a (6)})", _NOT_IN_PARENT),
    ("51.8.9", _S + 'T ::= S (WITH COMPONENTS {..., b (SIZE (0..5) ^ FROM ("a".."z"))})', None),
    ("51.8.9", _S + "T ::= S (WITH COMPONENTS {..., a (SIZE (1))})", "SIZE constrains a string"),
    ("51.8.9", _C + "T ::= C (WITH COMPONENTS {b (WITH COMPONENTS {x PRESENT})})", None),
    (
        "51.8.9",
        _C + "T ::= C (WITH COMPONENTS {b (WITH COMPONENTS {y PRESENT})})",
        "T.b: WITH COMPONENTS names 'y'",
    ),
    # a component's type that is only itself is none, whatever is said of it
    *(
        ("51.8.9", f"T ::= {written}", words)
        for written, words in (
            (
                "SEQUENCE { a B OPTIONAL } (WITH COMPONENTS {..., a PRESENT})\nB ::= B",
                "type 'B' is defined as itself",
            ),
            (
                "SEQUENCE { a B OPTIONAL } (WITH COMPONENTS {..., a (5)})\nB ::= C\nC ::= B",
                "type 'B' is defined as itself",
            ),
            ("SEQUENCE (WITH COMPONENT (5)) OF B\nB ::= B", _NO_TYPE),
        )
    ),
    # presence is a word on a component marked OPTIONAL
    *(
        ("51.8.10.1", _S + f"T ::= S (WITH COMPONENTS {{..., {written}}})", words)
        for written, words in (
            ("a PRESENT, b ABSENT", None),
            ("a OPTIONAL", None),
            (
                "c PRESENT",
                "PRESENT constrains a component marked OPTIONAL (X.680 51.8.10.1), and 'c'",
            ),
            (
                "c ABSENT",
                "ABSENT constrains a component marked OPTIONAL (X.680 51.8.10.1), and 'c'",
            ),
            (
                "c OPTIONAL",
                "OPTIONAL constrains a component marked OPTIONAL (X.680 51.8.10.1), and",
            ),
            (
                "d PRESENT",
                "PRESENT constrains a component marked OPTIONAL (X.680 51.8.10.1), and 'd'",
            ),
        )
    ),
    (
        "51.8.10.1",
        "T ::= SEQUENCE { a NULL, ..., b NULL } (WITH COMPONENTS {..., b PRESENT})",
        "PRESENT constrains a component marked OPTIONAL (X.680 51.8.10.1), and 'b'",
    ),
    ("51.8.10.2", _C + "T ::= C (WITH COMPONENTS {..., a PRESENT, b ABSENT})", None),
    (
        "51.8.10.2",
        _C + "T ::= C (WITH COMPONENTS {a PRESENT, b PRESENT})",
        "WITH COMPONENTS has PRESENT for 'a' and for 'b', and a value has one alternative (X.680 51.8.10.2)",
    ),
    (
        "51.8.10.2",
        _C + "T ::= C (WITH COMPONENTS {a OPTIONAL})",
        "is constrained to be PRESENT or ABSENT (X.680 51.8.10.2), and 'a' of C is OPTIONAL there",
    ),
    # a type in the parts of itself is there when they are constrained, wherever it is written
    (
        "51.8.9",
        "T ::= SEQUENCE { n INTEGER, t T (WITH COMPONENTS {..., n (1..3)}) OPTIONAL }",
        None,
    ),
    (
        "51.8.9",
        "T ::= SEQUENCE { n INTEGER, t T (WITH COMPONENTS {..., n (TRUE)}) OPTIONAL }",
        "T.t.n: constraint (TRUE): a BOOLEAN value is not a value of INTEGER",
    ),
    (
        "51.8.9",
        "T ::= SEQUENCE { n INTEGER, t T (WITH COMPONENTS {..., m (1..3)}) OPTIONAL }",
        "T.t: WITH COMPONENTS names 'm', and T has no such component (X.680 51.8.6)",
    ),
    ("51.8.9", "L ::= SEQUENCE OF M\nM ::= CHOICE { l L (SIZE (1..3)), n NULL }", None),
    ("51.8.9", "L ::= SEQUENCE OF M\nM ::= CHOICE { l L (5), n NULL }", "is not a value of"),
    (
        "51.8.9",
        "T ::= SEQUENCE { u U OPTIONAL, n INTEGER OPTIONAL }\nU ::= T (WITH COMPONENTS {..., n PRESENT})\n"
        "X ::= U (WITH COMPONENTS {..., n (7)})\nY ::= T (U)",
        None,
    ),
    # A constraint that needs a type still being built, for a value of it or for what the type itself contains, is read
    # when that type is there: `test_no_order_of_the_assignments_makes_a_module_legal_or_not` writes these in others.
    (
        "3.8.61",
        "A ::= B (WITH COMPONENTS {..., a (0..5)})\nB ::= SEQUENCE { a INTEGER, t C OPTIONAL }\n"
        "C ::= SEQUENCE ({{a 1}, {a 2, t {}}} | {}) OF A",
        None,
    ),
    (
        "3.8.61",
        "A ::= B (WITH COMPONENTS {..., a (0..5)})\nB ::= SEQUENCE { a INTEGER, t C OPTIONAL }\n"
        "C ::= SEQUENCE ({{a TRUE}}) OF A",
        "C.a: a BOOLEAN value is not a value of INTEGER",
    ),
    (
        "3.8.61",
        "A ::= C (B | c : a : 3)\nB ::= C (c : c : a : 0)\nC ::= CHOICE { a INTEGER, b IA5String, c A, d B }",
        None,
    ),
    (
        "3.8.61",
        "A ::= CHOICE { a SEQUENCE { a B, b B ({b : NULL, a : {a {}}}) OPTIONAL }, b NULL }\nB ::= SEQUENCE OF A",
        None,
    ),
    (
        "3.8.61",
        "A ::= CHOICE { a SEQUENCE { a B, b B ({c : NULL}) OPTIONAL }, b NULL }\nB ::= SEQUENCE OF A",
        "A.a.b: 'c' is not an alternative of A",
    ),
    (
        "3.8.61",
        "A ::= SEQUENCE (WITH COMPONENT ({{n 1}} | {})) OF B\nB ::= SEQUENCE OF C\n"
        "C ::= SEQUENCE { n INTEGER, t A OPTIONAL }",
        None,
    ),
    (
        "3.8.61",
        "A ::= SEQUENCE { a INTEGER, b B OPTIONAL } (CONSTRAINED BY {B : {{a 1}}})\nB ::= SEQUENCE OF A",
        None,
    ),
    (
        "3.8.61",
        'A ::= SEQUENCE { a INTEGER, b B OPTIONAL } (CONSTRAINED BY {B : {{a "x"}}})\nB ::= SEQUENCE OF A',
        "A.a: a character string is not a value of INTEGER",
    ),
    (
        "51.8.9",
        "A ::= SEQUENCE { a B OPTIONAL, b INTEGER } (WITH COMPONENTS {..., a (WITH COMPONENTS {..., x (D)})})\n"
        "B ::= SEQUENCE { x C, y A OPTIONAL }\nC ::= SEQUENCE { t B OPTIONAL, n INTEGER }\n"
        "D ::= C (WITH COMPONENTS {..., n (1)})",
        None,
    ),
    ("51.9.1", "T ::= IA5String (PATTERN)", _A_PATTERN),
    ("51.9.2", "T ::= IA5String (PATTERN 5)", _A_PATTERN),
    ("51.9.2", 'T ::= IA5String (PATTERN "a" "b")', "expected ')', found 'b'"),
    ("51.9.2", 'p UTF8String ::= "a*"\nT ::= IA5String (PATTERN p)', None),
    (
        "51.9.2",
        "p INTEGER ::= 5\nT ::= IA5String (PATTERN p)",
        "'p' is a value of INTEGER, which is none of UniversalString (X.680 C.6.1)",
    ),
    ("51.10.1", "T ::= TIME (SETTINGS)", "expected cstring, found ')'"),
    ("51.10.1", "T ::= TIME (SETTINGS 5)", "expected cstring, found '5'"),
    ("51.10.2", 'T ::= DATE (SETTINGS "Basic=Date")', "SETTINGS constrains a TIME type, not DATE"),
)

_THREE = (
    "it has the components mantissa, base and exponent, once each, in that order (X.680 51.8.6)"
)
_LIST = "P {INTEGER : n} ::= REAL (WITH COMPONENTS {mantissa (0..n), base (2), exponent (0..3)})\n"

#: A REAL's constraints: its values and ranges (X.680 51.2, 51.4), and its component lists (21.5, 51.8), whose text a
#: parameterized type's dummies may stand in (X.683 9).
REALS = (
    ("21.3", "T ::= REAL (1.5 | {mantissa 3, base 2, exponent -1} | -0 | NOT-A-NUMBER)", None),
    (
        "21.5",
        "T ::= REAL ({mantissa 0, base 2, exponent 1})",
        "a REAL in braces has a mantissa that is not 0 and base 2 or 10 (X.680 21.5)",
    ),
    (
        "21.5",
        "T ::= REAL (WITH COMPONENTS {mantissa (1), sign (2)})",
        "exponent, and no other (21.5)",
    ),
    # a list holds no zero (21.5 NOTE 2)
    ("21.5", "T ::= REAL (WITH COMPONENTS {mantissa (0), base (2)})", "permits no value at all"),
    ("21.5", "T ::= REAL (0 ^ WITH COMPONENTS {base (2)})", "permits no value at all (X.680 49)"),
    ("21.5", "T ::= REAL (0 | WITH COMPONENTS {base (2)}) (0)", None),
    (
        "21.5",
        "T ::= REAL (WITH COMPONENTS {base (3)})",
        "(3) names 3, which the type it is applied to",
    ),
    ("21.8", "T ::= SEQUENCE { a REAL (WITH COMPONENTS {base (2)}) DEFAULT 1.5 }", None),
    ("51.2.2", "T ::= INTEGER (1.5)", "a REAL value is not a value of INTEGER"),
    ("51.2.2", "T ::= BOOLEAN (-0)", "a REAL value is not a value of BOOLEAN"),
    ("51.2.2", 'T ::= REAL ("a")', "a character string is not a value of REAL"),
    (
        "51.3",
        "T ::= REAL (I)\nI ::= INTEGER",
        "is of type INTEGER, not a subtype of REAL (X.680 51.3)",
    ),
    ("51.3", "T ::= REAL (B)\nB ::= REAL (0 | WITH COMPONENTS {base (2)})", None),
    ("51.4.2", "T ::= REAL (MIN<..-0 | 0.5..<{mantissa 3, base 2, exponent -1} | 7<..MAX)", None),
    ("51.4.2", "T ::= REAL (PLUS-INFINITY<..MAX)", None),  # NOT-A-NUMBER is above every other
    ("51.4.2", "T ::= REAL (PLUS-INFINITY<..<MAX)", "permits no value at all (X.680 49)"),
    ("51.4.2", "T ::= REAL (NOT-A-NUMBER..0)", "permits no value at all (X.680 49)"),
    ("51.4.2", "T ::= REAL (0..-0)", "permits no value at all (X.680 49)"),
    ("51.4.2", "T ::= REAL (1..5) (1.5..2)", None),
    ("51.4.4", "T ::= REAL (-0<)", "`Value <` is a subtype element only in a range (X.680 51.4)"),
    ("51.4.4", "T ::= REAL (1.5<)", "`Value <` is a subtype element only in a range (X.680 51.4)"),
    (
        "51.8.4",
        "T ::= REAL (WITH COMPONENT (1))",
        "WITH COMPONENT constrains a SEQUENCE OF or a SET OF",
    ),
    ("51.8.5", "T ::= REAL (WITH COMPONENTS {..., base (2)})", None),
    ("51.8.5", "T ::= REAL (WITH COMPONENTS {mantissa, exponent (-9..9)} | 1.5, ..., 7)", None),
    ("51.8.5", "T ::= REAL (WITH COMPONENTS {...})", "expected ',', found '}'"),
    ("51.8.6", "T ::= REAL (WITH COMPONENTS {base (2), mantissa (1)})", _THREE),
    ("51.8.6", "T ::= REAL (WITH COMPONENTS {base (2), base (2)})", _THREE),
    (
        "51.8.10.1",
        "T ::= REAL (WITH COMPONENTS {mantissa (1) PRESENT, base (2)})",
        "PRESENT constrains a component marked OPTIONAL (X.680 51.8.10.1), and a REAL's mantissa is not",
    ),
    (
        "51.8.10.1",
        "T ::= REAL (WITH COMPONENTS {exponent ABSENT})",
        "ABSENT constrains a component marked OPTIONAL (X.680 51.8.10.1), and a REAL's exponent is not",
    ),
    (
        "X.682 11.3",
        "T ::= REAL (WITH COMPONENTS {mantissa (CONTAINING INTEGER), base (2)})",
        "a contents constraint applies only to OCTET STRING",
    ),
    (
        "51.9",
        'T ::= REAL (PATTERN "a")',
        "PATTERN constrains a restricted character string, not REAL",
    ),
    ("51.10", 'T ::= REAL (SETTINGS "Basic=Date")', "SETTINGS constrains a TIME type, not REAL"),
    ("X.683 9", "P {REAL : r} ::= REAL (0..r)\nT ::= P {1.5}\nU ::= P {PLUS-INFINITY}", None),
    (
        "X.683 9",
        "P {REAL : r} ::= Q {REAL (0.5..r)}\nQ {X} ::= SEQUENCE {x X}\nT ::= P {1.5}\nU ::= P {2.5}",
        None,
    ),
    (
        "X.683 9",
        "P {REAL : r, X} ::= SEQUENCE {x X, y P {r, REAL (0.5..5)} OPTIONAL, z REAL (0..r)}\nT ::= P {5, NULL}",
        None,
    ),
    ("X.683 9", _LIST + "T ::= P {5}\nU ::= P {7}", None),
    ("X.683 9", _LIST + "n INTEGER ::= 9\nT ::= P {5}", None),  # the dummy, and not the module's n
    (
        "X.683 9",
        _LIST + "Q {INTEGER : m, INTEGER : n} ::= SEQUENCE { a P {m}, b P {n} }\nT ::= Q {1, 2}",
        None,
    ),
    (
        "X.683 9",
        "P {INTEGER : mantissa} ::= REAL (WITH COMPONENTS {mantissa (-9..mantissa)})\nT ::= P {5}",
        None,
    ),
    (
        "X.683 9",
        "P {INTEGER : S} ::= REAL (WITH COMPONENTS {mantissa (S)})\nT ::= P {{0..7}}",
        None,
    ),
    (
        "X.683 9",
        "P {INTEGER : n} ::= REAL ({mantissa n, base 2, exponent 0}..MAX)\nT ::= P {5}",
        None,
    ),
    (
        "X.683 9",
        "P {BOOLEAN : b} ::= REAL (0..b)\nT ::= P {TRUE}",
        "dummy b is a value of BOOLEAN, which is none of REAL (X.680 C.6.1)",
    ),
    (
        "X.683 9",
        'P {IA5String : b} ::= REAL (0.5 | b)\nT ::= P {"a"}',
        "dummy b is a value of IA5String, which is none of REAL (X.680 C.6.1)",
    ),
)

#: Names that stand for more than one thing: selection types, open type values and actual parameters (X.680 30, X.681
#: 14.6, X.683 9).
_CH = "Ch ::= CHOICE { a INTEGER, b BOOLEAN }\n"
_CLS = "CLS ::= CLASS { &id INTEGER UNIQUE, &Type } WITH SYNTAX { ID &id TYPE &Type }\nob CLS ::= { ID 7 TYPE INTEGER }\n"
_PT = "PT {X} ::= SEQUENCE { x X }\n"
_PV = "PV {INTEGER : n} ::= SEQUENCE { x INTEGER DEFAULT n }\n"
_PC = "PC {Ch : n} ::= SEQUENCE { x Ch DEFAULT n }\n"
_PR = "PR {REAL : n} ::= SEQUENCE { x REAL DEFAULT n }\n"
_PO = "PO {OCTET STRING : n} ::= SEQUENCE { x OCTET STRING DEFAULT n }\n"

NAMES = (
    ("30.1", _CH + "T ::= SEQUENCE OF a < Ch\nv T ::= {1, 2}", None),
    ("30.1", _CH + "T ::= INTEGER (a < Ch)", None),
    # a range open below, no selection
    ("30.1", "a INTEGER ::= 1\nb INTEGER ::= 9\nT ::= INTEGER (a<..b)", None),
    ("X.683 9", _CH + _PC + "T ::= PC { a : 5 }\nU ::= PC { b : TRUE }", None),
    ("X.683 9", _CH + _PC + "T ::= PC { c : 5 }", "'c' is not an alternative of Ch"),
    ("X.683 9", _CH + _PT + "T ::= PT { a < Ch }\nU ::= PT { NULL }", None),
    ("X.683 9", _CLS + _PV + "T ::= PV { ob.&id }", None),
    ("X.683 9", _PV + "v INTEGER ::= 9\nT ::= PV { v }\nU ::= PV { 5 }", None),
    (
        "X.683 9",
        _PR + "T ::= PR { PLUS-INFINITY }\nU ::= PR { NOT-A-NUMBER }\nV ::= PR { -2 }",
        None,
    ),
    ("X.683 9", _PO + "T ::= PO { '00'H }", None),
    # X.208's ANY is a type wherever a class's name could stand: what follows it in braces is a value of it, or a set
    # of them, and refused as one (X.681 7.1 has a class's name without a lower-case letter, as ANY is)
    (
        "X.208",
        "x ANY ::= { a 1 }",
        "a braced value needs a SEQUENCE OF / SET OF or OBJECT IDENTIFIER type, not ANY",
    ),
    ("X.208", "X ANY ::= { 1 | 2 }", "an open type takes a type as its constraint, and no value"),
)

#: Legal notation the front end refuses by name.
UNREAD = (
    # the characters between the quotes of an IRI are its labels and solidi, and no lexical items with space between them
    (
        "34.3",
        'v OID-IRI ::= "/ISO /Registration_Authority"\nT ::= INTEGER',
        "the arc 'ISO ' is not a Unicode label (X.680 12.27)",
    ),
    (
        "34.3",
        'v RELATIVE-OID-IRI ::= "a--b--/c"\nT ::= INTEGER',
        "the arc 'a--b--' is not a Unicode label: a hyphen begins it or ends it",
    ),
    # a type that contains itself by a selection of the alternative that it is, and has no name to lead back to
    *(
        ("30.1", f"T ::= CHOICE {{ a {kind}, b NULL }}", "a < T selects itself (X.680 30)")
        for kind in ("SEQUENCE OF a < T", "SEQUENCE { n INTEGER, y a < T OPTIONAL }")
    ),
    # GeneralizedTime is a VisibleString under a tag, and so of one built-in type with it
    (
        "51.3.2",
        "T ::= VisibleString (GeneralizedTime)",
        "not a subtype of VisibleString (X.680 51.3)",
    ),
    (
        "51.3.2",
        "T ::= GeneralizedTime (VisibleString)",
        "not a subtype of GeneralizedTime (X.680 51.3)",
    ),
    # one time written in two ways in a constraint within a constraint
    (
        "C.3.2.5 f",
        """S ::= SEQUENCE { t GeneralizedTime }
A ::= SEQUENCE { s S (WITH COMPONENTS {t ("20260101120000.50Z")}) OPTIONAL }
B ::= SEQUENCE { s S (WITH COMPONENTS {t ("20260101120000.5Z")}) OPTIONAL }
a A ::= {}
T ::= SEQUENCE { x B DEFAULT a }""",
        "T.x: 'a' is a value of A, which is none of B: the two definitions are apart at s (X.680 C.6.1)",
    ),
    # the least and the greatest value of a type whose values are those of a set of objects that can grow, and that this
    # compiler does not keep: whatever else it is held to
    *(
        (
            "51.4.4",
            f"KLV ::= CLASS {{ &v {kind} }}\nS KLV ::= {{ {{&v {one}}} | {{&v {two}}}, ... }}\nT ::= {kind} {held}",
            f"leaves out the end of a type this compiler does not know the {known} of (X.680 51.4)",
        )
        for kind, one, two, known, forms in (
            (
                "INTEGER",
                "1",
                "5",
                "values",
                (
                    "(S.&v) (MIN<..5)",
                    "(S.&v) (1..<MAX)",
                    "(S.&v | 7) (MIN<..5)",
                    "(0..9) (S.&v) (MIN<..5)",
                    "(S.&v) (0..9) (1..<MAX)",
                ),
            ),
            ("REAL", "1.5", "5.0", "ends", ("(S.&v) (MIN<..5.0)", "(1.0..9.0) (S.&v) (1.0..<MAX)")),
        )
        for held in forms
    ),
    # as many bits as a named one of a value has before it are written out, to a bound of the front end's own
    (
        "22.15",
        "T ::= BIT STRING { a(99999999999) }\nv T ::= {a}",
        "v: 'a' is bit 99999999999, and a value of named bits has at most 16777216 here",
    ),
    ("16.2", "v ::= <INTEGER>5</INTEGER>\nT ::= INTEGER", "expected a type, found '::='"),
    (
        "22.9",
        "T ::= BIT STRING (CONTAINING INTEGER)\nv T ::= CONTAINING 5",
        "this compiler does not write one",
    ),
    (
        "23.3",
        "T ::= OCTET STRING (CONTAINING INTEGER)\nv T ::= CONTAINING 5",
        "this compiler does not write one",
    ),
    ("31.3", "T ::= [PER: WORD8] INTEGER", "PER encoding instructions (X.695) are not supported"),
    (
        "54",
        "M DEFINITIONS ::= BEGIN T ::= INTEGER ENCODING-CONTROL PER x END",
        "PER encoding instructions (X.695)",
    ),
    (
        "37.7",
        "v EXTERNAL ::= {identification syntax : {1 2 3}, data-value '00'H}",
        "v: a value of EXTERNAL is written as X.680 37.5's associated type",
    ),
    (
        "36.5",
        "T ::= EMBEDDED PDV (WITH COMPONENTS {..., identification (WITH COMPONENTS {syntaxes PRESENT})})",
        "this compiler does not read one",
    ),
    (
        "36.5",
        "T ::= SEQUENCE { a EMBEDDED PDV } (WITH COMPONENTS {a (U)})\nU ::= EMBEDDED PDV",
        "T.a: contained subtype U constrains EMBEDDED PDV, which takes none (X.680 51.1)",
    ),
    # a string that is left no character has one value, the empty string
    *(
        ("51.7", f"T ::= {body}", "permits no character of")
        for body in (
            'IA5String (FROM (""))',
            'IA5String (FROM ("a") ^ FROM ("b"))',
            'IA5String (FROM ("a")) (FROM ("b"))',
            'PrintableString (FROM ("Z"<..<"a"))',
        )
    ),
    # 3.8.61's NOTE: a subtype whose inner type constraint has the subtype itself in it is one of values, each of which
    # ends; the model holds a constraint whole, with what it contains
    *(
        ("3.8.61", f"{body}\nN ::= SEQUENCE {{ n INTEGER, next N OPTIONAL }}", _OF_ITSELF)
        for body in (
            "A ::= N (WITH COMPONENTS {..., n (0..9), next (A)})",
            "A ::= N (WITH COMPONENTS {..., next (B)})\nB ::= N (WITH COMPONENTS {..., n (0), next (A)})",
            "A ::= L (WITH COMPONENT (A))\nL ::= SEQUENCE OF L",
            "A ::= M (WITH COMPONENTS {..., m (WITH COMPONENTS {next (A)})})\n"
            "M ::= SEQUENCE { m SEQUENCE { next M OPTIONAL } OPTIONAL }",
            "A ::= SEQUENCE { b B OPTIONAL, n INTEGER } (WITH COMPONENTS {..., b (C)})\n"
            "B ::= SEQUENCE { a A OPTIONAL, n INTEGER }\nC ::= B (WITH COMPONENTS {..., a (A)})",
        )
    ),
    # And a DEFAULT that gives the component it is of, further in: it has an end, but whether a value is a DEFAULT is asked
    # of the DEFAULT's own encoding, which has that same component in it.
    (
        "3.8.61",
        "E ::= CHOICE { leaf INTEGER, node SEQUENCE { l E DEFAULT node : {l leaf : 0} } }",
        _NO_END,
    ),
)

#: Notation the standard forbids and the front end takes.
TOLERATED = (
    # RFC 5280's 1988 module restates universal types so; `test_asn1_if2` holds what such a restatement may say.
    ("31.2.5", "T ::= [UNIVERSAL 2] IMPLICIT INTEGER"),
    # The components of the types that 37.5 and 38.4.4.2 associate with these are not read, nor a name of one looked up.
    (
        "51.8.6",
        "T ::= EXTERNAL (WITH COMPONENTS {..., z ABSENT})\nU ::= DURATION (WITH COMPONENTS {z PRESENT})",
    ),
    # X.208's ANY, which modules older than X.680 write, and the one value of it that names its type (RFC 3370).
    ("X.208", "T ::= SEQUENCE { a INTEGER, b ANY DEFINED BY a DEFAULT v }\nv ANY ::= NULL"),
    # An exception specification says what a receiver does, and changes no value.
    ("49.6", "T ::= INTEGER (1..5 ! 7)"),
    # What its names stand for is not looked up in one either (53.4).
    ("53.4", "T ::= INTEGER (1..5, ... ! Gone : 7)\nU ::= INTEGER (1..5, ... ! gone)"),
    # An item's number where a constraint names the item: the same item to every rail, and in no encoding.
    ("51.2", "T ::= ENUMERATED { a, b(4) } (4)"),
    # A value with parts, a time and a bit string with named bits have more than one notation each, which is not
    # compared with the constraints before it; nor are the characters that a FROM names.
    ("50.10", "S ::= SEQUENCE { a INTEGER }\nT ::= S ({a 1} | {a 2}) ({a 2} | {a 3})"),
    ("50.10", 'T ::= DATE ("2020-01-01".."2020-12-31") ("2021-06-01")'),
    ("50.10", "T ::= BIT STRING { x(0) } (SIZE (2)) ('1'B)"),
    ("50.10", 'T ::= IA5String (FROM ("ab")) (FROM ("abc"))'),
    # A value is held to its type, and not to the constraint on it.
    ("51.2", "T ::= INTEGER (1..5)\nU ::= SEQUENCE { a T DEFAULT 9 }"),
)


#: Two definitions, a value of the first, and what the first place is where the two are apart (X.680 C.3, C.4): "" where
#: the two types themselves are, None where they are identical. After them, what else the module has.
_AUTO, _EXPL, _IMPL = "AUTOMATIC TAGS", "EXPLICIT TAGS", "IMPLICIT TAGS"
_TWO = "SEQUENCE { i INTEGER, j NULL }"
#: Object sets of one class: one, the same written in another way, and five that each differ in something.
_TABLES = """KLT ::= CLASS { &id INTEGER UNIQUE, &n INTEGER OPTIONAL, &m INTEGER OPTIONAL, &T }
U KLT ::= {{&id 1, &n 3, &T NULL} | {&id 2, &T INTEGER}}
V KLT ::= {{&T NULL, &n 3, &id 1} | t}   t KLT ::= {&id 2, &T INTEGER}
More KLT ::= {{&id 1, &n 3, &T NULL} | {&id 2, &T INTEGER}, ...}
Fewer KLT ::= {{&id 1, &n 3, &T NULL}}
Typed KLT ::= {{&id 1, &n 3, &T NULL} | {&id 2, &T BOOLEAN}}
Tagged KLT ::= {{&id 1, &n 3, &T [1] NULL} | {&id 2, &T INTEGER}}
Named KLT ::= {{&id 1, &m 3, &T NULL} | {&id 2, &T INTEGER}}
One KLT ::= {{&id 1, &n 1, &m 1, &T NULL}}
KLO ::= CLASS { &id INTEGER UNIQUE, &n INTEGER OPTIONAL, &m INTEGER OPTIONAL, &T, &Few INTEGER OPTIONAL }
W KLO ::= {{&id 1, &n 1, &m 1, &T NULL}}
Two KLO ::= {{&id 1, &Few {1 | 2}, &T NULL}}
Three KLO ::= {{&id 1, &Few {1 | 3}, &T NULL}}"""

_RELATED = "i %s ({%s}), j %s ({%s}{@i})"
_INNER = "SEQUENCE { i INTEGER OPTIONAL, j NULL OPTIONAL } (WITH COMPONENTS {%s})"

DEFINITIONS = (
    ("C.3.2.1", _AUTO, "SEQUENCE { i INTEGER -- one -- }", "SEQUENCE { i INTEGER /* two */ }", "{i 1}", None),
    ("C.3.2.2 a", _AUTO, "SEQUENCE { i Few }", "SEQUENCE { i INTEGER (1 | 2) }", "{i 1}", None, "Few INTEGER ::= {1 | 2}"),
    ("C.3.2.2 b", _AUTO, "SEQUENCE { i INTEGER { x(1), y(2) } }", "SEQUENCE { i INTEGER { y(2), x(1) } }", "{i y}", None),
    ("C.3.2.2 b", _AUTO, "SEQUENCE { i INTEGER { x(1) } }", "SEQUENCE { i INTEGER { y(1) } }", "{i 1}", "i"),
    ("C.3.2.2 b", _AUTO, "SEQUENCE { i INTEGER { x(1) } }", "SEQUENCE { i INTEGER { x(2) } }", "{i 1}", "i"),
    ("C.3.2.2 c", _AUTO, "ENUMERATED { x, y(0), z }", "ENUMERATED { z(2), y(0), x(1) }", "z", None),
    ("C.3.2.2 c", _AUTO, "ENUMERATED { x, y }", "ENUMERATED { y, x }", "x", "x"),
    ("C.3.2.2 c", _AUTO, "ENUMERATED { x, ..., y }", "ENUMERATED { x, y, ... }", "x", "y"),
    ("C.3.2.2 c", _AUTO, "ENUMERATED { x, ..., y, z }", "ENUMERATED { x, ..., y }", "x", "z"),
    ("C.3.2.2 c", _AUTO, "ENUMERATED { x, ..., y, z }", "ENUMERATED { x, ..., z, y }", "x", "z"),
    ("C.3.2.2 c", _AUTO, "ENUMERATED { x, ..., y (5) }", "ENUMERATED { x, ..., y (6) }", "x", "y"),
    ("C.3.2.2 c", _AUTO, "ENUMERATED { x, ... }", "ENUMERATED { x }", "x", "..."),
    ("C.3.2.2 d", _AUTO, "SEQUENCE { s BIT STRING { p(0), q(1) } }", "SEQUENCE { s BIT STRING { q(1), p(0) } }", "{s {q}}", None),
    ("C.3.2.2 d", _AUTO, "SEQUENCE { s BIT STRING { p(0) } }", "SEQUENCE { s BIT STRING }", "{s {p}}", "s"),
    ("C.3.2.2 e", _AUTO, "SEQUENCE { o OBJECT IDENTIFIER DEFAULT {iso standard 10646} }", "SEQUENCE { o OBJECT IDENTIFIER DEFAULT {1 0 10646} }", "{}", None),
    ("C.3.2.2 f", _AUTO, "SEQUENCE { o RELATIVE-OID DEFAULT {n(4) 5} }", "SEQUENCE { o RELATIVE-OID DEFAULT {4 5} }", "{}", None),
    ("C.3.2.2 g", _AUTO, "SEQUENCE { i INTEGER, ..., j NULL, ..., k BOOLEAN }", "SEQUENCE { i INTEGER, k BOOLEAN, ..., j NULL }", "{i 1, k TRUE}", None),
    ("C.3.2.2 g", _AUTO, "SEQUENCE { i INTEGER, ..., ..., k BOOLEAN }", "SEQUENCE { i INTEGER, k BOOLEAN, ... }", "{i 1, k TRUE}", None),
    ("C.3.2.2 g", _IMPL, "SEQUENCE { i [0] INTEGER }", "SEQUENCE { i [0] IMPLICIT INTEGER }", "{i 1}", None),
    ("C.3.2.2 g", _AUTO + " EXTENSIBILITY IMPLIED", "SEQUENCE { i INTEGER }", "SEQUENCE { i INTEGER, ... }", "{i 1}", None),
    ("C.3.2.2 g", _AUTO, "SEQUENCE { i INTEGER }", "SEQUENCE { i INTEGER, ... }", "{i 1}", "..."),
    ("C.3.2.2 g", _AUTO, "SEQUENCE { s SET { i INTEGER } }", "SEQUENCE { s SET { i INTEGER, ... } }", "{s {i 1}}", "s...."),
    ("C.3.2.2 h", _EXPL, "CHOICE { p INTEGER, q NULL }", "CHOICE { q NULL, p INTEGER }", "p:1", None),
    ("C.3.2.2 h", _AUTO, "CHOICE { p INTEGER, q NULL }", "CHOICE { q NULL, p INTEGER }", "p:1", None),
    ("C.3.2.2 h", _EXPL, "CHOICE { p [0] INTEGER, q [2] NULL }", "CHOICE { p [2] INTEGER, q [0] NULL }", "p:1", "p"),
    ("C.3.2.2 h", _EXPL, "CHOICE { p [0] INTEGER, q NULL }", "CHOICE { p [0] INTEGER, q [1] NULL }", "p:1", "q"),
    ("C.3.2.2 h", _EXPL, "CHOICE { p [0] INTEGER, ..., q [1] NULL }", "CHOICE { p [0] INTEGER, ..., q [2] NULL }", "p:1", "q"),
    ("C.3.2.2 h", _AUTO, "CHOICE { p INTEGER, ..., q NULL, r BOOLEAN }", "CHOICE { p INTEGER, ..., r BOOLEAN, q NULL }", "p:1", "r"),
    ("C.3.2.3 a", _AUTO, "SEQUENCE { o OBJECT IDENTIFIER DEFAULT {arc 5} }", "SEQUENCE { o OBJECT IDENTIFIER DEFAULT {1 2 5} }", "{}", None, "arc OBJECT IDENTIFIER ::= {1 2}"),
    ("C.3.2.3 b", _AUTO, "SEQUENCE { o RELATIVE-OID DEFAULT {rel 5} }", "SEQUENCE { o RELATIVE-OID DEFAULT {3 4 5} }", "{}", None, "rel RELATIVE-OID ::= {3 4}"),
    ("C.3.2.3 c", _AUTO, "SEQUENCE { i INTEGER, COMPONENTS OF S }", _TWO, "{i 1, j NULL}", None, "S ::= SEQUENCE { j NULL }"),
    ("C.3.2.3 d", _AUTO, _TWO, "SEQUENCE { i [0] INTEGER, j [1] NULL }", "{i 1, j NULL}", None),
    ("C.3.2.3 d", _EXPL, _TWO, "SEQUENCE { i [0] INTEGER, j [1] NULL }", "{i 1, j NULL}", "i"),
    ("C.3.2.3 d", _AUTO, _TWO, "SEQUENCE { i [0] INTEGER, j [2] NULL }", "{i 1, j NULL}", "j"),
    ("C.3.2.3 e", _AUTO, "SEQUENCE { i p < C, j NULL }", _TWO, "{i 1, j NULL}", None, "C ::= CHOICE { p INTEGER, q NULL }"),
    ("C.3.2.3 f", _AUTO, "SEQUENCE { i N, j NULL }", _TWO, "{i 1, j NULL}", None, "N ::= N1\nN1 ::= INTEGER"),
    ("C.3.2.3 f", _AUTO, "SEQUENCE { l L (SIZE (1..2)) }", "SEQUENCE { l SEQUENCE (SIZE (1..2)) OF INTEGER }", "{l {1}}", None, "L ::= SEQUENCE OF INTEGER"),
    ("C.3.2.3 f", _AUTO, "SEQUENCE { b Box {INTEGER} }", "SEQUENCE { b SEQUENCE { x INTEGER } }", "{b {x 1}}", None, "Box {X} ::= SEQUENCE { x X }"),
    ("C.3.2.3 f", _AUTO, "SEQUENCE { n INTEGER, r A OPTIONAL }", "SEQUENCE { n INTEGER, r B OPTIONAL }", "{n 1}", None),
    ("C.3.2.3 f", _AUTO, "SEQUENCE { n INTEGER, r A OPTIONAL }", "SEQUENCE { n INTEGER, r B OPTIONAL, m NULL OPTIONAL }", "{n 1}", "m"),
    ("C.3.2.3 g", _AUTO, "SEQUENCE { i INTEGER (0..top) DEFAULT top }", "SEQUENCE { i INTEGER (0..7) DEFAULT 7 }", "{}", None, "top INTEGER ::= 7"),
    ("C.3.2.4", _EXPL, "SET { i INTEGER, j NULL }", "SET { j NULL, i INTEGER }", "{i 1, j NULL}", None),
    ("C.3.2.4", _AUTO, "SET { i INTEGER, j NULL }", "SET { j NULL, i INTEGER }", "{i 1, j NULL}", "i"),
    ("C.3.2.5 a", _AUTO, "SEQUENCE { i INTEGER { x(1) } DEFAULT x }", "SEQUENCE { i INTEGER { x(1) } DEFAULT 1 }", "{}", None),
    ("C.3.2.5 b", _AUTO, "SEQUENCE { s BIT STRING { p(0), q(1) } DEFAULT {p} }", "SEQUENCE { s BIT STRING { p(0), q(1) } DEFAULT '1'B }", "{}", None),
    ("C.3.2.5 c", _AUTO, 'SEQUENCE { s IA5String DEFAULT "a  \n  b" }', 'SEQUENCE { s IA5String DEFAULT "ab" }', "{}", None),
    ("C.3.2.5 d", _AUTO, "SEQUENCE { s OCTET STRING DEFAULT 'A B'H }", "SEQUENCE { s OCTET STRING DEFAULT 'AB'H }", "{}", None),
    ("C.3.2.5 e", _AUTO, "SEQUENCE { r REAL DEFAULT {mantissa 4, base 2, exponent 0} }", "SEQUENCE { r REAL DEFAULT {mantissa 1, base 2, exponent 2} }", "{}", None),
    ("C.3.2.5 f", _AUTO, 'SEQUENCE { t GeneralizedTime DEFAULT "20260101120000.50Z" }', 'SEQUENCE { t GeneralizedTime DEFAULT "20260101120000.5Z" }', "{}", None),
    ("C.3.2.5 f", _AUTO, 'SEQUENCE { s S DEFAULT {t "20260101120000.50Z"} }', 'SEQUENCE { s S DEFAULT {t "20260101120000.5Z"} }', "{}", None, "S ::= SEQUENCE { t GeneralizedTime }"),
    ("C.3.2.5 f", _AUTO, 'SEQUENCE { s S DEFAULT {t "20260101120000.50Z"} }', 'SEQUENCE { s S DEFAULT {t "20260101120000Z"} }', "{}", "s", "S ::= SEQUENCE { t GeneralizedTime }"),
    ("C.3.2.5 g", _AUTO, "SEQUENCE { s UTF8String DEFAULT {0, 0, 0, 97} }", 'SEQUENCE { s UTF8String DEFAULT "a" }', "{}", None),
    ("C.3.2.6", _AUTO, "SEQUENCE { r REAL DEFAULT 1.50 }", "SEQUENCE { r REAL DEFAULT {mantissa 15, base 10, exponent -1} }", "{}", None),
    ("C.3.2.6", _AUTO, "SEQUENCE { r REAL DEFAULT 2 }", "SEQUENCE { r REAL DEFAULT {mantissa 1, base 2, exponent 1} }", "{}", "r"),
    # two that differ in a name, an order, a word, a value, a marker, a bracket or a type
    ("C.3.3", _AUTO, _TWO, "SEQUENCE { i INTEGER, k NULL }", "{i 1, j NULL}", "k"),
    ("C.3.3", _AUTO, _TWO, "SEQUENCE { j NULL, i INTEGER }", "{i 1, j NULL}", "j"),
    ("C.3.3", _AUTO, _TWO, "SEQUENCE { i INTEGER }", "{i 1, j NULL}", "j"),
    ("C.3.3", _AUTO, _TWO, "SEQUENCE { i INTEGER, j NULL OPTIONAL }", "{i 1, j NULL}", "j"),
    ("C.3.3", _AUTO, _TWO, "SEQUENCE { i INTEGER DEFAULT 1, j NULL }", "{i 1, j NULL}", "i"),
    ("C.3.3", _AUTO, "SEQUENCE { i INTEGER DEFAULT 1 }", "SEQUENCE { i INTEGER DEFAULT 2 }", "{}", "i"),
    ("C.3.3", _AUTO, "SEQUENCE { i INTEGER, ..., j NULL }", "SEQUENCE { i INTEGER, j NULL, ... }", "{i 1, j NULL}", "j"),
    ("C.3.3", _AUTO, "SEQUENCE { ..., [[ j NULL, k NULL ]] }", "SEQUENCE { ..., j NULL, k NULL }", "{}", "j"),
    ("C.3.3", _AUTO, "SEQUENCE { ..., [[ j NULL, k NULL ]] }", "SEQUENCE { ..., [[ j NULL ]], [[ k NULL ]] }", "{}", "k"),
    ("C.3.3", _AUTO, _TWO, "SET { i INTEGER, j NULL }", "{i 1, j NULL}", ""),
    ("C.3.3", _AUTO, "SEQUENCE OF INTEGER", "SET OF INTEGER", "{1}", ""),
    ("C.3.3", _AUTO, "SEQUENCE OF INTEGER", "SEQUENCE OF n INTEGER", "{1}", ""),
    ("C.3.3", _AUTO, "SEQUENCE OF INTEGER", "SEQUENCE OF REAL", "{1}", "element"),
    ("C.3.3", _AUTO, "SEQUENCE OF SEQUENCE OF INTEGER", "SEQUENCE OF SEQUENCE OF NULL", "{{1}}", "element element"),
    ("C.3.3", _AUTO, _TWO, "SEQUENCE { i BOOLEAN, j NULL }", "{i 1, j NULL}", "i"),
    ("C.3.3", _AUTO, "SEQUENCE { s IA5String }", "SEQUENCE { s VisibleString }", '{s "a"}', "s"),
    *(
        ("C.3.3", _AUTO, "SEQUENCE { s INTEGER }", f"SEQUENCE {{ s {kind} }}", "{s 1}", "s")
        for kind in ("SEQUENCE { i INTEGER }", "CHOICE { i INTEGER }", "SEQUENCE OF INTEGER")
    ),
    ("C.3.3", _EXPL, "SEQUENCE { i [0] INTEGER }", "SEQUENCE { i [APPLICATION 0] INTEGER }", "{i 1}", "i"),
    ("C.3.3", _EXPL, "SEQUENCE OF [0] [1] INTEGER", "SEQUENCE OF [2] [1] INTEGER", "{1}", "element"),
    ("C.3.3", _EXPL, "SEQUENCE { d G }", 'SEQUENCE { d DATE ("2026-01-01") }', '{d "2026-01-01"}', "d", 'H ::= [5] DATE\nG ::= H (g)\ng G ::= "2026-01-01"'),
    ("C.3.3", _AUTO, "SEQUENCE { o KLT.&T }", "SEQUENCE { o KLT.&U }", "{o NULL:NULL}", "o", "KLT ::= CLASS { &T, &U }"),
    ("C.3", _AUTO, "SEQUENCE { i INTEGER, o ANY }", "SEQUENCE { i INTEGER, o ANY DEFINED BY i }", "{i 1, o NULL}", "o"),
    ("C.3.3", _AUTO, 'SEQUENCE { d DATE ("2026-01-01") }', "SEQUENCE { d DATE }", '{d "2026-01-01"}', "d"),
    ("C.3.3", _AUTO, "SEQUENCE { i KLT.&id ({U}) }", "SEQUENCE { i KLT.&id ({Fewer}) }", "{i 1}", "i", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { i KLT.&id ({U}) }", "SEQUENCE { i KLT.&id ({More}) }", "{i 1}", "i", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { i KLT.&id ({U}) }", "SEQUENCE { i KLT.&id }", "{i 1}", "i", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { i KLT.&id ({U}), n KLT.&n ({U}{@i}) }", "SEQUENCE { i KLT.&id ({U}), n KLT.&n ({U}) }", "{i 1, n 3}", "n", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { t KLT.&T ({U}) }", "SEQUENCE { t KLT.&T ({Fewer}) }", "{t NULL:NULL}", "t", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { t KLT.&T ({U}) }", "SEQUENCE { t KLT.&T ({More}) }", "{t NULL:NULL}", "t", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { t KLT.&T ({U}) }", "SEQUENCE { t KLT.&T ({Typed}) }", "{t NULL:NULL}", "t", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { t KLT.&T ({U}) }", "SEQUENCE { t KLT.&T ({Tagged}) }", "{t NULL:NULL}", "t", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { t KLT.&T ({U}) }", "SEQUENCE { t KLT.&T ({Named}) }", "{t NULL:NULL}", "t", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { i INTEGER (U.&id) }", "SEQUENCE { i INTEGER (Fewer.&id) }", "{i 1}", "i", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { i INTEGER (U.&id) }", "SEQUENCE { i INTEGER (More.&id) }", "{i 1}", "i", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { t KLT.&T (INTEGER) }", "SEQUENCE { t KLT.&T (NULL) }", "{t INTEGER:1}", "t", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { i INTEGER ((1..5 ^ 3..9) | 12) }", "SEQUENCE { i INTEGER (1..5 | 3..9 | 12) }", "{i 3}", "i"),
    ("C.3.2.3 f", _AUTO, "SEQUENCE { s SEQUENCE (WITH COMPONENT (CONTAINING N)) OF OCTET STRING }", "SEQUENCE { s SEQUENCE (WITH COMPONENT (CONTAINING INTEGER)) OF OCTET STRING }", "{s {}}", None, "N ::= INTEGER"),
    ("C.3.3", _AUTO, "SEQUENCE { s SEQUENCE (WITH COMPONENT (CONTAINING NULL)) OF OCTET STRING }", "SEQUENCE { s SEQUENCE (WITH COMPONENT (CONTAINING INTEGER)) OF OCTET STRING }", "{s {}}", "s"),
    ("C.3.3", _AUTO, "SEQUENCE { s SEQUENCE (WITH COMPONENT (CONTAINING NULL)) OF OCTET STRING }", "SEQUENCE { s SEQUENCE (WITH COMPONENT (CONTAINING NULL ENCODED BY {2 1 1})) OF OCTET STRING }", "{s {}}", "s"),
    ("C.3.3", _AUTO, "SEQUENCE { i KLT.&id ({U}), t KLT.&T ({U}{@i}) }", "SEQUENCE { i KLT.&id ({U}), t KLT.&T ({U}) }", "{i 1, t NULL:NULL}", "t", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { i KLT.&id ({U}), j KLT.&id ({U}), t KLT.&T ({U}{@i}) }", "SEQUENCE { i KLT.&id ({U}), j KLT.&id ({U}), t KLT.&T ({U}{@j}) }", "{i 1, j 1, t NULL:NULL}", "t", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { i KLT.&id ({U}), s SEQUENCE { i KLT.&id ({U}), t KLT.&T ({U}{@i}) } }", "SEQUENCE { i KLT.&id ({U}), s SEQUENCE { i KLT.&id ({U}), t KLT.&T ({U}{@.i}) } }", "{i 1, s {i 1, t NULL:NULL}}", "s.t", _TABLES),
    *(
        ("C.3.3", _AUTO, f"SEQUENCE {{ {_RELATED % one} }}", f"SEQUENCE {{ {_RELATED % other} }}", "{i 1, j 1}", "j", _TABLES)
        for one, other in (  # the class, the field and the one that tells it, and what is in a value set field
            (("KLT.&id", "One", "KLT.&n", "One"), ("KLO.&id", "W", "KLO.&n", "W")),
            (("KLT.&id", "One", "KLT.&n", "One"), ("KLT.&id", "One", "KLT.&m", "One")),
            (("KLT.&id", "One", "KLT.&n", "One"), ("KLT.&m", "One", "KLT.&n", "One")),
            (("KLO.&id", "Two", "KLO.&id", "Two"), ("KLO.&id", "Three", "KLO.&id", "Three")),
        )
    ),
    ("C.3.3", _AUTO, "SEQUENCE { s SEQUENCE { e ENUMERATED { x } } }", "SEQUENCE { s SEQUENCE { e ENUMERATED { y } } }", "{s {e x}}", "s.e.y"),
    ("C.3.3", _AUTO, "SEQUENCE { o OCTET STRING (CONTAINING INTEGER) }", "SEQUENCE { o OCTET STRING }", "{o '00'H}", "o"),
    ("C.3.3", _AUTO, "SEQUENCE { o OCTET STRING (CONTAINING INTEGER) }", "SEQUENCE { o OCTET STRING (CONTAINING NULL) }", "{o '00'H}", "o"),
    ("C.3.3", _AUTO, "SEQUENCE { o OCTET STRING (ENCODED BY {2 1 1}) }", "SEQUENCE { o OCTET STRING (ENCODED BY {2 1 2 1}) }", "{o '00'H}", "o"),
    *(
        ("C.3.3", _AUTO, f"SEQUENCE {{ x {kind % one} }}", f"SEQUENCE {{ x {kind % other} }}", f"{{x {value}}}", "x")
        for kind, one, other, value in (
            ("INTEGER (%s)", "1, ..., 2", "1, ..., 3", "1"),
            ("INTEGER (%s)", "1, ..., 3", "2, ..., 3", "1"),
            ("INTEGER (%s)", "1..5 EXCEPT 3", "1..6 EXCEPT 3", "1"),
            ("INTEGER (%s)", "1..5 EXCEPT 3", "1..5 EXCEPT 4", "1"),
            ("OCTET STRING (SIZE (%s))", "1", "1 | 2", "'00'H"),
            ("IA5String (FROM (%s))", '"a"', '"a" | "b"', '"a"'),
            ("SEQUENCE (WITH COMPONENT (%s)) OF INTEGER", "1", "1 | 2", "{1}"),
            (_INNER, "i (1)", "i (1 | 2)", "{i 1}"),
            (_INNER, "i (1)", "..., i (1)", "{i 1}"),
            (_INNER, "..., i ABSENT", "..., i PRESENT", "{}"),
            (_INNER, "..., i ABSENT", "..., j ABSENT", "{}"),
        )
    ),
    # a tag and a constraint on the types themselves do not count (C.4.2, C.4.3), and inside them they do (its NOTE)
    ("C.4.2", _AUTO, "[5] SEQUENCE { i INTEGER, j NULL }", _TWO, "{i 1, j NULL}", None),
    ("C.4.3", _AUTO, "SEQUENCE (SIZE (1)) OF INTEGER", "SEQUENCE OF INTEGER", "{1}", None),
    ("C.4.3", _AUTO, "SEQUENCE { i INTEGER (0..7), j NULL }", _TWO, "{i 1, j NULL}", "i"),
    ("C.4.3", _AUTO, "SEQUENCE { i INTEGER (0..7), j NULL }", "SEQUENCE { i INTEGER (0..6), j NULL }", "{i 1, j NULL}", "i"),
    ("C.4.3", _AUTO, "SEQUENCE OF INTEGER (0..7)", "SEQUENCE OF INTEGER", "{1}", "element"),
    ("C.4.3", _AUTO, "SEQUENCE { i INTEGER (0..7, ...) }", "SEQUENCE { i INTEGER (0..7) }", "{i 1}", "i"),
    ("C.4.3", _AUTO, "SEQUENCE { i Few (MIN..5) }", "SEQUENCE { i Few (0..5) }", "{i 1}", "i", "Few ::= INTEGER (0..7)"),
)  # fmt: skip

#: Two definitions that are not identical by the letter and are here: what is told apart by a word or a notation that
#: leaves nothing in the type read, by a tag under another, or by a class, an object or an object set.
ALIKE_HERE = (
    ("C.3.2.2 g", _EXPL, "SEQUENCE { i [0] INTEGER }", "SEQUENCE { i [0] IMPLICIT INTEGER }", "{i 1}"),
    ("C.3.3", _EXPL, "SEQUENCE { i [0] [1] INTEGER }", "SEQUENCE { i [0] INTEGER }", "{i 1}"),
    ("C.3.2.2 h", _EXPL, "CHOICE { p [0] INTEGER, q [1] NULL }", "CHOICE { p [1] INTEGER, q [0] NULL }", "p:1"),
    ("C.3.2.2 h", _EXPL, "CHOICE { p [0] INTEGER, q [1] NULL, ..., r [5] NULL }", "CHOICE { p [1] INTEGER, q [0] NULL, ..., r [5] NULL }", "p:1"),
    ("C.3.3", _AUTO, "SEQUENCE { ..., [[ 2: j NULL ]] }", "SEQUENCE { ..., [[ 3: j NULL ]] }", "{}"),
    ("C.3.3", _AUTO, "CHOICE { p NULL, ..., [[ q NULL, r NULL ]] }", "CHOICE { p NULL, ..., q NULL, r NULL }", "p:NULL"),
    ("C.3.3", _AUTO, "SEQUENCE { i INTEGER (Few) }", "SEQUENCE { i INTEGER (0..7) }", "{i 1}", "Few ::= INTEGER (0..7)"),
    ("C.3.3", _AUTO, "SEQUENCE { i INTEGER (CONSTRAINED BY {}) }", "SEQUENCE { i INTEGER }", "{i 1}"),
    ("C.3.3", _AUTO, "SEQUENCE { i INTEGER (0..7, ... ! 1) }", "SEQUENCE { i INTEGER (0..7, ...) }", "{i 1}"),
    ("C.3.2.5", _AUTO, "SEQUENCE { s SET OF INTEGER DEFAULT {1, 2} }", "SEQUENCE { s SET OF INTEGER DEFAULT {2, 1} }", "{}"),
    ("C.3.3", _AUTO, 'SEQUENCE { d DATE ("2026-01-01") }', 'SEQUENCE { d DATE ("2027-01-01") }', '{d "2026-01-01"}'),
    ("C.3.3", _AUTO, "SEQUENCE { d D DEFAULT d1 }", "SEQUENCE { d D DEFAULT d2 }", "{}", 'D ::= DATE (d1 | d2)\nd1 D ::= "2026-01-01"\nd2 D ::= "2027-01-01"'),
    ("C.3.2.3 f", _AUTO, "SEQUENCE { n NULL, r A OPTIONAL }", "SEQUENCE { n NULL, r SEQUENCE { n NULL, r B OPTIONAL } OPTIONAL }", "{n NULL}"),
    ("C.3.3", _AUTO, "SEQUENCE { i KLT.&id ({U}), t KLT.&T ({U}{@i}) }", "SEQUENCE { i KLT.&id ({V}), t KLT.&T ({V}{@i}) }", "{i 1, t NULL:NULL}", _TABLES),
    ("C.3.3", _AUTO, "SEQUENCE { t KLT.&T (INTEGER) }", "SEQUENCE { t KLT.&T (N) }", "{t INTEGER:1}", _TABLES + "\nN ::= INTEGER"),
    ("C.3.3", _AUTO, "SEQUENCE { i INTEGER (U.&id) }", "SEQUENCE { i INTEGER (V.&id) }", "{i 1}", _TABLES),
    *(
        ("C.3.3", _AUTO, f"SEQUENCE {{ x {kind % '1 | (2 | (3 | 4))'} }}", f"SEQUENCE {{ x {kind % '1 | 2 | 3 | 4'} }}", f"{{x {value}}}")
        for kind, value in (
            ("INTEGER (%s)", "1"),
            ("INTEGER (%s, ..., 9)", "1"),
            ("INTEGER (ALL EXCEPT (%s))", "7"),
            ("OCTET STRING (SIZE (%s))", "'00'H"),
            ("SEQUENCE (WITH COMPONENT (%s)) OF INTEGER", "{1}"),
            ("SEQUENCE { i INTEGER } (WITH COMPONENTS {i (%s)})", "{i 1}"),
        )
    ),
    ("C.3.3", _AUTO, 'SEQUENCE { x IA5String (FROM ("a" | ("b" | "c"))) }', 'SEQUENCE { x IA5String (FROM ("a" | "b" | "c")) }', '{x "a"}'),
    ("C.3.3", _AUTO, "SEQUENCE { x INTEGER (0..9 ^ (1..8 ^ 2..7)) }", "SEQUENCE { x INTEGER (0..9 ^ 1..8 ^ 2..7) }", "{x 3}"),
    ("C.3.3", _AUTO, "SEQUENCE { e EXTERNAL (WITH COMPONENTS {..., a ABSENT}) OPTIONAL }", "SEQUENCE { e EXTERNAL (WITH COMPONENTS {..., b ABSENT}) OPTIONAL }", "{}"),
)  # fmt: skip


def _definitions(
    clause: str, tags: str, one: str, other: str, value: str, way: str | None, more=""
):
    """The rows of one of `DEFINITIONS`: a value of the first named where one of the second is asked for (C.6.1), and
    each as a contained subtype of the other (51.3.2)."""
    both = f"{more}\nA ::= {one}\nB ::= {other}\n"
    place, somewhere = (
        ("", "") if not way else (f"at {way} (X.680 ", "the two definitions are apart at ")
    )
    words = ("which is none of", "not a subtype of", "not a subtype of")
    rows = f"a A ::= {value}\nT ::= SEQUENCE {{ x B DEFAULT a }}", "T ::= B (A)", "T ::= A (B)"
    for said, tail, row in zip(words, (place, place, somewhere), rows, strict=True):
        yield clause, module(both + row, tags), None if way is None else tail or said


def _within(clause: str, kind: str, inside: str, outside: str, said: str):
    """The two rows of one in `WITHIN`."""
    yield clause, f"T ::= {kind} ({inside})", None
    yield clause, f"T ::= {kind} ({outside})", f" names {said}, {_NOT_IN_PARENT}"


#: Each table with the tag default its modules are written under.
TABLES = (
    (NOTATION, "AUTOMATIC TAGS"),
    (SIMPLE, "EXPLICIT TAGS"),
    (LISTS, "AUTOMATIC TAGS"),
    (tuple((clause, body, None) for clause, body, _plain in WRITTEN), "AUTOMATIC TAGS"),
    (tuple(row for each in WITHIN for row in _within(*each)), "AUTOMATIC TAGS"),
    (DISTINCT, "EXPLICIT TAGS"),
    (RECURSIVE, "AUTOMATIC TAGS"),
    (VALUES, "AUTOMATIC TAGS"),
    (CONSTRAINTS, "AUTOMATIC TAGS"),
    (SUBTYPES, "AUTOMATIC TAGS"),
    (REALS, "AUTOMATIC TAGS"),
    (NAMES, "AUTOMATIC TAGS"),
    (UNREAD, "AUTOMATIC TAGS"),
    (tuple((clause, body, None) for clause, body in TOLERATED), "AUTOMATIC TAGS"),
    (tuple(row for each in DEFINITIONS for row in _definitions(*each)), None),
    (tuple(row for each in ALIKE_HERE for row in _definitions(*each[:5], None, *each[5:])), None),
)


def rules() -> list[tuple[str, str, str | None]]:
    """Every row as `(clause, the module's text, the words of its refusal or None)`."""
    return [
        (clause, module(body, tags), words)
        for table, tags in TABLES
        for clause, body, words in table
    ]


def modules() -> list[tuple[str, str]]:
    """The rows' modules by name, for a parity test."""
    return [(f"X.680 {clause} ({k})", text) for k, (clause, text, _words) in enumerate(rules())]
