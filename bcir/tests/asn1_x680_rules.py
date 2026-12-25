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
    ("22.9", "T ::= SEQUENCE { e BIT STRING { a(1) } DEFAULT a }", "T.e: DEFAULT 'a' is neither"),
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
    (
        "25.5",
        "T ::= SEQUENCE { a SEQUENCE { COMPONENTS OF b < C } }\nC ::= CHOICE { b SEQUENCE { c b < C } }",
        "b < C selects itself (X.680 30)",
    ),
    ("30.1", "T ::= CHOICE { a a < T }", "T.a (a < T): a < T selects itself (X.680 30)"),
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
        "v OBJECT IDENTIFIER ::= {iso standard 8571}\nw OBJECT IDENTIFIER ::= {itu-t recommendation q 1}",
        None,
    ),
    (
        "32.6",
        "x BOOLEAN ::= TRUE\nv OBJECT IDENTIFIER ::= {1 2 x}",
        "v: object identifier component 'x' is a BOOLEAN value, which has no place there (X.680 32.5, 32.6)",
    ),
    ("32.7", "v OBJECT IDENTIFIER ::= {3 1}", "the first object identifier component is 0, 1 or 2"),
    ("32.7", "v OBJECT IDENTIFIER ::= {1 40}", "under arc 1 the second component is 0..39"),
    ("33.3", "r RELATIVE-OID ::= {5 6}\nv RELATIVE-OID ::= {r 7}", None),
    ("41.8", "v IA5String ::= {1, 15}\nw BMPString ::= {0, 0, 4, 1}", None),
    ("41.8", 'a IA5String ::= "x"\nv IA5String ::= {a, "bc", {1, 2}}', None),
    ("41.8", "v PrintableString ::= {4, 1}", _CELLS),
    ("41.8", "v IA5String ::= {0, 0, 0, 65}", _CELLS),
    (
        "41.8",
        'v IA5String ::= {"a", 5}',
        "lists strings, characters by their cells and value references (X.680 41.8)",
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
    (
        "C.5.1",
        'a DATE ::= "2024-02-29"\nb IA5String ::= a',
        "'a' is a value of DATE, which is none of IA5String (X.680 C.6.1)",
    ),
)

#: The types of C.6's examples.
_MAPPED = "V ::= [0] INTEGER (0..30)\nW ::= [1] INTEGER (25..35)\nY ::= [2] INTEGER (31..35)\nx V ::= 29\n"

#: Constraints (X.680 49 to 53).
CONSTRAINTS = (
    ("49.7", "T ::= INTEGER (1..5 ^ 7..9)", "permits no value at all (X.680 49)"),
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
    (
        "C.6.2",
        'A ::= IA5String (FROM ("a".."f"))\nT ::= NumericString (FROM (A | "1"))',
        _NOTHING_SHARED,
    ),
    ("C.6.2", 'A ::= IA5String (FROM ("1".."f"))\nT ::= NumericString (FROM (A | "1"))', None),
    # X.680's own example
    ("50.11", "A ::= INTEGER (1..6, ..., 73..80)\nT ::= A (73)", _NOT_IN_PARENT),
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
    ("51.2", "T ::= ENUMERATED { a, b(4), ..., c } (a | c)", None),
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
        "U: T is used as a contained subtype of itself (X.680 51.3)",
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
    ("51.5.3", "T ::= IA5String (SIZE (-1))", "permits no value at all (X.680 49)"),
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
    ("53.4", "T ::= INTEGER (1..5, ... ! 7)\nU ::= INTEGER (1..5, ... ! BOOLEAN : TRUE)", None),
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
    ("51.2.2", "T ::= INTEGER (1.5)", "a REAL value constrains a REAL, not INTEGER (X.680 51.2.2)"),
    ("51.2.2", "T ::= BOOLEAN (-0)", "a REAL value constrains a REAL, not BOOLEAN (X.680 51.2.2)"),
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
    ("51.4.2", "T ::= REAL (1..5) (0.5..2)", None),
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
)

#: Legal notation the front end refuses by name.
UNREAD = (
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
    (
        "31.3",
        'T ::= [XER: NAME AS "x"] INTEGER',
        "XER encoding instructions (X.693) are not supported",
    ),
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
)

#: Notation the standard forbids and the front end takes.
TOLERATED = (
    # RFC 5280's 1988 module restates universal types so; `test_asn1_if2` holds what such a restatement may say.
    ("31.2.5", "T ::= [UNIVERSAL 2] IMPLICIT INTEGER"),
    # An inner type constraint is no part of any encoding (X.691 10.3), and its names are not looked up.
    (
        "51.8.6",
        "U ::= SEQUENCE { a INTEGER OPTIONAL, b INTEGER OPTIONAL }\nT ::= U (WITH COMPONENTS {b ABSENT, a PRESENT})",
    ),
    ("51.8.6", "U ::= SEQUENCE { a INTEGER OPTIONAL }\nT ::= U (WITH COMPONENTS {z PRESENT})"),
    ("51.8.10", "U ::= SEQUENCE { a INTEGER }\nT ::= U (WITH COMPONENTS {a ABSENT})"),
    (
        "51.8.10.2",
        "U ::= CHOICE { a INTEGER, b NULL }\nT ::= U (WITH COMPONENTS {a PRESENT, b PRESENT})",
    ),
    # X.208's ANY, which modules older than X.680 write, and the one value of it that names its type (RFC 3370).
    ("X.208", "T ::= SEQUENCE { a INTEGER, b ANY DEFINED BY a OPTIONAL }\nv ANY ::= NULL"),
    # An exception specification says what a receiver does, and changes no value.
    ("49.6", "T ::= INTEGER (1..5 ! 7)"),
    # An item's number where a constraint names the item: the same item to every rail, and in no encoding.
    ("51.2", "T ::= ENUMERATED { a, b(4) } (4)"),
    # A value is held to its type, and not to the constraint on it.
    ("51.2", "T ::= INTEGER (1..5)\nU ::= SEQUENCE { a T DEFAULT 9 }"),
)

#: Each table with the tag default its modules are written under.
TABLES = (
    (NOTATION, "AUTOMATIC TAGS"),
    (SIMPLE, "EXPLICIT TAGS"),
    (LISTS, "AUTOMATIC TAGS"),
    (tuple((clause, body, None) for clause, body, _plain in WRITTEN), "AUTOMATIC TAGS"),
    (DISTINCT, "EXPLICIT TAGS"),
    (VALUES, "AUTOMATIC TAGS"),
    (CONSTRAINTS, "AUTOMATIC TAGS"),
    (REALS, "AUTOMATIC TAGS"),
    (NAMES, "AUTOMATIC TAGS"),
    (UNREAD, "AUTOMATIC TAGS"),
    (tuple((clause, body, None) for clause, body in TOLERATED), "AUTOMATIC TAGS"),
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
