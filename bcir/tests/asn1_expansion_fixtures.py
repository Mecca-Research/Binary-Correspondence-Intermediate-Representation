"""Modules for what a module's definitions stand for: how much it is, that it is as much in every order, the bound on it,
and the work that it takes to read them.

Every type is counted where it is written or named and once more in each instance that has it; a value with everything in
it, at each level it stands at; a constraint with each of its elements, for the constraint that it is and for each that is
written after it. What a front end reads anew is counted anew, so the count is what bounds its work and its memory
(`lower._MAX_EXPANSION`), and each row of `SIZES` is one of the places where something is counted. `ORDERS` holds modules
that write one thing in two places or in two ways, where a count is most easily a matter of which is read first. `DOUBLED`
are definitions each of which has the one after it twice: a few lines that would stand for more than any machine holds.
And `wide` gives definitions that are long and mean no more than they say, a type of many parts and as many uses of it:
the work of reading them is in proportion to that.
"""

from __future__ import annotations

import itertools
import random


def module(lines, name: str = "M", tags: str = "AUTOMATIC TAGS ") -> str:
    """The text of a module of these lines."""
    return f"{name} DEFINITIONS {tags}::= BEGIN\n" + "\n".join(lines) + "\nEND\n"


#: The class that the rows on objects use: two fields, of which one is UNIQUE.
_C = "C ::= CLASS { &n INTEGER UNIQUE, &T OPTIONAL } WITH SYNTAX { &n [&T] }"
#: Objects that lead to objects, and to sets of them.
_D = "D ::= CLASS { &n INTEGER, &o D OPTIONAL, &S D OPTIONAL } WITH SYNTAX { &n [TO &o] [IN &S] }"

#: How much the definitions of a module stand for: what is counted, and the assignments.
SIZES = (
    (0, "nothing", ""),
    # types
    (1, "a type", "T ::= NULL"),
    (
        4,
        "a type for each component, and one for what a list is of",
        "T ::= SEQUENCE { a NULL, b SET OF NULL }",
    ),
    (2, "the name of a type", "T ::= U\nU ::= NULL"),
    (3, "a type that leads back to itself: its name", "T ::= CHOICE { a NULL, ..., b T }"),
    (4, "each named number", "T ::= INTEGER { a (1), b (2), c (3) }"),
    (3, "each named bit", "T ::= BIT STRING { a (1), b (2) }"),
    (5, "each item of an enumeration, an added one too", "T ::= ENUMERATED { a, b, ..., c, d }"),
    (3, "each tag that the notation writes", "T ::= [1] NULL"),
    (5, "each tag, and with the inner one's", "T ::= [1] [2] NULL"),
    (4, "a tag of its own, which stays", "T ::= [1] EXPLICIT NULL"),
    (8, "and each that it stands around", "T ::= [1] EXPLICIT [2] EXPLICIT NULL"),
    (8, "those of the type that is named too", "T ::= [1] U\nU ::= [2] EXPLICIT NULL"),
    (
        10,
        "and of one that is still being read where it is named",
        "T ::= [1] EXPLICIT SEQUENCE { a U OPTIONAL }\nU ::= [2] EXPLICIT T",
    ),
    (3, "each encoding instruction before a type", "T ::= [JER: ARRAY] [JER: NOT ARRAY] NULL"),
    (
        2,
        "and none that the module gives its types apart from them",
        'T ::= SEQUENCE { a NULL } ENCODING-CONTROL JER [ARRAY] ALL, SEQUENCE [NAME AS "x"] SEQUENCE',
    ),
    (
        15,
        "nor the strings of one, which are only looked at",
        'v UTF8String ::= "abcdefghij"\nT ::= SEQUENCE { a [JER: NAME AS v] NULL }',
    ),
    (
        9,
        "each component that is another type's",
        "T ::= SEQUENCE { a NULL, COMPONENTS OF U }\nU ::= SEQUENCE { b NULL, c NULL }",
    ),
    (
        7,  # three uses of A, which is one, in one type, and once more the two that are taken over
        "and nothing more for the type that they are written in, if it has no name",
        "T ::= SEQUENCE { COMPONENTS OF SEQUENCE { a A, b A }, c A }\nA ::= INTEGER",
    ),
    (
        7,  # V, the types of x and W, the actual and what &T is; the field of the object; and the object, named once
        "a tag says nothing of what the type that it is over is, if that is not read yet",
        "K ::= CLASS { &T OPTIONAL }\no {X} K ::= { &T X }\nV ::= SEQUENCE { x [1] W OPTIONAL }\nW ::= o {V}.&T",
    ),
    (
        8,
        "nor does a constraint",
        "K ::= CLASS { &T OPTIONAL }\no {X} K ::= { &T X }\n"
        "V ::= SEQUENCE { x W (CONSTRAINED BY {}) OPTIONAL }\nW ::= o {V}.&T",
    ),
    (5, "a type selected from a choice", "T ::= b < A\nA ::= CHOICE { a NULL, b INTEGER }"),
    # instances
    (0, "a template that nothing uses", "P {X} ::= SEQUENCE { a X }"),
    (
        4,
        "an instance: the reference, and what the template has",
        "P {X} ::= SEQUENCE { a X }\nT ::= P {NULL}",
    ),
    (
        5,
        "one instance for all that refer to it alike",
        "P {X} ::= SEQUENCE { a X }\nT ::= P {NULL}\nU ::= P {NULL}",
    ),
    (
        8,
        "another for another type",
        "P {X} ::= SEQUENCE { a X }\nT ::= P {NULL}\nU ::= P {BOOLEAN}",
    ),
    (6, "the actual wherever its dummy stands", "P {X} ::= SEQUENCE { a X, b X }\nT ::= P {NULL}"),
    (7, "a value that is an actual", "P {INTEGER : x} ::= INTEGER (0..x)\nT ::= P {5}"),
    (
        9,
        "one that has a name",
        "P {INTEGER : x} ::= INTEGER (0..x)\nT ::= P {five}\nfive INTEGER ::= 5",
    ),
    # values
    (2, "a value", "v INTEGER ::= 5"),
    (2, "a number of eighteen digits, one", "v INTEGER ::= 123456789012345678"),
    (21, "each digit of a longer one", "v INTEGER ::= 1000000000000000000"),
    (22, "each digit, whatever the sign", "v INTEGER ::= -12345678901234567890"),
    (2, "a REAL's digits without the zeros they end with", "v REAL ::= 1.00000000000000000000"),
    (23, "and each of the others", "v REAL ::= 1.00000000000000000001"),
    (2, "eighteen digits of a REAL, one too", "v REAL ::= 1.23456789012345678"),
    (5, "a REAL by its three components", "v REAL ::= { mantissa 35, base 10, exponent -1 }"),
    (5, "each character of a string", 'v IA5String ::= "abc"'),
    (12, "each string that one is made of, and the whole", 'v IA5String ::= { "ab", "cd" }'),
    (15, "a time is a string too", 'v UTCTime ::= "991231235959Z"'),
    (5, "each octet", "v OCTET STRING ::= '010203'H"),
    (4, "the octets that hold a string's bits", "v BIT STRING ::= '010101011'B"),
    (
        9,
        "each value in a list, and the list with all in it",
        "v SEQUENCE OF INTEGER ::= { 1, 2, 3 }",
    ),
    (
        14,
        "each level of a list in a list",
        "v SEQUENCE OF SEQUENCE OF INTEGER ::= { { 1 }, { 2 } }",
    ),
    (
        10,
        "a component of a sequence, and the place it has",
        "v SEQUENCE { a INTEGER, b NULL } ::= { a 1, b NULL }",
    ),
    (12, "with everything in it", 'v SEQUENCE { a IA5String } ::= { a "abc" }'),
    (
        10,
        "a place that is left out",
        "v SEQUENCE { a NULL OPTIONAL, b NULL OPTIONAL, c NULL } ::= { c NULL }",
    ),
    (7, "what is chosen: the name, the value, and both", "v CHOICE { a INTEGER } ::= a : 1"),
    (
        7,
        "what is in an open type: the type, the value, and both",
        "K ::= CLASS { &T }\nv K.&T ::= INTEGER : 5",
    ),
    (4, "a value by its name", "v INTEGER ::= w\nw INTEGER ::= 5"),
    (3, "a DEFAULT", "T ::= SEQUENCE { a INTEGER DEFAULT 5 }"),
    (5, "each arc of an object identifier", "v OBJECT IDENTIFIER ::= { 1 2 3 }"),
    (24, "the digits of a long arc", "v OBJECT IDENTIFIER ::= { 1 2 1234567890123456789 }"),
    (
        15,
        "each arc of one that it goes on from",
        "v OBJECT IDENTIFIER ::= { 1 2 3 }\nw OBJECT IDENTIFIER ::= { v 4 }",
    ),
    (
        18,
        "and that as often as it is named",
        "v RELATIVE-OID ::= { 3 4 }\nw OBJECT IDENTIFIER ::= { 1 2 v v }",
    ),
    # constraints
    (3, "a constrained type, the one it is written on, and the value", "T ::= INTEGER (5)"),
    (3, "a range", "T ::= INTEGER (1..5)"),
    (22, "the digits of a range's end", "T ::= INTEGER (1..1234567890123456789)"),
    (6, "each member of a union, and the union", "T ::= INTEGER (1 | 3 | 5)"),
    (5, "each member of an intersection", "T ::= INTEGER (0..9 ^ 5..12)"),
    (5, "what an exception is from, and it", "T ::= INTEGER (0..9 EXCEPT 5)"),
    (4, "all but one", "T ::= INTEGER (ALL EXCEPT 5)"),
    (4, "a size, and what it is", "T ::= IA5String (SIZE (1..5))"),
    (4, "an alphabet, and its characters", 'T ::= IA5String (FROM ("a".."z"))'),
    (9, "each character of a string in one", 'T ::= IA5String ("ab" | "cd")'),
    (18, "a pattern: its string, and the text it is kept as", 'T ::= IA5String (PATTERN "ab")'),
    (24, "the settings of a time", 'T ::= TIME (SETTINGS "Basic=Date")'),
    (2, "a user-defined constraint", "T ::= INTEGER (CONSTRAINED BY {})"),
    (4, "each value that it names", "T ::= INTEGER (CONSTRAINED BY { INTEGER : 5 })"),
    (3, "what a string contains", "T ::= OCTET STRING (CONTAINING NULL)"),
    (
        7,
        "and the rules it is encoded by",
        "T ::= OCTET STRING (CONTAINING NULL ENCODED BY { 1 2 3 })",
    ),
    (7, "the element of a list", "T ::= SEQUENCE (WITH COMPONENT (5)) OF INTEGER"),
    (8, "of a list that has a name", "L ::= SEQUENCE OF INTEGER\nT ::= L (WITH COMPONENT (5))"),
    (
        8,
        "a component's presence",
        "T ::= SEQUENCE { a NULL OPTIONAL, b NULL } (WITH COMPONENTS { ..., a PRESENT })",
    ),
    (
        11,
        "a component's value",
        "A ::= SEQUENCE { a INTEGER, b NULL }\nT ::= A (WITH COMPONENTS { ..., a (5) })",
    ),
    (
        16,
        "a component's contents",
        "A ::= SEQUENCE { a OCTET STRING }\nT ::= A (WITH COMPONENTS { a (CONTAINING NULL ENCODED BY { 1 2 3 }) })",
    ),
    # what a constraint is applied to
    (6, "a constraint that is written after one: the first again", "T ::= INTEGER (1..5) (2)"),
    (7, "a look-up in it for each value", "T ::= INTEGER (1..5) (2..3)"),
    (
        15,
        "a look-up in each part that no one look-up answers",
        "T ::= INTEGER (0..9 ^ (1 | 3)) (3)",
    ),
    (12, "every value looked up", "T ::= INTEGER (1 | 3 | 5) (3)"),
    (
        16,
        "a look-up in what is excluded too, and in each part of an intersection",
        "T ::= INTEGER (0..9 EXCEPT (1..5 ^ 2..8)) (9)",
    ),
    (
        22,
        "a string with its characters, and in each part of its size",
        'T ::= IA5String (SIZE (1..9 ^ 2..8)) ("abc")',
    ),
    (15, "and so many of them", "T ::= INTEGER (1 | 3 | 5) (3 | 5)"),
    (10, "the constraint of the type that is named", "A ::= ENUMERATED { a, b } (a)\nT ::= A (a)"),
    (
        8,
        "a contained subtype: its type, and what it says",
        "A ::= INTEGER (1..5)\nT ::= INTEGER (A)",
    ),
    (16, "each of its elements", "A ::= INTEGER (1 | 3)\nT ::= INTEGER (A | 7)"),
    (14, "a value set", "S INTEGER ::= { 1 | 3 }\nT ::= INTEGER (S)"),
    (
        22,
        "a type that a component is held to, with what that says of its own",
        "A ::= SEQUENCE { a A OPTIONAL, b NULL }\nT ::= A (WITH COMPONENTS { ..., a (U) })\n"
        "U ::= A (WITH COMPONENTS { ..., a ABSENT })",
    ),
    (
        17,
        "a constraint inside, after another",
        "A ::= SEQUENCE { a INTEGER OPTIONAL }\n"
        "T ::= A (WITH COMPONENTS { a (0..9) PRESENT }) (WITH COMPONENTS { a (5) })",
    ),
    # objects
    (1, "a class: the type of a field", f"{_C}"),
    (5, "an object: each field of its class, and what it has there", f"{_C}\no C ::= {{ 1 NULL }}"),
    (4, "a field that it does not have", f"{_C}\no C ::= {{ 1 }}"),
    (8, "each object of a set", f"{_C}\nS C ::= {{ {{ 1 NULL }} | {{ 2 }} }}"),
    (
        10,
        "a set in a set: its objects once more",
        f"{_C}\nS C ::= {{ {{ 1 NULL }} | {{ 2 }} }}\nR C ::= {{ S }}",
    ),
    (
        11,
        "each object for a second UNIQUE field",
        "E ::= CLASS { &n INTEGER UNIQUE, &m INTEGER UNIQUE OPTIONAL } WITH SYNTAX { &n [&m] }\n"
        "S E ::= { { 1 2 } | { 2 } }",
    ),
    (8, "a value from an object", f"{_C}\no C ::= {{ 1 NULL }}\nv INTEGER ::= o.&n"),
    (7, "a type from an object", f"{_C}\no C ::= {{ 1 NULL }}\nT ::= o.&T"),
    (
        9,
        "an object written in place, with a type that no field's use asks for",
        f"{_C}\nT ::= C.&n ({{ {{ 1 SEQUENCE {{ a NULL, b NULL }} }} }})",
    ),
    (
        8,
        "a list of it: what an element of it is called is looked up, and no type",
        f"{_C}\no C ::= {{ 1 NULL }}\nT ::= SET OF o.&T",
    ),
    (
        13,
        "an object that another leads to",
        f"{_D}\no D ::= {{ 1 }}\np D ::= {{ 2 TO o }}\nv INTEGER ::= p.&o.&n",
    ),
    (
        17,
        "the values of a set of objects",
        f"{_D}\nS D ::= {{ {{ 1 }} | {{ 2 }} }}\nT ::= INTEGER (S.&n)",
    ),
    (
        23,
        "everything in each of them",
        'K ::= CLASS { &s IA5String } WITH SYNTAX { &s }\nS K ::= { { "abc" } | { "de" } }\nT ::= IA5String (S.&s)',
    ),
    (
        19,
        "a value of a set that an object says, which may have more",
        "K ::= CLASS { &V INTEGER }\nS K ::= { {&V {1..5, ..., 7}} }\nT ::= INTEGER (S.&V) (6)",
    ),
    (
        32,
        "and of an alphabet that may",
        'K ::= CLASS { &V IA5String }\nS K ::= { {&V {FROM ("a", ..., "b")}} }\nT ::= IA5String (S.&V) ("b")',
    ),
    (
        20,
        "the objects that a set leads to",
        f"{_D}\nS D ::= {{ {{ 1 }} | {{ 2 }} }}\nR D ::= {{ {{ 3 IN {{ S }} }} }}\nQ D ::= {{ R.&S }}",
    ),
    (
        24,
        "and their values",
        f"{_D}\nS D ::= {{ {{ 1 }} | {{ 2 }} }}\nR D ::= {{ {{ 3 IN {{ S }} }} }}\nT ::= INTEGER (R.&S.&n)",
    ),
    (
        10,
        "a column of a table: each cell",
        f"{_C}\nS C ::= {{ {{ 1 }} | {{ 2 }} }}\nT ::= C.&n ({{ S }})",
    ),
    (
        13,
        "a table: the objects of its rows, once",
        f"{_C}\nS C ::= {{ {{ 1 NULL }} | {{ 2 }} }}\nT ::= SEQUENCE {{ a C.&n ({{ S }}), b C.&T ({{ S }}{{ @a }}) OPTIONAL }}",
    ),
    (
        19,
        "a table for each that has one",
        f"{_C}\nS C ::= {{ {{ 1 NULL }} | {{ 2 }} }}\nT ::= SEQUENCE {{ a C.&n ({{ S }}), b C.&T ({{ S }}{{ @a }}) OPTIONAL }}\n"
        "U ::= SEQUENCE { c NULL, a C.&n ({ S }), b C.&T ({ S }{ @a }) OPTIONAL }",
    ),
    (
        32,
        "a table with a column that its objects lead to",
        f"{_D}\no D ::= {{ 1 }}\nS D ::= {{ {{ 2 TO o }} | {{ 3 }} }}\n"
        "T ::= SEQUENCE { a D.&n ({ S }), b D.&o.&n ({ S }{ @a }) OPTIONAL }",
    ),
    (
        21,
        "a column of what is in a column: a look-up of each cell in the other",
        f"{_C}\nS C ::= {{ {{ 1 }} | {{ 2 }} }}\nE ::= CLASS {{ &m C.&n ({{ S }}) }} WITH SYNTAX {{ &m }}\n"
        "R E ::= { { 1 } | { 2 } }\nT ::= E.&m ({ R })",
    ),
    (
        28,
        "and of each part of one that is a value set",
        "K ::= CLASS { &V INTEGER } WITH SYNTAX { &V }\nS K ::= { { {0..9 ^ 5..12} } | { {2} } }\n"
        "E ::= CLASS { &W K.&V ({ S }) } WITH SYNTAX { &W }\nR E ::= { { {5 ^ 5..7} } | { {2} } }\nT ::= E.&W ({ R })",
    ),
    (
        48,
        "the rows of such a table once for all sets of the same objects",
        f"{_D}\no D ::= {{ 1 }}\nS D ::= {{ {{ 2 TO o }} | {{ 3 }} }}\nR D ::= {{ {{ 3 }} | {{ 2 TO o }} }}\n"
        "T ::= SEQUENCE { a D.&n ({ S }), b D.&o.&n ({ S }{ @a }) OPTIONAL }\n"
        "U ::= SEQUENCE { a D.&n ({ R }), b D.&o.&n ({ R }{ @a }) OPTIONAL }",
    ),
    (
        49,
        "and for sets that have another object in the same place",
        f"{_D}\no D ::= {{ 1 }}\nS D ::= {{ {{ 2 TO o }} | {{ 3 }} }}\nR D ::= {{ {{ 4 TO o }} }}\n"
        "T ::= SEQUENCE { a D.&n ({ S }), b D.&o.&n ({ S }{ @a }) OPTIONAL }\n"
        "U ::= SEQUENCE { a D.&n ({ R }), b D.&o.&n ({ R }{ @a }) OPTIONAL }",
    ),
    (
        9,
        "what an object has: once for all that say the same",
        f"{_C}\no C ::= {{ 1 SEQUENCE {{ a NULL }} }}\np C ::= {{ 1 SEQUENCE {{ a NULL }} }}",
    ),
    (
        10,
        "and for each of those that do not",
        f"{_C}\nS C ::= {{ {{ 1 NULL }} | {{ 2 SET OF NULL }} }}",
    ),
    (
        9,
        "a field that an object turns out not to have: what is read to find that",
        "H ::= CLASS { &T OPTIONAL, &v &T OPTIONAL, &Vs &T OPTIONAL }\no H ::= {}\np H ::= { &T o.&T, &v o.&v }",
    ),
    (
        15,
        "for each of those that say so",
        "H ::= CLASS { &T OPTIONAL, &v &T OPTIONAL, &Vs &T OPTIONAL }\no H ::= {}\np H ::= { &T o.&T, &v o.&v }\n"
        "q H ::= { &T o.&T, &v o.&v }",
    ),
    (
        18,
        "a constraint on what is still being read: what it is of that in the end",
        "A ::= SEQUENCE { a A OPTIONAL, b NULL } (WITH COMPONENTS { ..., a (WITH COMPONENTS { ..., a ABSENT }) })",
    ),
    (
        19,
        "what is only looked at to find what an at-notation names: no more",
        f"{_C}\nS C ::= {{ {{ 1 NULL }} | {{ 2 }} }}\nU ::= SEQUENCE {{ a C.&n ({{ S }}) }}\n"
        "T ::= SEQUENCE { h SEQUENCE { COMPONENTS OF U }, b C.&T ({ S }{ @h.a }) OPTIONAL }",
    ),
)


_PAIR = "{{1 BOOLEAN} | {2 NULL}}"
_CLASS = "C ::= CLASS { &n INTEGER, &T } WITH SYNTAX { &n &T }"
_LINKS = (
    "K ::= CLASS { &k INTEGER, &o C OPTIONAL, &S C OPTIONAL } WITH SYNTAX { &k [TO &o] [IN &S] }"
)
_ROWS = "Box {C : S} ::= SEQUENCE { a C.&n ({S}), b C.&T ({S}{@a}) }"
_ONE = "Box {C : o} ::= SEQUENCE { a INTEGER (o.&n), c o.&T }"

#: Modules in which one thing is written in two places, or in two ways: what it is, the assignments that use it, and the
#: templates and classes, which may be another module's. What they stand for together is as much in every order.
ORDERS = {
    "a type for two templates, one in the other": (
        ("T ::= Box {INTEGER (0..7)}", "U ::= Held {INTEGER (0..7)}"),
        ("Box {X} ::= SEQUENCE { x X }", "Held {X} ::= SEQUENCE { a X, b Box {X} }"),
    ),
    "an instance for two templates": (
        ("T ::= Box {UpTo {7}}", "U ::= Held {UpTo {7}}"),
        (
            "Box {X} ::= SEQUENCE { x X }",
            "Held {X} ::= SEQUENCE { a X, b Box {X} }",
            "UpTo {INTEGER : n} ::= INTEGER (0..n)",
        ),
    ),
    "a value for two templates": (
        ("T ::= Box {7}", "U ::= Held {7}"),
        (
            "Box {INTEGER : n} ::= INTEGER (0..n)",
            "Held {INTEGER : n} ::= SEQUENCE { a INTEGER (0..n), b Box {n} }",
        ),
    ),
    "a value set for two templates": (
        ("T ::= Box {{1 | 2}}", "U ::= Held {{1 | 2}}"),
        (
            "Box {INTEGER : N} ::= INTEGER (N)",
            "Held {INTEGER : N} ::= SEQUENCE { a INTEGER (N), b Box {N} }",
        ),
    ),
    "an object set for two templates": (
        (f"T ::= Box {{{_PAIR}}}", f"U ::= Held {{{_PAIR}}}"),
        (_CLASS, _ROWS, "Held {C : S} ::= SEQUENCE { a C.&n ({S}), b Box {S} }"),
    ),
    "a value and its name": (
        ("T ::= Box {7}", "U ::= Box {seven}", "seven INTEGER ::= 7"),
        ("Box {INTEGER : n} ::= INTEGER (0..n)",),
    ),
    "a value and its name in a constraint kept as text": (
        ("T ::= Box {7}", "U ::= Box {seven}", "seven INTEGER ::= 7"),
        ("Box {INTEGER : n} ::= SEQUENCE { b INTEGER (CONSTRAINED BY {INTEGER : n}) }",),
    ),
    "a value set, in another order, by its name and in one": (
        (
            "T ::= Box {{1 | 2}}",
            "U ::= Box {{2 | 1}}",
            "V ::= Box {Few}",
            "W ::= Box {{Few}}",
            "Few INTEGER ::= {1 | 2}",
        ),
        ("Box {INTEGER : N} ::= SEQUENCE { a INTEGER (N), b INTEGER (N | 9) }",),
    ),
    "a value set of a value's name": (
        ("T ::= Box {{one | 2}}", "U ::= Box {{1 | 2}}", "one INTEGER ::= 1"),
        ("Box {INTEGER : N} ::= SEQUENCE { a INTEGER (N), b INTEGER (N | 9) }",),
    ),
    "a value set that one template hands to another": (
        (
            "T ::= Twig {BOOLEAN, {Few}}",
            "U ::= Twig {BOOLEAN, Few}",
            "V ::= Twig {BOOLEAN, {1 | 9}}",
            "Few INTEGER ::= {1 | 9}",
        ),
        (
            "Leaf {X, INTEGER : V} ::= SEQUENCE { x X, v V }",
            "Twig {X, INTEGER : V} ::= SEQUENCE { a Leaf {X, V}, c Leaf {SEQUENCE OF X, {1}} }",
        ),
    ),
    "an object set, by its name, in one, and with an object's name": (
        (
            "T ::= Box {{S}}",
            "U ::= Box {S}",
            f"V ::= Box {{{_PAIR}}}",
            "W ::= Box {{o | {2 NULL}}}",
            f"S C ::= {_PAIR}",
            "o C ::= {1 BOOLEAN}",
        ),
        (_CLASS, _ROWS),
    ),
    "an object set, by its name in a type too": (
        (
            "T ::= Box {{S}}",
            f"V ::= Box {{{_PAIR}}}",
            "X ::= SEQUENCE { a C.&n ({S}), b C.&T ({S}{@a}) }",
            f"S C ::= {_PAIR}",
        ),
        (_CLASS, _ROWS),
    ),
    "an object set in two orders": (
        (f"V ::= Box {{{_PAIR}}}", "W ::= Box {{{2 NULL} | {1 BOOLEAN}}}"),
        (_CLASS, _ROWS),
    ),
    "an object set that an object has": (
        (
            "T ::= Box {{K1.&S}}",
            f"V ::= Box {{{_PAIR}}}",
            f"K1 K ::= {{{{1 IN {_PAIR}}}}}",
        ),
        (_CLASS, _LINKS, _ROWS),
    ),
    "a class and its other name": (
        ("T ::= Box {C, {{1 BOOLEAN}}}", "U ::= Box {D, {{1 BOOLEAN}}}", "D ::= C"),
        (_CLASS, "Box {K, K : S} ::= SEQUENCE { a K.&n ({S}), b K.&T ({S}{@a}) }"),
    ),
    "objects that lead to objects": (
        (
            "T ::= Box {{K1}}",
            "V ::= Box {{{1 TO {1 BOOLEAN}} | {2 TO o2}}}",
            "K1 K ::= {{1 TO o1} | {2 TO o2}}",
            "o1 C ::= {1 BOOLEAN}",
            "o2 C ::= {2 NULL}",
            "X ::= SEQUENCE { a K.&o.&n ({K1}) }",
        ),
        (
            _CLASS,
            _LINKS,
            "Box {K : S} ::= SEQUENCE { k K.&k ({S}), a K.&o.&n ({S}{@k}), b K.&o.&T ({S}{@k}) }",
        ),
    ),
    "objects that lead to sets": (
        (
            "T ::= Box {{K1}}",
            "V ::= Box {{{1 IN {{1 BOOLEAN} | {3 NULL}}} | {2 IN {S2}}}}",
            "K1 K ::= {{1 IN {S1}} | {2 IN {S2}}}",
            "S1 C ::= {{1 BOOLEAN} | {3 NULL}}",
            "S2 C ::= {{2 NULL}}",
        ),
        (
            _CLASS,
            _LINKS,
            "Box {K : S} ::= SEQUENCE { k K.&k ({S}), a K.&S.&n ({S}{@k}), b K.&S.&T ({S}{@k, @a}) }",
        ),
    ),
    "an object, its name, and one of a value's name": (
        (
            "T ::= Box {o}",
            "U ::= Box {{1 BOOLEAN}}",
            "V ::= Box {{one BOOLEAN}}",
            "o C ::= {1 BOOLEAN}",
            "one INTEGER ::= 1",
        ),
        (_CLASS, _ONE),
    ),
    "an object whose type leads back to the one that has it": (
        (
            "T ::= Box {o}",
            "U ::= Box {{1 SEQUENCE {a INTEGER (0..5), b SEQUENCE OF Q}}}",
            "o C ::= {1 SEQUENCE {a INTEGER (0..5), b SEQUENCE OF Q}}",
            "Q ::= CHOICE {x NULL, y T}",
        ),
        (_CLASS, _ONE),
    ),
    "a DEFAULT and the same written": (
        (
            "T ::= Box {{{&n 1}}}",
            "U ::= Box {{{&n 1, &T BOOLEAN}}}",
            "V ::= Box {{S}}",
            "S D ::= {{&n 1}}",
        ),
        (
            "D ::= CLASS { &n INTEGER, &T DEFAULT BOOLEAN }",
            "Box {D : S} ::= SEQUENCE { a D.&n ({S}), b D.&T ({S}{@a}) }",
        ),
    ),
    "a type and its other name": (
        ("T ::= Box {A}", "U ::= Box {B}", "A ::= INTEGER (0..7)", "B ::= A"),
        ("Box {X} ::= SEQUENCE { x X }",),
    ),
    "a value of a template's type": (
        ("T ::= Box {{x 5}}", "U ::= Box {v}", "v P ::= {x 5}"),
        (
            "P ::= SEQUENCE { x INTEGER, y BOOLEAN DEFAULT TRUE }",
            "Box {P : v} ::= SEQUENCE { b P DEFAULT v }",
        ),
    ),
    "a value of an instance's type": (
        ("T ::= Box {Two {7}, {x 5}}", "U ::= Box {Two {7}, v}", "v Two {7} ::= {x 5}"),
        (
            "Two {INTEGER : n} ::= SEQUENCE { x INTEGER (0..n), y BOOLEAN DEFAULT TRUE }",
            "Box {X, X : v} ::= SEQUENCE { b X DEFAULT v }",
        ),
    ),
    "a value spaced in two ways, kept as text": (
        ("T ::= Box {{x 5}}", "U ::= Box {{x  5}}"),
        (
            "P ::= SEQUENCE { x INTEGER }",
            "Box {P : v} ::= SEQUENCE { b P (CONSTRAINED BY {P : v}) }",
        ),
    ),
    "a list of values": (
        ("T ::= Box {{1, 2}}", "U ::= Box {v}", "v L ::= {1, 2}"),
        ("L ::= SEQUENCE OF INTEGER", "Box {L : v} ::= SEQUENCE { b L DEFAULT v }"),
    ),
    "a string spaced in two ways, and its name": (
        ("T ::= Box {'0A'H}", "U ::= Box {'0 A'H}", "V ::= Box {o}", "o OCTET STRING ::= '0A'H"),
        ("Box {OCTET STRING : v} ::= SEQUENCE { b OCTET STRING DEFAULT v }",),
    ),
    "a string in bits and in octets": (
        ("T ::= Box {'00001010'B}", "U ::= Box {'0A'H}"),
        ("Box {OCTET STRING : v} ::= SEQUENCE { b OCTET STRING DEFAULT v }",),
    ),
}


#: What is read, and kept once it is, in something that has to wait then and is read again. It is counted once, though the
#: reading that came to it was given up. What it is, a type that has it, and the assignments that this needs.
KEPT = {
    "the value that is an actual": ("P {5}", ("P {INTEGER : n} ::= INTEGER (0..n)",)),
    "the type that is an actual": ("P {SET OF NULL}", ("P {X} ::= SEQUENCE { a X }",)),
    "an object set in place": (
        "C.&n ({ {1 NULL} | {2 BOOLEAN} })",
        ("C ::= CLASS { &n INTEGER, &T } WITH SYNTAX { &n &T }",),
    ),
    "an object in place": (
        "P {{1 SET OF NULL}}",
        (
            "C ::= CLASS { &n INTEGER, &T } WITH SYNTAX { &n &T }",
            "P {C : o} ::= SEQUENCE { a INTEGER (o.&n), b o.&T }",
        ),
    ),
    "the setting of an object": (
        "INTEGER (o.&n)",
        ("C ::= CLASS { &n INTEGER } WITH SYNTAX { &n }", "o C ::= { 12 }"),
    ),
    "a setting whose type is another": (
        "INTEGER (o.&v)",
        ("C ::= CLASS { &T, &v &T } WITH SYNTAX { &T &v }", "o C ::= { INTEGER 12 }"),
    ),
    "a value": (
        "SEQUENCE { a A DEFAULT v }",
        ("A ::= SEQUENCE OF INTEGER", "v A ::= { 1, 2 }"),
    ),
    "a type with a name": ("A", ("A ::= SEQUENCE OF INTEGER",)),
}

#: What has to wait after such a type: a constraint, where `B` holds a string `c` to the type `T`, whose component `x` is
#: held to `B`; a type with a number that an object says which has a value of the one it is read for; and the instance that
#: one is of a template in the other module. The assignments, in every order, and what each of the modules has beside them.
_NUMBER = (
    "K ::= CLASS { &n INTEGER, &v Q OPTIONAL }",
    "k K ::= { &n 1, &v {} }",
    "n INTEGER ::= k.&n",
)
AFTER = {
    "in a constraint": (
        (
            "S ::= SEQUENCE { c OCTET STRING, d OCTET STRING }",
            "B ::= S (WITH COMPONENTS { ..., c (CONTAINING T) })",
            "T ::= SEQUENCE { x S (WITH COMPONENTS { ..., d (CONTAINING %s) }) (B) }",
        ),
        (),
        (),
    ),
    "in a type": (
        (
            "Q ::= SEQUENCE { q R OPTIONAL }",
            "R ::= SEQUENCE { a %s, b INTEGER { one (n) } }",
        ),
        _NUMBER,
        (),
    ),
    "in an instance": (
        ("Q ::= SEQUENCE { q Lib.Held {%s} OPTIONAL }", "R ::= Lib.Held {%s}"),
        _NUMBER,
        ("Held {X} ::= SEQUENCE { a X, b INTEGER { one (M.n) } }",),
    ),
}

#: What is put off for the constraint: an inner type constraint on what is still being read, and one inside another that is
#: read to its end.
PUT_OFF = {
    "a constraint": (
        "W ::= SEQUENCE { b INTEGER, k B OPTIONAL }",
        "S ::= SEQUENCE { a W OPTIONAL, c OCTET STRING }",
        "B ::= S (WITH COMPONENTS { ..., c (CONTAINING T) })",
        "T ::= SEQUENCE { x S (WITH COMPONENTS { ..., a (WITH COMPONENTS { ..., b (5) }) }) (B) }",
    ),
    "a constraint in one that is read": (
        "W ::= SEQUENCE { b INTEGER, k B OPTIONAL }",
        "V ::= SEQUENCE { w W OPTIONAL }",
        "S ::= SEQUENCE { a V OPTIONAL, c OCTET STRING }",
        "B ::= S (WITH COMPONENTS { ..., c (CONTAINING T) })",
        "T ::= SEQUENCE { x S (WITH COMPONENTS { ..., a (WITH COMPONENTS { ..., w (WITH COMPONENTS { ..., b (5) }) }) }) (B) }",
    ),
}


def waiting() -> dict[str, list[list[tuple[str, str]]]]:
    """Modules in which something has to wait: what it is, and the module in every order of its assignments; `KEPT` has the
    ones that are needed in the module and in another one."""
    sets = {}
    for (what, (kind, needed)), (where, (lines, beside, of_lib)) in itertools.product(
        KEPT.items(), AFTER.items()
    ):
        names = ", ".join(line.split()[0] for line in (*of_lib, *needed))
        for there in (False, True):
            library = (*of_lib, *(needed if there else ()))
            sets[f"{what} {where}{', needing the other module' if there else ''}"] = same = []
            for order in itertools.permutations(line.replace("%s", kind) for line in lines):
                imports = (f"IMPORTS {names} FROM Lib;",) if there else needed
                texts = [("M", module([*imports, *order, *beside]))]
                same.append([*texts, ("Lib", module(library, "Lib"))] if library else texts)
    for what, lines in PUT_OFF.items():
        sets[what] = [[("M", module(order))] for order in itertools.permutations(lines)]
    return sets


#: Modules that take from one another, and so are read together, and what each of them stands for: an instance counts for the
#: module that has it, and what an object has by DEFAULT for the one of its class.
TOGETHER = {
    "an instance": {
        "M": (20, ("IMPORTS P FROM Lib;", "A ::= INTEGER", "T ::= P {P {P {NULL}}}")),
        "Lib": (2, ("IMPORTS A FROM M;", "P {X} ::= SEQUENCE { a X, b X }", "B ::= SET OF A")),
    },
    "an actual with a tag": {  # that no component takes off it
        "M": (8, ("IMPORTS P FROM Lib;", "A ::= INTEGER", "T ::= P {[5] EXPLICIT NULL}")),
        "Lib": (2, ("IMPORTS A FROM M;", "P {X} ::= SEQUENCE OF X", "B ::= SET OF A")),
    },
    "a DEFAULT": {
        "M": (2, ("IMPORTS C FROM Lib;", "A ::= INTEGER", "o C ::= {}")),
        "Lib": (
            12,
            ("IMPORTS A FROM M;", "C ::= CLASS { &v SEQUENCE OF A DEFAULT {1, 2} }"),
        ),
    },
}


#: An actual that leads back to the type that has the instance: it is asked for again while it is read.
_BACK = "SEQUENCE { COMPONENTS OF T }"
_K = (
    "K ::= CLASS { &id INTEGER UNIQUE, &v Big OPTIONAL, &T }",
    "Big ::= SEQUENCE { a INTEGER, b BOOLEAN }",
)
_S = (*_K, "S K ::= { {&id 1, &T NULL} | {&id 2, &T BOOLEAN} }")
#: Modules that each take something from those before them, which are read by then, and what each of them stands for. Types
#: are there and are taken as they are. Of classes, objects, object sets, values and templates what a module takes is read
#: once for it, by whichever ways it comes to them, and counts for it.
TAKEN = {
    "a type that a template names": {
        "Lib": (3, (_K[1], "R {X} ::= SEQUENCE { a Big, x X }")),
        "M": (6, ("IMPORTS R FROM Lib;", "T ::= R {NULL}")),
    },
    "the type of a field": {
        "Lib": (5, _K),
        "M": (5, ("IMPORTS K FROM Lib;", "T ::= SEQUENCE { a K.&v }", "U ::= SET OF K.&v")),
    },
    "a class, by two ways": {
        "Lib": (5, _K),
        "Via": (0, ("IMPORTS K FROM Lib;", "P {X} ::= SEQUENCE { p X, q K.&v }")),
        "M": (9, ("IMPORTS K FROM Lib P FROM Via;", "T ::= SEQUENCE { a K.&v, b P {NULL} }")),
    },
    "an object set, by two ways": {
        "Lib": (15, _S),
        "Via": (0, ("IMPORTS K, S FROM Lib;", "P {X} ::= SEQUENCE { p X, q K.&T ({S}) }")),
        "M": (
            19,
            ("IMPORTS K, S FROM Lib P FROM Via;", "T ::= SEQUENCE { a K.&T ({S}), b P {NULL} }"),
        ),
    },
    "an object set, for two types": {
        "Lib": (15, _S),
        "M": (13, ("IMPORTS K, S FROM Lib;", "T ::= K.&T ({S})", "U ::= K.&T ({S})")),
    },
    "a value, by two ways": {
        "Lib": (2, ("n INTEGER ::= 5",)),
        "Via": (0, ("IMPORTS n FROM Lib;", "P {X} ::= SEQUENCE { p X, q INTEGER DEFAULT n }")),
        "M": (
            12,
            (
                "IMPORTS n FROM Lib P FROM Via;",
                "T ::= SEQUENCE { a INTEGER DEFAULT n, b P {NULL} }",
            ),
        ),
    },
    "a value, by two ways, of modules that take from one another": {
        "Lib": (3, ("IMPORTS V FROM Via;", "n INTEGER ::= 5", "L ::= V")),
        "Via": (
            1,
            (
                "IMPORTS n FROM Lib;",
                "V ::= NULL",
                "P {X} ::= SEQUENCE { p X, q INTEGER DEFAULT n }",
            ),
        ),
        "M": (
            12,
            (
                "IMPORTS n FROM Lib P FROM Via;",
                "T ::= SEQUENCE { a INTEGER DEFAULT n, b P {NULL} }",
            ),
        ),
    },
    "a value, for two names": {
        "Lib": (2, ("n INTEGER ::= 5",)),
        "M": (7, ("IMPORTS n FROM Lib;", "T ::= INTEGER (0..n)", "m INTEGER ::= n")),
    },
    "a template that others pass on": {
        "Lib": (0, ("R {X} ::= SEQUENCE { r X }",)),
        "By": (1, ("IMPORTS R FROM Lib;", "B ::= NULL")),
        "Via": (1, ("IMPORTS R FROM By;", "V ::= NULL")),
        "M": (5, ("IMPORTS R FROM Via;", "T ::= R {NULL}")),
        "N": (5, ("IMPORTS R FROM By;", "T ::= R {NULL}")),
    },
    "an actual that leads back": {
        "Lib": (0, ("R {X} ::= SEQUENCE { r X }",)),
        "M": (8, ("IMPORTS R FROM Lib;", f"T ::= SEQUENCE {{ r R {{{_BACK}}} OPTIONAL }}")),
    },
    "an actual that leads back, for two templates": {
        "Lib": (0, ("R {X} ::= SEQUENCE { r X }", "Q {X} ::= SET { q X }")),
        "M": (
            14,
            (
                "IMPORTS R, Q FROM Lib;",
                f"T ::= SEQUENCE {{ r R {{{_BACK}}} OPTIONAL, q Q {{{_BACK}}} OPTIONAL }}",
            ),
        ),
    },
    "an actual that leads back, for a type and for an object": {
        "Lib": (
            0,
            (
                "K ::= CLASS { &Type }",
                "o {X} K ::= {&Type X}",
                "R {X} ::= X (CONSTRAINED BY {})",
            ),
        ),
        "M": (
            25,
            (
                "IMPORTS o, R FROM Lib;",
                f"T ::= SEQUENCE {{ r [0] SEQUENCE OF R {{o {{{_BACK}}}.&Type}} OPTIONAL, "
                f"s [1] R {{{_BACK}}} OPTIONAL }}",
            ),
        ),
    },
    "the DEFAULT of a type that is included by another module's template": {
        "Lib": (
            0,
            (
                "R {X} ::= SEQUENCE { COMPONENTS OF X }",
                "n {X} INTEGER (CONSTRAINED BY {X}) ::= 3",
            ),
        ),
        "M": (
            20,
            (
                "IMPORTS R, n FROM Lib;",
                "T ::= SEQUENCE { r INTEGER DEFAULT n {SEQUENCE OF T}, s R {[5] EXPLICIT T} OPTIONAL }",
            ),
        ),
    },
    "a template of modules that take from one another": {
        "Lib": (1, ("IMPORTS O FROM Other;", "R {X} ::= SEQUENCE { r X }", "L ::= O")),
        "Via": (1, ("IMPORTS R FROM Lib;", "V ::= NULL")),
        "Other": (5, ("IMPORTS R FROM Via;", "O ::= R {NULL}")),
        "M": (5, ("IMPORTS R FROM Via;", "T ::= R {BOOLEAN}")),
    },
}


def _order(rng: random.Random, lines) -> list[str]:
    return rng.sample(lines, len(lines))


def in_orders(what: str, count: int) -> list[list[tuple[str, str]]]:
    """Modules of `ORDERS[what]`, each as names and texts: `count` in one piece, and as many whose templates are another
    module's, of which each is in turn the first."""
    uses, shared = ORDERS[what]
    rng, sets = random.Random(what), []
    names = ", ".join(line.split()[0] for line in shared)
    for turn in range(count):
        sets.append([("M", module(_order(rng, uses + shared)))])
        two = [
            ("Lib", module(_order(rng, shared), "Lib")),
            ("M", module([f"IMPORTS {names} FROM Lib;", *_order(rng, uses)])),
        ]
        sets.append(two[:: 1 - 2 * (turn % 2)])
    return sets


_LADDER = "S ::= SEQUENCE { a S OPTIONAL, b S OPTIONAL }"
_LIST = "L ::= SEQUENCE OF L"


def _each(depth: int, line) -> list[str]:
    """The definitions 0 to `depth` - 1, each written by its number and the next."""
    return [line(k, k + 1) for k in range(depth)]


#: Definitions each of which has the next one twice: what a module of so many stands for is some power of two.
DOUBLED = {
    "types that are actuals": lambda d: [
        *_each(d, lambda k, n: f"T{k} {{X}} ::= SEQUENCE {{ x T{n} {{SEQUENCE {{a X, b X}}}} }}"),
        f"T{d} {{X}} ::= SEQUENCE {{ x X }}",
        "U ::= T0 {NULL}",
    ],
    "value sets that are actuals": lambda d: [
        *_each(
            d,
            lambda k, n: (
                f"T{k} {{INTEGER : X, INTEGER : Y}} ::= SEQUENCE {{ x T{n} {{{{X | Y}}, {{Y | X}}}} }}"
            ),
        ),
        f"T{d} {{INTEGER : X, INTEGER : Y}} ::= INTEGER (X | Y)",
        "U ::= T0 {{1}, {2}}",
    ],
    "values that are actuals": lambda d: [
        _LIST,
        *_each(d, lambda k, n: f"v{k} {{L : x}} L ::= v{n} {{{{x, x}}}}"),
        f"v{d} {{L : x}} L ::= {{x}}",
        "w L ::= v0 {{}}",
    ],
    "components of another type": lambda d: [
        *_each(
            d,
            lambda k, n: (
                f"T{k} ::= SEQUENCE {{ a{k} SEQUENCE {{ COMPONENTS OF T{n} }}, b{k} SEQUENCE {{ COMPONENTS OF T{n} }} }}"
            ),
        ),
        f"T{d} ::= SEQUENCE {{ x NULL }}",
    ],
    "inner constraints": lambda d: [
        _LADDER,
        *_each(d, lambda k, n: f"C{k} ::= S (WITH COMPONENTS {{..., a (C{n}), b (C{n})}})"),
        f"C{d} ::= S (WITH COMPONENTS {{..., a ABSENT}})",
    ],
    "inner constraints written on types": lambda d: [
        *_each(
            d,
            lambda k, n: (
                f"T{k} ::= SEQUENCE {{ a T{n}, b T{n} }} (WITH COMPONENTS {{ a (T{n}), b (T{n}) }})"
            ),
        ),
        f"T{d} ::= SEQUENCE {{ x INTEGER }} (WITH COMPONENTS {{ x (1) }})",
    ],
    "contained subtypes": lambda d: [
        *_each(d, lambda k, n: f"T{k} ::= INTEGER (T{n} | T{n})"),
        f"T{d} ::= INTEGER (1 | 2)",
    ],
    "value sets": lambda d: [
        *_each(d, lambda k, n: f"V{k} INTEGER ::= {{V{n} | V{n}}}"),
        f"V{d} INTEGER ::= {{1 | 2}}",
    ],
    "alphabets": lambda d: [
        *_each(d, lambda k, n: f"T{k} ::= IA5String (FROM (T{n} | T{n}))"),
        f'T{d} ::= IA5String (FROM ("a".."c"))',
    ],
    "sizes": lambda d: [
        *_each(
            d, lambda k, n: f"T{k} ::= INTEGER (T{n} | T{n})\nU{k} ::= OCTET STRING (SIZE (T{k}))"
        ),
        f"T{d} ::= INTEGER (1 | 2)",
    ],
    "values of components": lambda d: [
        *_each(
            d,
            lambda k, n: (
                f"T{k} ::= SEQUENCE {{ a T{n}, b T{n} }}\nv{k} T{k} ::= {{ a v{n}, b v{n} }}"
            ),
        ),
        f"T{d} ::= INTEGER",
        f"v{d} T{d} ::= 1",
    ],
    "lists of lists": lambda d: [
        _LIST,
        *_each(d, lambda k, n: f"v{k} L ::= {{ v{n}, v{n} }}"),
        f"v{d} L ::= {{}}",
    ],
    "strings of strings": lambda d: [
        *_each(d, lambda k, n: f"v{k} IA5String ::= {{ v{n}, v{n} }}"),
        f'v{d} IA5String ::= "ab"',
    ],
    "arcs": lambda d: [
        *_each(d, lambda k, n: f"v{k} RELATIVE-OID ::= {{ v{n} v{n} }}"),
        f"v{d} RELATIVE-OID ::= {{ 1 }}",
    ],
    "objects that lead to sets": lambda d: [
        "K ::= CLASS { &n INTEGER OPTIONAL, &S K OPTIONAL }",
        *_each(d, lambda k, n: f"S{k} K ::= {{{{&n 1, &S {{S{n}}}}} | {{&n 2, &S {{S{n}}}}}}}"),
        f"S{d} K ::= {{{{&n 1}} | {{&n 2}}}}",
        f"T ::= INTEGER (S0{'.&S' * d}.&n)",
    ],
}


def looked_at(depth: int) -> list[str]:
    """Types that have the components of the next one twice, which an at-notation has looked at before they are read: to find
    the component that it names, which is there two to the power of `depth` times."""
    return [
        _C,
        "S C ::= { { 1 NULL } | { 2 } }",
        "A ::= SEQUENCE { b C.&T ({ S }{ @h.x }) OPTIONAL, h T0 }",
        *_each(
            depth, lambda k, n: f"T{k} ::= SEQUENCE {{ COMPONENTS OF T{n}, COMPONENTS OF T{n} }}"
        ),
        f"T{depth} ::= SEQUENCE {{ x C.&n ({{ S }}) }}",
    ]


def standing_for(amount: int) -> str:
    """A module that stands for just `amount`, half a million or so: strings that are made of the next one twice, and one
    more that fills what is left."""
    depth, base = 15, 3
    lines = _each(depth, lambda k, n: f"v{k} IA5String ::= {{v{n}, v{n}}}")
    lines += [f'v{depth} IA5String ::= "{"a" * base}"']
    # A string is its type, itself and its characters, and one that is made of the next one twice has that one's twice, once
    # where they are named and once where they are put together.
    size = 2 + base + sum(4 + 2 * base * 2 ** (depth - k) for k in range(depth))
    return module([*lines, f'w IA5String ::= "{"b" * (amount - size - 2)}"'])


#: Definitions that name the next one twice and have it once: what they stand for is in proportion to their number.
NAMED_TWICE = {
    "types": lambda d: [
        *_each(d, lambda k, n: f"T{k} ::= SEQUENCE {{ a T{n}, b T{n} OPTIONAL }}"),
        f"T{d} ::= NULL",
    ],
    "DEFAULT values": lambda d: [
        *_each(d, lambda k, n: f"T{k} ::= SEQUENCE {{ a T{n} DEFAULT {{}}, b T{n} DEFAULT {{}} }}"),
        f"T{d} ::= SEQUENCE {{ x INTEGER DEFAULT 1 }}",
    ],
    "instances with one value twice": lambda d: [
        *_each(
            d, lambda k, n: f"T{k} {{INTEGER : x, INTEGER : y}} ::= SEQUENCE {{ x T{n} {{x, y}} }}"
        ),
        f"T{d} {{INTEGER : x, INTEGER : y}} ::= INTEGER (x | y)",
        "U ::= T0 {1, 1}",
    ],
    "object sets": lambda d: [
        "K ::= CLASS { &n INTEGER }",
        *_each(d, lambda k, n: f"S{k} K ::= {{S{n} | S{n}}}"),
        f"S{d} K ::= {{{{&n 1}}}}",
    ],
    "objects": lambda d: [
        "K ::= CLASS { &n INTEGER OPTIONAL, &a K OPTIONAL, &b K OPTIONAL }",
        *_each(d, lambda k, n: f"o{k} K ::= {{&a o{n}, &b o{n}}}"),
        f"o{d} K ::= {{&n 1}}",
    ],
}


#: What a name can be of, and a definition with that name in it.
_NAMED = {
    "a type": "{} ::= SEQUENCE {{ a SEQUENCE {{ b NULL }} }}",
    "a component": "T ::= SEQUENCE {{ {} NULL }}",
    "a value": "{} INTEGER ::= 5",
    "a field": "C ::= CLASS {{ &{} INTEGER }}",
}


def with_a_part_near(length: int) -> list[str]:
    """Modules that differ in the length of what two of their types share, a constraint: in one of them it is written in so
    many characters, and in the others in a few more or less."""
    words = ("a" * count for count in range(length - 12, length + 4))
    return [module([f'T ::= IA5String ("{word}")', "A ::= T"]) for word in words]


def with_a_name_of(length: int):
    """Modules with a name of so many characters: what it is of, the module's own name, the text, and where in it the name
    is, its line and its column."""
    letters = "A" * length
    yield "a module", letters, module([], letters), "1:1"
    for what, line in _NAMED.items():
        name = letters if what == "a type" else letters.lower()
        made = line.format(name)
        yield what, "M", module(["Q ::= NULL", made]), f"3:{made.index(name) + 1}"


#: Where a number stands, and what one begins and ends with: a decimal point and an exponent are characters of a
#: realnumber (X.680 12.9), and the minus sign before a number is not one of the number's.
_NUMBERED = {
    "a bound": ("", "", "T ::= INTEGER (0..{})"),
    "a bound below 0": ("", "", "T ::= INTEGER (-{}..0)"),
    "a tag": ("", "", "T ::= [{}] NULL"),
    "an item's number": ("", "", "T ::= ENUMERATED {{ a({}) }}"),
    "a value": ("", "", "v INTEGER ::= {}"),
    "a realnumber with a decimal point": ("1.", "", "T ::= REAL (0..{})"),
    "a realnumber with an exponent": ("", "E5", "T ::= REAL (0..{})"),
}


def with_a_number_of(length: int):
    """Modules with a number of so many characters: what it is, the text, and where in it the number is."""
    for what, (begin, end, line) in _NUMBERED.items():
        number = begin + "9" * (length - len(begin + end)) + end
        made = line.format(number)
        yield what, module(["Q ::= NULL", made]), f"3:{made.index(number) + 1}"


def _many(count: int, one, between: str = ", ") -> str:
    """`one` for each of `count` numbers of four digits, so that the text grows by as much for each."""
    return between.join(one(k) for k in range(1000, 1000 + count))


_KEYED = "O ::= CLASS { &id INTEGER UNIQUE, &T OPTIONAL } WITH SYNTAX { &id [&T] }\n"


def _objects(count: int) -> str:
    return f"{_KEYED}R O ::= {{ {_many(count, lambda k: f'{{{k} NULL}}', ' | ')} }}\n"


#: A type of many parts: its definition (`%s` its name), a value of it by a number, and a constraint on it by one.
PARTS = {
    "components": (
        lambda n: f"%s ::= SEQUENCE {{ {_many(n, lambda k: f'a{k} NULL OPTIONAL')} }}\n",
        lambda k: f"{{ a{k} NULL }}",
        lambda k: f"(WITH COMPONENTS {{ ..., a{k} PRESENT }})",
    ),
    "a SET's components": (
        lambda n: f"%s ::= SET {{ {_many(n, lambda k: f'a{k} NULL OPTIONAL')} }}\n",
        lambda k: f"{{ a{k} NULL }}",
        lambda k: f"(WITH COMPONENTS {{ ..., a{k} ABSENT }})",
    ),
    "added components": (
        lambda n: (
            f"%s ::= SEQUENCE {{ a NULL, ..., {_many(n, lambda k: f'a{k} NULL OPTIONAL')} }}\n"
        ),
        lambda k: "{ a NULL }",
        lambda k: f"(WITH COMPONENTS {{ ..., a{k} ABSENT }})",
    ),
    "components with a DEFAULT": (
        lambda n: f"%s ::= SEQUENCE {{ {_many(n, lambda k: f'a{k} INTEGER DEFAULT {k}')} }}\n",
        lambda k: f"{{ a{k} 5 }}",
        lambda k: f"(WITH COMPONENTS {{ ..., a{k} (5) }})",
    ),
    "alternatives": (
        lambda n: f"%s ::= CHOICE {{ {_many(n, lambda k: f'a{k} NULL')} }}\n",
        lambda k: f"a{k} : NULL",
        lambda k: f"(WITH COMPONENTS {{ ..., a{k} ABSENT }})",
    ),
    "items": (
        lambda n: f"%s ::= ENUMERATED {{ {_many(n, lambda k: f'a{k}')} }}\n",
        lambda k: f"a{k}",
        lambda k: f"(a{k})",
    ),
    "added items": (
        lambda n: f"%s ::= ENUMERATED {{ a, ..., {_many(n, lambda k: f'a{k}')} }}\n",
        lambda k: "a",
        lambda k: "(a)",
    ),
    "named numbers": (
        lambda n: f"%s ::= INTEGER {{ {_many(n, lambda k: f'a{k} ({k})')} }}\n",
        lambda k: f"a{k}",
        lambda k: f"(a{k})",
    ),
    "named bits": (
        lambda n: f"%s ::= BIT STRING {{ {_many(n, lambda k: f'a{k} ({k})')} }}\n",
        lambda k: f"{{ a{k} }}",
        lambda k: f"({{ a{k} }})",
    ),
    "numbers": (
        lambda n: f"%s ::= INTEGER ({_many(n, lambda k: f'{2 * k}', ' | ')})\n",
        lambda k: f"{2 * k}",
        lambda k: f"({2 * k})",
    ),
    "ranges": (
        lambda n: f"%s ::= INTEGER ({_many(n, lambda k: f'{k}0..{k}5', ' | ')})\n",
        lambda k: f"{k}1",
        lambda k: f"({k}1..{k}4)",
    ),
    "real numbers": (
        lambda n: f"%s ::= REAL ({_many(n, lambda k: f'{k}.25..{k}.75', ' | ')})\n",
        lambda k: f"{k}.5",
        lambda k: f"({k}.5)",
    ),
    "strings": (
        lambda n: f"%s ::= IA5String ({_many(n, lambda k: chr(34) + f'a{k}' + chr(34), ' | ')})\n",
        lambda k: f'"a{k}"',
        lambda k: f'("a{k}")',
    ),
    "characters": (
        lambda n: (
            f"%s ::= BMPString (FROM ({_many(n, lambda k: chr(34) + chr(0x4E00 + 2 * k) + chr(34), ' | ')}))\n"
        ),
        lambda k: f'"{chr(0x4E00 + 2 * k)}"',
        lambda k: f'(FROM ("{chr(0x4E00 + 2 * k)}"))',
    ),
    "sizes": (
        lambda n: f"%s ::= IA5String (SIZE (4 | {_many(n, lambda k: f'{2 * k}', ' | ')}))\n",
        lambda k: f'"{k}"',
        lambda k: f"(SIZE ({2 * k}))",
    ),
    "a column's cells": (
        lambda n: f"{_objects(n)}%s ::= O.&id ({{R}})\n",
        lambda k: f"{k}",
        lambda k: f"({k})",
    ),
    "a table's rows": (
        lambda n: (
            f"{_objects(n)}%s ::= SEQUENCE {{ i O.&id ({{R}}), v O.&T ({{R}}{{@i}}) OPTIONAL }}\n"
        ),
        lambda k: f"{{ i {k} }}",
        lambda k: f"(WITH COMPONENTS {{ ..., i ({k}) }})",
    ),
}
#: A use of such a type, one of many: what goes before them, and one by its number, the value and the constraint of it.
USES = {
    "its name": ("", lambda k, v, c: f"A{k} ::= T"),
    "a tag": ("", lambda k, v, c: f"A{k} ::= [{k}] T"),
    "a user-defined constraint": ("", lambda k, v, c: f"A{k} ::= T (CONSTRAINED BY {{}})"),
    "a constraint": ("", lambda k, v, c: f"A{k} ::= T {c}"),
    "itself as a contained subtype": ("", lambda k, v, c: f"A{k} ::= T (T)"),
    "a component": ("", lambda k, v, c: f"A{k} ::= SEQUENCE {{ x T }}"),
    "an optional component": ("", lambda k, v, c: f"A{k} ::= SEQUENCE {{ x T OPTIONAL, y NULL }}"),
    "a component with a DEFAULT": ("", lambda k, v, c: f"A{k} ::= SEQUENCE {{ x T DEFAULT {v} }}"),
    "a DEFAULT, by its name": (
        "u U ::= ",
        lambda k, v, c: f"A{k} ::= SEQUENCE {{ x U DEFAULT u }}",
    ),
    "what a list is of": ("", lambda k, v, c: f"A{k} ::= SEQUENCE OF T"),
    "what a string contains": ("", lambda k, v, c: f"A{k} ::= OCTET STRING (CONTAINING T)"),
    "an actual": (
        "P {X, INTEGER : n} ::= SEQUENCE { x X, y INTEGER (0..n) }",
        lambda k, v, c: f"A{k} ::= P {{T, {k}}}",
    ),
    "a value": ("", lambda k, v, c: f"v{k} T ::= {v}"),
    "a value of the tagged type": ("", lambda k, v, c: f"A{k} ::= [{k}] T\nv{k} A{k} ::= {v}"),
    "the type of an object of a table's": (
        "Q ::= CLASS { &id INTEGER UNIQUE, &T }",
        lambda k, v, c: (
            f"S{k} Q ::= {{ {{ &id {k}, &T [{k}] T }} }}\n"
            f"A{k} ::= SEQUENCE {{ i Q.&id ({{S{k}}}), v Q.&T ({{S{k}}}{{@i}}) }}"
        ),
    ),
    "the type of a class's field": ("", lambda k, v, c: f"K{k} ::= CLASS {{ &v [{k}] T }}"),
    "a value of the type under a constraint": (
        "",
        lambda k, v, c: f"A{k} ::= T {c}\nv{k} A{k} ::= {v}",
    ),
    "a value in a constraint": ("", lambda k, v, c: f"A{k} ::= T ({v})"),
    "a value of a component, by its name": (
        "W ::= SEQUENCE { x U }\nu U ::= ",
        lambda k, v, c: f"v{k} W ::= {{ x u }}",
    ),
    "a value of an open type": ("Q ::= CLASS { &T }", lambda k, v, c: f"v{k} Q.&T ::= T : {v}"),
    "a value of another definition": (
        "u U ::= ",
        lambda k, v, c: f"A{k} ::= [{k}] T\nv{k} A{k} ::= u",
    ),
}


def _word(k: int) -> str:
    """A word of four capital letters for a number of four digits."""
    return "W" + "".join(chr(65 + (k - 1000) // each % 26) for each in (676, 26, 1))


def _quoted(count: int, between: str = " | ") -> str:
    return _many(count, lambda k: f'"a{k}"', between)


def _asked(count: int, alphabet: str) -> str:
    """A long string where a type of `alphabet` is asked of each of its characters. RANGES in that are so many of 31
    characters each, no two of which meet, and TEXT is the string: every character of them once."""
    firsts = range(0x4E00, 0x4E00 + 32 * count, 32)
    ranges = " | ".join(f'"{chr(first)}".."{chr(first + 30)}"' for first in firsts)
    text = '"' + "".join(chr(first + k) for first in firsts for k in range(31)) + '"'
    alphabet = alphabet.replace("RANGES", ranges).replace("TEXT", text)
    return f"T ::= BMPString (FROM ({alphabet})) ({text})"


#: Other definitions that are long, or are many.
MANY = {
    "additions": lambda n: f"T ::= SEQUENCE {{ ..., {_many(n, lambda k: f'[[a{k} NULL]]')} }}",
    "an enumeration's numbers": lambda n: (
        f"T ::= ENUMERATED {{ {_many(n, lambda k: f'a{k} ({9999 - k})')}, b, ..., c }}"
    ),
    "an enumeration's additions": lambda n: (
        f"T ::= ENUMERATED {{ a, ..., {_many(n, lambda k: f'a{k}')} }}"
    ),
    "two unions of numbers": lambda n: (
        f"T ::= INTEGER ({_many(n, lambda k: f'{k}0..{k}5', ' | ')}) ({_many(n, lambda k: f'{k}3', ' | ')})"
    ),
    "two unions of real numbers": lambda n: (
        f"T ::= REAL ({_many(n, lambda k: f'{k}.0..{k}.5', ' | ')}) ({_many(n, lambda k: f'{k}.25', ' | ')})"
    ),
    "two unions of strings": lambda n: f"T ::= IA5String ({_quoted(n)}) ({_quoted(n)})",
    "a union of items": lambda n: (
        f"T ::= ENUMERATED {{ {_many(n, lambda k: f'a{k}')} }}\nU ::= T ({_many(n, lambda k: f'a{k}', ' | ')})"
    ),
    "a union of named numbers": lambda n: (
        f"T ::= INTEGER {{ {_many(n, lambda k: f'a{k} ({k})')} }}\nU ::= T ({_many(n, lambda k: f'a{k}', ' | ')})"
    ),
    "a union of alternatives": lambda n: (
        f"T ::= CHOICE {{ {_many(n, lambda k: f'a{k} NULL')} }}\nU ::= T ({_many(n, lambda k: f'a{k} : NULL', ' | ')})"
    ),
    "a union of named bits": lambda n: (
        f"T ::= BIT STRING {{ {_many(n, lambda k: f'a{k} ({k})')} }}\nU ::= T ({_many(n, lambda k: f'{{a{k}}}', ' | ')})"
    ),
    "a union of characters": lambda n: (
        f"T ::= BMPString (FROM ({_many(n, lambda k: chr(34) + chr(0x4E00 + 2 * k) + chr(34), ' | ')}))"
    ),
    "alphabets from a character on": lambda n: _many(
        n, lambda k: f'T{k} ::= BMPString (FROM ("{chr(0x4E00 + k)}"..MAX))', "\n"
    ),
    "a union of one subtype": lambda n: (
        f"A ::= INTEGER (0..9)\nT ::= INTEGER ({_many(n, lambda k: 'A', ' | ')})"
    ),
    "exceptions from one range": lambda n: (
        f"T ::= INTEGER (0..999999 EXCEPT ({_many(n, lambda k: f'{2 * k}', ' | ')}))"
    ),
    "exceptions, each from a number": lambda n: (
        f"T ::= INTEGER (0..999999) ({_many(n, lambda k: f'({k}0 EXCEPT {k}1)', ' | ')})"
    ),
    "one exception that values are asked of": lambda n: (
        f"T ::= INTEGER (0..999999 EXCEPT ({_many(n, lambda k: f'{2 * k}', ' | ')}))"
        f" ({_many(n, lambda k: f'{2 * k + 1}', ' | ')})"
    ),
    "exceptions that values are asked of": lambda n: (
        f"T ::= INTEGER ({_many(n, lambda k: f'{k}0..{k}9 EXCEPT {k}5', ' | ')}) ({_many(n, lambda k: f'{k}1', ' | ')})"
    ),
    "real exceptions that values are asked of": lambda n: (
        f"T ::= REAL ({_many(n, lambda k: f'{k}.0..{k}.9 EXCEPT {k}.5', ' | ')}) ({_many(n, lambda k: f'{k}.25', ' | ')})"
    ),
    "an intersection of ranges": lambda n: (
        f"T ::= INTEGER (0..999999) ({_many(n, lambda k: f'{k}..999999', ' ^ ')})"
    ),
    "an intersection that values are asked of": lambda n: (
        f"T ::= INTEGER ({_many(n, lambda k: f'{k}..999999', ' ^ ')}) ({_many(n, lambda k: f'{k}00', ' | ')})"
    ),
    "unions first and last in an intersection": lambda n: (
        f"T ::= INTEGER (({_many(n, lambda k: f'{2 * k}', ' | ')}) ^ {_many(n, lambda k: f'0..{k}00', ' ^ ')}"
        f" ^ ({_many(n, lambda k: f'{2 * k}', ' | ')}))"
    ),
    "unions in an intersection": lambda n: (
        f"T ::= INTEGER ({_many(n, lambda k: f'(0..999 | {k}0)', ' ^ ')}) ({_many(n, lambda k: '7', ' | ')})"
    ),
    "an intersection of sizes": lambda n: (
        f"T ::= IA5String ({_many(n, lambda k: f'SIZE (0..{k})', ' ^ ')}) ({_quoted(n)})"
    ),
    "sizes of a union in an intersection": lambda n: (
        f"T ::= OCTET STRING (SIZE (({_many(n, lambda k: f'{2 * k}', ' | ')}) ^ ({_many(n, lambda k: f'0..{k}00', ' ^ ')})))"
    ),
    "an intersection of alphabets": lambda n: (
        f"T ::= IA5String (FROM ({_many(n, lambda k: chr(34) + '0' + chr(34) + '..' + chr(34) + 'z' + chr(34), ' ^ ')}))"
        f" ({_quoted(n)})"
    ),
    "sizes in an alphabet, that strings are asked of": lambda n: (
        f"T ::= BMPString (FROM (SIZE ({_many(n, lambda k: f'{k}', ' | ')} | 1)))"
        f" ({_many(n, lambda k: chr(34) + chr(0x4E00 + k) + chr(34), ' | ')})"
    ),
    "a union of characters in an intersection, that strings are asked of": lambda n: (
        f'T ::= BMPString (FROM (({_many(n, lambda k: chr(34) + chr(0x4E00 + 2 * k) + chr(34), " | ")}) ^ (ALL EXCEPT "a")))'
        f" ({_many(n, lambda k: chr(34) + chr(0x4E00 + 2 * k) + chr(34), ' | ')})"
    ),
    "ranges of characters that a long string is asked of": lambda n: _asked(n, "RANGES"),
    "ranges in an intersection that a long string is asked of": lambda n: _asked(
        n, "(RANGES) ^ (RANGES)"
    ),
    "ranges without a string that this is asked of": lambda n: _asked(n, "(RANGES) EXCEPT TEXT"),
    "real numbers of a type of many": lambda n: (
        f"T ::= REAL ({_many(n, lambda k: f'{k}.5', ' | ')})\nv SEQUENCE OF T ::= {{ {_many(32 * n, lambda k: '0')} }}"
    ),
    "open ends": lambda n: (
        f"T ::= INTEGER ({_many(n, lambda k: f'{k}0..{k}5', ' | ')}) ({_many(n, lambda k: f'MIN<..{k}5', ' | ')})"
    ),
    "open ends in an alphabet": lambda n: (
        f"T ::= BMPString (FROM ({_many(n, lambda k: chr(34) + chr(0x4E00 + 2 * k) + chr(34), ' | ')}))"
        f" (FROM ({_many(n, lambda k: 'MIN..' + chr(34) + chr(0x4E00 + 2 * k) + chr(34), ' | ')}))"
    ),
    "components that are present": lambda n: (
        f"T ::= SEQUENCE {{ {_many(n, lambda k: f'a{k} NULL OPTIONAL')} }}\n"
        f"U ::= T (WITH COMPONENTS {{ {_many(n, lambda k: f'a{k} PRESENT')} }})"
    ),
    "objects by their names": lambda n: (
        f"{_KEYED}{_many(n, lambda k: f'o{k} O ::= {{{k} NULL}}', chr(10))}\n"
        f"R O ::= {{ {_many(n, lambda k: f'o{k}', ' | ')} }}\nT ::= SEQUENCE {{ a O.&id ({{R}}), b O.&T ({{R}}{{@a}}) }}"
    ),
    "types of their own with one table": lambda n: (
        f"{_objects(n)}"
        f"{_many(n, lambda k: f'T{k} ::= SEQUENCE {{ a{k} O.&id ({{R}}), b O.&T ({{R}}{{@a{k}}}) OPTIONAL }}', chr(10))}"
    ),
    "sets of an object each": lambda n: (
        f"{_KEYED}{_many(n, lambda k: f'R{k} O ::= {{{{{k} NULL}}}}', chr(10))}\n"
        f"R O ::= {{ {_many(n, lambda k: f'R{k}', ' | ')} }}\nT ::= O.&id ({{R}})"
    ),
    "objects with a value set each": lambda n: (
        f"K ::= CLASS {{ &N INTEGER }}\nR K ::= {{ {_many(n, lambda k: f'{{&N {{{k} | {k}0}}}}', ' | ')} }}\n"
        f"T ::= INTEGER (R.&N) ({_many(n, lambda k: f'{k}', ' | ')})"
    ),
    "values and types of objects": lambda n: (
        f"{_KEYED}{_many(n, lambda k: f'o{k} O ::= {{{k} NULL}}', chr(10))}\n"
        f"{_many(n, lambda k: f'v{k} INTEGER ::= o{k}.&id{chr(10)}T{k} ::= o{k}.&T', chr(10))}"
    ),
    "fields": lambda n: (
        f"K ::= CLASS {{ {_many(n, lambda k: f'&n{k} INTEGER OPTIONAL')} }}\n"
        f"o K ::= {{ {_many(n, lambda k: f'&n{k} {k}')} }}\nR K ::= {{o}}\n"
        f"{_many(n, lambda k: f'v{k} INTEGER ::= o.&n{k}{chr(10)}T{k} ::= INTEGER (R.&n{k}){chr(10)}U{k} ::= K.&n{k}', chr(10))}"
    ),
    "fields of a linked object": lambda n: (
        f"K ::= CLASS {{ {_many(n, lambda k: f'&n{k} INTEGER OPTIONAL')} }}\nI ::= CLASS {{ &id INTEGER UNIQUE, &o K }}\n"
        f"o K ::= {{&n1000 1}}\nR I ::= {{{{&id 1, &o o}}}}\n"
        f"T ::= SEQUENCE {{ a I.&id ({{R}}), {_many(n, lambda k: f'b{k} I.&o.&n{k} ({{R}}{{@a}}) OPTIONAL')} }}"
    ),
    "tables of a field each": lambda n: (
        f"K ::= CLASS {{ &id INTEGER UNIQUE, {_many(n, lambda k: f'&n{k} INTEGER OPTIONAL')} }}\nR K ::= {{{{&id 1}}}}\n"
        f"{_many(n, lambda k: f'T{k} ::= SEQUENCE {{ a K.&id ({{R}}), b K.&n{k} ({{R}}{{@a}}) OPTIONAL }}', chr(10))}"
    ),
    "object sets of a class of many fields": lambda n: (
        f"K ::= CLASS {{ &id INTEGER UNIQUE, {_many(n, lambda k: f'&n{k} INTEGER OPTIONAL')} }}\no K ::= {{&id 1}}\n"
        f"{_many(n, lambda k: f'R{k} K ::= {{o}}{chr(10)}T{k} ::= K.&id ({{R{k}}})', chr(10))}"
    ),
    "UNIQUE fields": lambda n: (
        f"K ::= CLASS {{ {_many(n, lambda k: f'&n{k} INTEGER UNIQUE OPTIONAL')} }}\no K ::= {{&n1000 1}}\n"
        f"{_many(n, lambda k: f'R{k} K ::= {{o}}', chr(10))}"
    ),
    "a syntax's groups": lambda n: (
        f"K ::= CLASS {{ {_many(n, lambda k: f'&n{k} INTEGER OPTIONAL')} }}"
        f" WITH SYNTAX {{ {_many(n, lambda k: f'[{_word(k)} &n{k}]', ' ')} }}\n"
        f"o K ::= {{ {_many(n, lambda k: f'{_word(k)} {k}', ' ')} }}\n"
        f"{_many(n, lambda k: f'p{k} K ::= {{}}', chr(10))}"
    ),
    "a syntax's words": lambda n: (
        f"K ::= CLASS {{ &n INTEGER }} WITH SYNTAX {{ {_many(n, _word, ' ')} &n }}\n"
        f"o K ::= {{ {_many(n, _word, ' ')} 5 }}"
    ),
    "dummies": lambda n: (
        f"P {{{_many(n, lambda k: f'X{k}')}}} ::= SEQUENCE {{ {_many(n, lambda k: f'a{k} X{k}')} }}\n"
        f"T ::= P {{{_many(n, lambda k: 'NULL')}}}"
    ),
    "instances": lambda n: (
        f"P {{INTEGER : x}} ::= INTEGER (0..x)\n{_many(n, lambda k: f'T{k} ::= P {{{k}}}', chr(10))}"
    ),
    "templates": lambda n: _many(
        n, lambda k: f"P{k} {{X}} ::= SEQUENCE {{ a X }}\nT{k} ::= P{k} {{NULL}}", "\n"
    ),
    "types, values, objects and classes by their names": lambda n: _many(
        n,
        lambda k: (
            f"T{k} ::= INTEGER\nv{k} T{k} ::= {k}\n{_word(k)} ::= CLASS {{ &n INTEGER }}\no{k} {_word(k)} ::= {{&n {k}}}"
        ),
        "\n",
    ),
    "names of values, each where one may stand": lambda n: (
        f"{_many(n, lambda k: f'v{k} INTEGER ::= {k}', chr(10))}\n"
        f"T ::= SEQUENCE {{ {_many(n, lambda k: f'a{k} [v{k}] INTEGER (0..v{k}) DEFAULT v{k}')} }}\n"
        f"U ::= INTEGER {{ {_many(n, lambda k: f'a{k} (v{k})')} }} ({_many(n, lambda k: f'v{k}', ' | ')})\n"
        f"W ::= ENUMERATED {{ {_many(n, lambda k: f'a{k} (v{k})')} }}\nw SEQUENCE OF INTEGER ::= {{ {_many(n, lambda k: f'v{k}')} }}"
    ),
    "object identifiers from one": lambda n: (
        f"o OBJECT IDENTIFIER ::= {{1 2}}\n{_many(n, lambda k: f'o{k} OBJECT IDENTIFIER ::= {{o {k}}}', chr(10))}"
    ),
    "arcs": lambda n: f"o OBJECT IDENTIFIER ::= {{1 2 {_many(n, lambda k: f'{k}', ' ')}}}",
    "a string of strings": lambda n: f"v IA5String ::= {{ {_quoted(n, ', ')} }}",
    "long strings": lambda n: (
        f"v IA5String ::= \"{'abc' * n}\"\nw OCTET STRING ::= '{'0F' * n}'H\nx BIT STRING ::= '{'01' * n}'B\n"
        "T ::= SEQUENCE { a IA5String DEFAULT v, b OCTET STRING DEFAULT w, c BIT STRING DEFAULT x }"
    ),
    "a list of values": lambda n: (
        f"v SEQUENCE OF INTEGER ::= {{ {_many(n, lambda k: f'{k}')} }}\nT ::= SEQUENCE {{ a SEQUENCE OF INTEGER DEFAULT v }}"
    ),
    "a list of alternatives": lambda n: (
        f"A ::= CHOICE {{ {_many(n, lambda k: f'a{k} NULL')} }}\nv SEQUENCE OF A ::= {{ {_many(n, lambda k: f'a{k} : NULL')} }}"
    ),
    "a value of every bit": lambda n: (
        f"T ::= BIT STRING {{ {_many(n, lambda k: f'a{k} ({k})')} }}\nv T ::= {{ {_many(n, lambda k: f'a{k}')} }}"
    ),
    "exports": lambda n: (
        f"EXPORTS {_many(n, lambda k: f'T{k}')};\n{_many(n, lambda k: f'T{k} ::= NULL', chr(10))}"
    ),
    "imports": lambda n: f"IMPORTS {_many(n, lambda k: f'T{k}')} FROM Gone;\nT ::= NULL",
    "comments": lambda n: (
        f"{_many(n, lambda k: '-- one -- /* and /* another */ */', chr(10))}\nT ::= NULL"
    ),
    "COMPONENTS OF types of one each": lambda n: (
        f"{_many(n, lambda k: f'A{k} ::= SEQUENCE {{ a{k} NULL }}', chr(10))}\n"
        f"T ::= SEQUENCE {{ {_many(n, lambda k: f'COMPONENTS OF A{k}')} }}"
    ),
    "types of a component each": lambda n: (
        f"T ::= SEQUENCE {{ {_many(n, lambda k: f'a{k} SEQUENCE {{ b NULL }}')} }}"
    ),
    "selections": lambda n: (
        f"A ::= CHOICE {{ {_many(n, lambda k: f'a{k} NULL')} }}\n{_many(n, lambda k: f'T{k} ::= a{k} < A', chr(10))}"
    ),
    "patterns, sizes and alphabets": lambda n: _many(
        n,
        lambda k: (
            f'T{k} ::= IA5String (PATTERN "a{k}*")\nU{k} ::= IA5String (SIZE (1..{k})) (FROM ("a".."z"))'
        ),
        "\n",
    ),
}
_LONG = "W ::= INTEGER ({})\n"
_LISTED = "L ::= SEQUENCE OF INTEGER\nw L ::= {{ {} }}\n"


def _alike(count: int, long: str, before: str, one: str, between: str = " | ") -> str:
    """`long` with so many parts, what goes `before`, and as many of `one`, which differ in their names alone."""
    parts = _many(count, str, between)
    return (
        f"{long.format(parts)}{before}\n{_many(count, lambda k: one.replace('%', str(k)), chr(10))}"
    )


#: Definitions of which many say the same of something long: what an object has is read once for all of them.
ALIKE = {
    "a constrained type": lambda n: _alike(
        n, _LONG, "K ::= CLASS { &T }", "o% K ::= {&T W (1000)}"
    ),
    "a type that includes another": lambda n: (
        f"W ::= SEQUENCE {{ {_many(n, lambda k: f'a{k} NULL')} }}\nK ::= CLASS {{ &T }}\n"
        f"{_many(n, lambda k: f'o{k} K ::= {{&T SEQUENCE {{ COMPONENTS OF W }}}}', chr(10))}"
    ),
    "a type with a DEFAULT": lambda n: _alike(
        n, _LISTED, "K ::= CLASS { &T }", "o% K ::= {&T SEQUENCE { a L DEFAULT w }}", ", "
    ),
    "a type of an object of their own": lambda n: _alike(
        n, _LONG, "J ::= CLASS { &T }\nK ::= CLASS { &o J }", "o% K ::= {&o {&T W (1000)}}"
    ),
    "a class's DEFAULT": lambda n: _alike(
        n, _LONG, "K ::= CLASS { &n INTEGER, &T DEFAULT W (1000) }", "o% K ::= {&n 1}"
    ),
    "an object that is a class's DEFAULT": lambda n: _alike(
        n,
        _LONG,
        "J ::= CLASS { &T }\nK ::= CLASS { &n INTEGER, &o J DEFAULT {&T W (1000)} }",
        "o% K ::= {&n %}",
    ),
    "a set that is a class's DEFAULT": lambda n: _alike(
        n,
        _LONG,
        "J ::= CLASS { &T }\nK ::= CLASS { &n INTEGER, &O J DEFAULT {{&T W (1000)}} }",
        "o% K ::= {&n %}",
    ),
    "an actual": lambda n: _alike(
        n, _LONG, "K ::= CLASS { &T }\np {X} K ::= {&T SEQUENCE { a X (1000) }}", "o% K ::= p {W}"
    ),
    "an actual of a set": lambda n: _alike(
        n,
        _LONG,
        "K ::= CLASS { &T }\nP {X} K ::= {{&T X}}",
        "T% ::= SEQUENCE { a K.&T ({P {W (1000)}}) }",
    ),
    "a value of a type of their own": lambda n: _alike(
        n, _LISTED, "K ::= CLASS { &T, &v &T }", "o% K ::= {&T L, &v w}", ", "
    ),
    "a value set of a type of their own": lambda n: _alike(
        n, "W INTEGER ::= {{ {} }}\n", "K ::= CLASS { &T, &V &T }", "o% K ::= {&T INTEGER, &V {W}}"
    ),
}
#: Definitions whose tags a component's neighbours are told apart by: they are explicit, and a CHOICE has its alternatives'.
TAGGED = {
    "a choice after another": lambda n: (
        f"C ::= CHOICE {{ {_many(n, lambda k: f'a{k} [{k}] NULL')} }}\n"
        f"T ::= SEQUENCE {{ {_many(n, lambda k: f'u{k} C, x{k} NULL')} }}"
    ),
    "an optional choice after another": lambda n: (
        f"C ::= CHOICE {{ {_many(n, lambda k: f'a{k} [{k}] NULL')} }}\n"
        f"T ::= SEQUENCE {{ {_many(n, lambda k: f'u{k} C OPTIONAL, x{k} NULL')} }}"
    ),
    "a choice in many types": lambda n: (
        f"C ::= CHOICE {{ {_many(n, lambda k: f'a{k} [{k}] NULL')} }}\n"
        f"{_many(n, lambda k: f'T{k} ::= SEQUENCE {{ a C OPTIONAL, b BOOLEAN }}', chr(10))}"
    ),
    "a constrained choice in many types": lambda n: (
        f"C ::= CHOICE {{ {_many(n, lambda k: f'a{k} [{k}] NULL')} }}\n"
        + _many(
            n,
            lambda k: (
                f"U{k} ::= C (CONSTRAINED BY {{}})\nT{k} ::= SEQUENCE {{ a U{k} OPTIONAL, b BOOLEAN }}"
            ),
            "\n",
        )
    ),
    "choices in a choice": lambda n: (
        f"{_many(n, lambda k: f'A{k} ::= CHOICE {{ a [{k}] NULL }}', chr(10))}\n"
        f"T ::= CHOICE {{ {_many(n, lambda k: f'b{k} A{k}')} }}"
    ),
    "COMPONENTS OF types of one tagged each": lambda n: (
        f"{_many(n, lambda k: f'A{k} ::= SEQUENCE {{ a{k} [{k}] NULL }}', chr(10))}\n"
        f"T ::= SEQUENCE {{ {_many(n, lambda k: f'COMPONENTS OF A{k}')} }}"
    ),
}
#: The class of the objects in the chains.
_K = "K ::= CLASS { &id INTEGER UNIQUE, &T OPTIONAL, &o K OPTIONAL, &S K OPTIONAL, &v INTEGER OPTIONAL }"
#: Chains: what the first definition names, and the one numbered `k`, which names the one numbered `j` before it. They
#: are numbered from 1000, so that all are of one length.
CHAINS = {
    "types": ("A1000 ::= NULL", lambda j, k: f"A{k} ::= A{j}"),
    "tagged types": ("A1000 ::= NULL", lambda j, k: f"A{k} ::= [{k}] A{j}"),
    "constrained types": ("A1000 ::= INTEGER (0..9)", lambda j, k: f"A{k} ::= A{j} (0..9)"),
    "constrained strings": (
        'A1000 ::= IA5String (FROM ("a".."z"))',
        lambda j, k: f'A{k} ::= A{j} (FROM ("a".."z") ^ SIZE (0..9))',
    ),
    "types with a constrained component": (
        "A1000 ::= SEQUENCE { a INTEGER }",
        lambda j, k: f"A{k} ::= A{j} (WITH COMPONENTS {{ a (0..9) }})",
    ),
    "types with constrained elements": (
        "A1000 ::= SEQUENCE OF INTEGER",
        lambda j, k: f"A{k} ::= A{j} (WITH COMPONENT (0..9))",
    ),
    "contained subtypes": ("A1000 ::= INTEGER (0..9)", lambda j, k: f"A{k} ::= INTEGER (A{j})"),
    "sequences": (
        "A1000 ::= NULL",
        lambda j, k: f"A{k} ::= SEQUENCE {{ a A{j} OPTIONAL, b NULL }}",
    ),
    "sets": ("A1000 ::= NULL", lambda j, k: f"A{k} ::= SET {{ a A{j}, b NULL }}"),
    "choices": ("A1000 ::= NULL", lambda j, k: f"A{k} ::= CHOICE {{ a A{j}, b NULL }}"),
    "lists": ("A1000 ::= NULL", lambda j, k: f"A{k} ::= SEQUENCE OF A{j}"),
    "strings that contain the next": (
        "A1000 ::= NULL",
        lambda j, k: f"A{k} ::= OCTET STRING (CONTAINING A{j})",
    ),
    "enumerations": (
        "A1000 ::= ENUMERATED { a, b }",
        lambda j, k: f"A{k} ::= A{j}\nv{k} A{k} ::= a",
    ),
    "values": ("v1000 INTEGER ::= 5", lambda j, k: f"v{k} INTEGER ::= v{j}"),
    "types and values of them": (
        "A1000 ::= INTEGER\nv1000 A1000 ::= 5",
        lambda j, k: f"A{k} ::= A{j}\nv{k} A{k} ::= v{j}",
    ),
    "types and values that hold the next": (
        "A1000 ::= NULL\nv1000 A1000 ::= NULL",
        lambda j, k: f"A{k} ::= SEQUENCE {{ a A{j} }}\nv{k} A{k} ::= {{ a v{j} }}",
    ),
    "values that types are given": (
        "v1000 INTEGER ::= 5",
        lambda j, k: (
            f"v{k} INTEGER ::= v{j}\nA{k} ::= SEQUENCE {{ a INTEGER {{ b (v{k}) }} DEFAULT v{k} }}"
        ),
    ),
    "value sets": ("S1000 INTEGER ::= { 1 }", lambda j, k: f"S{k} INTEGER ::= {{ S{j} }}"),
    "object identifiers": (
        "v1000 OBJECT IDENTIFIER ::= { 1 2 }",
        lambda j, k: f"v{k} OBJECT IDENTIFIER ::= v{j}",
    ),
    "classes": (f"{_K}\nK1000 ::= K", lambda j, k: f"K{k} ::= K{j}"),
    "classes with objects of the next": (
        f"{_K}\nK1000 ::= K",
        lambda j, k: f"K{k} ::= CLASS {{ &o K{j} }}",
    ),
    "classes with object sets of the next": (
        f"{_K}\nK1000 ::= K",
        lambda j, k: f"K{k} ::= CLASS {{ &S K{j} }}",
    ),
    "objects": (f"{_K}\no1000 K ::= {{ &id 1000 }}", lambda j, k: f"o{k} K ::= o{j}"),
    "objects that hold the next": (
        f"{_K}\no1000 K ::= {{ &id 1000 }}",
        lambda j, k: f"o{k} K ::= {{ &id {k}, &o o{j} }}",
    ),
    "objects that hold a set of the next": (
        f"{_K}\no1000 K ::= {{ &id 1000 }}",
        lambda j, k: f"o{k} K ::= {{ &id {k}, &S {{ o{j} }} }}",
    ),
    "objects with the next one's value": (
        f"{_K}\no1000 K ::= {{ &id 1000, &v 5 }}",
        lambda j, k: f"o{k} K ::= {{ &id {k}, &v o{j}.&v }}",
    ),
    "objects with the next one's type": (
        f"{_K}\no1000 K ::= {{ &id 1000, &T NULL }}",
        lambda j, k: f"o{k} K ::= {{ &id {k}, &T o{j}.&T }}",
    ),
    "object sets": (
        f"{_K}\nS1000 K ::= {{ {{ &id 1000 }} }}",
        lambda j, k: f"S{k} K ::= {{ S{j} }}",
    ),
    "tables of the next one's type": (
        f"{_K}\nA1000 ::= NULL",
        lambda j, k: (
            f"S{k} K ::= {{ {{ &id {k}, &T A{j} }} }}\n"
            f"A{k} ::= SEQUENCE {{ i K.&id ({{S{k}}}), v K.&T ({{S{k}}}{{@i}}) }}"
        ),
    ),
    "templates": (
        "P1000 {X} ::= SEQUENCE { a X }\nT ::= P1000 {NULL}",
        lambda j, k: f"P{k} {{X}} ::= P{j} {{X}}",
    ),
    "templates that hold an instance of the next": (
        "P1000 {X} ::= SEQUENCE { a X }\nT ::= P1000 {NULL}",
        lambda j, k: f"P{k} {{X}} ::= SEQUENCE {{ a X, b P{j} {{NULL}} }}",
    ),
    "templates of values": (
        "T ::= SEQUENCE { a INTEGER }\np1000 {INTEGER : n} T ::= { a n }",
        lambda j, k: f"p{k} {{INTEGER : n}} T ::= p{j} {{n}}",
    ),
    "templates of classes": (
        "K1000 {X} ::= CLASS { &v X }\nT ::= NULL",
        lambda j, k: f"K{k} {{X}} ::= K{j} {{X}}",
    ),
    "templates of objects": (
        f"{_K}\np1000 {{X}} K ::= {{ &id 1000, &T X }}",
        lambda j, k: f"p{k} {{X}} K ::= p{j} {{X}}",
    ),
    "templates of object sets": (
        f"{_K}\nP1000 {{X}} K ::= {{ {{ &id 1000, &T X }} }}",
        lambda j, k: f"P{k} {{X}} K ::= {{ P{j} {{X}} }}",
    ),
    "instances": (
        "P {X} ::= SEQUENCE { a X }\nA1000 ::= NULL",
        lambda j, k: f"A{k} ::= P {{A{j}}}",
    ),
    "selections": ("A1000 ::= CHOICE { a NULL }", lambda j, k: f"A{k} ::= CHOICE {{ a a < A{j} }}"),
    "COMPONENTS OF": (
        "A1000 ::= SEQUENCE { a NULL }",
        lambda j, k: f"A{k} ::= SEQUENCE {{ COMPONENTS OF A{j} }}",
    ),
    "types and a selection of each": (
        "A1000 ::= CHOICE { a NULL }",
        lambda j, k: f"A{k} ::= A{j}\nB{k} ::= a < A{k}",
    ),
    "selections and a selection of each": (
        "A1000 ::= CHOICE { b NULL }",
        lambda j, k: f"A{k} ::= a < CHOICE {{ a A{j} }}\nB{k} ::= b < A{k}",
    ),
    "types and a selection of each as an object's": (
        f"{_K}\nA1000 ::= CHOICE {{ a NULL }}",
        lambda j, k: f"A{k} ::= A{j}\no{k} K ::= {{ &id {k}, &T A{k} }}\nB{k} ::= a < o{k}.&T",
    ),
    "types and the components of each": (
        "A1000 ::= SEQUENCE { a NULL }",
        lambda j, k: f"A{k} ::= A{j}\nB{k} ::= SEQUENCE {{ COMPONENTS OF A{k}, b NULL }}",
    ),
    "types of an instance and the components of each": (
        "P {X} ::= SEQUENCE { a X }\nA1000 ::= P {NULL}",
        lambda j, k: f"A{k} ::= A{j}\nB{k} ::= SEQUENCE {{ COMPONENTS OF A{k}, b NULL }}",
    ),
    "types and a table's row by a component of each": (
        f"{_K}\nS K ::= {{ {{ &id 1, &T NULL }} }}\nA1000 ::= SEQUENCE {{ i K.&id ({{S}}) }}",
        lambda j, k: f"A{k} ::= A{j}\nB{k} ::= SEQUENCE {{ a A{k}, v K.&T ({{S}}{{@a.i}}) }}",
    ),
    "types and a table's row by each": (
        f"{_K}\nS K ::= {{ {{ &id 1, &T NULL }} }}\nA1000 ::= K.&id ({{S}})",
        lambda j, k: f"A{k} ::= A{j}\nB{k} ::= SEQUENCE {{ i A{k}, v K.&T ({{S}}{{@i}}) }}",
    ),
}


def _set_of(many: int, one, library: str = "") -> list[str]:
    """The texts of so many modules A1001, A1002, … after the module Lib with its lines, A1000 where there is no library:
    `one(j, k)` is what the one numbered `k` has in its IMPORTS, and its lines, with `j` the one before it."""
    first = module([library], "Lib") if library else module(one(None, 1000)[1:], "A1000")
    return [
        first,
        *(
            module([f"IMPORTS {imports};", lines], f"A{k}")
            for k, (imports, lines) in ((k, one(k - 1, k)) for k in range(1001, 1001 + many))
        ),
    ]


def _library(one, another, first: str = ""):
    """A library of as many definitions as there are modules, each of which uses one of them."""
    return lambda n: _set_of(
        n, lambda j, k: another(k), first + _many(n, lambda k: one(k + 1), "\n")
    )


#: Sets of so many modules that import from a library, or a name that each of them passes on. Of these each module says
#: as little, however many there are, so they are read in proportion whether they are read together or one after another.
LIBRARIES = {
    "types": _library(
        lambda k: f"T{k} ::= NULL",
        lambda k: (f"T{k} FROM Lib", f"U ::= SEQUENCE {{ a T{k} }}"),
    ),
    "templates": _library(
        lambda k: f"P{k} {{X}} ::= SEQUENCE {{ a X }}",
        lambda k: (f"P{k} FROM Lib", f"U ::= P{k} {{NULL}}"),
    ),
    "templates of values": _library(
        lambda k: f"p{k} {{INTEGER : n}} T ::= {{ a n }}",
        lambda k: (f"p{k}, T FROM Lib", f"U ::= SEQUENCE {{ t T DEFAULT p{k} {{5}} }}"),
        "T ::= SEQUENCE { a INTEGER }\n",
    ),
    "values": _library(
        lambda k: f"v{k} INTEGER ::= 5", lambda k: (f"v{k} FROM Lib", f"U ::= INTEGER (v{k})")
    ),
    "classes": _library(
        lambda k: f"K{k} ::= CLASS {{ &v INTEGER }}",
        lambda k: (f"K{k} FROM Lib", f"U ::= K{k}.&v"),
    ),
    "objects": _library(
        lambda k: f"o{k} K ::= {{ &id {k}, &T NULL }}",
        lambda k: (f"o{k}, K FROM Lib", f"U ::= o{k}.&T"),
        _K + "\n",
    ),
    "object sets": _library(
        lambda k: f"S{k} K ::= {{ {{ &id {k} }} }}",
        lambda k: (f"S{k}, K FROM Lib", f"U ::= SEQUENCE {{ i K.&id ({{S{k}}}) }}"),
        _K + "\n",
    ),
    "a type passed on": lambda n: _set_of(
        n, lambda j, k: (f"T FROM A{j}", "U ::= T") if j else ("", "T ::= NULL")
    ),
    "a template passed on": lambda n: _set_of(
        n,
        lambda j, k: (
            (f"P FROM A{j}", "U ::= P {NULL}") if j else ("", "P {X} ::= SEQUENCE { a X }")
        ),
    ),
    "a value passed on": lambda n: _set_of(
        n, lambda j, k: (f"v FROM A{j}", "U ::= INTEGER (v)") if j else ("", "v INTEGER ::= 5")
    ),
    "a class passed on": lambda n: _set_of(
        n, lambda j, k: (f"K FROM A{j}", "U ::= K.&v") if j else ("", _K)
    ),
}
#: Sets of so many modules of which each has something of all of them, or of as many things of one: read together.
SETS = {
    "a long type in a table of each module": lambda n: _set_of(
        n,
        lambda j, k: (
            "T, K FROM Lib",
            "S K ::= { { &id 1, &T T } }\nU ::= SEQUENCE { i K.&id ({S}), v K.&T ({S}{@i}) }",
        ),
        f"{_K}\nT ::= SEQUENCE {{ {_many(n, lambda k: f'a{k} NULL')} }}",
    ),
    "a chain of types": lambda n: _set_of(
        n,
        lambda j, k: (
            (f"T{j} FROM A{j}", f"T{k} ::= SEQUENCE {{ a T{j} }}") if j else ("", "T1000 ::= NULL")
        ),
    ),
    "a chain of classes": lambda n: _set_of(
        n,
        lambda j, k: (
            (f"K{j} FROM A{j}", f"K{k} ::= CLASS {{ &o K{j} }}")
            if j
            else ("", "K1000 ::= CLASS { &v NULL }")
        ),
    ),
    "types that hold one another in a ring": lambda n: [
        module(
            [
                f"IMPORTS T{1001 + (k + 1) % n} FROM A{1001 + (k + 1) % n};",
                f"T{1001 + k} ::= SEQUENCE {{ a T{1001 + (k + 1) % n} OPTIONAL }}",
            ],
            f"A{1001 + k}",
        )
        for k in range(n)
    ],
    "a type of each of many modules": lambda n: [
        *(module([f"T{k} ::= NULL"], f"A{k}") for k in range(1000, 1000 + n)),
        module(
            [
                f"IMPORTS {_many(n, lambda k: f'T{k} FROM A{k}', ' ')};",
                f"U ::= SEQUENCE {{ {_many(n, lambda k: f'a{k} T{k}')} }}",
            ],
            "Z",
        ),
    ],
}


def not_at_hand(many: int) -> list[str]:
    """So many modules, each of which lists a name of eight that are not there and has none of them."""
    listed = " ".join(f"T{k} FROM G{k}" for k in range(8))
    return [module([f"IMPORTS {listed};", "U ::= NULL"], f"A{k}") for k in range(1000, 1000 + many)]


#: The type of a class's field cannot hold the open type of one (X.681 14.2 a).
_ILLEGAL = {"a table's rows: the type of a class's field"}


def chain(name: str, many: int, forth: bool = False) -> str:
    """The module of a chain of so many definitions, each written after the one it names or, `forth`, before it."""
    first, one = CHAINS[name]
    lines = [first, *(one(k - 1, k) for k in range(1001, 1001 + many))]
    return module(lines[::-1] if forth else lines)


def wide() -> dict:
    """The text of a long module by a number, for each name: a type of so many parts and as many uses of it, a chain of
    so many definitions, and the others."""
    forms = {}
    for part, (text, value, constraint) in PARTS.items():
        for use, (before, one) in USES.items():

            def form(n, text=text, value=value, constraint=constraint, before=before, one=one):
                lines = text(n) % "T"
                if before.endswith("::= "):
                    lines += (text(n) % "U").replace(_objects(n), "") + f"{before}{value(1000)}\n"
                elif before:
                    lines += before + "\n"
                return module([lines + _many(n, lambda k: one(k, value(k), constraint(k)), "\n")])

            forms[f"{part}: {use}"] = form
    forms = {name: text for name, text in forms.items() if name not in _ILLEGAL}
    forms |= {f"a chain of {name}": (lambda n, name=name: chain(name, n)) for name in CHAINS}
    forms |= {name: (lambda n, lines=lines: module([lines(n)])) for name, lines in MANY.items()}
    forms |= {
        f"objects that say the same: {name}": (lambda n, lines=lines: module([lines(n)]))
        for name, lines in ALIKE.items()
    }
    forms |= {
        name: (lambda n, lines=lines: module([lines(n)], tags="")) for name, lines in TAGGED.items()
    }
    return forms
