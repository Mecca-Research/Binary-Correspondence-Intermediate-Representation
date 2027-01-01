"""X.682 (02/2021) clause by clause: a module for each rule on user-defined, table and contents constraints, and what the
rule says of it.

The rows are as in `asn1_x680_rules`: a clause, a module body, and the words of its refusal or None where the module is
legal. `test_asn1_x682` holds the oracle to every row and says what the legal ones mean; `test_cpp_asn1_front` and
`test_cpp_asn1_lower` hold the C++ twin to the oracle over the same modules. `TOLERATED` is the notation the standard
forbids and the front end takes, each for the reason its row gives, and `UNREAD` what it allows and the front end refuses
by name; `SETS` are modules that import from one another, each to be read whatever order they come in, as those of
`NO_SETS` are to be refused.
"""

from __future__ import annotations

from bcir.tests.asn1_x680_rules import module

_KLT = "KLT ::= CLASS { &id INTEGER UNIQUE, &Type }\n"
_SET = (
    _KLT + "a KLT ::= {&id 1, &Type INTEGER}\nb KLT ::= {&id 2, &Type BOOLEAN}\nS KLT ::= {a | b}\n"
)
_ID = "id KLT.&id ({S})"
#: An open type under a table constraint, beside two components a component relation constraint can name.
_REL = _SET + "A ::= SEQUENCE { " + _ID + ", n KLT.&id ({S}), v KLT.&Type (%s) }"
#: One under the at-notations `%s`, with what is beside it.
_AT = "v KLT.&Type ({S}{%s})"

_ONE_SET = "a component relation constraint names one object set (X.682 10.7)"
_INNER = "a table constraint in an inner type constraint is one this compiler does not read"
_OUTSIDE = "an at-notation is for a component within a SEQUENCE or SET (X.682 10.10)"


def _up(at: str, count: int, around: int) -> str:
    """The refusal of `at`, which goes up `count` levels from a SEQUENCE or SET with `around` levels around it."""
    levels = "1 level" if count == 1 else f"{count} levels"
    return f"{at} goes up {levels} from the innermost SEQUENCE or SET, which has {around} around it"


#: What a table constraint is written as (10.3, 10.7).
NOTATION = (
    *(
        ("10.7", _REL % table, None)
        for table in (
            "{S}{@id}",
            "{S}{@.id}",
            "{S}{@id, @n}",
            "{S}{@id, @.n}",
            "{S}{@id, @id}",
            " { S } { @ id , @ . n } ",
            "{S}{@id} ! 5",
            "{S}{@id} ! INTEGER : 5",
            "{S} ! 5",
        )
    ),
    # a DefinedObjectSet may be a dummy or an instance of a parameterized one (X.683 9.2)
    (
        "10.7",
        _SET + "T {KLT : Set} ::= SEQUENCE { id KLT.&id ({Set}), v KLT.&Type ({Set}{@id}) }\n"
        "A ::= T {{a | b}}",
        None,
    ),
    (
        "10.7",
        _SET + "Of {INTEGER : n} KLT ::= {a | {&id n, &Type NULL}}\n"
        "A ::= SEQUENCE { id KLT.&id ({Of {5}}), v KLT.&Type ({Of {5}}{@id}) }",
        None,
    ),
    (
        "10.7",
        _SET + "Of {INTEGER : n} KLT ::= {a | {&id n, &Type NULL}}\n"
        "A ::= SEQUENCE { id KLT.&id ({Of {5}, ...}), v KLT.&Type ({Of {5}, ...}{@id}) }",
        _ONE_SET,
    ),
    # and nothing else: a simple table constraint alone may have its set in place
    *(
        (clause, _REL % f"{{{spec}}}{relation}", words)
        for spec in ("a | b", "S, ...", "...", "{&id 1, &Type INTEGER}", "(S)", "a", "S EXCEPT a")
        for clause, relation, words in (("10.3", "", None), ("10.7", "{@id}", _ONE_SET))
    ),
    (
        "10.7",
        "KLT ::= CLASS { &id INTEGER UNIQUE, &Type OPTIONAL, &Set KLT OPTIONAL }\n"
        "a KLT ::= {&id 1, &Type NULL}\no KLT ::= {&id 2, &Set {a}}\n"
        "A ::= SEQUENCE { id KLT.&id ({o.&Set}), v KLT.&Type ({o.&Set}{@id}) }",
        _ONE_SET,
    ),
    *(
        ("10.7", _REL % table, words)
        for table, words in (
            ("{}{@id}", "expected ')', found '{'"),
            ("{S}{}", "expected '@', found '}'"),
            ("{S}{id}", "expected '@', found 'id'"),
            ("{S}{@}", "expected identifier, found '}'"),
            ("{S}{@id,}", "expected '@', found '}'"),
            ("{S}{@id @n}", "expected '}', found '@'"),
            ("{S}{@id.}", "expected identifier, found '}'"),
            ("{S}{@Id}", "expected identifier, found 'Id'"),
            ("{S}{@.}", "expected identifier, found '}'"),
            ("{S}{@..}", "expected identifier, found '}'"),
            ("{S}{@id..n}", "expected"),
            ("{S}{@id}{@n}", "expected ')', found '{'"),
            ("{S}{@id} | {S}", "expected ')', found '|'"),
            ("{S}{@id}, ...", "expected ')', found ','"),
        )
    ),
)

#: Two components called `id`: one beside the place of the at-notation, the other around that.
_TWO = _SET + "A ::= SEQUENCE { " + _ID + ", c SEQUENCE { " + _ID + ", " + _AT + " } }"
_IN_LIST = _SET + "A ::= SEQUENCE { " + _ID + ", l SEQUENCE OF SEQUENCE { " + _AT + " } }"
_LIST_OUT = _SET + "A ::= SEQUENCE OF SEQUENCE { " + _ID + ", " + _AT + " }"
_IN_CHOICE = (
    _SET + "A ::= SEQUENCE { " + _ID + ", c CHOICE { s SEQUENCE { n NULL, " + _AT + " }, n NULL } }"
)
_CHOICE_OUT = _SET + "A ::= CHOICE { s SEQUENCE { " + _ID + ", " + _AT + " }, n NULL }"
_IN_CONTENTS = (
    _SET + "A ::= SEQUENCE { " + _ID + ", o OCTET STRING (CONTAINING SEQUENCE { " + _AT + " }) }"
)

#: Which structure an at-notation begins in: the outermost, or one that is so many levels up (10.10).
LEVELS = (
    *(
        ("10.10", body % at, words)
        for body, cases in (
            (
                _TWO,
                (
                    ("@id", None),
                    ("@c.id", None),
                    ("@.id", None),
                    ("@..id", None),
                    ("@..c.id", None),
                    ("@...id", _up("@...id", 2, 1)),
                    ("@....c.id", _up("@....c.id", 3, 1)),
                ),
            ),
            (
                _IN_LIST,
                (
                    ("@id", None),
                    ("@.id", "@.id: A.l element has no component id (X.682 10.9)"),
                    (
                        "@..id",
                        "@..id goes up to a SEQUENCE OF, which has no component to name (X.682 10.8)",
                    ),
                    ("@...id", None),
                    ("@....id", _up("@....id", 3, 2)),
                ),
            ),
            # a list is no structure with components, so that around one is not the outermost of 10.10 a)
            (
                _LIST_OUT,
                (("@id", None), ("@.id", None), ("@..id", "@..id goes up to a SEQUENCE OF")),
            ),
            (
                _IN_CHOICE,
                (
                    ("@id", None),
                    ("@.id", "@.id: A.c.s has no component id (X.682 10.9)"),
                    ("@..id", "@..id: A.c has no alternative id (X.682 10.9)"),
                    ("@...id", None),
                    ("@....id", _up("@....id", 3, 2)),
                ),
            ),
            (
                _CHOICE_OUT,
                (
                    ("@s.id", None),
                    ("@.id", None),
                    ("@..s.id", None),
                    ("@id", "@id: A has no alternative id (X.682 10.9)"),
                ),
            ),
            # and so it is where the alternative is one that a selection type takes out of it
            (
                _SET
                + "B ::= CHOICE { s SEQUENCE { "
                + _ID
                + ", "
                + _AT
                + " }, n NULL }\nA ::= s < B",
                (
                    ("@s.id", None),
                    ("@.id", None),
                    ("@..s.id", None),
                    ("@id", "@id: B has no alternative id (X.682 10.9)"),
                ),
            ),
            # what a string contains is textually within what the string is a component of
            (
                _IN_CONTENTS,
                (("@id", None), ("@..id", None), ("@.id", "has no component id (X.682 10.9)")),
            ),
            (
                _SET
                + "A ::= SEQUENCE { "
                + _ID
                + ", o BIT STRING (CONTAINING KLT.&Type ({S}{%s})) }",
                (("@id", None), ("@.id", None), ("@..id", _up("@..id", 1, 0))),
            ),
            # a list or a choice between is no level of its own SEQUENCE or SET
            (
                _SET + "A ::= SEQUENCE { " + _ID + ", l SEQUENCE OF KLT.&Type ({S}{%s}) }",
                (("@id", None), ("@.id", None), ("@..id", _up("@..id", 1, 0))),
            ),
            (
                _SET + "A ::= SET { " + _ID + ", l SET OF SET OF el KLT.&Type ({S}{%s}) }",
                (("@id", None), ("@.id", None)),
            ),
            (
                _SET + "A ::= SEQUENCE { " + _ID + ", c CHOICE { " + _AT + ", n NULL } }",
                (("@id", None), ("@.id", None), ("@..id", _up("@..id", 1, 0))),
            ),
            # nor is a tag, a constraint or a version bracket one
            (
                _SET
                + "A ::= SEQUENCE { a [0] KLT.&id ({S}), c [1] SEQUENCE { d [2] SEQUENCE { v [3] KLT.&Type ({S}{%s}) } "
                "(WITH COMPONENTS { v }) } }",
                (("@a", None), ("@...a", None), ("@..a", "A.c has no component a (X.682 10.9)")),
            ),
            (
                _SET + "A ::= SEQUENCE { n NULL, ..., [[ " + _ID + ", " + _AT + " ]] }",
                (("@id", None), ("@.id", None), ("@..id", _up("@..id", 1, 0))),
            ),
        )
        for at, words in cases
    ),
    # the outermost structure, though an inner one alone has a component of the name
    (
        "10.10",
        _SET + "A ::= SEQUENCE { c SEQUENCE { " + _ID + ", " + _AT % "@id" + " } }",
        "@id: A has no component id (X.682 10.9)",
    ),
    # within a SEQUENCE or SET, and no other type (NOTE)
    *(
        ("10.10", _SET + f"A ::= {of}", _OUTSIDE)
        for of in (
            "KLT.&Type ({S}{@id})",
            "SEQUENCE OF KLT.&Type ({S}{@id})",
            "CHOICE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}) }",
            "OCTET STRING (CONTAINING KLT.&Type ({S}{@id}))",
        )
    ),
    # before or after the component it names, in the root or among the additions
    ("10.10", _SET + "A ::= SEQUENCE { " + _AT % "@id" + ", " + _ID + " }", None),
    ("10.10", _SET + "A ::= SEQUENCE { " + _ID + ", ..., " + _AT % "@id" + " }", None),
    ("10.10", _SET + "A ::= SEQUENCE { " + _AT % "@id" + ", ..., " + _ID + " }", None),
    ("10.10", _SET + "A ::= SEQUENCE { " + _AT % "@id" + ", ..., ..., " + _ID + " }", None),
)

_CLASSES = (
    _SET + "KLU ::= CLASS { &id INTEGER UNIQUE, &Type }\nU KLU ::= {{&id 1, &Type INTEGER}}\n"
)
_WIDE = (
    "KLW ::= CLASS { &id INTEGER UNIQUE, &n INTEGER, &V INTEGER, &Type }\n"
    "w KLW ::= {&id 1, &n 10, &V {1..3}, &Type BOOLEAN}\nx KLW ::= {&id 2, &n 20, &V {5}, &Type INTEGER}\n"
    "W KLW ::= {w | x}\n"
)

_INSTANCES = (
    _SET + "S2 KLT ::= {a}\nId {KLT : Set} ::= KLT.&id ({Set})\n"
    "Holder {KLT : Set} ::= SEQUENCE { id KLT.&id ({Set}) }\n"
)

#: Which component a list of names leads to (10.8, 10.9), and what that one is to be (10.14, 10.15).
COMPONENTS = (
    *(
        (clause, _SET + "A ::= SEQUENCE { " + beside + ", " + _AT % at + " }", words)
        for clause, beside, at, words in (
            ("10.8", "s SEQUENCE { " + _ID + " }", "@s.id", None),
            ("10.8", "s SET { t SEQUENCE { " + _ID + " } }", "@s.t.id", None),
            ("10.8", "s [5] SEQUENCE { " + _ID + " }", "@s.id", None),
            (
                "10.8",
                "n INTEGER",
                "@n.id",
                "@n.id: n is no SEQUENCE, SET or CHOICE, and has no id (X.682 10.8)",
            ),
            (
                "10.8",
                "l SEQUENCE OF SEQUENCE { " + _ID + " }",
                "@l.id",
                "@l.id: l is no SEQUENCE, SET or CHOICE, and has no id (X.682 10.8)",
            ),
            (
                "10.8",
                "o OCTET STRING (CONTAINING SEQUENCE { " + _ID + " })",
                "@o.id",
                "@o.id: o is no SEQUENCE, SET or CHOICE, and has no id (X.682 10.8)",
            ),
            ("10.9", _ID, "@no", "@no: A has no component no (X.682 10.9)"),
            (
                "10.9",
                "s SEQUENCE { " + _ID + " }",
                "@s.no",
                "@s.no: s has no component no (X.682 10.9)",
            ),
            ("10.9", "c CHOICE { " + _ID + ", n NULL }", "@c.id", None),
            (
                "10.9",
                "c CHOICE { " + _ID + ", n NULL }",
                "@c.no",
                "@c.no: c has no alternative no (X.682 10.9)",
            ),
            (
                "10.15",
                "s SEQUENCE { " + _ID + " }",
                "@s",
                "@s: s is of no field of KLT, as a referenced component is (X.682 10.15)",
            ),
            (
                "10.15",
                "id INTEGER",
                "@id",
                "@id: id is of no field of KLT, as a referenced component is (X.682 10.15)",
            ),
            (
                "10.15",
                "id KLT.&id",
                "@id",
                "@id: id is not constrained by S, as a referenced component is (X.682 10.15)",
            ),
            (
                "10.15",
                "id KLT.&id ({a})",
                "@id",
                "@id: id is not constrained by S, as a referenced component is (X.682 10.15)",
            ),
            # an extensible set is another than the one it has the objects of
            (
                "10.15",
                "id KLT.&id ({S, ...})",
                "@id",
                "@id: id is not constrained by S, as a referenced component is (X.682 10.15)",
            ),
            (
                "10.15",
                "t KLT.&Type ({S})",
                "@t",
                "@t: t is of &Type, which is no value or value set field (X.682 10.15)",
            ),
            # one with other constraints too, before the table constraint or after it, or with a tag
            ("10.15", "id KLT.&id ({S}) (1..5)", "@id", None),
            ("10.15", "id KLT.&id (1..5) ({S})", "@id", None),
            ("10.15", "id [7] EXPLICIT KLT.&id ({S})", "@id", None),
            # the same set, in place or by whatever name
            ("10.15", "id KLT.&id ({a | b})", "@id", None),
            ("10.15", "id KLT.&id ({b | a})", "@id", None),
        )
    ),
    (
        "10.15",
        _SET + "S2 KLT ::= {S}\nA ::= SEQUENCE { id KLT.&id ({S2}), " + _AT % "@id" + " }",
        None,
    ),
    # what a name is for
    (
        "10.15",
        _SET + "KLA ::= KLT\nA ::= SEQUENCE { id KLA.&id ({S}), " + _AT % "@id" + " }",
        None,
    ),
    ("10.15", _SET + "Id ::= KLT.&id ({S})\nA ::= SEQUENCE { id Id, " + _AT % "@id" + " }", None),
    (
        "10.15",
        _SET
        + "Id ::= [3] Key\nKey ::= KLT.&id ({S}) (0..9)\nA ::= SEQUENCE { id Id, "
        + _AT % "@id"
        + " }",
        None,
    ),
    (
        "10.15",
        _SET
        + "Id {KLT : Set} ::= KLT.&id ({Set})\nA ::= SEQUENCE { id Id {S}, "
        + _AT % "@id"
        + " }",
        None,
    ),
    # an instance of a parameterized type is what its actuals make of it, read before this component or after
    *(
        ("10.15", _INSTANCES + f"A ::= SEQUENCE {{ {', '.join(order)} }}", words)
        for of, at, words in (
            ("id Id {{S}}", "@id", None),
            (
                "id Id {{S2}}",
                "@id",
                "@id: id is not constrained by S, as a referenced component is (X.682 10.15)",
            ),
            (
                "h Holder {{S2}}",
                "@h.id",
                "@h.id: id is not constrained by S, as a referenced component is (X.682 10.15)",
            ),
            ("id Id {INTEGER}", "@id", "the actual for Set must be an object or object set"),
        )
        for order in ((of, _AT % at), (_AT % at, of))
    ),
    # what is no type, or has no end, is refused as such wherever the relation with it stands
    *(
        ("10.15", _SET + more + f"A ::= SEQUENCE {{ {', '.join(order)} }}", words)
        for more, of, at, words in (
            ("", "id Gone", "@id", "Gone"),
            ("", "h Gone", "@h.id", "Gone"),
            ("", "id KLT.&gone ({S})", "@id", "&gone"),
            ("Id ::= Id\n", "id Id", "@id", "Id is defined only as a reference to itself"),
            (
                "Id {X} ::= Id {SEQUENCE { x X }}\n",
                "id Id {NULL}",
                "@id",
                "has an actual that holds a dummy among other notation (X.683 8.7)",
            ),
        )
        for order in ((of, _AT % at), (_AT % at, of))
    ),
    (
        "10.15",
        _CLASSES + "A ::= SEQUENCE { id KLU.&id ({U}), " + _AT % "@id" + " }",
        "@id: id is of a field of KLU, not of KLT (X.682 10.15)",
    ),
    # another alternative of a choice is never there with this one, however deep either is (10.14)
    (
        "10.14",
        _SET + "A ::= SEQUENCE { c CHOICE { " + _ID + ", " + _AT % "@c.id" + " } }",
        "@c.id: id and v are alternatives of one CHOICE, and a value has only one of them (X.682 10.14)",
    ),
    (
        "10.14",
        _SET
        + "A ::= SEQUENCE { c CHOICE { s SEQUENCE { "
        + _ID
        + " }, t SEQUENCE OF SEQUENCE { "
        + _AT % "@c.s.id"
        + " } } }",
        "@c.s.id: s and t are alternatives of one CHOICE",
    ),
    (
        "10.14",
        _SET + "A ::= CHOICE { s SEQUENCE { " + _ID + " }, t SEQUENCE { " + _AT % "@s.id" + " } }",
        "@s.id: s and t are alternatives of one CHOICE",
    ),
    (
        "10.14",
        _SET
        + "A ::= SEQUENCE { c CHOICE { s SEQUENCE { "
        + _ID
        + ", "
        + _AT % "@c.s.id"
        + " }, n NULL } }",
        None,
    ),
    (
        "10.14",
        _SET
        + "A ::= SEQUENCE { c CHOICE { "
        + _ID
        + ", n NULL }, d CHOICE { "
        + _AT % "@c.id"
        + ", m NULL } }",
        None,
    ),
    # the relation of a value or of a value set, as of a type; two that name each other, and none that names itself
    *(
        ("10.15", _WIDE + f"A ::= SEQUENCE {{ {body} }}", words)
        for body, words in (
            (
                "i KLW.&id ({W}), n KLW.&n ({W}{@i}), m KLW.&V ({W}{@i}), v KLW.&Type ({W}{@n, @m})",
                None,
            ),
            ("i KLW.&id ({W}{@n}), n KLW.&n ({W}{@i})", None),
            (
                "i KLW.&id ({W}{@i})",
                "@i: i is the component this constraint is on, and a relation is with others (X.682 3.4.1)",
            ),
            (
                "s SEQUENCE { i KLW.&id ({W}{@s.i}) }",
                "@s.i: i is the component this constraint is on, and a relation is with others (X.682 3.4.1)",
            ),
        )
    ),
    # fields of an object that one is linked to are of the class it is an object of
    (
        "10.15",
        "KLL ::= CLASS { &id INTEGER UNIQUE, &T OPTIONAL, &link KLL OPTIONAL }\nk KLL ::= {&id 1, &T NULL}\n"
        "l KLL ::= {&id 2, &link k}\nL KLL ::= {k | l}\n"
        "A ::= SEQUENCE { i KLL.&link.&id ({L}), v KLL.&link.&T ({L}{@i}), w KLL.&T ({L}{@i}) }",
        None,
    ),
    # the rows a relation selects among may hold the type it is in, and one that waits for this one to be built
    (
        "10.7",
        "KLR ::= CLASS { &id INTEGER UNIQUE, &n INTEGER, &link KLR OPTIONAL, &T }\nr KLR ::= {&id 1, &n 10, &T A}\n"
        "R KLR ::= {r | {&id 2, &n 20, &link r, &T BOOLEAN}}\n"
        "A ::= SEQUENCE { id KLR.&id ({R}), n KLR.&n ({R}{@id}), l SEQUENCE OF KLR.&link.&n ({R}{@id}) OPTIONAL }",
        None,
    ),
    (
        "10.7",
        "KLR ::= CLASS { &id INTEGER UNIQUE, &n INTEGER, &T }\nR KLR ::= {{&id 1, &n 1, &T Use}}\n"
        "G ::= SEQUENCE { id KLR.&id ({R}), n KLR.&n ({R}{@id}) }\nP {G : g} ::= SEQUENCE { a G DEFAULT g }\n"
        "Use ::= P {{id 1, n 1}}",
        None,
    ),
    # what is included has the relations it had
    (
        "10.13",
        _SET
        + "B ::= SEQUENCE { "
        + _ID
        + ", "
        + _AT % "@id"
        + " }\nA ::= SEQUENCE { COMPONENTS OF B, n NULL }",
        None,
    ),
)

_NO_OBJECTS = (
    "an object set is no value, and a table constraint is one on a field of a class, written alone (X.682 8.1, "
    "10.1)"
)

#: What a table constraint is on, and by which class (10.1, 10.4, 10.6).
COLUMNS = (
    (
        "10.1",
        _SET + "A ::= SEQUENCE { " + _ID + ", n INTEGER ({S}{@id}) }",
        _NO_OBJECTS,
    ),
    *(
        (clause, _SET + body, _NO_OBJECTS)
        for clause, body in (
            ("10.1", "A ::= INTEGER ({S})"),
            ("10.1", "A ::= SEQUENCE { a INTEGER } ({S})"),
            ("10.1", "A ::= SEQUENCE ({S}) OF INTEGER"),
            ("10.1", "A ::= SEQUENCE { a INTEGER ({S}), b NULL }"),
            ("10.1", "Id ::= KLT.&id\nA ::= Id ({S})"),
            ("10.1", "V INTEGER ::= {{S}}"),
            ("8.1", "A ::= KLT.&id ({S} | 5)"),
            ("8.1", "A ::= KLT.&id (5 | {S})"),
            ("8.1", "A ::= KLT.&id (({S}))"),
            ("8.1", "A ::= KLT.&id ({S}, ...)"),
            ("8.1", "A ::= KLT.&Type ({S} | {S})"),
        )
    ),
    *(
        ("10.4", _CLASSES + f"A ::= SEQUENCE {{ {body} }}", words)
        for body, words in (
            ("v KLT.&Type ({U})", "U is an object set of KLU, not of KLT (X.682 10.4)"),
            ("v KLT.&id ({U})", "U is an object set of KLU, not of KLT (X.682 10.4)"),
            (
                "id KLU.&id ({U}), v KLT.&Type ({U}{@id})",
                "U is an object set of KLU, not of KLT (X.682 10.4)",
            ),
        )
    ),
    # a type, a value, a value set, and a value and a value set of a type another field holds
    *(
        (
            "10.6",
            "KLV ::= CLASS { &id INTEGER UNIQUE, &T, &v &T OPTIONAL, &V &T OPTIONAL, &N INTEGER OPTIONAL }\n"
            "S KLV ::= {{&id 1, &T INTEGER, &v 5, &V {1 | 2}, &N {3..4}} | {&id 2, &T BOOLEAN, &v TRUE, &V {TRUE}, &N {9}}}\n"
            f"A ::= SEQUENCE {{ i KLV.&id ({{S}}), x KLV.{field} ({{S}}{relation}) }}",
            None,
        )
        for field in ("&id", "&T", "&v", "&V", "&N")
        for relation in ("", "{@i}")
    ),
    # among other constraints of the same type, which are of that type (X.680 49.7)
    ("10.6", _SET + "A ::= SEQUENCE { a KLT.&id ({S}) (1..5), b KLT.&id (1..5) ({S}) }", None),
    (
        "10.6",
        _SET + "A ::= KLT.&id ({S}) (SIZE (1))",
        "SIZE constrains a string",
    ),
)

_BY = _SET + "u KLU ::= {&n 1}\nKLU ::= CLASS { &n INTEGER }\nA ::= INTEGER (CONSTRAINED BY {%s})"

#: A parameterized definition of each kind that such a constraint may name, and one that has it name what its dummies do.
_TEMPLATES = (
    "Box {X} ::= SEQUENCE { x X }\nKLP {X} ::= CLASS { &v X }\n"
    "Of {INTEGER : n} KLT ::= {{&id n, &Type NULL}}\nfive INTEGER ::= 5\n"
    "In {X, INTEGER : n} ::= INTEGER (CONSTRAINED BY {Box {X}, Box {X} : {x n}, KLT : {&id n, &Type X}})\n"
)

#: A constraint in words, and what it may name (clause 9).
USER = (
    *(
        ("9.3", _BY % parameters, None)
        for parameters in (
            "",
            " -- in words alone -- ",
            "INTEGER : 5",
            "INTEGER : 5, BOOLEAN : TRUE",
            "INTEGER : a.&id",
            "SEQUENCE { n INTEGER } : {n 5}",
            "KLT : a",
            "KLT : {&id 7, &Type NULL}",
            "S",
            "INTEGER",
            "SEQUENCE OF BOOLEAN",
            "KLT",
            "-- it depends on -- KLT : a, S, INTEGER, -- and on -- KLT, INTEGER : 5",
        )
    ),
    (
        "9.3",
        _KLT
        + "T {X, INTEGER : v, KLT : o, KLT : Set, CLS} ::= INTEGER (CONSTRAINED BY {X, INTEGER : v, KLT : o, Set, CLS})\n"
        "A ::= T {BOOLEAN, 5, {&id 1, &Type NULL}, {{&id 2, &Type NULL}}, KLT}",
        None,
    ),
    # an instance of a parameterized definition, and what a dummy stands for within a type, a value and an object
    *(
        ("9.3", _KLT + _TEMPLATES + f"A ::= {of}", words)
        for of, words in (
            ("INTEGER (CONSTRAINED BY {Box {INTEGER}, Of {5}, KLP {INTEGER}})", None),
            ("INTEGER (CONSTRAINED BY {Box {INTEGER} : {x 5}, KLP {INTEGER} : {&v 5}})", None),
            ("In {INTEGER, 5}", None),
            (
                "INTEGER (CONSTRAINED BY {Box {INTEGER} : {x TRUE}})",
                "a BOOLEAN value is not a value",
            ),
            (
                "INTEGER (CONSTRAINED BY {KLP {INTEGER} : {&v TRUE}})",
                "a BOOLEAN value is not a value",
            ),
            ("INTEGER (CONSTRAINED BY {Of {TRUE}})", "a BOOLEAN value is not a value"),
            (
                "INTEGER (CONSTRAINED BY {Of {5} : five})",
                "has a type, or a class, before it (X.682 9.3)",
            ),
            ("INTEGER (CONSTRAINED BY {Box})", "Box is parameterized"),
            (
                "In {BOOLEAN, 5}",
                "dummy n is a value of INTEGER, which is none of BOOLEAN (X.680 C.6.1)",
            ),
        )
    ),
    ("9.1", "A ::= INTEGER (CONSTRAINED BY {} ! 5)", None),
    ("9.1", "A ::= SEQUENCE { a INTEGER } (CONSTRAINED BY { -- a is odd -- })", None),
    ("9.1", "A ::= INTEGER (0..5) (CONSTRAINED BY {}) (1..4)", None),
    ("9.1", "A ::= INTEGER (CONSTRAINED BY {A})", None),
    *(
        ("9.3", _BY % parameters, words)
        for parameters, words in (
            # a value or an object has a governor
            ("5", "expected a type, found '5'"),
            ("five", "expected a type, found 'five'"),
            ("a", "expected a type, found 'a'"),
            ("TRUE", "'TRUE' is a reserved word, not a type"),
            ("a.&id", "a.&id is a value, and a type or a value set is needed here (X.681 15.5)"),
            ("INTEGER : TRUE", "a BOOLEAN value is not a value of INTEGER"),
            ("KLT : u", "u is an object of KLU, not of KLT"),
            ("KLU : a", "a is an object of KLT, not of KLU"),
            ("KLT : 5", "an object of KLT follows it in a user-defined constraint (X.682 9.3)"),
            ("KLT : S", "expected a value, found 'S'"),
            ("S : a", "has a type, or a class, before it (X.682 9.3)"),
            ("KLT : gone", "'gone' is not an information object"),
            ("KLT : {&id 7, &Type Gone}", "type 'Gone' is referenced but never assigned"),
            # an object that is written there is read in all that it says, as one under a name is (X.681 11)
            ("KLT : {&id 7, &Type SEQUENCE { a INTEGER, a BOOLEAN }}", "'a' names two components"),
            ("INTEGER : gone", "'gone' is neither an enumeration item of INTEGER nor a value"),
            ("Gone", "type 'Gone' is referenced but never assigned"),
            # an object set is by its name alone
            ("{S}", "expected a type, found '{'"),
            ("...", "expected a type, found '...'"),
            ("{a | b}", "expected a type, found '{'"),
            ("INTEGER BOOLEAN", "expected '}', found 'BOOLEAN'"),
            ("INTEGER,", "expected a type, found '}'"),
            ("INTEGER :", "expected a value, found '}'"),
            ("KLT : , S", "expected a value, found ','"),
            (", INTEGER", "expected a type, found ','"),
        )
    ),
    # and one that an inner type constraint puts on a component or on the elements (X.680 51.8.3) is read as well
    (
        "9.1",
        "T ::= SEQUENCE OF INTEGER (0..5)\nU ::= T (WITH COMPONENT (CONSTRAINED BY {T}))",
        None,
    ),
    *(
        (
            "9.3",
            f"T ::= SEQUENCE {{ a INTEGER }} (WITH COMPONENTS {{a (CONSTRAINED BY {{{parameters}}})}})",
            words,
        )
        for parameters, words in (
            ("Gone", "type 'Gone' is referenced but never assigned"),
            ("INTEGER : TRUE", "T.a: a BOOLEAN value is not a value of INTEGER"),
        )
    ),
    ("9.1", "A ::= INTEGER (CONSTRAINED)", "expected 'BY', found ')'"),
    ("9.1", "A ::= INTEGER (CONSTRAINED BY)", "expected '{', found ')'"),
    ("9.1", "A ::= INTEGER (BY {})", "'BY' is a reserved word, not a type"),
    ("8.1", "A ::= INTEGER (CONSTRAINED BY {} | 5)", "expected ')', found '|'"),
    (
        "8.1",
        "A ::= INTEGER (5 | CONSTRAINED BY {})",
        "'CONSTRAINED' is a reserved word, not a type",
    ),
    ("8.1", "A ::= INTEGER (CONSTRAINED BY {}, ...)", "expected ')', found ','"),
)

_NO_OTHER = "a type with a contents constraint has no other constraint"
_NO_STRING = "applies only to OCTET STRING and to BIT STRING without a NamedBitList (X.682 11.3)"

#: What a string holds (clause 11).
CONTENTS = (
    *(
        ("11.1", f"ber OBJECT IDENTIFIER ::= {{2 1 1}}\nA ::= {of}", None)
        for of in (
            "OCTET STRING (CONTAINING INTEGER)",
            "BIT STRING (CONTAINING INTEGER)",
            "OCTET STRING (ENCODED BY {2 1 1})",
            "BIT STRING (ENCODED BY ber)",
            "OCTET STRING (CONTAINING SEQUENCE { n INTEGER } ENCODED BY {joint-iso-itu-t asn1(1) basic-encoding(1)})",
            "BIT STRING (CONTAINING INTEGER ENCODED BY ber)",
            "OCTET STRING (CONTAINING INTEGER ! 5)",
            "SEQUENCE OF OCTET STRING (CONTAINING OCTET STRING (CONTAINING INTEGER))",
            "[5] OCTET STRING (CONTAINING [6] INTEGER (0..5))",
        )
    ),
    ("11.3", "S ::= [5] OCTET STRING\nA ::= S (CONTAINING INTEGER)", None),
    ("11.3", "T {X} ::= OCTET STRING (CONTAINING X)\nA ::= T {INTEGER}", None),
    ("11.3", "T {X} ::= X (CONTAINING INTEGER)\nA ::= T {BIT STRING}", None),
    *(
        ("11.1", f"n INTEGER ::= 5\nA ::= OCTET STRING ({contents})", words)
        for contents, words in (
            ("CONTAINING", "expected a type, found ')'"),
            ("ENCODED BY", "expected a value, found ')'"),
            ("ENCODED {2 1 1}", "expected 'BY', found '{'"),
            ("ENCODED BY {2 1 1} CONTAINING INTEGER", "expected ')', found 'CONTAINING'"),
            ("CONTAINING 5", "expected a type, found '5'"),
            ("CONTAINING INTEGER ENCODED BY {2 1 1} ENCODED BY {2 1 1}", "expected ')', found"),
        )
    ),
    *(
        ("11.2", f"n INTEGER ::= 5\nA ::= OCTET STRING (ENCODED BY {value})", words)
        for value, words in (
            ("5", "is not a value of OBJECT IDENTIFIER"),
            ("TRUE", "is not a value of OBJECT IDENTIFIER"),
            ("n", "'n' is a value of INTEGER, which is none of OBJECT IDENTIFIER"),
            ("{5}", "an object identifier has at least two components"),
            ("gone", "'gone' is neither an enumeration item of OBJECT IDENTIFIER nor a value"),
        )
    ),
    *(
        ("11.3", f"A ::= {of}", _NO_STRING)
        for of in (
            "INTEGER (CONTAINING INTEGER)",
            "UTF8String (CONTAINING INTEGER)",
            "BIT STRING { b(0) } (CONTAINING INTEGER)",
            "BIT STRING { b(0) } (ENCODED BY {2 1 1})",
            "SEQUENCE { a INTEGER } (CONTAINING INTEGER)",
        )
    ),
    ("11.3", "S ::= BIT STRING { b(0) }\nA ::= S (CONTAINING INTEGER)", _NO_STRING),
    # nor has it another constraint, whichever comes first, and wherever that is written
    *(
        ("11.3", f"A ::= {string} {one} {two}", _NO_OTHER)
        for string in ("OCTET STRING", "BIT STRING")
        for one, two in (
            ("(CONTAINING INTEGER)", "(SIZE (2))"),
            ("(SIZE (2))", "(CONTAINING INTEGER)"),
            ("(ENCODED BY {2 1 1})", "(SIZE (2))"),
            ("(CONTAINING INTEGER)", "(CONTAINING INTEGER)"),
            ("(CONTAINING INTEGER)", "(ENCODED BY {2 1 1})"),
            ("(CONTAINING INTEGER)", "(CONSTRAINED BY {})"),
            ("(CONSTRAINED BY {})", "(CONTAINING INTEGER)"),
        )
    ),
    *(
        ("11.3", body, _NO_OTHER)
        for body in (
            "S ::= OCTET STRING (SIZE (2))\nA ::= S (CONTAINING INTEGER)",
            "S ::= OCTET STRING (CONTAINING INTEGER)\nA ::= S (SIZE (2))",
            "S ::= OCTET STRING (CONTAINING INTEGER)\nR ::= [5] S\nA ::= SEQUENCE { a R (SIZE (2)) }",
            "S ::= OCTET STRING (CONSTRAINED BY {})\nA ::= S (CONTAINING INTEGER)",
            "T {X} ::= X (SIZE (2))\nA ::= T {OCTET STRING (CONTAINING INTEGER)}",
            "T {X} ::= X (CONTAINING INTEGER)\nA ::= T {OCTET STRING (SIZE (2))}",
            "T {INTEGER : n} ::= OCTET STRING (SIZE (n))\nA ::= T {5} (CONTAINING INTEGER)",
            # a string that contains what it is in, and is still being built where the other constraint is on it
            "S ::= OCTET STRING (CONTAINING A)\nA ::= SEQUENCE { a S (SIZE (2)) OPTIONAL }",
            "S ::= OCTET STRING (CONTAINING A)\nA ::= SEQUENCE { a S (CONSTRAINED BY {}) OPTIONAL }",
            "S ::= OCTET STRING (CONTAINING A)\nA ::= SEQUENCE { a S (CONTAINING A) OPTIONAL }",
            "S ::= BIT STRING (CONTAINING A)\nR ::= [5] S\nA ::= SEQUENCE { a R (SIZE (2)) OPTIONAL }",
            "T {X} ::= OCTET STRING (CONTAINING X)\nS ::= T {A}\nA ::= CHOICE { a S (SIZE (2)), n NULL }",
        )
    ),
    # nor by way of an inner type constraint (X.680 51.8.3)
    *(
        ("11.3", body, f"{where}: a type with a contents constraint has no other constraint")
        for body, where in (
            (
                "T ::= SEQUENCE { a OCTET STRING (CONTAINING INTEGER) } (WITH COMPONENTS {a (SIZE (1..2))})",
                "T.a",
            ),
            (
                "T ::= SEQUENCE { a OCTET STRING (SIZE (1..2)) } (WITH COMPONENTS {a (CONTAINING INTEGER)})",
                "T.a",
            ),
            (
                "T ::= SEQUENCE { a OCTET STRING (ENCODED BY {2 1 1}) } (WITH COMPONENTS {a (SIZE (1..2))})",
                "T.a",
            ),
            (
                "T ::= SEQUENCE OF OCTET STRING (CONTAINING INTEGER)\nU ::= T (WITH COMPONENT (CONTAINING BOOLEAN))",
                "U element",
            ),
        )
    ),
    # and one of its own constraint only, however often it is reached while it is built
    (
        "11.3",
        "S ::= OCTET STRING (CONTAINING A)\nR ::= [5] S\nA ::= SEQUENCE { a S OPTIONAL, b [6] R OPTIONAL }",
        None,
    ),
    *(
        ("8.1", f"A ::= OCTET STRING ({contents})", words)
        for contents, words in (
            ("CONTAINING INTEGER | SIZE (2)", "expected ')', found '|'"),
            ("SIZE (2) | CONTAINING INTEGER", "a contents constraint is a constraint of its own"),
            ("CONTAINING INTEGER ^ SIZE (2)", "expected ')', found '^'"),
            ("CONTAINING INTEGER, ...", "expected ')', found ','"),
        )
    ),
)

_KLI = "KLI ::= TYPE-IDENTIFIER\ni KLI ::= {INTEGER IDENTIFIED BY {1 2 3}}\nI KLI ::= {i, ...}\n"

#: A table constraint on an INSTANCE OF (Annex A).
INSTANCES = (
    ("A.2", _KLI + "A ::= INSTANCE OF KLI", None),
    ("A.2", _KLI + "A ::= INSTANCE OF KLI ({I})", None),
    ("A.2", _KLI + "A ::= INSTANCE OF KLI ({i | {BOOLEAN IDENTIFIED BY {1 2 4}}} ! 5)", None),
    (
        "A.2",
        _KLI + "A ::= SEQUENCE { a INSTANCE OF KLI ({I}), b SET OF INSTANCE OF KLI ({i}) }",
        None,
    ),
    (
        "A.2",
        _KLI + "A ::= INSTANCE OF KLI ({I}{@type-id})",
        "INSTANCE OF takes a simple table constraint",
    ),
    (
        "A.2",
        _KLI + "A ::= SEQUENCE { t INTEGER, a INSTANCE OF KLI ({I}{@t}) }",
        "INSTANCE OF takes a simple table constraint",
    ),
    (
        "A.2",
        _KLI + _SET + "A ::= INSTANCE OF KLI ({S})",
        "S is an object set of KLT, not of KLI (X.682 10.4)",
    ),
    ("A.2", _KLI + "A ::= INSTANCE OF KLI (CONTAINING INTEGER)", "(X.682"),
)

#: The standard's worked examples, their structure under other names.
EXAMPLES = (
    # 9.4: a seal over any type, its exception a value of a type of the module, and a subtype of what carries it
    (
        "9.4",
        "SEALED {Plain} ::= BIT STRING (CONSTRAINED BY {-- what sealing the BER of a value of -- Plain -- gives --}"
        " ! Fault : badSeal)\nFault ::= ENUMERATED {badSeal}\nOrder ::= SEQUENCE { lines INTEGER }\n"
        "A ::= SEALED {Order}\nB ::= BIT STRING (SEALED {Order})",
        None,
    ),
    # clause 10: what went wrong in one group, by the group and a number that is only one's within it
    (
        "10",
        "FAILURE ::= CLASS { &group PrintableString (SIZE (1)), &number INTEGER, &Detail } WITH SYNTAX { &group &number &Detail }\n"
        'Failures FAILURE ::= { {"X" 1 INTEGER} | {"X" 2 REAL} | {"Y" 1 CHARACTER STRING} | {"Y" 2 GeneralString} }\n'
        "Report ::= SEQUENCE { group FAILURE.&group ({Failures}) OPTIONAL, list SEQUENCE OF SEQUENCE {"
        " number FAILURE.&number ({Failures}{@group}), detail FAILURE.&Detail ({Failures}{@group, @.number}) } OPTIONAL }",
        None,
    ),
    # 10.10: a component two structures up, past the list that is between
    (
        "10.10",
        "NOTE ::= CLASS { &weight INTEGER, &id INTEGER, &Value } WITH SYNTAX { &weight &id &Value }\n"
        "Notes NOTE ::= { {1 1 NULL} | {1 2 BOOLEAN} | {2 1 INTEGER} }\n"
        "Message ::= SEQUENCE { weight NOTE.&weight ({Notes}), parts SEQUENCE OF SEQUENCE { id NOTE.&id ({Notes}),"
        " data SEQUENCE OF SEQUENCE { value NOTE.&Value ({Notes}{@weight, @...id}), text VisibleString } } }",
        None,
    ),
    # A.4: what an INSTANCE OF under a table constraint stands for
    (
        "A.4",
        "PART ::= TYPE-IDENTIFIER\nParts PART ::= { {IA5String IDENTIFIED BY {1 2 1}} | {OCTET STRING IDENTIFIED BY {1 2 2}}, ... }\n"
        "Part ::= INSTANCE OF PART ({Parts})\nWritten ::= [UNIVERSAL 8] IMPLICIT SEQUENCE {"
        " type-id PART.&id ({Parts}), value [0] PART.&Type ({Parts}{@.type-id}) }",
        None,
    ),
)

#: What the standard forbids and the front end takes.
TOLERATED = (
    # A component is reached through the name of the type it is in, or through COMPONENTS OF, though none is textually
    # there: RFC 5958 and RFC 5912 write the first of AlgorithmIdentifier, whose own type it is in.
    (
        "10.13",
        _SET
        + "Holder ::= SEQUENCE { "
        + _ID
        + " }\nA ::= SEQUENCE { h Holder, "
        + _AT % "@h.id"
        + " }",
    ),
    *(
        ("10.13", _INSTANCES + f"A ::= SEQUENCE {{ {', '.join(order)} }}")
        for order in (("h Holder {S}", _AT % "@h.id"), (_AT % "@h.id", "h Holder {S}"))
    ),
    *(
        (
            "10.13",
            _SET
            + "Holder ::= SEQUENCE { "
            + _ID
            + " }\nPart ::= SEQUENCE { n NULL, COMPONENTS OF Holder }\nA ::= SEQUENCE { "
            + beside
            + ", "
            + _AT % at
            + " }",
        )
        for beside, at in (("COMPONENTS OF Holder", "@id"), ("p Part", "@p.id"))
    ),
)

#: Notation the standard allows and the front end refuses by name.
UNREAD = (
    # more than one table constraint of a type (10.21, A.3)
    (
        "10.21",
        _REL % "{S}{@id}) ({S}{@n}",
        "a second table constraint of one type is not read by this compiler (X.682 10.21)",
    ),
    (
        "10.21",
        _SET + "A ::= SEQUENCE { a KLT.&id ({S}) (1..5) ({a}) }",
        "a second table constraint of one type is not read by this compiler (X.682 10.21)",
    ),
    (
        "A.3",
        _KLI + "A ::= INSTANCE OF KLI ({I}) ({i})",
        "a second table constraint of one type is not read by this compiler",
    ),
    # one that an inner type constraint puts on a component or an element (X.680 51.8.3)
    ("10.1", _SET + "A ::= SEQUENCE { a KLT.&id } (WITH COMPONENTS {a ({S})})", _INNER),
    ("10.1", _SET + "A ::= SEQUENCE (WITH COMPONENT ({S})) OF KLT.&id", _INNER),
    # a referenced component whose own type is what another field holds
    (
        "10.19",
        "KLV ::= CLASS { &id INTEGER UNIQUE, &T, &v &T, &U }\nS KLV ::= {{&id 1, &T INTEGER, &v 5, &U NULL}}\n"
        "A ::= SEQUENCE { i KLV.&id ({S}), v KLV.&v ({S}{@i}), u KLV.&U ({S}{@v}) }",
        "@v: the type of v, &v, is what &T holds, and a relation with one is not read by this compiler (X.682 10.19)",
    ),
    # an at-notation out of a text that is read apart from what is around it, or in one that is kept as it is written
    (
        "10.10",
        _SET
        + "T {X} ::= SEQUENCE { x X }\nA ::= SEQUENCE { "
        + _ID
        + ", t T {KLT.&Type ({S}{@id})} }",
        "@id is in an actual parameter and names a component outside of it, which this compiler does not read (X.682 10.10)",
    ),
    (
        "10.10",
        _SET
        + "A ::= SEQUENCE { "
        + _ID
        + ", w KLT.&Type ({{&id 1, &Type SEQUENCE { "
        + _ID
        + ", "
        + _AT % "@.id"
        + " }}}) }",
        "an at-notation in braces is not read by this compiler (X.682 10.10)",
    ),
    (
        "10.10",
        _SET
        + "A ::= SEQUENCE { "
        + _ID
        + ", l SEQUENCE OF KLT.&Type (WITH COMPONENT ({S}{@id})) }",
        "an at-notation in a constraint is not read by this compiler (X.682 10.10)",
    ),
    # a component the relation is with that COMPONENTS OF leaves behind, for being an addition (X.680 25.5)
    (
        "10.18",
        _SET
        + "B ::= SEQUENCE { "
        + _AT % "@id"
        + ", ..., "
        + _ID
        + " }\nA ::= SEQUENCE { COMPONENTS OF B, n NULL }",
        "@id: A.B has no component id (X.682 10.9)",
    ),
)


def _module(
    name: str, body: str, imports: str = "", tags: str = "AUTOMATIC TAGS"
) -> tuple[str, str]:
    imported = f"IMPORTS {imports};\n" if imports else ""
    return name, f"{name} DEFINITIONS {tags} ::= BEGIN\n{imported}{body}\nEND\n"


_LIB = _module(
    "Lib", _SET + "Id ::= KLT.&id ({S})\nPart ::= SEQUENCE { " + _ID + ", " + _AT % "@id" + " }"
)
#: Modules that import from one another, the last of each their user; read in any order, each says one thing.
SETS = (
    (
        "the set of another module, by its name and by the module's",
        (
            _LIB,
            _module(
                "Mine",
                "A ::= SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}), w KLT.&Type ({Lib.S}{@id}) }",
                "KLT, S FROM Lib",
            ),
        ),
    ),
    (
        "a component of a type of another module, and all of one",
        (
            _LIB,
            _module(
                "Mine",
                "A ::= SEQUENCE { p Part, w KLT.&Type ({S}{@p.id}), COMPONENTS OF Part }\n"
                "B ::= SEQUENCE { id Id, v KLT.&Type ({S}{@id}) }",
                "KLT, S, Part, Id FROM Lib",
            ),
        ),
    ),
    # a set is its class and its objects, whatever module names it
    (
        "one set by the names of two modules",
        (
            _LIB,
            _module("Mid", "Same KLT ::= {S}\nId ::= KLT.&id ({Same})", "KLT, S FROM Lib"),
            _module(
                "Mine",
                "A ::= SEQUENCE { id Id, v KLT.&Type ({S}{@id}) }",
                "KLT, S FROM Lib Id FROM Mid",
            ),
        ),
    ),
    (
        "relations within a template of another module",
        (
            _module(
                "Lib",
                _KLT
                + "Pair {KLT : Set} ::= SEQUENCE { id KLT.&id ({Set}), l SEQUENCE OF SEQUENCE { v KLT.&Type ({Set}{@...id}) } }",
            ),
            _module(
                "Mine",
                "S KLT ::= {{&id 1, &Type NULL}}\nA ::= SEQUENCE { p Pair {S}, v KLT.&Type ({S}{@p.id}) }",
                "KLT, Pair {} FROM Lib",
            ),
        ),
    ),
    (
        "a relation with what a type of a module that imports this one has",
        (
            _module(
                "One",
                _SET + "A ::= SEQUENCE { h Holder, " + _AT % "@h.id" + " }",
                "Holder FROM Two",
            ),
            _module("Two", "Holder ::= SEQUENCE { id KLT.&id ({S}) }", "KLT, S FROM One"),
        ),
    ),
    (
        "constraints in words and on contents that name what another module has",
        (
            _module(
                "Lib", _SET + "ber OBJECT IDENTIFIER ::= {2 1 1}\nBody ::= SEQUENCE { n INTEGER }"
            ),
            _module(
                "Mine",
                "A ::= OCTET STRING (CONTAINING Body ENCODED BY ber)\n"
                "B ::= BIT STRING (CONSTRAINED BY {Body, KLT, S, KLT : a, OBJECT IDENTIFIER : ber})",
                "KLT, S, a, ber, Body FROM Lib",
            ),
        ),
    ),
)

#: What a module does with the types of another that are, or hold, a type a third was refused in the middle of.
_AFTER_A_REFUSAL = {
    "nothing": "C ::= Text",
    "a component of it": "C ::= SEQUENCE { a Alias, t Text }",
    "an alternative of it": "C ::= CHOICE { a Alias, n NULL }",
    "a tag over it": "C ::= SEQUENCE { a [0] Alias }",
    "an IMPLICIT tag over it": "C ::= SEQUENCE { a [0] IMPLICIT Alias }",
    "a constraint on it": "C ::= SEQUENCE { a Alias (WITH COMPONENTS {..., m PRESENT}) }",
    "a constraint on a list of it": "C ::= Many (SIZE (3))",
    "a selection from it": "C ::= m < Pick",
    "the components of what holds it": "C ::= SEQUENCE { COMPONENTS OF Text }",
    "a value of what holds it": "C ::= INTEGER\nv Text ::= { b { a { t { b {} }, n 5 } } }",
    "a value of it": "C ::= INTEGER\nv Alias ::= { t { b {} }, n 5 }",
    "a DEFAULT of what holds it": "C ::= SEQUENCE { t Text DEFAULT { b { a { t { b {} }, n 5 } } } }",
    "an instance over it": "T {X} ::= SEQUENCE { x X, y CHOICE { x X, n NULL } }\nC ::= T {Alias}",
    "a tag of its own on it": "C ::= [0] Alias",
    "a list of it under a tag": "C ::= SEQUENCE OF [0] Alias",
    "two tags over it": "C ::= SEQUENCE { a [0] [1] Alias }",
    "a tag over a constraint on it": "D ::= Alias (WITH COMPONENTS {..., m PRESENT})\nC ::= [0] D",
    "an object with it": (
        "KLS ::= CLASS { &id INTEGER UNIQUE, &T, &v &T }\nS KLS ::= {o}\nC ::= KLS.&T ({S})\n"
        "o KLS ::= {&id 1, &T Alias, &v { t { b {} }, n 5 }}"
    ),
}


def _after_a_refusal(use: str) -> tuple:
    """Three modules that import one another, where what `Mine` refuses is a type that `Lib` holds, and `Third`
    makes `use` of it."""
    return (
        _module(
            "Lib",
            "Text ::= SEQUENCE { b B }\nB ::= SEQUENCE { a [0] A OPTIONAL }\nAlias ::= A\n"
            "Many ::= SEQUENCE OF A\nPick ::= CHOICE { m [1] A, k NULL }",
            "A FROM Mine C FROM Third",
        ),
        _module(
            "Mine",
            "A ::= SEQUENCE { t Text, m BOOLEAN OPTIONAL, p Pick OPTIONAL, s Many OPTIONAL, l Alias OPTIONAL, "
            "n INTEGER DEFAULT TRUE }",
            "Text, Pick, Many, Alias FROM Lib",
        ),
        _module("Third", use, "Text, Alias, Many, Pick FROM Lib"),
    )


#: And what one does with such a type within the building of it, which is refused after that.
_WITHIN_A_REFUSAL = {
    "a constraint on it": "C ::= SEQUENCE { a [1] Alias (WITH COMPONENTS {..., m PRESENT}) OPTIONAL }",
    "a constraint alone": "C ::= Alias (WITH COMPONENTS {..., m PRESENT})",
    "a constraint on the elements of a list": "C ::= SEQUENCE OF Alias (WITH COMPONENTS {..., m PRESENT})",
    "a tag over a constraint": "C ::= [3] Alias (WITH COMPONENTS {..., m PRESENT})",
    "two tags over it": "C ::= SEQUENCE { a [1] [2] Alias OPTIONAL }",
}


def _within_a_refusal(use: str, tags: str) -> tuple:
    """Three modules, where `Mine` refuses a type that holds one of `Third`'s, which makes `use` of it."""
    return (
        _module(
            "Lib",
            "Text ::= SEQUENCE { b B }\nB ::= SEQUENCE { a [0] A OPTIONAL, c [1] C OPTIONAL }\nAlias ::= A",
            "A FROM Mine C FROM Third",
            tags,
        ),
        _module(
            "Mine",
            "A ::= SEQUENCE { t Text, m BOOLEAN OPTIONAL, n INTEGER DEFAULT TRUE }",
            "Text FROM Lib",
            tags,
        ),
        _module("Third", use, "Alias FROM Lib", tags),
    )


#: Modules of which one or more is none, with the words that say so, by module.
NO_SETS = (
    *(
        (
            f"a type refused while a third module held it, with {what}, under {tags}",
            _within_a_refusal(use, tags),
            {
                "Lib": "imports Mine (s/Mine), which is refused",
                "Mine": "A.n: a BOOLEAN value is not a value of INTEGER",
                "Third": "imports Mine (s/Mine), which is refused",
            },
        )
        for tags in ("AUTOMATIC TAGS", "EXPLICIT TAGS")
        for what, use in _WITHIN_A_REFUSAL.items()
    ),
    *(
        (
            f"a type refused while others held it, and {what}",
            _after_a_refusal(use),
            {
                "Lib": "imports Mine (s/Mine), which is refused",
                "Mine": "A.n: a BOOLEAN value is not a value of INTEGER",
                "Third": "which is refused",
            },
        )
        for what, use in _AFTER_A_REFUSAL.items()
    ),
    (
        "a set of the same name in another module",
        (
            _LIB,
            _module(
                "Mine",
                "S KLT ::= {{&id 1, &Type NULL}}\nA ::= SEQUENCE { id Id, v KLT.&Type ({S}{@id}) }",
                "KLT, Id FROM Lib",
            ),
        ),
        {"Mine": "@id: id is not constrained by S, as a referenced component is (X.682 10.15)"},
    ),
    (
        "a class of the same fields in another module",
        (
            _LIB,
            _module(
                "Mine",
                _KLT
                + "S KLT ::= {{&id 1, &Type NULL}}\nA ::= SEQUENCE { id Id, v KLT.&Type ({S}{@id}) }",
                "Id FROM Lib",
            ),
        ),
        {"Mine": "@id: id is of a field of"},
    ),
    (
        "a relation with what the type of another module has not",
        (
            _LIB,
            _module(
                "Mine",
                "A ::= SEQUENCE { p Part, v KLT.&Type ({S}{@p.no}) }",
                "KLT, S, Part FROM Lib",
            ),
        ),
        {"Mine": "@p.no: p has no component no (X.682 10.9)"},
    ),
    (
        "a contents constraint on a string another module has constrained",
        (
            _module("Lib", "Short ::= OCTET STRING (SIZE (2))"),
            _module("Mine", "A ::= Short (CONTAINING INTEGER)", "Short FROM Lib"),
        ),
        {"Mine": "a type with a contents constraint has no other constraint"},
    ),
    (
        "a second constraint on a string another module is still building",
        (
            _module(
                "Lib",
                "Text ::= OCTET STRING (CONTAINING B)\nB ::= SEQUENCE { a A OPTIONAL }",
                "A FROM Mine",
            ),
            _module("Mine", "A ::= Text (SIZE (2))", "Text FROM Lib"),
        ),
        {
            "Lib": "imports Mine (s/Mine), which is refused",
            "Mine": "a type with a contents constraint has no other constraint",
        },
    ),
    (
        "a constraint that waits for its type, which another module asks for first",
        (
            _module(
                "Lib",
                "T ::= SEQUENCE { n INTEGER (0..9), b C OPTIONAL }\n"
                "C ::= T (WITH COMPONENTS {..., n (12)})\nW ::= SEQUENCE { v V }",
                "V FROM Mine",
            ),
            _module(
                "Mine",
                "V ::= INTEGER\nU ::= SEQUENCE { t T, c C (WITH COMPONENTS {..., b ABSENT}) }",
                "T, C FROM Lib",
            ),
        ),
        {
            "Lib": "C.n: constraint (12) names 12, which the type it is applied to does not have",
            "Mine": "imports Lib (s/Lib), which is refused",
        },
    ),
    (
        "a template of another module whose at-notation goes to nothing",
        (
            _module(
                "Lib",
                _KLT
                + "Pair {KLT : Set} ::= SEQUENCE { id KLT.&id ({Set}), v KLT.&Type ({Set}{@no}) }",
            ),
            _module(
                "Mine", "S KLT ::= {{&id 1, &Type NULL}}\nA ::= Pair {S}", "KLT, Pair {} FROM Lib"
            ),
        ),
        {"Mine": "@no: "},
    ),
)

TABLES = (
    (NOTATION, "AUTOMATIC TAGS"),
    (LEVELS, "AUTOMATIC TAGS"),
    (COMPONENTS, "AUTOMATIC TAGS"),
    (COLUMNS, "AUTOMATIC TAGS"),
    (USER, "AUTOMATIC TAGS"),
    (CONTENTS, "AUTOMATIC TAGS"),
    (INSTANCES, "AUTOMATIC TAGS"),
    (EXAMPLES, "AUTOMATIC TAGS"),
    (tuple((clause, body, None) for clause, body in TOLERATED), "AUTOMATIC TAGS"),
    (UNREAD, "AUTOMATIC TAGS"),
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
    return [(f"X.682 {clause} ({k})", text) for k, (clause, text, _words) in enumerate(rules())]
