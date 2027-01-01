"""X.681 (02/2021) clause by clause: a module for each rule on information object classes, objects and object sets, and
what the rule says of it.

The rows are as in `asn1_x680_rules`: a clause, a module body, and the words of its refusal or None where the module is
legal. `test_asn1_x681` holds the oracle to every row and says what the legal ones mean; `test_cpp_asn1_front` and
`test_cpp_asn1_lower` hold the C++ twin to the oracle over the same modules. `TOLERATED` is the notation the standard
forbids and the front end takes, each for the reason its row gives, and `SETS` are modules that import from one
another, each to be read whatever order they come in, as those of `NO_SETS` are to be refused.
"""

from __future__ import annotations

from bcir.tests.asn1_x680_rules import module

_NO_TAG = "is an open type without a tag, which begins with whatever tag its value has, so nothing tells it from"

#: Names, and the classes every module has (7, 8).
NAMES = (
    ("7.1", "Kls ::= CLASS { &n INTEGER }", "class Kls: a class's name has no lower-case letter"),
    ("7.1", "KLT ::= CLASS { &n INTEGER }\nKls ::= KLT", "no lower-case letter (X.681 7.1)"),
    ("7.1", "Kls ::= TYPE-IDENTIFIER", "no lower-case letter (X.681 7.1)"),
    # an object begins with a small letter and an object set with a capital, so each is read as the other is written
    ("7.2", "KLS ::= CLASS { &n INTEGER }\nO KLS ::= {&n 1}", "an object set element must be"),
    (
        "7.3",
        "KLS ::= CLASS { &n INTEGER }\na KLS ::= {&n 1}\ns KLS ::= {a | a}",
        "s: '{ a | a }' is not an object",
    ),
    ("7.4", "KLS ::= CLASS { & INTEGER }", "a field reference needs a name after '&'"),
    (
        "7.5",
        "KLS ::= CLASS { &n INTEGER }\no KLS ::= {&n INTEGER}",
        "expected a value, found 'INTEGER'",
    ),
    ("7.6", "KLS ::= CLASS { &N INTEGER }\no KLS ::= {&N {1}}", None),
    ("7.6", "KLS ::= CLASS { &N INTEGER }\no KLS ::= {&N 1}", "expected '{', found '1'"),
    (
        "7.9",
        "KLS ::= CLASS { &n INTEGER } WITH SYNTAX { WORD1 &n }",
        "WORD1 is no word of a WITH SYNTAX",
    ),
    (
        "7.9",
        "KLS ::= CLASS { &n INTEGER } WITH SYNTAX { Word &n }",
        "Word is no word of a WITH SYNTAX",
    ),
    (
        "7.9",
        "KLS ::= CLASS { &n INTEGER } WITH SYNTAX { TWO-WORDS &n }\no KLS ::= {TWO-WORDS 1}",
        None,
    ),
    # an object, or a set, of a class is one of that class under any name, and of no other however alike
    (
        "8.2",
        "KLS ::= CLASS { &n INTEGER }\nKLT ::= KLS\no KLT ::= {&n 1}\nS KLS ::= {o}\nR KLT ::= {S}",
        None,
    ),
    (
        "8.2",
        "KLS ::= CLASS { &n INTEGER }\nKLT ::= CLASS { &n INTEGER }\no KLT ::= {&n 1}\np KLS ::= o",
        "p: o is an object of KLT, not of KLS (X.681 11.3)",
    ),
    (
        "8.2",
        "KLS ::= CLASS { &n INTEGER }\nKLT ::= CLASS { &n INTEGER }\nS KLT ::= {{&n 1}}\nR KLS ::= {S}",
        "R: S is an object set of KLT, not of KLS (X.681 12.10)",
    ),
    ("8.4", "TYPE-IDENTIFIER ::= CLASS { &n INTEGER }", "found 'TYPE-IDENTIFIER'"),
    ("8.4", "ABSTRACT-SYNTAX ::= CLASS { &n INTEGER }", "found 'ABSTRACT-SYNTAX'"),
    ("8.4", "KLS ::= ABSTRACT-SYNTAX\no KLS ::= { INTEGER IDENTIFIED BY {1 2 3} }", None),
)

_KLT = "KLT ::= CLASS { &T }\n"
_KLN = "KLN ::= CLASS { &n INTEGER }\n"
#: One whose objects are written without names, so that braces after a value can be a value set.
_KLP = "KLP ::= CLASS { &n INTEGER, &Few INTEGER OPTIONAL } WITH SYNTAX { &n [&Few] }\n"
_TWO = "a KLS ::= {&id 1, &n 1}\nb KLS ::= {&id 1, &n 2}\n"

#: Classes (9).
CLASSES = (
    ("9.2", "KLS ::= NOSUCH", "type 'NOSUCH' is referenced but never assigned"),
    ("9.2", "KLS ::= KLT\nKLT ::= KLS", "is defined only as a reference to itself"),
    (
        "9.2",
        "KLS ::= KLT\nKLT ::= KLS\nT ::= SEQUENCE { a KLS.&id }",
        "information object class 'KLS' is referenced but never defined",
    ),
    ("9.3", "KLS ::= CLASS { }", "expected fieldreference, found '}'"),
    ("9.3", "KLS ::= CLASS { &n INTEGER, }", "expected fieldreference, found '}'"),
    ("9.5", "KLS ::= CLASS { &T OPTIONAL }\no KLS ::= {}", None),
    ("9.5", "KLS ::= CLASS { &T DEFAULT INTEGER }\no KLS ::= {}\nU ::= o.&T", None),
    (
        "9.5",
        "KLS ::= CLASS { &T DEFAULT Nosuch }",
        "type 'Nosuch' is referenced but never assigned",
    ),
    (
        "9.5",
        "KLS ::= CLASS { &T }\no KLS ::= {}",
        "o: &T is not set, and every object of KLS has one",
    ),
    (
        "9.5",
        "KLS ::= CLASS { &T UNIQUE }",
        "UNIQUE is said of a value field with a type of its own (X.681 9.6)",
    ),
    ("9.6", "KLS ::= CLASS { &id INTEGER UNIQUE OPTIONAL }", None),
    (
        "9.6",
        "KLS ::= CLASS { &id INTEGER UNIQUE DEFAULT 1 }",
        "&id is UNIQUE, and such a field has no DEFAULT",
    ),
    (
        "9.6",
        "KLS ::= CLASS { &id INTEGER DEFAULT TRUE }",
        "KLS.&id: a BOOLEAN value is not a value of INTEGER",
    ),
    ("9.6", "KLS ::= CLASS { &id INTEGER OPTIONAL DEFAULT 1 }", "expected '}', found 'DEFAULT'"),
    ("9.6", "KLS ::= CLASS { &v }", "the value field &v has no type (X.681 9.6)"),
    ("9.6", "KLS ::= CLASS { &v OPTIONAL }", "the value field &v has no type (X.681 9.6)"),
    ("9.6", "KLS ::= CLASS { &v INTEGER DEFAULT }", "expected a value, found '}'"),
    # a value of an identifier field names one object of a set; an object written twice is one object
    (
        "9.7",
        "KLS ::= CLASS { &id INTEGER UNIQUE, &n INTEGER }\n" + _TWO + "S KLS ::= {a | b}",
        "S: a and b have one value in &id, which is UNIQUE (X.681 9.7)",
    ),
    ("9.7", "KLS ::= CLASS { &id INTEGER, &n INTEGER }\n" + _TWO + "S KLS ::= {a | b}", None),
    (
        "9.7",
        "KLS ::= CLASS { &id INTEGER UNIQUE, &n INTEGER }\n"
        + _TWO
        + "S KLS ::= {a | a | {&n 1, &id 1}}",
        None,
    ),
    (
        "9.7",
        "KLS ::= CLASS { &id INTEGER UNIQUE, &n INTEGER }\n"
        + _TWO
        + "S KLS ::= {(a | b) EXCEPT b}",
        None,
    ),
    (
        "9.7",
        "KLS ::= CLASS { &id INTEGER UNIQUE OPTIONAL, &n INTEGER }\nS KLS ::= {{&n 1} | {&n 2}}",
        None,
    ),
    # two objects are one by what they have, in whatever words, and two by the least of it
    (
        "9.7",
        "five INTEGER ::= 5\nKLS ::= CLASS { &id INTEGER UNIQUE }\nS KLS ::= {{&id 5} | {&id five}}",
        None,
    ),
    *(
        (
            "9.7",
            _KLN
            + "KLS ::= CLASS { &id INTEGER UNIQUE, &T, &v &T, &o KLN, &O KLN }\nS KLS ::= {\n"
            + "  {&id 1, &T INTEGER, &v 1, &o {&n 1}, &O {{&n 1}}} |\n"
            + f"  {{&id 1, &T {of}, &v {v}, &o {{&n {n}}}, &O {{{{&n 1}}{more}}}}} }}",
            words,
        )
        for of, v, n, more, words in (
            ("INTEGER", 1, 1, "", None),
            ("INTEGER (0..7)", 1, 1, "", "S: S.1 and S.2 have one value in &id"),
            ("INTEGER", 2, 1, "", "S: S.1 and S.2 have one value in &id"),
            ("INTEGER", 1, 2, "", "S: S.1 and S.2 have one value in &id"),
            ("INTEGER", 1, 1, " | {&n 2}", "S: S.1 and S.2 have one value in &id"),
            ("INTEGER", 1, 1, ", ...", "S: S.1 and S.2 have one value in &id"),
        )
    ),
    # a value has one object in whichever of its forms (X.690 11.2.2, 11.5 to 11.9): of a local time nothing says that it
    # is another, and what no rule makes one is two
    *(
        (
            "9.7",
            f"KLS ::= CLASS {{ &id {of} UNIQUE, &n INTEGER }}\n"
            f"S KLS ::= {{ {{&id {one}, &n 1}} | {{&id {other}, &n 2}} }}",
            "S: S.1 and S.2 have one value in &id, which is UNIQUE (X.681 9.7)" if same else None,
        )
        for of, one, other, same in (
            ("GeneralizedTime", '"2026122812Z"', '"20261228130000.0+01"', True),
            ("GeneralizedTime", '"2026122812"', '"202612281200"', False),
            ("CHOICE { t UTCTime, n INTEGER }", 't:"2612281200Z"', 't:"261228120000Z"', True),
            ("CHOICE { t UTCTime, n INTEGER }", 't:"2612281200Z"', 't:"261228120001Z"', False),
            ("DURATION", '"P1Y0M2D"', '"P1Y2D"', True),
            ("SEQUENCE { a INTEGER, b INTEGER DEFAULT 5 }", "{a 1}", "{a 1, b 5}", True),
            ("SEQUENCE { a INTEGER, b INTEGER DEFAULT 5 }", "{a 1}", "{a 1, b 6}", False),
            ("SET OF INTEGER", "{1, 2}", "{2, 1}", True),
            ("SEQUENCE OF INTEGER", "{1, 2}", "{2, 1}", False),
            ("BIT STRING {one(0), two(1)}", "'1'B", "'1000'B", True),
            ("BIT STRING", "'1'B", "'1000'B", False),
        )
    ),
    # which waits for a type that is still being built, and for the DEFAULTs in it
    *(
        (
            "9.7",
            "Tree ::= SEQUENCE { v INTEGER DEFAULT one, kids SEQUENCE OF Tree DEFAULT {} }\n"
            "KLS ::= CLASS { &id Tree UNIQUE, &T }\none INTEGER ::= 1\n"
            f"S KLS ::= {{ {{&id {{v 2, kids {{{{v 1}}}}}}, &T Tree}} | {{&id {{v 2, kids {{{kid}}}}}, &T NULL}} }}",
            "S: S.1 and S.2 have one value in &id" if same else None,
        )
        for kid, same in (("{}", True), ("{v 3}", False))
    ),
    # and by its notation, where only that tells a value set: one with a type in it, or whose parts may wait for one
    (
        "9.7",
        "KLS ::= CLASS { &id INTEGER UNIQUE, &Set Seq }\n"
        "Rec ::= SEQUENCE { id KLS.&id ({S}), b BOOLEAN OPTIONAL, s Seq OPTIONAL }\n"
        "Seq ::= SEQUENCE { r Rec OPTIONAL }\n"
        "S KLS ::= { {&id 1, &Set {WITH COMPONENTS {..., r (WITH COMPONENTS {..., b PRESENT})}}} |\n"
        "  {&id 1, &Set {WITH COMPONENTS {..., r (WITH COMPONENTS {..., b ABSENT})}}} }",
        "S: S.1 and S.2 have one value in &id",
    ),
    (
        "9.7",
        "KLS ::= CLASS { &id INTEGER UNIQUE, &Set Seq }\n"
        "Rec ::= SEQUENCE { id KLS.&id ({S}), b BOOLEAN OPTIONAL, s Seq OPTIONAL }\n"
        "Seq ::= SEQUENCE { r Rec OPTIONAL }\nS KLS ::= { a }\nR KLS ::= { a | b }\n"
        "a KLS ::= {&id 1, &Set {WITH COMPONENTS {..., r (WITH COMPONENTS {..., b PRESENT})}}}\n"
        "b KLS ::= {&id 1, &Set {WITH COMPONENTS {..., r (WITH COMPONENTS {..., b PRESENT})}}}",
        None,
    ),
    *(
        (
            "9.7",
            "KLS ::= CLASS { &id INTEGER UNIQUE, &Set Seq }\n"
            "Seq ::= SEQUENCE { o OCTET STRING OPTIONAL, r Rec OPTIONAL }\n"
            "Rec ::= SEQUENCE { b BOOLEAN OPTIONAL }\n"
            f"S KLS ::= {{ {{&id 1, &Set {{WITH COMPONENTS {{..., {one}}}}}}} |\n"
            f"  {{&id 1, &Set {{WITH COMPONENTS {{..., {other}}}}}}} }}",
            words,
        )
        for one, other, words in (
            ("o (CONTAINING Rec)", "o (CONTAINING Rec)", None),
            ("o (CONTAINING Rec)", "o (CONTAINING Seq)", "S: S.1 and S.2 have one value in &id"),
            (
                "r (WITH COMPONENTS {..., b PRESENT})",
                "r (WITH COMPONENTS {..., b PRESENT})",
                None,
            ),
            (
                "r (WITH COMPONENTS {..., b PRESENT})",
                "r (WITH COMPONENTS {..., b ABSENT})",
                "S: S.1 and S.2 have one value in &id",
            ),
        )
    ),
    ("9.8", "KLS ::= CLASS { &T, &v &T }\no KLS ::= {&T INTEGER, &v 5}", None),
    (
        "9.8",
        "KLS ::= CLASS { &x INTEGER, &v &x }",
        "&v takes its type from &x, which is no type field",
    ),
    ("9.8", "KLS ::= CLASS { &v &Nope }", "&v takes its type from &Nope, which is no type field"),
    ("9.8", _KLT + "KLS ::= CLASS { &o KLT, &v &o.&T }\no KLS ::= {&o {&T INTEGER}, &v 5}", None),
    (
        "9.8",
        _KLT + "KLS ::= CLASS { &O KLT, &v &O.&T }",
        "&v takes its type from &O.&T, which is no type field",
    ),
    (
        "9.8",
        _KLT + "KLS ::= CLASS { &o KLT, &v &nosuch.&T }",
        "&v takes its type from &nosuch.&T, which is no type field",
    ),
    (
        "9.8",
        _KLT + "KLS ::= CLASS { &n INTEGER, &v &n.&T }",
        "&v takes its type from &n.&T, which is no type field",
    ),
    (
        "9.8",
        "KLS ::= CLASS { &o NOSUCH, &v &o.&T }",
        "its field &o is governed by 'NOSUCH', which is no information object class",
    ),
    (
        "9.8",
        "KLS ::= CLASS { &T, &v &T UNIQUE }",
        "UNIQUE is said of a value field with a type of its own",
    ),
    ("9.8 a", "KLS ::= CLASS { &T OPTIONAL, &v &T OPTIONAL }\no KLS ::= {&T INTEGER}", None),
    (
        "9.8 a",
        "KLS ::= CLASS { &T OPTIONAL, &v &T }",
        "&v is not OPTIONAL, and &T, which has its type, is",
    ),
    ("9.8 b", "KLS ::= CLASS { &T DEFAULT INTEGER, &v &T DEFAULT 5 }\no KLS ::= {}", None),
    (
        "9.8 b",
        "KLS ::= CLASS { &T, &v &T DEFAULT 5 }",
        "&v has a DEFAULT, and &T, which has its type, has none",
    ),
    (
        "9.8 b",
        "KLS ::= CLASS { &T DEFAULT INTEGER, &v &T DEFAULT TRUE }",
        "KLS.&v: a BOOLEAN value is not a value of INTEGER",
    ),
    # and so where the type is in an object the class is linked to
    *(
        (
            "9.8 b",
            f"KLT ::= CLASS {{ &T{of} }}\nKLS ::= CLASS {{ &o KLT, {field} &o.&T DEFAULT {value} }}",
            words,
        )
        for of, field, value, words in (
            (" DEFAULT INTEGER", "&v", "5", None),
            (" DEFAULT INTEGER", "&v", "TRUE", "KLS.&v: a BOOLEAN value is not a value of INTEGER"),
            (" DEFAULT INTEGER", "&Vs", "{5}", None),
            (
                " DEFAULT INTEGER",
                "&Vs",
                "{TRUE}",
                "KLS.&Vs: constraint (TRUE): a BOOLEAN value is not a",
            ),
            (
                "",
                "&v",
                "5",
                "&v has a DEFAULT, and &o.&T, which has its type, has none (X.681 9.8 b)",
            ),
            (
                "",
                "&Vs",
                "{5}",
                "&Vs has a DEFAULT, and &o.&T, which has its type, has none (X.681 9.10 b)",
            ),
        )
    ),
    # through two links, each of them an object field
    *(
        (
            "9.8",
            f"LNK ::= CLASS {{ &T, &o LNK OPTIONAL }}\nKLS ::= CLASS {{ {fields} OPTIONAL }}",
            words,
        )
        for fields, words in (
            ("&a LNK, &v &a.&o.&T", None),
            ("&a INTEGER, &v &a.&o.&T", "&v takes its type from &a.&o.&T, which is no type field"),
            ("&a LNK, &v &a.&T.&T", "&v takes its type from &a.&T.&T, which is no type field"),
        )
    ),
    ("9.9", "KLS ::= CLASS { &Vs INTEGER }\no KLS ::= {&Vs {1|2}}", None),
    ("9.9", "Few ::= INTEGER (1..3)\nKLS ::= CLASS { &Vs INTEGER }\no KLS ::= {&Vs {Few}}", None),
    # a value set is in braces (X.680 16.6, 16.7), a type's name among them
    (
        "9.9",
        "Few ::= INTEGER (1..3)\nKLS ::= CLASS { &Vs INTEGER }\no KLS ::= {&Vs Few}",
        "expected '{', found 'Few'",
    ),
    ("9.9", "KLS ::= CLASS { &Vs INTEGER DEFAULT {1|2} }\no KLS ::= {}", None),
    (
        "9.9",
        "KLS ::= CLASS { &Vs INTEGER DEFAULT {TRUE} }",
        "KLS.&Vs: constraint (TRUE): a BOOLEAN value is not a",
    ),
    (
        "9.9",
        "KLS ::= CLASS { &Vs INTEGER UNIQUE }",
        "UNIQUE is said of a value field with a type of its own",
    ),
    ("9.10", "KLS ::= CLASS { &T, &Vs &T }\no KLS ::= {&T INTEGER, &Vs {1|2}}", None),
    (
        "9.10 a",
        "KLS ::= CLASS { &T OPTIONAL, &Vs &T }",
        "&Vs is not OPTIONAL, and &T, which has its type, is",
    ),
    (
        "9.10 b",
        "KLS ::= CLASS { &T, &Vs &T DEFAULT {5} }",
        "&Vs has a DEFAULT, and &T, which has its type, has none",
    ),
    ("9.11", _KLN + "KLS ::= CLASS { &o KLN DEFAULT {&n 1} }\no KLS ::= {}", None),
    (
        "9.11",
        _KLN + "KLS ::= CLASS { &o KLN DEFAULT 5 }",
        "expected an information object, found '5'",
    ),
    ("9.11", "KLS ::= CLASS { &o KLS OPTIONAL }\no KLS ::= {&o {&o {}}}", None),
    (
        "9.11",
        "KLS ::= CLASS { &o NOSUCH OPTIONAL }",
        "class KLS: its field &o is governed by 'NOSUCH', which is no information object class (X.681 9.11)",
    ),
    (
        "9.11",
        _KLN + "KLS ::= CLASS { &o KLN UNIQUE }",
        "UNIQUE is said of a value field with a type of its own",
    ),
    (
        "9.11",
        _KLN
        + "KLU ::= CLASS { &n INTEGER }\nu KLU ::= {&n 1}\nKLS ::= CLASS { &o KLN }\ns KLS ::= {&o u}",
        "s.&o: u is an object of KLU, not of KLN",
    ),
    (
        "9.11",
        _KLN + "KLU ::= CLASS { &n INTEGER }\nu KLU ::= {&n 1}\nKLS ::= CLASS { &o KLN DEFAULT u }",
        "KLS.&o: u is an object of KLU, not of KLN",
    ),
    ("9.12", _KLN + "KLS ::= CLASS { &O KLN DEFAULT {{&n 1}|{&n 2}} }\no KLS ::= {}", None),
    ("9.12", _KLN + "U KLN ::= {{&n 1}}\nKLS ::= CLASS { &O KLN }\ns KLS ::= {&O {U}}", None),
    (
        "9.12",
        _KLN
        + "KLU ::= CLASS { &n INTEGER }\nU KLU ::= {{&n 1}}\nKLS ::= CLASS { &O KLN }\ns KLS ::= {&O {U}}",
        "s.&O: U is an object set of KLU, not of KLN",
    ),
    (
        "9.12",
        "KLS ::= CLASS { &O NOSUCH OPTIONAL }",
        "class KLS: its field &O is governed by 'NOSUCH', which is no information object class (X.681 9.12)",
    ),
    ("9.13", "KLS ::= CLASS { &n INTEGER, &n BOOLEAN }", "class KLS has two fields &n"),
    *(
        (
            "9.14",
            f"{_KLN}KLS ::= CLASS {{ &o KLN, &n INTEGER }}\nT ::= SEQUENCE {{ a KLS.{link}.&n }}",
            words,
        )
        for link, words in (
            ("&o", None),
            ("&nosuch", "T.a: &nosuch is not an object or object set field of KLS (X.681 9.14)"),
            ("&n", "T.a: &n is not an object or object set field of KLS (X.681 9.14)"),
        )
    ),
    # an object of a class has an object in it for each link field, so one on a circle may be left out
    (
        "9.15",
        "KLS ::= CLASS { &n INTEGER, &o KLS }",
        "class KLS has no finite object: KLS.&o leads back to it",
    ),
    (
        "9.15",
        "KLS ::= CLASS { &o KLT }\nKLT ::= CLASS { &p KLS }",
        "KLT.&p, KLS.&o lead back to it, and none of them is OPTIONAL or given a DEFAULT",
    ),
    # KLS, which is read through first, only leads to the class that has none, and that is the one said
    (
        "9.15",
        "KLT ::= CLASS { &o KLS OPTIONAL, &p KLT }\nKLS ::= CLASS { &q KLT }",
        "class KLT has no finite object: KLT.&p leads back to it, and is not OPTIONAL",
    ),
    # and a class is as wrong where it is asked for again, having waited for a value that needed it
    *(
        (
            "9.15",
            "A ::= INTEGER (0..v)\nv U ::= 5\nU ::= INTEGER (0..w)\nw KLS.&id ::= 7\n"
            f"KLS ::= CLASS {{ &id INTEGER, &o KV OPTIONAL, &s KLS{word} }}\n"
            "KP {U : x} ::= CLASS { &T OPTIONAL, &u U DEFAULT x }\nKV ::= KP {v}",
            words,
        )
        for word, words in (
            (" OPTIONAL", None),
            ("", "class KLS has no finite object: KLS.&s leads back to it"),
        )
    ),
    ("9.15", "KLS ::= CLASS { &o KLT }\nKLT ::= CLASS { &p KLS OPTIONAL }", None),
    ("9.15", "KLS ::= CLASS { &o KLT OPTIONAL }\nKLT ::= CLASS { &p KLS }", None),
)


def _syntax(syntax: str, *objects: str, fields: str = "&n INTEGER, &m INTEGER") -> str:
    """A class of these fields with this syntax, and objects of it."""
    written = "\n".join(f"o{k} KLS ::= {text}" for k, text in enumerate(objects))
    return f"KLS ::= CLASS {{ {fields} }} WITH SYNTAX {syntax}\n{written}"


_BOTH = "&n INTEGER OPTIONAL, &m INTEGER OPTIONAL"
_ONE = "&n INTEGER"

#: The syntax a class gives its objects (10).
SYNTAX = (
    ("10.5", _syntax("{ }", fields=_BOTH), "a WITH SYNTAX list is empty"),
    ("10.5", _syntax("{ [] N &n }", fields=_ONE), "an optional group of a WITH SYNTAX is empty"),
    ("10.5", _syntax("{ [N &n }", fields=_BOTH), "optional groups do not balance"),
    ("10.5", _syntax("{ N &n] }", fields=_ONE), "optional groups do not balance"),
    (
        "10.5",
        _syntax("{ &n : &m }"),
        "a WITH SYNTAX has words, commas and field names, and ':' is none",
    ),
    # the words a setting begins with, or that end the module, and one that does neither
    ("10.6", _syntax("{ INTEGER &n }", fields=_ONE), "INTEGER cannot be a word of a WITH SYNTAX"),
    ("10.6", _syntax("{ SET &n }", fields=_ONE), "SET cannot be a word of a WITH SYNTAX"),
    ("10.6", _syntax("{ END &n }", fields=_ONE), "END cannot be a word of a WITH SYNTAX"),
    ("10.6", _syntax("{ SIZE &n OF &m }", "{SIZE 5 OF 6}"), None),
    ("10.7", _syntax("{ &n , &m }", "{1 , 2}"), None),
    ("10.8", _syntax("{ [N &n [M &m]] }", "{N 1 M 2}", "{N 1}", "{}", fields=_BOTH), None),
    ("10.9", _syntax("{ N &n }"), "its WITH SYNTAX leaves out &m"),
    (
        "10.9",
        _syntax("{ N &n }", fields="&n INTEGER, &m INTEGER OPTIONAL"),
        "its WITH SYNTAX leaves out &m",
    ),
    ("10.9", _syntax("{ W }"), "its WITH SYNTAX leaves out &n"),
    ("10.9", _syntax("{ N &n [M &n] }", fields=_ONE), "its WITH SYNTAX has &n twice"),
    (
        "10.9",
        _syntax("{ N &n M &m }", fields=_ONE),
        "its WITH SYNTAX names &m, which is no field of the class",
    ),
    ("10.10", _syntax("{ [N &n [M &m]] }", "{M 2}", fields=_BOTH), "expected '}', found 'M'"),
    # a word the syntax asks for there is no type's name, and a string is no word
    (
        "10.10",
        _syntax("{ [&T] N &n }", "{N 1}", "{NULL N 1}", fields="&T OPTIONAL, &n INTEGER"),
        None,
    ),
    (
        "10.10",
        _syntax("{ N &n [&T] }", "{N 1}", "{N 1 NULL}", fields="&n INTEGER, &T OPTIONAL"),
        None,
    ),
    (
        "10.10",
        _syntax("{ [&s] N &n }", "{{1, 2} N 3}", "{N 3}", fields="&s Many OPTIONAL, &n INTEGER")
        + "\nMany ::= SEQUENCE OF INTEGER",
        None,
    ),
    # and so is one that it asks for after the group which holds the type's
    (
        "10.10",
        _syntax(
            "{ [M &m [&T]] N &n }",
            "{M 1 N 2}",
            "{M 1 NULL N 2}",
            "{N 1}",
            fields="&m INTEGER OPTIONAL, &T OPTIONAL, &n INTEGER",
        ),
        None,
    ),
    # or that the one after the next begins with, where the next one can be absent; and no other is, though the group that
    # is around the type's begins with it
    (
        "10.10",
        _syntax(
            "{ [&T] [M &m] [N &n] }",
            "{N 1}",
            "{M 1 N 2}",
            "{N N 1}",
            fields="&T OPTIONAL, &m INTEGER OPTIONAL, &n INTEGER OPTIONAL",
        )
        + "\nN ::= NULL",
        "o2: '{ N N 1 }' is not an object: o2<actual>:1:5: expected a value, found 'N'",
    ),
    (
        "10.10",
        _syntax(
            "{ [M &m [&T]] N &n }",
            "{M 1 M N 2}",
            fields="&m INTEGER OPTIONAL, &T OPTIONAL, &n INTEGER",
        )
        + "\nM ::= NULL",
        None,
    ),
    ("10.10", _syntax("{ N &n }", '{"N" 1}', fields=_ONE), "expected 'N' (X.681 11.4/11.6)"),
    (
        "10.11",
        _syntax("{ [N &n] [M &m] }", "{M 2}"),
        "o0: &n is not set, and every object of KLS has one",
    ),
    (
        "10.11",
        _syntax("{ N &n M &m }", "{M 2 N 1}"),
        "does not match the WITH SYNTAX of its class: expected 'N'",
    ),
    (
        "10.12 a",
        _syntax("{ N &n [WORD] }", fields=_ONE),
        "an optional group of its WITH SYNTAX, [WORD], has no field",
    ),
    (
        "10.12 a",
        _syntax("{ [N &n [WORD]] }", fields="&n INTEGER OPTIONAL"),
        "an optional group of its WITH SYNTAX, [WORD], has no field",
    ),
    (
        "10.12 a",
        _syntax("{ &n [, &m] }", "{1, 2}", "{1}", fields="&n INTEGER, &m INTEGER OPTIONAL"),
        None,
    ),
    ("10.12 b", _syntax("{ [&n] [&m] }", fields=_BOTH), "a setting could be that of &n or of &m"),
    # what comes after a group in a group is what comes after that one too
    (
        "10.12 b",
        "KLT ::= CLASS { &n INTEGER }\n"
        + _syntax("{ [&T [&n]] &o }", fields="&T OPTIONAL, &n INTEGER OPTIONAL, &o KLT"),
        "a setting could be that of &n or of &o",
    ),
    (
        "10.12 b",
        _syntax("{ [N &n [&m] [&p]] }", fields=_BOTH + ", &p INTEGER OPTIONAL"),
        "a setting could be that of &m or of &p",
    ),
    (
        "10.12 b",
        _syntax("{ [[&T] [&U]] }", fields="&T OPTIONAL, &U OPTIONAL"),
        "that of &T or of &U",
    ),
    (
        "10.12 b",
        _syntax("{ [&N] &M }", fields="&N INTEGER OPTIONAL, &M INTEGER"),
        "that of &N or of &M",
    ),
    (
        "10.12 b",
        _syntax("{ [&N] &n }", fields="&N INTEGER OPTIONAL, &n INTEGER"),
        "that of &N or of &n",
    ),
    # what is said is the first field that could be meant, of the first group that is none, before those in it
    (
        "10.12 b",
        _syntax("{ [&p] [[&n] &m] }", fields=_BOTH + ", &p INTEGER OPTIONAL"),
        "a setting could be that of &p or of &n",
    ),
    (
        "10.12 b",
        _syntax("{ [&n] [&m] [&p] }", fields=_BOTH + ", &p INTEGER OPTIONAL"),
        "a setting could be that of &n or of &m",
    ),
    (
        "10.12 b",
        _syntax("{ [[&n] &m] [&p] }", fields=_BOTH + ", &p INTEGER OPTIONAL"),
        "a setting could be that of &n or of &p",
    ),
    # NULL is a type and a value; but nothing that is a type is an object, or a set, which braces hold
    ("10.12 b", _syntax("{ [&T] &n }", fields="&T OPTIONAL, &n INTEGER"), "that of &T or of &n"),
    (
        "10.12 b",
        _syntax("{ [&N] &T }", "{{1|2} NULL}", "{NULL}", fields="&N INTEGER OPTIONAL, &T"),
        None,
    ),
    (
        "10.12 b",
        "KLT ::= CLASS { &n INTEGER }\na KLT ::= {&n 1}\n"
        + _syntax(
            "{ [&T] &o }", "{NULL {&n 5}}", "{{&n 5}}", "{INTEGER a}", fields="&T OPTIONAL, &o KLT"
        ),
        None,
    ),
    (
        "10.12 b",
        "KLT ::= CLASS { &n INTEGER }\na KLT ::= {&n 1}\n"
        + _syntax(
            "{ [&o] &T }", "{{&n 5} NULL}", "{NULL}", "{a INTEGER}", fields="&o KLT OPTIONAL, &T"
        ),
        None,
    ),
    # an object's name can be the first item of a type, `a.&T`, so the group of the type is taken to be there (10.10)
    (
        "10.10",
        "KLT ::= CLASS { &n INTEGER }\na KLT ::= {&n 1}\n"
        + _syntax("{ [&T] &o }", "{a}", fields="&T OPTIONAL, &o KLT"),
        "expected a type, found 'a'",
    ),
    (
        "10.12 c",
        _syntax("{ [N &n] &m }", fields="&n INTEGER OPTIONAL, &m INTEGER"),
        "the group that begins with 'N' is followed by &m, not by a word",
    ),
    (
        "10.12 c",
        _syntax("{ [N &n] [N &m] }", fields=_BOTH),
        "'N' begins an optional group and what follows it",
    ),
    (
        "10.12 c",
        _syntax("{ [N &n] N &m }", fields=_BOTH),
        "'N' begins an optional group and what follows it",
    ),
    # what follows a group follows the last group in it too
    (
        "10.12 c",
        _syntax("{ [N &n [M &m]] M &p }", fields=_BOTH + ", &p INTEGER"),
        "'M' begins an optional group and what follows it",
    ),
    (
        "10.12 c",
        _syntax(
            "{ [N &n [M &m]] P &p }",
            "{P 1}",
            "{N 1 P 2}",
            "{N 1 M 2 P 3}",
            fields=_BOTH + ", &p INTEGER",
        ),
        None,
    ),
    (
        "10.12 d",
        _syntax("{ [WORD [N &n] [M &m]] }", "{WORD M 1}", "{WORD N 1 M 2}", "{}", fields=_BOTH),
        None,
    ),
    (
        "10.12 d",
        _syntax("{ [WORD [N &n] [M &m]] }", "{WORD}", fields=_BOTH),
        "WORD is written without a setting of its optional group",
    ),
)

_KNM = "KLS ::= CLASS { &n INTEGER, &m INTEGER OPTIONAL, &o KLS OPTIONAL, &O KLS OPTIONAL }\n"
_KID = "KID ::= CLASS { &id INTEGER UNIQUE, &T, &v &T OPTIONAL }\n"
#: Objects with a value of the type that uses them: %s are the objects, and what a component of the type is.
_OWN = (
    "KLV ::= CLASS { &n INTEGER OPTIONAL, &v T OPTIONAL }\n%s\nT ::= SEQUENCE { a INTEGER, b %s }"
)
_THEIRS = (
    "T, the type of the field, needs what the field has for its own definition (X.681 11.2, 12.2)"
)

#: Objects (11) and object sets (12).
OBJECTS = (
    (
        "11.1",
        "o NOSUCH ::= {&id 1}",
        "o: information object class 'NOSUCH' is referenced but never defined",
    ),
    *(
        ("11.2", _KNM + body, "object a is defined in terms of itself (X.681 11.2)")
        for body in ("a KLS ::= b\nb KLS ::= a", "a KLS ::= {&n 1, &o a}")
    ),
    ("11.3", _KNM + "a KLS ::= {&n 1}\nb KLS ::= a\nv INTEGER ::= b.&n", None),
    ("11.3", _KNM + "b KLS ::= nosuch", "b: 'nosuch' is not an information object"),
    ("11.3", _KNM + "five INTEGER ::= 5\nb KLS ::= five", "b: 'five' is not an information object"),
    (
        "11.4",
        "KLS ::= CLASS { &n INTEGER } WITH SYNTAX { N &n }\no KLS ::= {&n 1}",
        "does not match the WITH SYNTAX of its class: expected 'N' (X.681 11.4/11.6)",
    ),
    ("11.4", _KNM + "o KLS ::= {N 1}", "expected fieldreference, found 'N'"),
    ("11.5", _KNM + "o KLS ::= {&m 1, &n 2}", None),
    ("11.5", _KNM + "o KLS ::= {&m 1}", "o: &n is not set, and every object of KLS has one"),
    ("11.5", _KNM + "o KLS ::= {&n 1, &n 2}", "&n is set twice"),
    ("11.5", _KNM + "o KLS ::= {&n 1, &x 2}", "&x is no field of the class"),
    ("11.5", _KNM + "o KLS ::= {&n 1 &m 2}", "expected '}', found '&m'"),
    ("11.5", _KNM + "o KLS ::= {&n 1", "unterminated {"),
    (
        "11.2",
        "KLS ::= CLASS { &n INTEGER, &o KLS DEFAULT one }\none KLS ::= {&n 1}",
        "object one is defined in terms of itself (X.681 11.2)",
    ),
    # by way of a value, of another object, of a set it is in, and of the DEFAULT of a component of its value's type
    (
        "11.2",
        "KLS ::= CLASS { &n INTEGER, &m INTEGER }\na KLS ::= {&n v, &m 5}\nv INTEGER ::= a.&m",
        "value 'v' is defined in terms of itself (X.680 16.2)",
    ),
    (
        "11.2",
        "KLS ::= CLASS { &n INTEGER, &m INTEGER }\na KLS ::= {&n b.&m, &m 5}\nb KLS ::= {&n a.&m, &m 6}",
        "object a is defined in terms of itself (X.681 11.2)",
    ),
    (
        "11.2",
        _KNM + "S KLS ::= {o}\no KLS ::= {&n 1, &O {S}}",
        "object o is defined in terms of itself (X.681 11.2)",
    ),
    (
        "11.2",
        _OWN % ("o KLV ::= {&v {a 1}}", "T DEFAULT o.&v"),
        "T.b: the DEFAULT is defined in terms of itself (X.680 3.8.61)",
    ),
    ("11.7", _KNM + "o KLS ::= {&n 1, &o 5}", "expected an information object, found '5'"),
    # a value of a type is read once that type is there, whichever is written first
    (
        "11.7",
        _OWN % ("o KLV ::= {&v {a 1}}", "T OPTIONAL") + "\nU ::= SEQUENCE { t T DEFAULT o.&v }",
        None,
    ),
    # an object is held to its types however it is reached, each of a set's among them
    *(
        ("11.7", f"{_KLT}KLS ::= CLASS {{ &l KLT OPTIONAL, &L KLT OPTIONAL }}\n{body}", words)
        for body, words in (
            ("o KLS ::= {&l {&T Nosuch}}", "type 'Nosuch' is referenced but never assigned"),
            ("o KLS ::= {&L {{&T NULL} | {&T Nosuch}}}", "type 'Nosuch' is referenced but never"),
            (
                "S KLT ::= {{&T NULL} | {&T Nosuch}}",
                "type 'Nosuch' is referenced but never assigned",
            ),
            (
                "S KLT ::= {{&T NULL} | {&T SEQUENCE {a NULL, a NULL}}}",
                "S.2.&T: 'a' names two components",
            ),
        )
    ),
    # the value of a variable-type field is of the type beside it, and does not say its type
    (
        "11.8",
        "KLS ::= CLASS { &T, &v &T }\no KLS ::= {&T INTEGER, &v INTEGER : 5}",
        "o.&v: `Type : Value` is a value of an open type, not of INTEGER",
    ),
    (
        "11.8",
        "KLS ::= CLASS { &T, &v &T }\no KLS ::= {&T INTEGER, &v TRUE}",
        "o.&v: a BOOLEAN value is not a value of",
    ),
    (
        "11.8",
        "KLS ::= CLASS { &T OPTIONAL, &v &T OPTIONAL }\no KLS ::= {&v 5}",
        "o.&v: it is set, and &T, which has its type, is not (X.681 11.8)",
    ),
    (
        "11.8",
        _KLT + "KLS ::= CLASS { &o KLT OPTIONAL, &v &o.&T OPTIONAL }\no KLS ::= {&v 5}",
        "o.&v: it is set, and &o.&T, which has its type, is not (X.681 11.8)",
    ),
    (
        "11.9",
        "KLS ::= CLASS { &T OPTIONAL, &Vs &T OPTIONAL }\no KLS ::= {&Vs {5}}",
        "o.&Vs: it is set, and &T, which has its type, is not (X.681 11.9)",
    ),
    (
        "11.9",
        "KLS ::= CLASS { &T, &Vs &T }\no KLS ::= {&T INTEGER, &Vs {TRUE}}",
        "o.&Vs: constraint (TRUE): a BOOLEAN value is not a value of INTEGER",
    ),
    (
        "12.1",
        "S NOSUCH ::= {...}",
        "S: information object class 'NOSUCH' is referenced but never defined",
    ),
    *(
        ("12.2", _KNM + body, "object set S is defined in terms of itself (X.681 12.2)")
        for body in (
            "S KLS ::= {S}",
            "S KLS ::= {R}\nR KLS ::= {{&n 1} | S}",
            "S KLS ::= {{&n 1, &O {S}}}",
        )
    ),
    # a set of the values of a type, which a table constraint in that type names: its class leads back to it
    ("12.2", _OWN % ("S KLV ::= {{&v {a 1}}}", "KLV.&v ({S}) OPTIONAL"), f"S.1.&v: {_THEIRS}"),
    (
        "12.2",
        "U ::= SEQUENCE { u KLV.&v ({S}) }\n"
        + _OWN % ("S KLV ::= {{&v {a 1}}}", "KLV.&v ({S}) OPTIONAL"),
        "object set S is defined in terms of itself (X.681 12.2)",
    ),
    (
        "12.2",
        "KLS ::= CLASS { &id INTEGER UNIQUE, &T, &v T }\nS KLS ::= {o | p}\n"
        "o KLS ::= {&id 1, &T INTEGER, &v {i 1}}\np KLS ::= {&id 2, &T T, &v {i 2, t T : {i 1}}}\n"
        "T ::= SEQUENCE { i KLS.&id ({S}), t KLS.&T ({S}{@i}) OPTIONAL }",
        f"o.&v: {_THEIRS}",
    ),
    ("12.3", _KNM + "S KLS ::= {}", "an object set has an object, or `...`"),
    (
        "12.3",
        _KNM + "S KLS ::= {...}\nR KLS ::= {..., {&n 1}}\nQ KLS ::= {{&n 1}, ..., {&n 2} | {&n 3}}",
        None,
    ),
    ("12.3", _KNM + "S KLS ::= {{&n 1}, ..., {&n 2}, ...}", "expected '}', found ','"),
    ("12.3", _KNM + "S KLS ::= {{&n 1}, {&n 2}}", "expected '...', found '{'"),
    ("12.3", _KNM + "S KLS ::= {{&n 1}}\nR KLS ::= S", "expected '{', found 'S'"),
    (
        "12.4",
        _KNM
        + "a KLS ::= {&n 1}\nS KLS ::= {((a | {&n 2}) EXCEPT a) ^ {&n 2} UNION a INTERSECTION a}",
        None,
    ),
    (
        "12.4",
        _KNM + "a KLS ::= {&n 1}\nS KLS ::= {ALL EXCEPT a}",
        "ALL EXCEPT is of values, not of objects",
    ),
    ("12.10", _KNM + "S KLS ::= {Nosuch}", "S: 'Nosuch' is not an information object set"),
    (
        "12.10",
        _KNM + "KLT ::= CLASS { &n INTEGER }\no KLT ::= {&n 1}\nS KLS ::= {o}",
        "S: o is an object of KLT, not of KLS (X.681 12.10)",
    ),
    # and a set that has no object, nor will have one
    (
        "12.10",
        _KNM + "KLT ::= CLASS { &l KLS OPTIONAL }\nBare KLT ::= {{}}\nS KLT ::= {Bare.&l}",
        "S: Bare.&l is an object set of KLS, not of KLT (X.681 12.10)",
    ),
    # an object that is written in place says no less than one with a name: all of it is held to its class, whichever of
    # its fields the type around it takes
    *(
        ("11.4", _KID + body % "&id 1, &T Gone", "type 'Gone' is referenced but never assigned")
        for body in (
            "U ::= SEQUENCE { b KID.&id ({ {%s} }) }",
            "U ::= INTEGER (KID.&id ({ {%s} }))",
            "U ::= SEQUENCE OF KID.&id ({ {&id 2, &T NULL} | {%s}, ... })",
            "P {X} ::= SEQUENCE { a X, b KID.&id ({ {%s} }) }\nU ::= P {INTEGER}",
            "P {KID : X} ::= SEQUENCE { b KID.&id ({X}) }\nU ::= P { { {%s} } }",
            "P {KID : x} ::= SEQUENCE { b INTEGER (x.&id) }\nU ::= P { {%s} }",
            "U ::= SEQUENCE { b KID.&id ({ {&id 2, &T SEQUENCE { c KID.&id ({ {%s} }) }} }) }",
            "KLS ::= CLASS { &o KID }\nU ::= SEQUENCE { b INTEGER (KLS.&o.&id ({ {&o {%s}} })) }",
        )
    ),
    (
        "11.4",
        _KID + "U ::= SEQUENCE { b KID.&id ({ {&id 1, &T INTEGER, &v TRUE} }) }",
        "KID.1.&v: a BOOLEAN value is not a",
    ),
    ("11.4", _KID + "U ::= SEQUENCE { b KID.&id ({ {&id 1, &T INTEGER, &v 5} }) }", None),
    ("11.4", _KID + "U ::= SEQUENCE { b KID.&id ({ {&id 1, &T U} }) OPTIONAL }", None),
)

_ROWS = "KLS ::= CLASS { &id INTEGER UNIQUE, &T, &v &T OPTIONAL, &Vs &T OPTIONAL, &o KLT OPTIONAL, &O KLT OPTIONAL }\n"
_IN_SEQUENCE = _KLT + "A ::= SEQUENCE { a INTEGER, b KLT.&T%s }"

_ONE_AND = "one INTEGER ::= 1\n"

#: The types and the values of a class's fields (14).
FIELDS = (
    # which may be one that contains itself (X.680 3.8.61)
    (
        "14.1",
        "KLS ::= CLASS { &v SEQUENCE { a INTEGER, next KLS.&v OPTIONAL } }\no KLS ::= { &v { a 1, next { a 2 } } }\n"
        "T ::= SEQUENCE { t KLS.&v ({{&v {a 1}}}) }",
        None,
    ),
    # a name of the type is one of the field to a table's column, and of the CHOICE that the field has to a selection
    *(
        (
            "14.1",
            "KLS ::= CLASS { &c CHOICE { a NULL, b INTEGER } UNIQUE, &T }\nS KLS ::= { {&c a : NULL, &T NULL} }\n"
            f"{names}T ::= SEQUENCE {{ i {last}, v KLS.&T ({{S}}{{@i}}) }}\nU ::= b < {last}",
            None,
        )
        for names, last in (
            ("A ::= KLS.&c ({S})\n", "A"),
            ("A ::= KLS.&c ({S})\nB ::= A\n", "B"),
        )
    ),
    # X.208's ANY, no value of which is told from another
    (
        "14.1",
        "KLS ::= CLASS { &id INTEGER UNIQUE, &v ANY }\nS KLS ::= {{ &id 1, &v INTEGER : 5 }}\n"
        "T ::= SEQUENCE { i KLS.&id ({S}), v KLS.&v ({S}{@i}) }",
        None,
    ),
    ("14.1", "KLS ::= CLASS { &n INTEGER }\nT ::= KLS.&m", "T: KLS has no field '&m'"),
    (
        "14.1",
        _KLT + "KLS ::= CLASS { &o KLT, &O KLT }\nU ::= SEQUENCE { a KLS.&o.&T, b KLS.&O.&T }",
        None,
    ),
    (
        "14.2 a",
        _KLT + "KLS ::= CLASS { &v KLT.&T }",
        "the type of &v holds the open type of a class's field",
    ),
    (
        "14.2 a",
        _KLT + "A ::= SEQUENCE { t KLT.&T }\nKLS ::= CLASS { &Vs A }",
        "the type of &Vs holds the open type of a class's field",
    ),
    *(
        (
            "14.2 a",
            f"{_KLT}KLS ::= CLASS {{ &v {of} }}\nA ::= CHOICE {{ a INTEGER, b SEQUENCE OF B }}\n"
            f"B ::= SEQUENCE {{ a [0] A OPTIONAL, b [1] {held} }}",
            words,
        )
        for of, held, words in (
            ("SEQUENCE OF KLT.&T", "INTEGER", "holds the open type of a class's field"),
            ("OCTET STRING (CONTAINING KLT.&T)", "INTEGER", "holds the open type of a class's"),
            ("A", "KLT.&T", "holds the open type of a class's field (X.681 14.2 a)"),
            ("SET OF B", "KLT.&T", "holds the open type of a class's field (X.681 14.2 a)"),
            ("A", "INTEGER", None),
        )
    ),
    (  # and so behind a type that is built before the class is read
        "14.2 a",
        _KLT + "B ::= SEQUENCE { x KLT.&T, a [0] A OPTIONAL }\nA ::= SEQUENCE { b B }\n"
        "KLS ::= CLASS { &v A }",
        "class KLS: the type of &v holds the open type of a class's field (X.681 14.2 a)",
    ),
    # an open type has no tag to tell it by
    ("14.2 b", _KLT + "A ::= CHOICE { a KLT.&T, b INTEGER }", f"'a' {_NO_TAG} 'b'"),
    ("14.2 b", _KLT + "A ::= CHOICE { a KLT.&T, ... }", f"'a' {_NO_TAG} what a later version adds"),
    ("14.2 b", _KLT + "A ::= CHOICE { a KLT.&T }", None),
    ("14.2 b", _KLT + "A ::= CHOICE { a [0] KLT.&T, b INTEGER, ... }", None),
    ("14.2 b", _KLT + "A ::= SET { a INTEGER, b KLT.&T }", f"'b' {_NO_TAG} 'a'"),
    ("14.2 b", _KLT + "A ::= SET { b KLT.&T }", None),
    ("14.2 b", _KLT + "A ::= SEQUENCE { a INTEGER OPTIONAL, b KLT.&T }", f"'b' {_NO_TAG} 'a'"),
    ("14.2 b", _KLT + "A ::= SEQUENCE { a KLT.&T OPTIONAL, b INTEGER }", f"'a' {_NO_TAG} 'b'"),
    ("14.2 b", _IN_SEQUENCE % "", None),
    ("14.2 b", _IN_SEQUENCE % " OPTIONAL", None),
    ("14.2 b", _IN_SEQUENCE % ", ...", None),
    ("14.2 b", _IN_SEQUENCE % " OPTIONAL, ...", f"'b' {_NO_TAG} what a later version adds"),
    ("14.2 c", _KLT + "A ::= [0] IMPLICIT KLT.&T", "IMPLICIT cannot tag a CHOICE or an open type"),
    ("14.2 c", _KLT + "A ::= [0] EXPLICIT KLT.&T\nB ::= [0] KLT.&T", None),
    # a constraint that could be a value of the field's type is the table constraint it could be
    (
        "14.3",
        "KLS ::= CLASS { &s SEQUENCE OF INTEGER }\no KLS ::= {&s {1}}\nS KLS ::= {o}\nT ::= SEQUENCE { f KLS.&s ({S}) }",
        None,
    ),
    *(
        (
            "14.3",
            _ONE_AND + f"KLS ::= CLASS {{ &s {of} }}\nT ::= SEQUENCE {{ f KLS.&s ({value}) }}",
            None,
        )
        for of, value in (
            ("SEQUENCE OF INTEGER", "{1, 2}"),
            ("SEQUENCE OF INTEGER", "{}"),
            ("SEQUENCE OF INTEGER", "{one} | {2}"),
            ("SEQUENCE OF SEQUENCE OF INTEGER", "{{1}, {2}}"),
        )
    ),
    # and its set is of the class whose field it constrains (X.682 10.4)
    *(
        (
            "14.3",
            f"{_KLN}KLO ::= CLASS {{ &n INTEGER }}\nS KLO ::= {{ {{&n 1}} }}\nT ::= SEQUENCE {{ f KLN.&n ({{{of}}}) }}",
            words,
        )
        for of, words in (
            ("S", "S is an object set of KLO, not of KLN (X.682 10.4)"),
            ("S | {&n 2}", "S is an object set of KLO, not of KLN (X.681 12.10)"),
            ("{&n 2}", None),
        )
    ),
    (
        "14.3",
        _KLT + "T ::= SEQUENCE { f KLT.&T ({}) }",
        "T.f: an open type takes a type as its constraint, and no value (X.680 51.1, 51.6)",
    ),
    # a table constraint is said of a class's field, and the type a set gives is none (X.682 10.1)
    *(
        (
            "14.3",
            f"KLS ::= CLASS {{ &n INTEGER, &T }}\nS KLS ::= {{ {{&n 1, &T NULL}} }}\nT ::= SEQUENCE {{ a S.{field}{of} }}",
            words,
        )
        for field, of, words in (
            ("&n", "", None),
            (
                "&n",
                " ({S})",
                "T.a: a table constraint is one on a field of a class, and S is an object set",
            ),
            (
                "&T",
                " ({S})",
                "T.a: a table constraint is one on a field of a class, and S is an object set",
            ),
        )
    ),
    ("14.4", _KLT + _ROWS + "U ::= SEQUENCE { a KLS.&v, b KLS.&Vs }", None),
    (
        "14.4",
        _KLT + _ROWS + "U ::= [0] IMPLICIT KLS.&v",
        "IMPLICIT cannot tag a CHOICE or an open type",
    ),
    (
        "14.5",
        _KLT + _ROWS + "U ::= KLS.&o",
        "U: KLS.&o is an object field, and the type of a field is",
    ),
    (
        "14.5",
        _KLT + _ROWS + "U ::= KLS.&O",
        "U: KLS.&O is an object set field, and the type of a field is",
    ),
    ("14.6", _KLT + "T ::= KLT.&T\nv T ::= INTEGER : 5", None),
    ("14.6", _KLT + "T ::= KLT.&T\nv T ::= 5", "v: an INTEGER value is not a value of KLT&T"),
    (
        "14.6",
        _KLT + "v KLT.&T ::= '01'B",
        "v: a bstring or hstring is not a value of KLT&T, which is `Type : Value` (X.681 14.6)",
    ),
    ("14.6", _KLT + "v KLT.&T ::= OBJECT IDENTIFIER : {1 2 3}", None),
    # a SET's value has its components in the order of their tags, and none that has the value of its DEFAULT
    (
        "14.6",
        _KLT
        + "T ::= SEQUENCE { a [0] KLT.&T DEFAULT SET { w [APPLICATION 4] NULL, x [2] INTEGER DEFAULT 5, "
        "y [1] BOOLEAN, z CHOICE { p [5] NULL, q [0] NULL } } : { x 5, y TRUE, w NULL, z q : NULL } }",
        None,
    ),
    (
        "14.6",
        _KLT
        + "T ::= SEQUENCE { a [0] KLT.&T DEFAULT SEQUENCE { l SET OF INTEGER DEFAULT { 2, 1 }, "
        "m INTEGER DEFAULT 5 } : { l { 1, 2 }, m 7 } }",
        None,
    ),
    (
        "14.6",
        _KLN + "T ::= KLN.&n\nv T ::= INTEGER : 5",
        "`Type : Value` is a value of an open type, not of INTEGER",
    ),
)

#: A class with a field of every kind, an object that sets them all, one that sets none, and sets of them.
_HAS = "HAS ::= CLASS { &T OPTIONAL, &v &T OPTIONAL, &Vs &T OPTIONAL }\n"
_ALL = (
    "ALL-KINDS ::= CLASS { &T OPTIONAL, &f INTEGER OPTIONAL, &v &T OPTIONAL, &Fs INTEGER OPTIONAL, &Vs &T OPTIONAL,"
    " &o SMALL OPTIONAL, &Os SMALL OPTIONAL }\n"
    "SMALL ::= CLASS { &n INTEGER, &m INTEGER OPTIONAL }\n"
    'full ALL-KINDS ::= { &T IA5String, &f 1, &v "abc", &Fs {1 | 2}, &Vs {"d" | "e"}, &o {&n 5},'
    " &Os {{&n 6} | {&n 7, &m 8}} }\n"
    "none ALL-KINDS ::= {}\n"
    "Full ALL-KINDS ::= { full }\nNone ALL-KINDS ::= { none }\n"
    "Later ALL-KINDS ::= { none, ... }\nBoth ALL-KINDS ::= { full | none }\n"
)

#: Information from objects (15), Table 1 row by row and then the rules after it.
FROM_OBJECTS = tuple(
    (clause, _ALL + body, words)
    for clause, body, words in (
        ("15.5", "v INTEGER ::= full.&f", None),
        ("15.5", "v IA5String ::= full.&v", None),
        ("15.5", "V INTEGER ::= {full.&Fs}\nT ::= full.&Fs", None),
        (
            "15.5",
            "V IA5String ::= {full.&Vs}",
            "full.&Vs: a variable-type value set field of an object gives nothing",
        ),
        ("15.5", "U ::= full.&T", None),
        # one type by two names, each of which is said where it is meant
        *(
            (
                "15.5",
                f"one ALL-KINDS ::= {{&T {kind}}}\ntwo ALL-KINDS ::= one\n"
                f"U ::= {first}\nW ::= b < two.&T",
                f"W: {said}",
            )
            for kind, first, said in (
                ("CHOICE { a NULL }", "a < one.&T", "two.&T has no alternative 'b'"),
                (
                    "SEQUENCE { a NULL }",
                    "SEQUENCE { COMPONENTS OF one.&T }",
                    "b < two.&T needs a CHOICE type",
                ),
            )
        ),
        ("15.5", "U ::= INTEGER (0..7, ... ! full.&T : 5)", None),
        ("15.5", "s SMALL ::= full.&o\nv INTEGER ::= s.&n\nw INTEGER ::= full.&o.&n", None),
        ("15.5", "S SMALL ::= {full.&Os}\nV INTEGER ::= {S.&n}\nW INTEGER ::= {full.&Os.&n}", None),
        ("15.5", "V INTEGER ::= {Full.&f}\nT ::= Full.&f", None),
        (
            "15.5",
            "V IA5String ::= {Full.&v}",
            "Full.&v: a variable-type value field of a set gives nothing",
        ),
        ("15.5", "V INTEGER ::= {Full.&Fs}\nT ::= Full.&Fs", None),
        (
            "15.5",
            "V IA5String ::= {Full.&Vs}",
            "Full.&Vs: a variable-type value set field of a set gives nothing",
        ),
        ("15.5", "U ::= Full.&T", "U: Full.&T: a type field of a set gives nothing"),
        ("15.5", "S SMALL ::= {Full.&o}\nV INTEGER ::= {S.&n}", None),
        ("15.5", "S SMALL ::= {Full.&Os}\nV INTEGER ::= {S.&n}", None),
        # one thing where another is needed
        (
            "15.5",
            "v INTEGER ::= full.&Os.&n",
            "full.&Os.&n is a value set, and a value is needed here",
        ),
        ("15.5", "s SMALL ::= full.&Os", "s: full.&Os is an object set, not an object"),
        # a set of objects on the way gives a set, and so where the last link is one object
        *(
            (
                "15.5",
                "LINKED ::= CLASS { &Of ALL-KINDS }\none LINKED ::= { &Of {full} }\n" + body,
                words,
            )
            for body, words in (
                ("V INTEGER ::= {one.&Of.&o.&n}", None),
                (
                    "v INTEGER ::= one.&Of.&o.&n",
                    "one.&Of.&o.&n is a value set, and a value is needed",
                ),
            )
        ),
        (
            "15.4",
            "V INTEGER ::= {full.&f.&n}",
            "&f is not an object or object set field of ALL-KINDS",
        ),
        (
            "15.4",
            "V INTEGER ::= {full.&T.&n}",
            "&T is not an object or object set field of ALL-KINDS",
        ),
        ("15.4", "v INTEGER ::= full.&nosuch", "ALL-KINDS has no field '&nosuch'"),
        (
            "15.6",
            "v BOOLEAN ::= full.&f",
            "full.&f is a value of INTEGER, which is none of BOOLEAN",
        ),
        ("15.6", "V BOOLEAN ::= {full.&Fs}", "is of type INTEGER, not a subtype of BOOLEAN"),
        *(
            (
                "15.5",
                f"U ::= {use}",
                f"U: full.&v is a value of IA5String, which is none of {of} (X.680 C.6.1)",
            )
            for use, of in (
                ("INTEGER (0..full.&v)", "INTEGER"),
                ("INTEGER (full.&v)", "INTEGER"),
                ("REAL (0..full.&v)", "REAL"),
            )
        ),
        # a REAL that is a value of an object and another one, which no object has or one has
        (
            "15.6",
            "FEW ::= CLASS { &r REAL }\nF FEW ::= {{&r 0} | {&r 1.5}}\nT ::= REAL (0 ^ F.&r)",
            None,
        ),
        (
            "15.6",
            "FEW ::= CLASS { &r REAL }\nF FEW ::= {{&r 0} | {&r 1.5}}\nT ::= REAL (2 ^ F.&r)",
            "permits no value at all (X.680 49)",
        ),
        ("15.6", "x ALL-KINDS ::= full.&o", "x: full.&o is an object of SMALL, not of ALL-KINDS"),
        (
            "15.6",
            "X ALL-KINDS ::= {full.&Os}",
            "X: full.&Os is an object set of SMALL, not of ALL-KINDS",
        ),
        ("15.9", "V INTEGER ::= {Later.&f}", None),
        ("15.10", "V INTEGER ::= {Both.&Fs}\nS SMALL ::= {Both.&Os}", None),
        ("15.12", "S SMALL ::= {None.&o | full.&o}\nV INTEGER ::= {S.&n}", None),
        ("15.12", "S SMALL ::= {None.&o}", None),
        ("15.12", "S SMALL ::= {None.&o, ...}\nU ::= SEQUENCE { n SMALL.&n ({S}) }", None),
        (
            "15.12",
            "S SMALL ::= {None.&o}\nU ::= SEQUENCE { n SMALL.&n ({S}) }",
            "a table constraint's object set is empty",
        ),
        (
            "15.12",
            "U ::= SEQUENCE { n SMALL.&n ({None.&Os}) }",
            "a table constraint's object set is empty",
        ),
        ("15.12", "S SMALL ::= {None.&o}\nV INTEGER ::= {S.&n}", "S.&n: no object has a &n there"),
        ("15.13", "V INTEGER ::= {None.&f}", "None.&f: no object has a &f there"),
        ("15.13", "v INTEGER ::= none.&f", "none.&f: no object has a &f there"),
        ("15.13", "U ::= none.&T", "none.&T: no object has a &T there"),
        ("15.13", "s SMALL ::= none.&o", "none.&o: no object has a &o there"),
        ("15.13", "v INTEGER ::= none.&o.&n", "none.&o.&n: no object has a &n there"),
        ("15.13", "V INTEGER ::= {none.&Fs}", "none.&Fs: no object has a &Fs there"),
        # nor has a link that is not set, for whatever comes after it
        (
            "15.13",
            "LNK ::= CLASS { &o LNK OPTIONAL, &p LNK OPTIONAL }\nend LNK ::= {}\nmore LNK ::= end.&o.&p",
            "end.&o.&p: no object has a &p there",
        ),
        # a set that may gain objects gives what those of now have not, and so where a link leads to it
        ("15.13", "V INTEGER ::= {Later.&f}\nW INTEGER ::= {V | 5}", None),
        ("15.13", "more ALL-KINDS ::= {&Os {...}}\nV INTEGER ::= {more.&Os.&n}", None),
        # nothing sets a field to nothing, where the field may be left out
        ("15.13", "other ALL-KINDS ::= {&f none.&f, &T none.&T, &o none.&o}", None),
        ("15.13", "other ALL-KINDS ::= {&Fs {none.&Fs}}", None),
        (
            "15.13",
            "other ALL-KINDS ::= {&Fs {none.&Fs | 5}}",
            "other.&Fs.contained: none.&Fs: no object has a &Fs there",
        ),
        (
            "15.13",
            "HAS ::= CLASS { &f INTEGER DEFAULT 3 }\nother HAS ::= {&f none.&f}\nv INTEGER ::= other.&f",
            None,
        ),
        (
            "15.13",
            "HAS ::= CLASS { &T DEFAULT INTEGER }\nother HAS ::= {&T none.&T}\nU ::= SEQUENCE { a other.&T (0..5) }",
            None,
        ),
        # and its DEFAULT is not nothing either
        (
            "15.13",
            "HAS ::= CLASS { &f INTEGER DEFAULT none.&f }",
            "HAS.&f: none.&f: no object has a &f there",
        ),
        (
            "15.13",
            "HAS ::= CLASS { &T DEFAULT none.&T }\nother HAS ::= {}\nU ::= SEQUENCE { a other.&T }",
            "other.&T: none.&T: no object has a &T there",
        ),
        (
            "15.13",
            "HAS ::= CLASS { &f INTEGER }\nother HAS ::= {&f none.&f}",
            "other.&f: none.&f: no object has a &f",
        ),
        # it is so of a value whose type another field has, and of that type
        ("15.13", _HAS + "a HAS ::= {}\nb HAS ::= {&T a.&T, &v a.&v}", None),
        ("15.13", _HAS + "a HAS ::= {&T NULL}\nb HAS ::= {&T a.&T, &v a.&v}", None),
        ("15.13", _HAS + "b HAS ::= {&T INTEGER, &Vs {None.&f}}", None),
        ("15.13", _HAS + "b HAS ::= {&Vs {None.&f}}", None),
        (
            "15.13",
            _HAS + "a HAS ::= {&T NULL, &v NULL}\nb HAS ::= {&v a.&v}",
            "b.&v: it is set, and &T, which has its type, is not (X.681 11.8)",
        ),
        (
            "15.13",
            _HAS + "b HAS ::= {&Vs {Later.&f}}",
            "b.&Vs: it is set, and &T, which has its type, is not (X.681 11.9)",
        ),
        (
            "15.13",
            "HAS ::= CLASS { &T, &v &T }\nb HAS ::= {&T INTEGER, &v none.&f}",
            "b.&v: none.&f: no object has a &f there",
        ),
    )
)

#: The two classes every module has, and the type of an instance of the first (Annexes A to C).
INSTANCES = (
    (
        "A.2",
        "KLS ::= TYPE-IDENTIFIER\no KLS ::= {BIT STRING IDENTIFIED BY {1 2 3}}\nB ::= INSTANCE OF KLS",
        None,
    ),
    (
        "B.2",
        "Pdu ::= INTEGER\ns ABSTRACT-SYNTAX ::= { Pdu IDENTIFIED BY {1 2 5} HAS PROPERTY {handles-invalid-encodings} }",
        None,
    ),
    (
        "B.2",
        "Pdu ::= INTEGER\ns ABSTRACT-SYNTAX ::= { Pdu HAS PROPERTY {} IDENTIFIED BY {1 2 5} }",
        "expected 'IDENTIFIED'",
    ),
    ("C.1", "KLS ::= TYPE-IDENTIFIER\nKLT ::= KLS\nT ::= INSTANCE OF KLT", None),
    (
        "C.1",
        "KLS ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type }\nT ::= INSTANCE OF KLS",
        "INSTANCE OF is of a class that is TYPE-IDENTIFIER, and KLS is another one",
    ),
    (
        "C.8",
        "KLS ::= TYPE-IDENTIFIER\nT ::= INSTANCE OF KLS\nv T ::= {type-id {1 2 3}, value INTEGER : 5}",
        None,
    ),
    (
        "C.10",
        "KLS ::= TYPE-IDENTIFIER\nS KLS ::= {{NULL IDENTIFIED BY {1 2}}}\nT ::= INSTANCE OF KLS ({S})",
        None,
    ),
    (
        "C.10",
        "KLS ::= TYPE-IDENTIFIER\nS KLS ::= {...}\nT ::= INSTANCE OF KLS ({S}{@x})",
        "INSTANCE OF takes a simple table constraint",
    ),
)

_SERVICE = (
    "SERVICE ::= CLASS { &Asks OPTIONAL, &Answers OPTIONAL, &Faults FAULT OPTIONAL, &Follows SERVICE OPTIONAL,"
    " &answered BOOLEAN DEFAULT TRUE, &number INTEGER UNIQUE }"
)
_SERVICE_SYNTAX = (
    " WITH SYNTAX { [ASKS &Asks] [ANSWERS &Answers] [IS ANSWERED &answered] [FAULTS &Faults] [FOLLOWS &Follows]"
    " NUMBER &number }\n"
)
_FAULT = "FAULT ::= CLASS { &Detail OPTIONAL, &number INTEGER UNIQUE }"
_FAULT_SYNTAX = " WITH SYNTAX { [DETAIL &Detail] NUMBER &number }\n"
_GRID = "Grid ::= SEQUENCE OF SEQUENCE OF INTEGER\n"
_WRITTEN = _SERVICE + _SERVICE_SYNTAX + _FAULT + _FAULT_SYNTAX + _GRID
_TURN = "turn SERVICE ::= { ASKS Grid ANSWERS Grid FAULTS {singular} NUMBER 7 }\nsingular FAULT ::= { NUMBER 1 }\n"
_MINE = """Mine SERVICE ::= { first | second }
first SERVICE ::= { ASKS INTEGER FAULTS { { DETAIL INTEGER NUMBER 1000 } | { NUMBER 1001 } } NUMBER 1 }
second SERVICE ::= { ASKS IA5String ANSWERS BOOLEAN FAULTS { { NUMBER 1002 } | { DETAIL IA5String NUMBER 1003 } } NUMBER 2 }
"""
_SAMPLE = """SAMPLE ::= CLASS { &T OPTIONAL, &fixed INTEGER OPTIONAL, &varying &T OPTIONAL, &Fixed INTEGER OPTIONAL,
  &Varying &T OPTIONAL, &link SMALL OPTIONAL, &Links SMALL OPTIONAL }
WITH SYNTAX { [OF-TYPE &T] [FIXED &fixed] [VARYING &varying] [FIXED-SET &Fixed] [VARYING-SET &Varying] [LINK &link]
  [LINKS &Links] }
SMALL ::= CLASS { &value INTEGER } WITH SYNTAX { &value }
p SAMPLE ::= { FIXED 123 FIXED-SET {1|2|3} LINK {1} LINKS {{2}|{3}} }
q SAMPLE ::= { OF-TYPE IA5String FIXED 456 VARYING "abc" VARYING-SET { "d" | "e" | "f" } }
Samples SAMPLE ::= { p | q | { OF-TYPE INTEGER FIXED 789 VARYING-SET {4|5|6} } }
"""

#: The standard's worked examples (9.16, 10.13, 11.10, 11.11, 14.13, 15.14 and Annex D), under names of our own.
EXAMPLES = (
    ("9.16", _SERVICE + "\n" + _FAULT, None),
    ("10.13", _WRITTEN, None),
    (
        "11.10",
        _SERVICE + "\n" + _FAULT + "\n" + _GRID
        + "turn SERVICE ::= { &Asks Grid, &Answers Grid, &Faults {singular}, &number 7 }\nsingular FAULT ::= { &number 1 }",
        None,
    ),
    ("11.11", _WRITTEN + _TURN, None),
    ("14.13", _WRITTEN + "T ::= SERVICE.&number\nv T ::= 7", None),
    ("14.13", _WRITTEN + "T ::= SERVICE.&Asks\nv T ::= Grid : {{1, 0}, {0, 1}}", None),
    ("14.13", _WRITTEN + "T ::= SERVICE.&Follows.&Follows.&Faults.&number\nv T ::= 1", None),
    (
        "14.13",
        _WRITTEN + 'h UniversalString ::= "h"\nk UniversalString ::= "k"\nT ::= SERVICE.&Follows.&Asks\n'
        'v T ::= UniversalString : {h, " and ", k}',
        None,
    ),
    ("15.14", _WRITTEN + _TURN + "v INTEGER ::= turn.&number\nT ::= turn.&Asks", None),
    ("15.14", _WRITTEN + _TURN + "V INTEGER ::= { turn.&Faults.&number }\nT ::= turn.&Faults.&number", None),
    (
        "15.14",
        _WRITTEN + _TURN + "Fs FAULT ::= { turn.&Faults }\n"
        "T ::= SEQUENCE { n FAULT.&number ({Fs}), d FAULT.&Detail ({Fs}{@n}) OPTIONAL }",
        None,
    ),
    (
        "D.1",
        _WRITTEN + _MINE + "Fs FAULT ::= { Mine.&Faults }\nNs INTEGER ::= { Mine.&Faults.&number }\n"
        "T ::= SEQUENCE { n FAULT.&number ({Fs}), d FAULT.&Detail ({Fs}{@n}) OPTIONAL }",
        None,
    ),
    (
        "D.2",
        _SAMPLE + "T ::= SEQUENCE { a SAMPLE.&T, b SAMPLE.&fixed, c SAMPLE.&varying, d SAMPLE.&Fixed, e SAMPLE.&Varying }\n"
        "v T ::= { a BOOLEAN : TRUE, b 123, c IA5String : \"abcdef\", d 456, e BIT STRING : '0101010101'B }",
        None,
    ),
    (
        "D.3",
        _SAMPLE + "v INTEGER ::= p.&fixed\nw IA5String ::= q.&varying\nV INTEGER ::= { p.&Fixed }\nU ::= q.&T\n"
        "o SMALL ::= p.&link\nx INTEGER ::= o.&value\nO SMALL ::= { p.&Links }\nW INTEGER ::= {O.&value}",
        None,
    ),
    (
        "D.3",
        _SAMPLE + "V INTEGER ::= { Samples.&fixed }\nW INTEGER ::= { Samples.&Fixed }\nO SMALL ::= { Samples.&link }\n"
        "P SMALL ::= { Samples.&Links }",
        None,
    ),
)  # fmt: skip

#: A type's name may have no lower-case letter either (X.680 12.2), so what a name in capitals governs is of a type or
#: of a class by what the name is, which may come after it.
CAPITALS = (
    (
        "X.680 12.2",
        "v SEQ ::= {a 1}\nSEQ ::= SEQUENCE { a INTEGER }\nT ::= SEQUENCE { s SEQ DEFAULT v }",
        None,
    ),
    ("X.680 12.2", "SEQ ::= SEQUENCE { a INTEGER }\nv SEQ ::= {a 1}", None),
    (
        "X.680 12.2",
        "v SEQ ::= {b 1}\nSEQ ::= SEQUENCE { a INTEGER }",
        "v: SEQ has no component 'b'",
    ),
    ("X.680 12.2", "v COL ::= red\nCOL ::= ENUMERATED { red, green }", None),
    ("X.680 12.2", "Few COL ::= { red | green }\nCOL ::= ENUMERATED { red, green, blue }", None),
    (
        "X.680 12.2",
        "Few NUM ::= { one, ..., two }\none NUM ::= 1\ntwo NUM ::= 2\nNUM ::= INTEGER",
        None,
    ),
    (
        "X.680 12.2",
        "KLS ::= CLASS { &id NUM UNIQUE, &d COL DEFAULT red, &Ds COL DEFAULT {red | blue}, &c CHO DEFAULT a : 5 }\n"
        "COL ::= ENUMERATED { red, green, blue }\nNUM ::= INTEGER\nCHO ::= CHOICE { a INTEGER, b NULL }\n"
        "o KLS ::= { &id 1 }\nS KLS ::= { o | {&id 2, &d green, &Ds {green}, &c b : NULL} }",
        None,
    ),
    (
        "X.680 12.2",
        "KLS ::= KLT\nKLT ::= CLASS { &n INTEGER }\no KLS ::= { &n 5 }\nS KLT ::= { o }",
        None,
    ),
    ("X.680 12.2", "NUN ::= NUM\nNUM ::= INTEGER (0..7)\nv NUN ::= 5\nT ::= NUN (1..3)", None),
    (
        "X.680 12.2",
        "Few {NUM : n} NUM ::= { n | seven }\nseven NUM ::= 7\nNUM ::= INTEGER\nT ::= Few {5}",
        None,
    ),
    ("X.680 12.2", "Few {NUM, NUM : n} NUM ::= { n | 7 }\nT ::= Few {INTEGER, 5}", None),
    (
        "X.680 12.2",
        "KLS ::= CLASS { &Few NUM DEFAULT {1 | 2} }\nNUM ::= INTEGER\nS KLS ::= {{}}",
        None,
    ),
    (
        "X.680 12.2",
        "KLS ::= CLASS { &c COL DEFAULT }\nCOL ::= INTEGER",
        "expected an information object, found '}'",
    ),
    (
        "X.680 12.2",
        "KLN ::= CLASS { &n INTEGER }\nx KLN ::= { &n 5 }\nv NUM ::= x.&n\nNUM ::= INTEGER\nT ::= INTEGER (0..v)",
        None,
    ),
    # `Type : Value` where an object would do, but for its colon
    (
        "14.6",
        "KLT ::= CLASS { &T }\na KLT ::= {&T INTEGER}\nv OPEN ::= a.&T : 5\nOPEN ::= KLT.&T",
        None,
    ),
    (
        "14.6",
        "KLT ::= CLASS { &T }\na KLT ::= {&T INTEGER}\nv KLT ::= a.&T : 5",
        "expected an assignment, found ':'",
    ),
    ("X.680 12.2", "AAA ::= BBB\nBBB ::= AAA", "is defined only as a reference to itself"),
)

#: Notation the standard forbids and the front end takes.
TOLERATED = (
    # RFC 5958 has `{...}` of one class where a set of another is due, no erratum corrects it, and CMS's key packages
    # need its module. A set that has no object and may be given some says nothing its class could contradict.
    (
        "12.10",
        _KLN
        + "KLS ::= CLASS { &n INTEGER }\nNone KLN ::= {...}\nS KLS ::= { None }\nR KLS ::= { None, ... }",
    ),
    # An object set may be reached from the type of one of its own objects: RFC 5652's content types hold content of
    # any of them. Every object has then a definition that ends, and no reference to an object or a set is circular.
    (
        "12.2",
        "KLS ::= CLASS { &n INTEGER UNIQUE, &T }\nS KLS ::= {{&n 1, &T T} | {&n 2, &T NULL}}\n"
        "T ::= SEQUENCE { n KLS.&n ({S}), t KLS.&T ({S}{@n}) }",
    ),
    # and so may an object from its own type
    (
        "11.2",
        _KLT + "o KLT ::= { &T SEQUENCE { next o.&T OPTIONAL } }\nT ::= SEQUENCE { t o.&T }",
    ),
    (
        "11.2",
        _KLT
        + "o KLT ::= { &T SEQUENCE { next p.&T OPTIONAL } }\np KLT ::= { &T SEQUENCE OF o.&T }",
    ),
    ("11.2", _KLT + "B ::= SEQUENCE { x o.&T OPTIONAL }\no KLT ::= { &T B }"),
    # So may either from a type that its class gives a field, where that type can be built before what they have is known:
    # where a table has no value of it, in a DEFAULT and in a constraint, in whatever order they are asked for.
    ("12.2", _OWN % ("S KLV ::= {...}", "KLV.&v ({S}) OPTIONAL")),
    ("12.2", _OWN % ("S KLV ::= {{&n 1}, ...}", "KLV.&v ({S}) OPTIONAL")),
    *(
        ("11.2", _OWN % (f"o KLV ::= {{&n 5, &v {value}}}", "INTEGER DEFAULT o.&n"))
        for value in ("{a 1}", "{a 1, b 5}")
    ),
    (
        "11.2",
        "KLV ::= CLASS { &v L OPTIONAL }\no KLV ::= {&v {}}\nL ::= SEQUENCE OF T\n"
        "T ::= SEQUENCE { a INTEGER, b L DEFAULT o.&v }",
    ),
    (
        "11.2",
        "KLS ::= CLASS { &n INTEGER, &T }\no KLS ::= {&n 1, &T SEQUENCE { x INTEGER (0..o.&n) }}\n"
        "T ::= SEQUENCE { t o.&T }",
    ),
    *(
        (clause, f"{first}\n{_OWN % (objects, back)}")
        for clause, objects, back in (
            ("11.2", "o KLV ::= {&n 5, &v {a 1}}", "INTEGER (0..o.&n) OPTIONAL"),
            ("12.2", "S KLV ::= {{&n 1, &v {a 1}} | {&n 5}}", "INTEGER (S.&n) OPTIONAL"),
        )
        for first in ("", f"A ::= {back.removesuffix(' OPTIONAL')}")
    ),
    (
        "11.2",
        "A ::= INTEGER (o.&p.&n)\nKLP ::= CLASS { &n INTEGER, &p KLP OPTIONAL, &v T OPTIONAL }\n"
        "o KLP ::= {&n 1, &p q, &v {a 5}}\nq KLP ::= {&n 5}\nT ::= SEQUENCE { a INTEGER (o.&p.&n), b T OPTIONAL }",
    ),
)

#: Notation the standard allows and the front end refuses by name.
UNREAD = (
    # the values a SIZE or a FROM takes from the objects of a set
    *(
        (
            "15.8",
            f'KLS ::= CLASS {{ &n INTEGER, &s IA5String }}\nS KLS ::= {{{{&n 1, &s "a"}}}}\nT ::= {use}',
            f"takes its values from objects, and this compiler does not read a {word} that does",
        )
        for word, use in (
            ("SIZE", "OCTET STRING (SIZE (S.&n))"),
            ("FROM", "IA5String (FROM (S.&s))"),
        )
    ),
)

_NUM = "NUM ::= CLASS { &n INTEGER OPTIONAL, &o NUM OPTIONAL, &O NUM OPTIONAL }\n"
_WIDE = (
    "KLS ::= CLASS { &id INTEGER UNIQUE, &T OPTIONAL, "
    + ", ".join(f"&{link} KLS OPTIONAL" for link in "ABCDEF")
    + " }\nTEN KLS ::= { "
    + " | ".join(f"{{&id {k}}}" for k in range(10))
    + " }\n"
)


def _wide(links: str, objects: int, none: str = "") -> str:
    """A table over `objects` that each hold ten in every one of `links`, whose columns a type uses; and no object in
    the one called `none`."""
    held = "".join(f", &{link} {{{'...' if link == none else 'TEN'}}}" for link in links)
    return (
        f"{_WIDE}S KLS ::= {{ {' | '.join(f'{{&id {k}{held}}}' for k in range(10, 10 + objects))} }}\n"
        f"T ::= SEQUENCE {{ {''.join(f'{link.lower()} KLS.&{link}.&id ({{S}}), ' for link in links)}"
        f"x KLS.&A.&T ({{S}}{{{', '.join(f'@{link.lower()}' for link in links)}}}) }}"
    )


_TOO_WIDE = (
    "S: its associated table with the columns of linked objects takes more than 65536 rows to make"
)
#: Bounds of BCIR's own: X.681 13.4 multiplies the rows of a table by those of its links, and X.683 9.7 makes an
#: instance of every reference to a parameterized assignment, those in the instance among them.
BOUNDS = (
    ("13.4", _wide("ABCDE", 1), _TOO_WIDE),
    ("13.4", _wide("ABCD", 7), _TOO_WIDE),
    ("13.4", _wide("ABC", 3), None),
    # the rows on the way count, though the last link leaves none of them
    ("13.4", _wide("ABCDE", 1, "E"), None),
    ("13.4", _wide("ABCDEF", 1, "F"), _TOO_WIDE),
    (
        "11.2",
        f"{_NUM}grow {{NUM : one}} NUM ::= {{&o grow {{{{&o one}}}}}}\no NUM ::= grow {{{{&n 1}}}}",
        "object grow is 64 instances deep; an instance that changes its own actuals has no end (X.683 9.7)",
    ),
    (
        "12.2",
        f"{_NUM}Grow {{NUM : One}} NUM ::= {{ {{&O {{Grow {{{{ {{&O {{One}}}} }}}}}}}} }}\n"
        "T ::= SEQUENCE { x NUM.&n ({Grow {{ {&n 1} }}}) }",
        "object set Grow is 64 instances deep; an instance that changes its own actuals has no end",
    ),
    (
        "12.2",
        _NUM
        + "".join(
            f"G{k} {{NUM : One}} NUM ::= {{ {{&O {{G{k + 1} {{{{One}}}}}}}} }}\n" for k in range(40)
        )
        + "G40 {NUM : One} NUM ::= { One }\nS NUM ::= { G0 {{ {&n 1} }} }",
        None,
    ),
    # exactly so many, and what the last of them names is none
    *(
        (
            "12.2",
            _NUM
            + "".join(
                f"G{k} {{NUM : One}} NUM ::= {{ {{&O {{G{k + 1} {{{{One}}}}}}}} }}\n"
                for k in range(1, depth)
            )
            + f"G{depth} {{NUM : One}} NUM ::= {{ One | Rest }}\nS NUM ::= {{ G1 {{{{ {{&n 1}} }}}} }}\n"
            "Rest NUM ::= { {&n 2} }",
            words,
        )
        for depth, words in (
            (64, None),
            (65, "object set G65 is 64 instances deep; an instance that changes its own actuals"),
        )
    ),
    # as many as there are beside one another
    (
        "12.2",
        f"{_NUM}One {{INTEGER : n}} NUM ::= {{ {{&n n}} }}\n"
        f"T ::= SEQUENCE {{ {', '.join(f'a{k} NUM.&n ({{One {{{k}}}}})' for k in range(70))} }}",
        None,
    ),
    # names of names are no instances
    (
        "11.2",
        f"{_NUM}made {{INTEGER : n}} NUM ::= {{&n n}}\n"
        + "".join(f"o{k} NUM ::= o{k + 1}\n" for k in range(70))
        + "o70 NUM ::= made {1}",
        None,
    ),
)

#: Each table with the tag default its modules are written under.
TABLES = (
    (NAMES, "AUTOMATIC TAGS"),
    (CLASSES, "AUTOMATIC TAGS"),
    (SYNTAX, "AUTOMATIC TAGS"),
    (OBJECTS, "AUTOMATIC TAGS"),
    (FIELDS, "EXPLICIT TAGS"),
    (FROM_OBJECTS, "AUTOMATIC TAGS"),
    (INSTANCES, "EXPLICIT TAGS"),
    (EXAMPLES, "EXPLICIT TAGS"),
    (CAPITALS, "AUTOMATIC TAGS"),
    (tuple((clause, body, None) for clause, body in TOLERATED), "AUTOMATIC TAGS"),
    (UNREAD, "AUTOMATIC TAGS"),
    (BOUNDS, "AUTOMATIC TAGS"),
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
    return [(f"X.681 {clause} ({k})", text) for k, (clause, text, _words) in enumerate(rules())]


def _module(name: str, body: str, imports: str = "") -> tuple[str, str]:
    imported = f"IMPORTS {imports};\n" if imports else ""
    return name, f"{name} DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{imported}{body}\nEND\n"


_CLS = "%s ::= CLASS { &id INTEGER UNIQUE, &T } WITH SYNTAX { ID &id TYPE &T }"
_USE = "o %s ::= { ID 5 TYPE NULL }\nS %s ::= { o }\nT ::= SEQUENCE { i %s.&id ({S}), t %s.&T ({S}{@i}) }"
_SIZED = "SIZED ::= OCTET STRING (SIZE (3..8))\nEXT ::= CLASS { &id INTEGER UNIQUE, &T } WITH SYNTAX { ID &id TYPE &T }"
_IN_CAPITALS = {
    "a type under another name": "SAME ::= SIZED\nv SAME ::= '010203'H\nT ::= SEQUENCE { a SAME DEFAULT v }",
    "a type under another name, constrained": "SAME ::= SIZED (SIZE (4))\nT ::= SEQUENCE { a SAME }",
    "a type through two names": "SAME ::= AGAIN\nAGAIN ::= SIZED\nFew SAME ::= { '010203'H }\nT ::= SEQUENCE { a Few }",
    "a value and a set of a type": "v SIZED ::= '010203'H\nFew SIZED ::= { v | '01020304'H }\nT ::= SEQUENCE { a Few }",
    "fields of a type": "KLS ::= CLASS { &id SIZED UNIQUE, &v SIZED OPTIONAL, &Vs SIZED OPTIONAL, &d SIZED DEFAULT '010203'H }\n"
    "o KLS ::= { &id '010203'H, &v '01020304'H, &Vs { '0102030405'H } }\nS KLS ::= { o }\n"
    "T ::= SEQUENCE { i KLS.&id ({S}), v KLS.&v ({S}{@i}), s KLS.&Vs ({S}{@i}), d KLS.&d ({S}{@i}) }",
    "a class under another name": "KLS ::= EXT\n" + _USE.replace("%s", "KLS"),
    "a class through two names": "KLS ::= AGAIN\nAGAIN ::= EXT\n" + _USE.replace("%s", "KLS"),
    "a class by its module's name": "KLS ::= Their.EXT\nq Their.EXT ::= { ID 6 TYPE NULL }\n" + _USE.replace("%s", "KLS"),
    "a type by its module's name": "SAME ::= Their.SIZED\nv SAME ::= '010203'H\nT ::= SEQUENCE { a SAME DEFAULT v }",
}  # fmt: skip


def _aliased(*names: str) -> tuple[tuple[str, str], ...]:
    """A class handed on from module to module, each giving it the next of `names`, and a use of the last."""
    out = [_module("Mod0", _CLS % names[0])]
    for k, (name, own) in enumerate(zip(names, names[1:]), 1):
        out.append(_module(f"Mod{k}", f"{own} ::= {name}", f"{name} FROM Mod{k - 1}"))
    last = names[-1]
    return (*out, _module("Mine", _USE.replace("%s", last), f"{last} FROM Mod{len(names) - 1}"))


#: Modules that import from one another, by what they show: each a legal one whatever order they are read in.
SETS = (
    *(
        (what, (_module("Their", _SIZED), _module("Mine", body, "SIZED, EXT FROM Their")))
        for what, body in _IN_CAPITALS.items()
    ),
    # and all that a module has by its name and its module's (X.680 14.6)
    (
        "references that name their module",
        (
            _module("Their", _SIZED + "\nob EXT ::= { ID 1 TYPE NULL }\nObs EXT ::= { ob | { ID 2 TYPE BOOLEAN }, ... }"),
            _module("Mine", "KLS ::= CLASS { &id Their.SIZED UNIQUE, &o Their.EXT OPTIONAL, &Os Their.EXT OPTIONAL, "
                    "&d Their.EXT DEFAULT Their.ob }\no KLS ::= { &id '010203'H, &o Their.ob, &Os { Their.ob | Their.Obs } }\n"
                    "S KLS ::= { o }\nb Their.EXT ::= Their.ob\nT ::= SEQUENCE { i KLS.&id ({S}), j Their.EXT.&id ({Their.Obs}), "
                    "t Their.EXT.&T ({Their.Obs}{@j}), n INTEGER (b.&id | o.&d.&id), s INTEGER (o.&Os.&id) }",
                    "SIZED, EXT, ob, Obs FROM Their"),
        ),
    ),
    (
        "an exception's type from another module's object",
        (
            _module("Their", _SIZED + "\nob EXT ::= { ID 1 TYPE INTEGER }"),
            _module("Mine", "T ::= INTEGER (0..7, ... ! Their.ob.&T : 5)", "ob FROM Their"),
        ),
    ),
    # one object, in two modules, by the value sets it has: values from objects, a pattern, and the parts of a REAL
    *(
        (
            f"one object in two modules, by its value set of {of}",
            (
                _module(
                    "Their",
                    "KLN ::= CLASS { &n INTEGER }\nN KLN ::= { {&n 1} | {&n 2} }\n"
                    f"KLS ::= CLASS {{ &id INTEGER UNIQUE, &Set {of} }}\na KLS ::= {{ &id 1, &Set {{{held}}} }}",
                ),
                _module(
                    "Mine",
                    f"b KLS ::= {{ &id 1, &Set {{{held}}} }}\nBoth KLS ::= {{ a | b }}\n"
                    "T ::= SEQUENCE { i KLS.&id ({Both}), s KLS.&Set ({Both}{@i}) }",
                    "KLS, N, a FROM Their",
                ),
            ),
        )
        for of, held in (
            ("INTEGER", "N.&n"),
            ("IA5String", 'PATTERN "a"'),
            ("REAL", "WITH COMPONENTS {..., base (2)}"),
        )
    ),
    # a component that COMPONENTS OF brings in governs a column as one written there does
    (
        "what is included, and a column it governs",
        (
            _module("Their", _SIZED + "\nObs EXT ::= { { ID 1 TYPE NULL } | { ID 2 TYPE BOOLEAN }, ... }\n"
                    "Head ::= SEQUENCE { i EXT.&id ({Obs}), b BOOLEAN }\nWhole ::= SEQUENCE { i EXT.&id ({Obs}), v EXT.&T ({Obs}{@i}) }\n"
                    "Held { X } ::= SEQUENCE { COMPONENTS OF X, v EXT.&T ({Obs}{@i}) }"),
            _module("Mine", "T ::= SEQUENCE { COMPONENTS OF Head, v EXT.&T ({Obs}{@i}) }\nU ::= SEQUENCE { b BOOLEAN, COMPONENTS OF Whole }\n"
                    "V ::= Held {SEQUENCE { i EXT.&id ({Obs}), b BOOLEAN }}\nW ::= Held {Head}", "EXT, Obs, Head, Whole, Held FROM Their"),
        ),
    ),
    ("a class handed on", _aliased("EXT", "KLS")),
    ("a class handed on under names that cross", _aliased("KLS", "KLT", "KLS")),
    ("a class handed on twice", _aliased("EXT", "KLS", "KLT")),
    # the type an object sets, and the type of a class's field, are each a name of the module that writes it
    (
        "namesakes",
        (
            _module("Their", "Num ::= INTEGER (0..7)\nEXT ::= CLASS { &id Num UNIQUE, &T } WITH SYNTAX { ID &id TYPE &T }\n"
                    "theirs EXT ::= { ID 1 TYPE Num }"),
            _module("Mine", "Num ::= BOOLEAN\nmine EXT ::= { ID 2 TYPE Num }\nS EXT ::= { mine | theirs }\n"
                    "T ::= SEQUENCE { i EXT.&id ({S}), t EXT.&T ({S}{@i}) }", "EXT, theirs FROM Their"),
        ),
    ),
    # and so where a template of one module is given the class, or a set of it, by another
    (
        "a template given a class",
        (
            _module("Lib", "Num ::= BOOLEAN\nField { KLS, KLS : Set } ::= SEQUENCE { i KLS.&id ({Set}), t KLS.&T ({Set}{@i}) }\n"
                    "Plain { KLS } ::= SEQUENCE { i KLS.&id }"),
            _module("Their", "Num ::= INTEGER (0..7)\nEXT ::= CLASS { &id Num UNIQUE, &T } WITH SYNTAX { ID &id TYPE &T }"),
            _module("Mine", "S EXT ::= { { ID 1 TYPE NULL } }\nT ::= Field {EXT, {S}}\nU ::= Plain {EXT}",
                    "EXT FROM Their Field, Plain FROM Lib"),
        ),
    ),
    # what a dummy stands for, handed on to a template of another module: of each kind, and `few` is one thing in the
    # module that hands it on and another in each template's (X.683 9.6, 9.8)
    (
        "a dummy handed on",
        (
            _module("Lib", "few INTEGER ::= 90\nOf {T} ::= SEQUENCE OF T\nUpTo {INTEGER : n} ::= INTEGER (0..n)\n"
                    "In {INTEGER : Set} ::= INTEGER (Set)\n"
                    "Field { KLS, KLS : Set } ::= SEQUENCE { i KLS.&id ({Set}), t KLS.&T ({Set}{@i}) }\n"
                    "Id { KLS, KLS : ob } ::= INTEGER (ob.&id)"),
            _module("Mid", "few INTEGER ::= 80\nMOf {T} ::= Of {T}\nMUpTo {INTEGER : n} ::= UpTo {n}\n"
                    "MIn {INTEGER : Set} ::= In {Set}\nMWith {INTEGER : n} ::= In {{few | n}}\n"
                    "MField { KLS, KLS : Set } ::= Field {KLS, {Set}}\nMId { KLS, KLS : ob } ::= Id {KLS, ob}",
                    "Of, UpTo, In, Field, Id FROM Lib"),
            _module("Mine", _CLS % "EXT" + "\nfew INTEGER ::= 3\nFew INTEGER ::= { 1 | few }\no EXT ::= { ID few TYPE NULL }\n"
                    "S EXT ::= { o }\nT ::= SEQUENCE { a MOf {BOOLEAN}, b MUpTo {few}, c MIn {{ 1 | few }}, d MIn {Few}, "
                    "e MWith {few}, f MField {EXT, {S}}, g MId {EXT, o} }", "MOf, MUpTo, MIn, MWith, MField, MId FROM Mid"),
        ),
    ),
    # a DEFAULT value whose type is the DEFAULT of a class of another module (9.8 b)
    (
        "a linked type's namesake",
        (
            _module("Their", "Num ::= INTEGER (0..7)\nKLT ::= CLASS { &T DEFAULT Num }"),
            _module("Mine", "Num ::= BOOLEAN\nKLS ::= CLASS { &id INTEGER UNIQUE, &l KLT, &v &l.&T DEFAULT 5 }\n"
                    "o KLS ::= { &id 1, &l {} }\nS KLS ::= { o }\nT ::= SEQUENCE { i KLS.&id ({S}), v KLS.&v ({S}{@i}) }",
                    "KLT FROM Their"),
        ),
    ),
)  # fmt: skip

_OBJ = "KLT ::= CLASS { &T }\nS KLT ::= { o }\no KLT ::= { &T %s }"
_PARTS = "Rec ::= SEQUENCE { a INTEGER OPTIONAL, b BOOLEAN OPTIONAL }\nFew ::= Rec (WITH COMPONENTS {..., b PRESENT})\n"
#: Modules that import from one another and are none of ASN.1, whatever order they are read in: the refusal of each.
_TWICE = "SEQUENCE { a INTEGER, a INTEGER }"
_WHICH = "which is refused"
NO_SETS = (
    (
        "a class that is each time another's",
        (_module("Their", "KLS ::= KLT", "KLT FROM Mine"), _module("Mine", "KLT ::= KLS", "KLS FROM Their")),
        {"Their": "class KLS is defined in terms of itself: KLS -> KLT -> KLS",
         "Mine": "class KLT is defined in terms of itself: KLT -> KLS -> KLT"},
    ),
    (
        "and round three",
        (
            _module("Their", "KLS ::= KLU", "KLU FROM Third"),
            _module("Third", "KLU ::= KLT", "KLT FROM Mine"),
            _module("Mine", "KLT ::= KLS", "KLS FROM Their"),
        ),
        {"Their": "class KLS is defined in terms of itself: KLS -> KLU -> KLT -> KLS",
         "Third": "class KLU is defined in terms of itself: KLU -> KLT -> KLS -> KLU",
         "Mine": "class KLT is defined in terms of itself: KLT -> KLS -> KLU -> KLT"},
    ),
    (
        "a class that its module has not",
        (_module("Their", "T ::= INTEGER"), _module("Mine", "KLS ::= NOSUCH", "NOSUCH FROM Their")),
        {"Mine": "class KLS: 'NOSUCH' is imported from Their, which does not offer it"},
    ),
    (
        "an object of no type",
        (_module("Their", _OBJ % "Nosuch"), _module("Mine", "T ::= SEQUENCE { a KLT.&T ({S}) }", "KLT, S FROM Their")),
        {"Their": "module Their: type 'Nosuch' is referenced but never assigned", "Mine": "which is refused"},
    ),
    (
        "an object of a type that is none",
        (
            _module("Their", _OBJ % "SEQUENCE { a INTEGER, a INTEGER }"),
            _module("Mine", "T ::= SEQUENCE { a KLT.&T ({S}) }", "KLT, S FROM Their"),
        ),
        {"Their": "o.&T: 'a' names two components (X.680 25.14)", "Mine": "which is refused"},
    ),
    # of every module that comes to it, and not of the first alone
    (
        "an object of a type that is none, and two that use it",
        (
            _module("Their", _OBJ % "SEQUENCE { a INTEGER, a INTEGER }"),
            _module("Mine", "T ::= SEQUENCE { a KLT.&T ({S}) }", "KLT, S FROM Their"),
            _module("Also", "U ::= SEQUENCE { b KLT.&T ({S}) }", "KLT, S FROM Their"),
        ),
        {"Their": "o.&T: 'a' names two components (X.680 25.14)", "Mine": "which is refused",
         "Also": "which is refused"},
    ),
    # which is as wrong when another module has asked for it before its own does
    (
        "a class of no finite object",
        (
            _module("Their", "KLS ::= CLASS { &o KLS, &T }\nU ::= BOOLEAN", "T FROM Mine"),
            _module("Mine", "T ::= SEQUENCE { a KLS.&T }", "KLS FROM Their"),
        ),
        {"Their": "class KLS has no finite object: KLS.&o leads back to it, and is not OPTIONAL", "Mine": ""},
    ),
    (
        "a value that is none of a linked type",
        (
            _module("Their", "Num ::= BOOLEAN\nKLT ::= CLASS { &T DEFAULT Num }"),
            _module("Mine", "Num ::= INTEGER\nKLS ::= CLASS { &l KLT, &v &l.&T DEFAULT 5 }", "KLT FROM Their"),
        ),
        {"Mine": "KLS.&v: an INTEGER value is not a value of BOOLEAN"},
    ),
    (
        "an object of a namesake class",
        (
            _module("Their", "KLS ::= CLASS { &n INTEGER }\no KLS ::= { &n 1 }"),
            _module("Mine", "KLS ::= CLASS { &n INTEGER }\np KLS ::= o", "o FROM Their"),
        ),
        {"Mine": "p: o is an object of Their.KLS, not of Mine.KLS (X.681 11.3)"},
    ),
    # An inner type constraint is told from another by its notation and its module, as a type is, for its parts may still
    # wait for the types they need: an object that has one in a value set, written in two modules, is two.
    *(
        (
            f"an object written in two modules, by its value set of {of}",
            (
                _module("Their", f"{_PARTS}KLS ::= CLASS {{ &id INTEGER UNIQUE, &Set {of} }}\na KLS ::= {{ &id 1, &Set {{{held}}} }}"),
                _module(
                    "Mine",
                    f"b KLS ::= {{ &id 1, &Set {{{held}}} }}\nBoth KLS ::= {{ a | b }}\n"
                    "T ::= SEQUENCE { i KLS.&id ({Both}), s KLS.&Set ({Both}{@i}) }",
                    "KLS, Few, a FROM Their",
                ),
            ),
            {"Mine": "a and b have one value in &id, which is UNIQUE (X.681 9.7)"},
        )
        for of, held in (
            ("Rec", "WITH COMPONENTS {..., b PRESENT}"),
            ("Rec", "Few"),
            ("SEQUENCE OF INTEGER", "WITH COMPONENT (0..5)"),
            ("SEQUENCE { x OCTET STRING }", "WITH COMPONENTS {x (CONTAINING Few)}"),
        )
    ),
    # What is wrong with a module is its own refusal, whichever module comes to it first, and others import it.
    *(
        (f"a wrong {what} asked for by another module", (_module("Their", f"{body}\nU ::= T", "T FROM Mine"),
         _module("Mine", f"T ::= SEQUENCE {{ a {use} }}", f"{taken} FROM Their")), {"Their": words, "Mine": _WHICH})
        for what, body, use, taken, words in (
            ("type", f"W ::= {_TWICE}", "W", "W", "W: 'a' names two components"),
            ("value", "v INTEGER ::= TRUE", "INTEGER (0..v)", "v", "v: a BOOLEAN value is not a value of INTEGER"),
            ("class", "KLT ::= CLASS { &n INTEGER, &n BOOLEAN }", "KLT.&n", "KLT", "class KLT has two fields &n"),
            ("class field", f"KLT ::= CLASS {{ &n {_TWICE} }}", "KLT.&n", "KLT", "KLT.&n: 'a' names two components"),
            ("object", _KLN + "o KLN ::= {&n TRUE}", "INTEGER (o.&n)", "o", "o.&n: a BOOLEAN value is not a value"),
            ("object set", _KLN + "S KLN ::= {{&n TRUE}}", "KLN.&n ({S})", "KLN, S", "S.1.&n: a BOOLEAN value"),
            ("object's type", _OBJ % _TWICE, "KLT.&T ({S})", "KLT, S", "o.&T: 'a' names two components"),
            ("object's type, by its name", _OBJ % _TWICE, "o.&T", "o", "o.&T: 'a' names two components"),
        )
    ),
    (
        "a wrong type two modules away",
        (
            _module("Their", f"X ::= SEQUENCE {{ a T }}\nW ::= {_TWICE}", "T FROM Mine"),
            _module("Mine", "T ::= SEQUENCE { a Y }", "Y FROM Third"),
            _module("Third", "Y ::= SEQUENCE { a W }", "W FROM Their"),
        ),
        {"Their": "W: 'a' names two components", "Mine": _WHICH, "Third": _WHICH},
    ),
    (
        "a DEFAULT type of a class wrong for another module's object",
        (
            _module("Their", f"KLT ::= CLASS {{ &T DEFAULT {_TWICE} }}\nU ::= T", "T FROM Mine"),
            _module("Mine", "S KLT ::= {{}}\nT ::= SEQUENCE { a KLT.&T ({S}) }", "KLT FROM Their"),
        ),
        {"Their": "S.1.&T: 'a' names two components", "Mine": _WHICH},
    ),
    (
        "a DEFAULT value of a class wrong for another module's object",
        (
            _module("Their", "KLS ::= CLASS { &n INTEGER, &a BOOLEAN DEFAULT 5 }\nQ ::= Z", "Z FROM Mine"),
            _module("Mine", "Z ::= INTEGER (o.&n)\no KLS ::= {&n 1}", "KLS FROM Their"),
        ),
        {"Their": "&a: an INTEGER value is not a value of BOOLEAN", "Mine": _WHICH},
    ),
    (  # each comes upon the other's before it comes to its own
        "two modules that are each wrong",
        (
            _module("Their", f"U ::= SEQUENCE {{ t T }}\nW ::= {_TWICE}", "T FROM Mine"),
            _module("Mine", f"A ::= SEQUENCE {{ w W }}\nT ::= {_TWICE}", "W FROM Their"),
        ),
        {"Their": "W: 'a' names two components", "Mine": "T: 'a' names two components"},
    ),
    (  # and another comes upon the second thing that is wrong with it before it comes to the first itself
        "a module that is wrong twice",
        (
            _module("Their", f"V ::= {_TWICE}\nW ::= SEQUENCE {{ b NULL, b NULL }}\nX ::= T", "T FROM Mine"),
            _module("Mine", "T ::= SEQUENCE { w W }", "W FROM Their"),
        ),
        {"Their": "V: 'a' names two components", "Mine": _WHICH},
    ),
    (  # by the names of the template's module, and for the one that writes the object set
        "a table too wide in an instance of another module's template",
        (
            _module(
                "Their",
                f"{_WIDE}TPL {{KLS:Set}} ::= SEQUENCE {{ "
                + "".join(f"{link.lower()} KLS.&{link}.&id ({{Set}}), " for link in "ABCDE")
                + "x KLS.&A.&T ({Set}{@a, @b, @c, @d, @e}) }\nX ::= T",
                "T FROM Mine",
            ),
            _module(
                "Mine",
                f"S KLS ::= {{{{&id 10{''.join(f', &{link} {{TEN}}' for link in 'ABCDE')}}}}}\nT ::= TPL {{{{S}}}}",
                "KLS, TEN, TPL {} FROM Their",
            ),
        ),
        {"Mine": _TOO_WIDE, "Their": _WHICH},
    ),
    (
        "a wrong object in an instance of a third module's template",
        (
            _module("Base", "KLT ::= CLASS { &T }\nTPL {KLT:Set} ::= SEQUENCE { a KLT.&T ({Set}) }"),
            _module("Their", "Z ::= SEQUENCE { t T }", "T FROM Mine"),
            _module(
                "Mine",
                f"o KLT ::= {{ &T {_TWICE} }}\nS KLT ::= {{o}}\nT ::= TPL {{{{S}}}}\nY ::= Z",
                "KLT, TPL FROM Base Z FROM Their",
            ),
        ),
        {"Mine": "o.&T: 'a' names two components", "Their": "imports Mine (s/Mine), which is refused"},
    ),
    (  # nor does one that asks for the instance import the module of the template
        "a wrong object in a third module's template",
        (
            _module(
                "Base",
                "KLT ::= CLASS { &T }\n"
                f"TPL {{INTEGER:n}} ::= SEQUENCE {{ a INTEGER (0..n), b KLT.&T ({{{{&T {_TWICE}}}}}) }}",
            ),
            _module("Their", "Z ::= SEQUENCE { t T }", "T FROM Mine"),
            _module("Mine", "T ::= TPL {5}\nY ::= Z", "TPL FROM Base Z FROM Their"),
        ),
        {"Mine": "'a' names two components", "Their": "imports Mine (s/Mine), which is refused"},
    ),
)  # fmt: skip

_FAR = "Far, FAR, far, Fars FROM Gone"
#: What a module says of a module that is not at hand, no type of its own needing it: read, as an import nothing uses is.
#: And what a type of its own needs, with the refusal.
NOT_AT_HAND = tuple(
    (body, words)
    for body, words in (
        ("o FAR ::= { &id 1 }\nS FAR ::= { o }", None),
        ("KLS ::= FAR", None),
        ("KLS ::= CLASS { &o FAR OPTIONAL }", None),
        ("KLS ::= CLASS { &o FAR, &v &o.&T }", None),
        ("KLS ::= CLASS { &n INTEGER, &o FAR }", None),
        ("KLS ::= CLASS { &T DEFAULT Far }", None),
        ("KLS ::= CLASS { &n Far }", None),
        (_KLT + "o KLT ::= { &T Far }", None),
        (_KLT + "S KLT ::= { {&T NULL} | {&T Far} }", None),
        (_KLT + "KLS ::= CLASS { &l KLT }\no KLS ::= { &l {&T Far} }", None),
        (_KLT + "S KLT ::= { far | Fars }", None),
        (_KLT + "S KLT ::= { Gone.far }", None),
        (_KLT + "o KLT ::= far", None),
        (_KLN + "o KLN ::= { &n far }", None),
        (_KLN + "o KLN ::= { &n Gone.far }", None),
        ("KLS ::= CLASS { &n INTEGER DEFAULT far }", None),
        ("KLS ::= CLASS { &V INTEGER }\no KLS ::= { &V {0..far} }", None),
        (_KLT + "o KLT ::= { &T SEQUENCE { a [far] INTEGER, b OBJECT IDENTIFIER DEFAULT {far 5} } }", None),
        # an object in place, of which that type is not what the one around it takes, and of which it is
        (_KID + "U ::= SEQUENCE { a KID.&id ({ {&id 1, &T Far} }) }", None),
        (_KID + "P {KID : X} ::= SEQUENCE { a KID.&id ({X}) }\nU ::= P { { {&id 1, &T Far} } }", None),
        (
            _KID + "U ::= SEQUENCE { a KID.&T ({ {&id 1, &T Far} }) }",
            "'Far' is imported from Gone, which is not available",
        ),
        (
            _KID + "U ::= SEQUENCE { a KID.&id ({ {&id 1, &T Far} }), b KID.&T ({ {&id 1, &T Far} }) }",
            "'Far' is imported from Gone, which is not available",
        ),
        # a parameterized one, which only that module says that it is
        (_KLN + "o KLN ::= { &n far {5} }", None),
        (_KLT + "o KLT ::= { &T Far {INTEGER} }", None),
        (_KLP + "o KLP ::= { far {5} }", None),
        (_KLP + "o KLP ::= { far {1 | 2} }", None),
        (_KLP + "o KLP ::= { far {5} {1 | 2} }", None),
        # an object whose type has the object in it, or a table of a set with the object, before what needs that module
        (_KLT + "o KLT ::= { &T SEQUENCE { v o.&T OPTIONAL, a Far } }", None),
        (_KLT + "o KLT ::= { &T SEQUENCE { v [5] o.&T OPTIONAL, a Far } }", None),
        (_KLT + "o KLT ::= { &T SEQUENCE { v SEQUENCE OF o.&T, a Far } }\nS KLT ::= { o }", None),
        (_KLT + "o KLT ::= { &T SEQUENCE { v KLT.&T ({S}), a Far } }\nS KLT ::= { o }", None),
        (_KLT + "o KLT ::= { &T SEQUENCE { v KLT.&T ({S}) } }\nS KLT ::= { o | {&T Far} }", None),
        (
            _KLT + "P {KLT : X} ::= SEQUENCE { v KLT.&T ({X}) }\no KLT ::= { &T P {S} }\nS KLT ::= { {&T Far} | o }",
            None,
        ),
        (
            _KLT + "o KLT ::= { &T SEQUENCE { v KLT.&T ({S}) } }\nS KLT ::= { o | {&T Far} }\nU ::= SEQUENCE { u KLT.&T ({S}) }",
            "'Far' is imported from Gone, which is not available",
        ),
        # a value nothing uses, and its own type, which waits for another object that has the value
        (
            "KLU ::= CLASS { &n INTEGER, &u SEQUENCE { n INTEGER } }\nq KLU ::= {&n 5, &u v}\nw INTEGER ::= q.&n\n"
            "v SEQUENCE { n INTEGER, p In {NULL} OPTIONAL } ::= {n 1}\nIn {X} ::= SEQUENCE { x X, e ENUMERATED { a (w) }, "
            "i INTEGER (CONSTRAINED BY {In {NULL} : {x NULL, e a, i far}}) OPTIONAL }",
            "q.&u: 'v' is a value of v, which is none of KLU.&u: the two definitions are apart at p (X.680 C.6.1)",
        ),
        *(
            (
                f"KLU ::= CLASS {{ &n INTEGER, &u SEQUENCE {{ n INTEGER, p In {{NULL}} OPTIONAL }} }}\nq KLU ::= {{&n 5, &u v}}\n"
                f"w INTEGER ::= q.&n\nv SEQUENCE {{ n INTEGER, p In {{NULL}} OPTIONAL }} ::= {{n 1}}\n{used}"
                f"In {{X}} ::= SEQUENCE {{ x X, e ENUMERATED {{ a (w) }}, "
                f"i INTEGER (CONSTRAINED BY {{In {{NULL}} : {{x NULL, e a, i far}}}}) OPTIONAL }}",
                words,
            )
            for used, words in (
                ("", None),
                (  # which is of the object, and that is used whole
                    "U ::= INTEGER (0..w)\n",
                    "KLU.&u.p[In].i.i: 'far' is imported from Gone, which is not available",
                ),
            )
        ),
        # what is wrong in itself is so whatever the other module says
        ("KLS ::= CLASS { &o FAR, &n INTEGER, &n BOOLEAN }", "class KLS has two fields &n"),
        ("KLS ::= CLASS { &o FAR OPTIONAL, &v &x }", "&v takes its type from &x, which is no type"),
        (_KLT + "KLS ::= CLASS { &o FAR OPTIONAL, &n INTEGER DEFAULT TRUE }", "KLS.&n: a BOOLEAN value"),
        # tags that are the same, over a type whose constraint has to wait and then needs that module
        *(
            (
                _KLT + "KLS ::= CLASS { &s o.&T, &n INTEGER }\np KLS ::= {&s {b 5}, &n far}\n"
                f"o KLT ::= {{ &T SEQUENCE {{ a [1] INTEGER (0..p.&n) OPTIONAL, b [{tag}] INTEGER }} }}",
                words,
            )
            for tag, words in ((1, "o.&T: 'a' and 'b' share the tag [CONTEXT 1] (X.680 25.6)"), (2, None))
        ),
        ("U ::= SEQUENCE { a FAR.&T }", "U.a: 'FAR' is imported from Gone, which is not available"),
        (_KLT + "U ::= SEQUENCE { a KLT.&T ({Fars}) }", "U.a: 'Fars' is imported from Gone, which is not available"),
        (_KLT + "S KLT ::= { {&T Far} }\nU ::= SEQUENCE { a KLT.&T ({S}) }", "'Far' is imported from Gone, which is not available"),
        *(
            (f"U ::= {used}", f"{where}: '{'Far' if 'Far' in used else 'far'}' is imported from Gone, which is not available")
            for used, where in (
                ("Far", "module Mine"),
                ("Far {INTEGER}", "U"),
                ("a < Far", "U"),
                ("SEQUENCE { COMPONENTS OF Far }", "U"),
                ("[far] INTEGER", "U"),
                ("INTEGER (0..far)", "U"),
                ("INTEGER { a(far) }", "U"),
                ("ENUMERATED { a(far) }", "U"),
                ("OCTET STRING (SIZE (far))", "U"),
                ("OCTET STRING (CONTAINING INTEGER ENCODED BY far)", "U ENCODED BY"),
                ("SEQUENCE { a INTEGER DEFAULT far }", "U.a"),
                ("SEQUENCE { a OBJECT IDENTIFIER DEFAULT {far 5} }", "U.a"),
            )
        ),
        (_KLN + "o KLN ::= { &n far {5} }\nU ::= INTEGER (o.&n)", "o.&n: 'far' is imported from Gone, which is not available"),
        (_KLP + "o KLP ::= { far {5} }\nU ::= INTEGER (o.&n)", "o.&n: 'far' is imported from Gone, which is not available"),
        # a value nothing uses is asked for no more than an object is, nor is what its own type needs
        ("v INTEGER ::= far", None),
        ("v Far ::= 5", None),
        ("v Gone.Far ::= 5", None),
        ("v INTEGER (0..far) ::= 3", None),
        ("v OBJECT IDENTIFIER ::= {far 5}", None),
        ("v SEQUENCE { a Far, b INTEGER } ::= {a 5, b TRUE}", None),
        ("v SEQUENCE { a KLT.&T ({S}) } ::= {a NULL : NULL}\nS KLT ::= { {&T Far} }\n" + _KLT, None),
        ("v INTEGER ::= w\nw INTEGER ::= far", None),
        (_KLN + "v INTEGER ::= far\no KLN ::= {&n v}", None),
        ("v INTEGER ::= far\nU ::= INTEGER (0..v)", "v: 'far' is imported from Gone, which is not available"),
        ("v INTEGER ::= w\nw INTEGER ::= far\nU ::= INTEGER (0..v)", "w: 'far' is imported from Gone, which is not available"),
        (_KLN + "v INTEGER ::= far\no KLN ::= {&n v}\nU ::= INTEGER (o.&n)", "v: 'far' is imported from Gone, which is not available"),
        ("KLS ::= FAR\nv KLS ::= 5\nU ::= INTEGER (0..v)", "module Mine: KLS is another name for FAR, whose module is not available"),
        # nor is what an encoding instruction names which no type of the module has
        ("ENCODING-CONTROL JER [NAME AS far] ENUMERATED", None),
        (
            "U ::= SEQUENCE { a ENUMERATED {b} }\nENCODING-CONTROL JER [NAME AS far] ENUMERATED",
            "module Mine: a JER NAME: 'far' is imported from Gone, which is not available",
        ),
        # but what is wrong with it whatever that module says is so for it too
        ("v INTEGER ::= far\nw INTEGER ::= TRUE", "w: a BOOLEAN value"),
        ("v SEQUENCE { a Far, a INTEGER } ::= {a 5}", "'a' names two components"),
        ("v INTEGER ::= {far 5}", "v: "),
        (
            _KLP + "o KLP ::= { far {1 | 2} }\nU ::= INTEGER (o.&n)",
            "o: far is of a module that is not available, which alone says whether the braces after it are its actual parameters",
        ),
        # but where nothing else than actual parameters may come after a name, what does not read as one is wrong
        (_KLN + "o KLN ::= { &n far {5} 7 }", "is not an object: o<actual>:1:16: expected '}', found '7'"),
        # and so what a name in capitals is, a type here and not a class
        ("NUN ::= NUM\nNUM ::= Far\nv NUN ::= {a 1}", "'Far' is imported from Gone, which is not available"),
        ("Num ::= FAR", "'FAR' is imported from Gone, which is not available"),
        # another name for one of that module, by any more in between, is no more at hand than that one is
        ("KLA ::= KLS\nKLS ::= FAR", None),
        ("KLA ::= KLS\nKLS ::= Gone.FAR", None),
        ("KLS ::= FAR\no KLS ::= { &id 1 }\nS KLS ::= { o }", None),
        ("KLS ::= FAR\nKLB ::= CLASS { &o KLS }\no KLB ::= { &o {&id 1} }", None),
        ("KLS ::= FAR\nU ::= SEQUENCE { a KLS.&T }", "U.a: KLS is another name for FAR, whose module is not available"),
        ("KLA ::= KLS\nKLS ::= Gone.FAR\nU ::= SEQUENCE { a KLA }", "module Mine: KLA is another name for Gone.FAR, whose module"),
        ("KLS ::= FAR\nv KLS ::= 5", None),
        ("Num ::= KLS\nKLS ::= FAR", "module Mine: KLS is another name for FAR, whose module is not available"),
    )
)  # fmt: skip


#: And by a module without IMPORTS, whose references name the one that is not at hand (X.680 13.17).
NOT_AT_HAND_BY_NAME = (
    ("KLS ::= Gone.FAR", None),
    ("KLA ::= KLS\nKLS ::= Gone.FAR", None),
    ("o Gone.FAR ::= {&id 1}", None),
    ("KLS ::= Gone.FAR\no KLS ::= {&id 1}\nS KLS ::= {o, ...}", None),
    (_KLN + "o KLN ::= {&n Gone.far}", None),
    (_KLN + "o KLN ::= {&n Gone.far {5}}", None),
    (_KLT + "o KLT ::= {&T Gone.Far {INTEGER}}", None),
    (_KLP + "o KLP ::= {Gone.far {1 | 2}}", None),
    ("U ::= SEQUENCE { a Gone.Far }", "U.a: 'Gone.Far' is of Gone, which is not available"),
    (
        "KLS ::= Gone.FAR\nU ::= SEQUENCE { a KLS.&id }",
        "KLS is another name for Gone.FAR, whose module is not available",
    ),
    ("U ::= INTEGER (0..Gone.far)", "U: 'Gone.far' is of Gone, which is not available"),
    ("v INTEGER ::= Gone.far", None),
    ("v Gone.Far ::= 5\nw INTEGER ::= 5", None),
    (_KLP + "o KLP ::= {Gone.far {1 | 2}}\nU ::= INTEGER (o.&n)", "o: Gone.far is of a module that is not available"),
)  # fmt: skip

#: Modules that need one another, read without a third that they import from: what each is refused with.
NOT_AT_HAND_SETS = (
    (  # in a circle each module comes to the table of the one that needs what is gone: that is told as that module's
        # to each of them, whichever of them is read first
        "a circle around a table that needs what is not at hand",
        (
            _module("Mine", "Int ::= INTEGER", "Seq FROM Third"),
            _module(
                "Their",
                "KLT ::= CLASS { &id INTEGER UNIQUE, &T }\nS KLT ::= { { &id 1, &T Far } }\n"
                "Msg ::= SEQUENCE { id KLT.&id ({S}), v KLT.&T ({S}{@id}) }",
                "Int FROM Mine Far FROM Gone",
            ),
            _module("Third", "Seq ::= SEQUENCE { b BOOLEAN, m Msg OPTIONAL }", "Int FROM Mine Msg FROM Their"),
        ),
        dict.fromkeys(("Mine", "Their", "Third"), "module Their: 'Far' is imported from Gone, which is not available"),
    ),
    (
        "a type that needs what is not at hand",
        (
            _module("Their", "U ::= SEQUENCE { a Far, t T OPTIONAL }", "T FROM Mine Far FROM Gone"),
            _module("Mine", "T ::= SEQUENCE { u U OPTIONAL }", "U FROM Their"),
        ),
        {"Their": "'Far' is imported from Gone, which is not available", "Mine": _WHICH},
    ),
    (  # the table of a type of Their is no less Their's need where an object of Mine, which needs none, is what is read
        "an object that has such a type of another module",
        (
            _module(
                "Their",
                "KLT ::= CLASS { &id INTEGER UNIQUE, &T }\nS KLT ::= {{&id 1, &T NULL} | {&id 2, &T Far}}\n"
                "U ::= SEQUENCE { i KLT.&id ({S}), v KLT.&T ({S}{@i}), t T OPTIONAL }",
                "T FROM Mine Far FROM Gone",
            ),
            _module("Mine", "T ::= INTEGER\no KLT ::= {&id 5, &T U}", "KLT, U FROM Their"),
        ),
        {"Their": "'Far' is imported from Gone, which is not available", "Mine": ""},
    ),
    (  # and that is Their's need, though it is a value of Mine, which none has, for which it may be read first
        "a value of a type of another module, which needs what is not at hand",
        (
            _module(
                "Their",
                _KLT + "S KLT ::= {{&T Far}}\nU ::= SEQUENCE { a KLT.&T ({S}) OPTIONAL, t T OPTIONAL }",
                "T FROM Mine Far FROM Gone",
            ),
            _module("Mine", "T ::= INTEGER\nv U ::= {t 5}", "U FROM Their"),
        ),
        {"Their": "'Far' is imported from Gone, which is not available", "Mine": ""},  # which may come upon it, or not
    ),
    (
        "a name that two modules pass on to one another",
        (
            _module("Their", "KLN ::= CLASS { &n INTEGER }", "far FROM Mine"),
            _module("Mine", "U ::= INTEGER (0..far)", "KLN, far FROM Their"),
        ),
        {"Mine": "U: 'far' is imported from Their, which does not offer it", "Their": _WHICH},
    ),
    (
        "a name that a module makes itself, though it lists it in IMPORTS too",
        (
            _module("Their", "FAR ::= CLASS { &id INTEGER }", "FAR FROM Gone"),
            _module("Mine", "U ::= SEQUENCE { a FAR }", "FAR FROM Their"),
        ),
        {"Mine": "type 'FAR' is imported from Their, which does not offer it"},
    ),
    (
        "a name that a module has from two, and so passes on from neither",
        (
            _module("Their", "KLN ::= CLASS { &n INTEGER }", "far FROM Gone far FROM Away"),
            _module("Mine", "U ::= INTEGER (0..far)", "far FROM Their"),
        ),
        {"Mine": "U: 'far' is imported from Their, which does not offer it"},
    ),
    (
        "a name that a module has from one that is not at hand, and does not export",
        (
            ("Their", "Their DEFINITIONS ::= BEGIN EXPORTS KLN; IMPORTS far FROM Gone; KLN ::= CLASS { &n INTEGER } END\n"),
            _module("Mine", "U ::= INTEGER (0..far)", "far FROM Their"),
        ),
        {"Mine": "U: 'far' is imported from Their, which does not offer it"},
    ),
    *(  # what a module at hand passes on from one that is not: a type, a value, a class, an object set and a template
        (
            f"a name that a module passes on: {used}",
            (
                _module("Their", "KLN ::= CLASS { &n INTEGER }", "Far, far, FAR, Fars, Fat{} FROM Gone"),
                _module("Mine", f"T ::= INTEGER\n{used}", "KLN, Far, far, FAR, Fars, Fat{} FROM Their"),
            ),
            {"Mine": f"{where} is of Gone, which is not available"} if where else {},
        )
        for used, where in (
            ("U ::= SEQUENCE { a Far }", "module Mine: 'Far'"),
            ("U ::= INTEGER (0..far)", "U: 'far'"),
            ("U ::= SEQUENCE { a FAR.&T }", "U.a: 'FAR'"),
            ("U ::= INTEGER (KLN.&n ({Fars}))", "'Fars'"),
            ("U ::= Fat {INTEGER}", "U: 'Fat'"),
            ("v INTEGER ::= far", ""),
        )
    ),
    (
        "an object that only another module's type needs",
        (
            _module("Their", f"{_KLT}o KLT ::= {{&T Far}}\nU ::= T", "T FROM Mine Far FROM Gone"),
            _module("Mine", "T ::= SEQUENCE { a o.&T }", "o FROM Their"),
        ),
        {"Mine": "module Their: 'Far' is imported from Gone, which is not available", "Their": _WHICH},
    ),
    (
        "an object that only another module's object needs",
        (
            _module("Their", f"{_KLT}o KLT ::= {{&T Far}}\nU ::= T", "T FROM Mine Far FROM Gone"),
            _module("Mine", "T ::= INTEGER\np KLT ::= {&T SEQUENCE { a o.&T }}", "KLT, o FROM Their"),
        ),
        {},
    ),
)  # fmt: skip


def not_at_hand() -> list[tuple[str, str | None]]:
    """The modules of `NOT_AT_HAND` and `NOT_AT_HAND_BY_NAME`, each with a type that needs nothing, and their refusals."""
    return [
        (_module("Mine", f"T ::= INTEGER\n{body}", imports)[1], words)
        for table, imports in ((NOT_AT_HAND, _FAR), (NOT_AT_HAND_BY_NAME, ""))
        for body, words in table
    ]
