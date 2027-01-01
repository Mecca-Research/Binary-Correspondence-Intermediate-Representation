"""X.683 (02/2021) clause by clause: a module for each rule on parameterized assignments and the references to them, and
what the rule says of it.

The rows are as in `asn1_x680_rules`: a clause, a module body, and the words of its refusal or None where the module is
legal. `test_asn1_x683` holds the oracle to every row and says what the legal ones mean; `test_cpp_asn1_front` and
`test_cpp_asn1_lower` hold the C++ twin to the oracle over the same modules. `TOLERATED` is the notation the standard
forbids and the front end takes, each for the reason its row gives; `SETS` are modules that import from one another,
each to be read whatever order they come in, as those of `NO_SETS` are to be refused.
"""

from __future__ import annotations

from bcir.tests.asn1_x680_rules import module

_KLN = "KLN ::= CLASS { &n INTEGER }\n"
_KLT = "KLT ::= CLASS { &id INTEGER UNIQUE, &Type }\n"
_SEQ = "T {%s} ::= SEQUENCE { %s }\n"

#: Each kind of assignment with a parameter list (8.1, 8.2), and what a list is made of (8.3).
PARAMETERS = (
    ("8.3", "T {TYPE-IDENTIFIER} ::= SEQUENCE { a NULL }", "expected a type, found '{'"),
    ("8.3", "T {ABSTRACT-SYNTAX} ::= SEQUENCE { a NULL }", "expected a type, found '{'"),
    # one governed by a type in capitals is of a value, or of a value set, once that is known; text that is none, by then
    (
        "8.2",
        "v {INTEGER : n} NUM ::= {&a n}\nNUM ::= INTEGER",
        "v: '{ &a n }' is not a value: v<actual>:1:1: brace content is neither a value list",
    ),
    (
        "8.2",
        "V {INTEGER : n} NUM ::= {..., n}\nNUM ::= INTEGER",
        "V: '{ ..., n }' is not a value-set",
    ),
    ("8.2", "T {X} ::= SEQUENCE { a X }\nA ::= T {INTEGER}", None),
    ("8.2", "NUM {X} ::= SEQUENCE { a X }\nA ::= NUM {INTEGER}", None),
    ("8.2", "v {INTEGER : n} REAL ::= {mantissa n, base 2, exponent 0}\nA ::= REAL (v {5})", None),
    ("8.2", "V {INTEGER : n} INTEGER ::= {1 | n}\nA ::= SEQUENCE { a V {5} }", None),
    ("8.2", "KLS {X} ::= CLASS { &n X }\nKLT ::= KLS {INTEGER}\no KLT ::= {&n 1}", None),
    ("8.2", _KLN + "o {INTEGER : n} KLN ::= {&n n}\nS KLN ::= {o {5}}", None),
    ("8.2", _KLN + "S {KLN : o} KLN ::= {{&n 1} | o}\nR KLN ::= {S {{&n 2}}}", None),
    # one of these that is another with some of its dummies
    (
        "8.2",
        "KA {X} ::= CLASS { &x X, &n INTEGER }\nKB {X} ::= KA {X}\nKLS ::= KB {BOOLEAN}\n"
        "o KLS ::= {&x TRUE, &n 3}\nS KLS ::= {o}\nA ::= SEQUENCE { a INTEGER (S.&n), b KLS.&x }",
        None,
    ),
    (
        "8.2",
        "KA {INTEGER : v} ::= CLASS { &n INTEGER DEFAULT v }\nKB {INTEGER : v} ::= KA {v}\nKC {INTEGER : v} ::= KB {v}\n"
        "THREE ::= KC {3}\nFOUR ::= KC {4}\no THREE ::= {}\np FOUR ::= {}\n"
        "A ::= SEQUENCE { a INTEGER DEFAULT o.&n, b INTEGER DEFAULT p.&n }",
        None,
    ),
    # a parameterized name is one of the module's names (NOTE 1)
    ("8.2", "T {X} ::= SEQUENCE { a X }\nT ::= INTEGER", "T is assigned twice in this module"),
    (
        "8.2",
        "T {X} ::= SEQUENCE { a X }\nT {Y} ::= SET { a Y }",
        "T is assigned twice in this module",
    ),
    # value notation governed by a dummy is judged by each instance (NOTE 2)
    ("8.2", _SEQ % ("X", "a X DEFAULT 5") + "A ::= T {INTEGER}", None),
    (
        "8.2",
        _SEQ % ("X", "a X DEFAULT 5") + "A ::= T {BOOLEAN}",
        "an INTEGER value is not a value of BOOLEAN",
    ),
    ("8.2", _SEQ % ("X", "a X DEFAULT 5"), None),
    ("8.3", "T {} ::= INTEGER", "expected"),
    ("8.3", "T {X,} ::= SEQUENCE { a X }", "expected"),
    ("8.3", "T {X Y} ::= SEQUENCE { a X, b Y }", "expected"),
    ("8.3", "T {5} ::= INTEGER", "expected"),
    # a) without a governor a dummy stands for a type or a class, so it has a capital
    (
        "8.3 a",
        "T {n} ::= INTEGER (0..n)",
        "T: dummy n stands for a value or an object, and has no governor (X.683 8.3)",
    ),
    (
        "8.3 a",
        _KLN + "S {o} KLN ::= {o}",
        "S: dummy o stands for a value or an object, and has no governor (X.683 8.3)",
    ),
    ("8.3 a", _KLN + _SEQ % ("C", "a C.&n") + "A ::= T {KLN}", None),
    # b) with a type before it, for a value, or for a value set, which is a type wherever one stands
    ("8.3 b", _SEQ % ("INTEGER : n", "a INTEGER (0..n)") + "A ::= T {5}", None),
    ("8.3 b", _SEQ % ("INTEGER : Ns", "a Ns, b INTEGER (Ns)") + "A ::= T {{1 | 2}}", None),
    ("8.3 b", _SEQ % ("X, X : v", "a X DEFAULT v") + "A ::= T {INTEGER, 5}", None),
    (
        "8.3 b",
        _KLN + _SEQ % ("X, X : v", "a X DEFAULT v") + "A ::= T {KLN, 5}",
        "the actual for X must be a type (X.683 9.6)",
    ),
    # c) with a class before it, for an object or an object set
    ("8.3 c", _KLN + _SEQ % ("KLN : o", "a INTEGER (o.&n)") + "A ::= T {{&n 5}}", None),
    ("8.3 c", _KLN + _SEQ % ("KLN : Os", "a KLN.&n ({Os})") + "A ::= T {{{&n 5}}}", None),
    ("8.3 c", _KLN + _SEQ % ("C, C : Os", "a C.&n ({Os})") + "A ::= T {KLN, {{&n 5}}}", None),
    (
        "8.3 c",
        _KLN + _SEQ % ("C, C : Os", "a C.&n ({Os})") + "A ::= T {INTEGER, {5}}",
        "the actual for C must be an information object class (X.683 9.6)",
    ),
    # a DummyGovernor has no governor itself
    (
        "8.3",
        _SEQ % ("X, X : Y, Y : v", "a Y DEFAULT v"),
        "T: dummy v is governed by Y, which has a governor of its own (X.683 8.9)",
    ),
)

#: The scope of a dummy, which hides other references and no identifier (8.4).
_ITEMS = "E ::= ENUMERATED { a, b, c }\n"
#: An enumeration with an item that a later version added.
_LATER = "L ::= ENUMERATED { c, ..., z }\n"

SCOPE = (
    ("8.4", "T {X, X} ::= SEQUENCE { a X }", "T has two dummies X (X.683 8.4)"),
    ("8.4", "T {X, INTEGER : X} ::= SEQUENCE { a X }", "T has two dummies X (X.683 8.4)"),
    ("8.4", "N ::= BOOLEAN\n" + _SEQ % ("N", "a N") + "A ::= T {INTEGER (0..7)}", None),
    ("8.4", "T {T} ::= SEQUENCE { a T }\nA ::= T {INTEGER}", None),
    ("8.4", "X ::= SEQUENCE { t T {INTEGER} }\n" + _SEQ % ("X", "x X"), None),
    (  # and braces after it are no actual parameters, as they would be of the other
        "8.4",
        "KLP ::= CLASS { &n INTEGER, &Few INTEGER OPTIONAL } WITH SYNTAX { &n [&Few] }\nd {INTEGER : x} INTEGER (0..9 | x) ::= 0\n"
        "o {INTEGER : d} KLP ::= { d {1 | 2} }\np KLP ::= o {5}\nA ::= INTEGER (0..p.&n)\nB ::= INTEGER (p.&Few)",
        None,
    ),
    # and is no name of an item, a number, a bit or an arc, which hide it in turn (X.680 19.12, 20.11): not even an object
    *(
        ("8.4", "E ::= ENUMERATED { a, b }\n" + _KLN + body, words)
        for body, words in (
            (_SEQ % ("KLN : a", "x E DEFAULT a, y INTEGER (0..a.&n)") + "A ::= T {{&n 5}}", None),
            (
                _SEQ % ("KLN : a", "x SEQUENCE OF E DEFAULT {a, b}, y INTEGER (0..a.&n)")
                + "A ::= T {{&n 5}}",
                None,
            ),
            (
                _SEQ % ("KLN : a", "x INTEGER { a(3) } (a), y INTEGER (0..a.&n)")
                + "A ::= T {{&n 5}}",
                None,
            ),
            (
                _SEQ % ("KLN : a", "x BIT STRING { a(1) } DEFAULT {a}, y INTEGER (0..a.&n)")
                + "A ::= T {{&n 5}}",
                None,
            ),
            (
                _SEQ % ("KLN : iso", "x OBJECT IDENTIFIER DEFAULT {iso 3}, y INTEGER (0..iso.&n)")
                + "A ::= T {{&n 5}}",
                None,
            ),
            (
                _SEQ % ("KLN : a", "x U {a}, y INTEGER (0..a.&n)")
                + "U {E : v} ::= SEQUENCE { e E DEFAULT v }\nA ::= T {{&n 5}}",
                None,
            ),
            ("v {INTEGER : a} INTEGER { a(3) } (0..a) ::= a\nA ::= INTEGER (v {9})", None),
            ("v {INTEGER : a} F (CONSTRAINED BY {INTEGER : a}) ::= a\nF ::= E", None),
            (_LATER + "v {INTEGER : z} L (CONSTRAINED BY {INTEGER : z}) ::= z", None),
            (
                _LATER
                + _SEQ % ("KLN : z", "x L DEFAULT z, y INTEGER (0..z.&n)")
                + "A ::= T {{&n 5}}",
                None,
            ),
            ("v {G, G : a} G ::= a", "v is assigned its dummy a alone (X.683 8.10)"),
            ("v {E : c} E ::= c", "v is assigned its dummy c alone (X.683 8.10)"),
            (
                _SEQ % ("KLN : c", "x E DEFAULT c, y INTEGER (0..c.&n)"),
                "T: the uses of dummy c do not agree",
            ),
            (
                _SEQ % ("KLN : c", "x SEQUENCE OF E DEFAULT {c}, y INTEGER (0..c.&n)")
                + "A ::= T {{&n 5}}",
                "A[T].x: dummy c stands for a object, not a value (X.683 9.6)",
            ),
            (
                _SEQ % ("KLN : arc", "x OBJECT IDENTIFIER DEFAULT {arc 3}, y INTEGER (0..arc.&n)")
                + "A ::= T {{&n 5}}",
                "A[T].x: dummy arc stands for a object, not a value (X.683 9.6)",
            ),
            (
                _SEQ % ("KLN : c", "x U {c}, y INTEGER (0..c.&n)")
                + "U {E : v} ::= SEQUENCE { e E DEFAULT v }\nA ::= T {{&n 5}}",
                "A[T].x[U]: the actual for v: dummy c stands for a object, not a value (X.683 9.6)",
            ),
        )
    ),
    # its scope is the list it is in, too: one may be governed by another that comes after it
    ("8.4", _SEQ % ("G : v, G", "a G DEFAULT v") + "A ::= T {5, INTEGER}", None),
    (
        "8.4",
        _KLN + _SEQ % ("G : o, G", "a INTEGER (0..o.&n), b G.&n") + "A ::= T {{&n 5}, KLN}",
        None,
    ),
    (
        "8.4",
        _SEQ % ("G : v, G", "a G DEFAULT v") + "A ::= T {INTEGER, 5}",
        "must be a type (X.683 9.6)",
    ),
    ("8.4", "n INTEGER ::= 9\n" + _SEQ % ("INTEGER : n", "a INTEGER (0..n)") + "A ::= T {5}", None),
    (
        "8.4",
        _KLN
        + "o KLN ::= {&n 9}\n"
        + _SEQ % ("KLN : o", "a INTEGER (0..o.&n)")
        + "A ::= T {{&n 5}}",
        None,
    ),
    (
        "8.4",
        "KLN ::= CLASS { &b BOOLEAN }\nKLM ::= CLASS { &n INTEGER }\n"
        + _SEQ % ("KLN", "a KLN.&n")
        + "A ::= T {KLM}",
        None,
    ),
    # a name of two things in the module is one thing where it is a dummy
    (
        "8.4",
        "NUM ::= INTEGER\nKLM ::= CLASS { &n INTEGER }\nmade {NUM} NUM ::= {&n 1}\no KLM ::= made {KLM}",
        None,
    ),
    # a dummy also hides the class or the type of its name while the assignment is read
    ("8.4", "NUM ::= CLASS { &n INTEGER }\nv {NUM} NUM ::= 5\nA ::= INTEGER (v {INTEGER})", None),
    (
        "8.4",
        "NUM ::= INTEGER\nS {NUM} NUM ::= {{&n 1}}\n"
        + _KLN
        + "A ::= SEQUENCE { a KLN.&n ({S {KLN}}) }",
        None,
    ),
    # one in capitals governs as what it stands for, a type or a class, which is known of an instance
    (
        "8.4",
        "w INTEGER ::= 5\nv {NUM} NUM ::= w\nV {NUM} NUM ::= {w | w}\n"
        "A ::= SEQUENCE { a INTEGER DEFAULT v {INTEGER}, b V {INTEGER} }",
        None,
    ),
    (
        "8.4",
        _KLN + "q KLN ::= {&n 5}\no {KLS} KLS ::= q\nS {KLS} KLS ::= {q | q}\n"
        "A ::= INTEGER (o {KLN}.&n | S {KLN}.&n)",
        None,
    ),
    (
        "8.4",
        _KLN + "w INTEGER ::= 5\nv {NUM} NUM ::= w\nA ::= INTEGER (0..v {KLN})",
        "A: v is a parameterized object, used where a value is required (X.683 9.2)",
    ),
    ("8.4", "v {NUM} NUM ::= 5\na INTEGER ::= v {INTEGER}\nA ::= INTEGER (0..a)", None),
    (
        "8.4",
        "V {NUM} NUM ::= {1 | 2}\nA ::= SEQUENCE { a V {INTEGER}, b V {INTEGER (0..7)} }",
        None,
    ),
    (
        "8.4",
        "V {NUM} NUM ::= {1 | 2}\nA ::= V {ENUMERATED { x(1) }}",
        "A[V]: constraint (1 | 2): 2 is the number of no item of ENUMERATED (X.680 20)",
    ),
    (
        "8.4",
        "o {KLS} KLS ::= {&n 5}\nS {KLS} KLS ::= {{&n 6}}\n"
        + _KLN
        + "a INTEGER ::= o {KLN}.&n\nA ::= INTEGER (a | S {KLN}.&n)",
        None,
    ),
    *(
        (
            "8.4",
            f"v {{NUM}} NUM ::= 5\nV {{NUM}} NUM ::= {{1 | 2}}\n{_KLN}A ::= {use}",
            f"A[{name}]: the actual for NUM must be a type (X.683 9.6)",
        )
        for name, use in (("v", "INTEGER (0..v {KLN})"), ("V", "V {KLN}"))
    ),
    *(
        (
            "8.4",
            f"o {{KLS}} KLS ::= {{&n 5}}\nS {{KLS}} KLS ::= {{{{&n 5}}}}\nA ::= INTEGER ({use})",
            f"{name} is a parameterized {kind}, used where an object or object set is required (X.683 9.2)",
        )
        for name, kind, use in (
            ("o", "value", "0..o {INTEGER}.&n"),
            ("S", "type", "S {INTEGER}.&n"),
        )
    ),
    # what a type calls an item, a number or a bit is no reference (NOTE)
    (
        "8.4",
        _SEQ % ("INTEGER : a", "x ENUMERATED { a, b } DEFAULT a, y INTEGER (0..a)") + "A ::= T {5}",
        None,
    ),
    (
        "8.4",
        _SEQ % ("INTEGER : a", "x INTEGER { a(7) } DEFAULT a, y INTEGER DEFAULT a") + "A ::= T {5}",
        None,
    ),
    (
        "8.4",
        _SEQ % ("INTEGER : a", "x BIT STRING { a(1) } DEFAULT {a}, y INTEGER DEFAULT a")
        + "A ::= T {5}",
        None,
    ),
    ("8.4", _ITEMS + _SEQ % ("E : a", "x E DEFAULT a, y E (a)") + "A ::= T {c}", None),
    ("8.4", _SEQ % ("INTEGER : a", "x INTEGER { a(a) } DEFAULT a") + "A ::= T {5}", None),
    (
        "8.4",
        "v {INTEGER : iso} OBJECT IDENTIFIER ::= {iso member-body(2) iso}\nA ::= SEQUENCE { o OBJECT IDENTIFIER DEFAULT v {5} }",
        None,
    ),
    # the scope is the list and what follows it, of this assignment alone
    (
        "8.4",
        _SEQ % ("X", "a X") + "A ::= SEQUENCE { a X }",
        "type 'X' is referenced but never assigned",
    ),
)

#: The uses of a dummy agree, and there is one (8.5, 8.6).
_ALL_FIELDS = (
    "KLS {X, INTEGER : v, INTEGER : Vs} ::= CLASS { &one X, &two INTEGER DEFAULT v, &three INTEGER (Vs), "
    "&Four INTEGER DEFAULT {Vs} }\n"
)
USES = (
    (
        "8.5",
        _ALL_FIELDS
        + "MINE ::= KLS {BIT STRING, 123, {4 | 5 | 6}}\no MINE ::= {&one '0101'B, &three 5}",
        None,
    ),
    (
        "8.5",
        _ALL_FIELDS + "MINE ::= KLS {BIT STRING, 123, {4 | 5 | 6}}\no MINE ::= {&one 5, &three 5}",
        "o.&one: an INTEGER value is not a value of BIT STRING",
    ),
    (
        "8.5",
        _SEQ % ("X", "a X, b X.&n"),
        "T: the uses of dummy X do not agree with one another, or not with its governor (X.683 8.5)",
    ),
    ("8.5", _SEQ % ("INTEGER : V", "a V.&n"), "the uses of dummy V do not agree"),
    ("8.5", _KLN + _SEQ % ("KLN : S", "a S"), "the uses of dummy S do not agree"),
    ("8.5", _KLN + _SEQ % ("KLN : o", "a INTEGER DEFAULT o"), "the uses of dummy o do not agree"),
    # what a dummy in capitals governs is a value or an object, a value set or an object set, by what that stands for
    *(
        ("8.5", body, None)
        for body in (
            "KLS {G, INTEGER : d} ::= CLASS { &f G DEFAULT d }\nMINE ::= KLS {INTEGER, 5}",
            "KLS {G, G : d} ::= CLASS { &f G DEFAULT d, &g INTEGER DEFAULT d }\nMINE ::= KLS {INTEGER, 5}",
            _KLN
            + "KLS {G, G : d} ::= CLASS { &f G DEFAULT d, &g INTEGER DEFAULT d.&n }\nMINE ::= KLS {KLN, {&n 5}}",
            "KLS {G, INTEGER : D} ::= CLASS { &F G DEFAULT {D} }\nMINE ::= KLS {INTEGER, {5 | 6}}",
            "KLS {G, G : D} ::= CLASS { &F G DEFAULT {D}, &g INTEGER (D) }\nMINE ::= KLS {INTEGER, {5 | 6}}",
            "V {G, INTEGER : n} G ::= {n}\nA ::= INTEGER (V {INTEGER, 5})",
            "v {G, INTEGER : n} G ::= {n}\nL ::= SEQUENCE OF INTEGER\nA ::= SEQUENCE { l L DEFAULT v {L, 5} }",
        )
    ),
    (
        "8.5",
        "KLS {G, G : d} ::= CLASS { &f G DEFAULT d, &g INTEGER DEFAULT d, &h INTEGER DEFAULT d.&n }",
        "KLS: the uses of dummy d do not agree with one another, or not with its governor (X.683 8.5)",
    ),
    (
        "8.5",
        _KLN + "KLS {G, INTEGER : d} ::= CLASS { &f G DEFAULT d }\nMINE ::= KLS {KLN, 5}",
        "dummy d stands for a value, where object",
    ),
    (
        "8.5",
        _SEQ % ("INTEGER : n", "a INTEGER (0..n.&n)") + "A ::= T {5}",
        "dummy n stands for a value, where object",
    ),
    (
        "8.5",
        _KLN + _SEQ % ("KLN : o", "a INTEGER (0..o)") + "A ::= T {{&n 5}}",
        "dummy o stands for a object, not a value",
    ),
    ("8.5", _SEQ % ("X", "a X {INTEGER}"), "the uses of dummy X do not agree"),
    # one that is only handed on is what the other assignment takes
    (
        "8.5",
        "U {C} ::= SEQUENCE { a C.&n }\n" + _KLN + _SEQ % ("C", "u U {C}") + "A ::= T {KLN}",
        None,
    ),
    (
        "8.5",
        "U {C} ::= SEQUENCE { a C.&n }\n" + _SEQ % ("C", "u U {C}") + "A ::= T {INTEGER}",
        "the actual for C must be an information object class (X.683 9.6)",
    ),
    ("8.6", _SEQ % ("X", "a INTEGER"), "T: dummy X is not used (X.683 8.6)"),
    ("8.6", _SEQ % ("X, INTEGER : n", "a X"), "T: dummy n is not used (X.683 8.6)"),
    ("8.6", "KLS {X} ::= CLASS { &n INTEGER }", "KLS: dummy X is not used (X.683 8.6)"),
    ("8.6", "v {X} INTEGER ::= 5", "v: dummy X is not used (X.683 8.6)"),
    (
        "8.6",
        "KLS {X} ::= MINE\nMINE ::= CLASS { &n INTEGER }",
        "KLS: dummy X is not used (X.683 8.6)",
    ),
    # used only where the lexical items around it are kept as text, or as another's governor
    ("8.6", _SEQ % ("X, X : v", "a INTEGER (0..v)") + "A ::= T {INTEGER, 5}", None),
    ("8.6", "T {X} ::= OCTET STRING (CONTAINING X)\nA ::= T {INTEGER}", None),
    (
        "8.6",
        "T {X} ::= OCTET STRING (CONSTRAINED BY { -- the encoding of -- X })\nA ::= T {INTEGER}",
        None,
    ),
    (
        "8.6",
        "T {INTEGER : n} ::= OCTET STRING (CONSTRAINED BY {} ! INTEGER : n)\nA ::= T {5}",
        None,
    ),
    ("8.6", "T {INTEGER : n} ::= INTEGER (0..7, ... ! n)\nA ::= T {5}", None),
    ("8.6", "T {X} ::= INTEGER (0..7, ... ! X : 5)\nA ::= T {INTEGER}", None),
    ("8.6", _KLN + "S {INTEGER : n} KLN ::= {{&n n}}\nA ::= SEQUENCE { a KLN.&n ({S {5}}) }", None),
    ("8.6", "E {INTEGER : n} ::= ENUMERATED { a(n), b }\nA ::= E {5}", None),
    ("8.6", "E {INTEGER : n} ::= [n] INTEGER\nA ::= E {5}", None),
    (
        "8.6",
        "v {INTEGER : n} OBJECT IDENTIFIER ::= {1 2 n}\nA ::= SEQUENCE { a OBJECT IDENTIFIER DEFAULT v {5} }",
        None,
    ),
    # no value, value set, object or object set is defined by itself
    (
        "8.6",
        "v {INTEGER : n} INTEGER ::= v {n}",
        "value v is defined in terms of itself (X.683 8.6)",
    ),
    (
        "8.6",
        "v {INTEGER : n} INTEGER ::= w {n}\nw {INTEGER : n} INTEGER ::= v {n}",
        "value v is defined in terms of itself (X.683 8.6)",
    ),
    (
        "8.6",
        "v {INTEGER : n} Pair ::= {a n, b v {n}}\nPair ::= SEQUENCE { a INTEGER, b Pair OPTIONAL }",
        "value v is defined in terms of itself (X.683 8.6)",
    ),
    *(
        ("8.6", body, "value v is defined in terms of itself (X.683 8.6)")
        for body in (
            "v {INTEGER : n} List ::= {{}, v {n}}\nList ::= SEQUENCE OF List",
            "v {INTEGER : n} List ::= {v {n}}\nList ::= SEQUENCE OF List\nA ::= SEQUENCE { l List DEFAULT v {5} }",
            "v {INTEGER : n} OBJECT IDENTIFIER ::= {1 2 v {n}}",
        )
    ),
    (
        "8.6",
        _KLN + "o {INTEGER : n} KLN ::= o {n}",
        "object o is defined in terms of itself (X.683 8.6)",
    ),
    (
        "8.6",
        _KLN + "S {KLN : o} KLN ::= {o | S {o}}",
        "object set S is defined in terms of itself (X.683 8.6)",
    ),
    ("8.6", "V {INTEGER : n} INTEGER ::= {n | V {n}}", "type V leads back to itself"),
)

#: What leads back to itself: with which actuals (8.7), and to an end (8.8).
RECURSION = (
    ("8.7", _SEQ % ("X", "a X, next T {X} OPTIONAL") + "A ::= T {INTEGER}", None),
    (
        "8.7",
        _SEQ % ("X", "a X, next T {[0] X} OPTIONAL"),
        "T: T leads back to it, and has an actual that holds a dummy among other notation (X.683 8.7)",
    ),
    ("8.7", _SEQ % ("X", "a X, next T {X (5)} OPTIONAL"), "among other notation (X.683 8.7)"),
    (
        "8.7",
        _SEQ % ("X", "a X, b SEQUENCE { z NULL } (T {SEQUENCE { a X }}) OPTIONAL"),
        "among other notation (X.683 8.7)",
    ),
    ("8.6", "v {INTEGER : n} INTEGER (0..v {n}) ::= 5", "value v is defined in terms of itself"),
    (
        "8.8",
        _SEQ % ("X", "a X, t OCTET STRING (CONTAINING T {X})"),
        "type T leads back to itself, and neither",
    ),
    (
        "8.8",
        _SEQ % ("X", "a X, t OCTET STRING (CONTAINING T {X}) OPTIONAL") + "A ::= T {NULL}",
        None,
    ),
    (
        "8.7",
        _SEQ % ("X", "a X, next T {SEQUENCE OF X} OPTIONAL"),
        "among other notation (X.683 8.7)",
    ),
    (
        "8.7",
        _SEQ % ("INTEGER : V", "a V, next T {{V}} OPTIONAL"),
        "among other notation (X.683 8.7)",
    ),
    ("8.7", _SEQ % ("INTEGER : V", "a V, next T {V} OPTIONAL") + "A ::= T {{1..5}}", None),
    ("8.7", _SEQ % ("INTEGER : n", "a INTEGER (0..n), next T {n} OPTIONAL") + "A ::= T {5}", None),
    # an actual that holds no dummy ends in one instance
    ("8.7", _SEQ % ("X", "a X, next T {[0] INTEGER} OPTIONAL") + "A ::= T {BOOLEAN}", None),
    # each reference along the way
    (
        "8.7",
        _SEQ % ("X", "a X, u U {X} OPTIONAL") + "U {Y} ::= SEQUENCE OF T {Y}\nA ::= T {INTEGER}",
        None,
    ),
    (
        "8.7",
        _SEQ % ("X", "a X, u U {X} OPTIONAL") + "U {Y} ::= SEQUENCE OF T {[0] Y}",
        "U: T leads back to it, and has an actual",
    ),
    (
        "8.7",
        _KLT
        + _SEQ % ("C", "a C.&id, u U {C.&id} OPTIONAL")
        + "U {X} ::= SEQUENCE { x X, t T {KLT} OPTIONAL }",
        "T: U leads back to it, and has an actual",
    ),
    (
        "8.7",
        _SEQ % ("X, Y", "a X, b Y, next T {Y, X} OPTIONAL") + "A ::= T {INTEGER, BOOLEAN}",
        None,
    ),
    # a type of the module, handed on by a template, is that type
    (
        "8.7",
        "U {X} ::= SEQUENCE { x X }\nN ::= INTEGER (0..7)\n"
        + _SEQ % ("Y", "a U {N}, b U {Y}")
        + "A ::= T {BOOLEAN}",
        None,
    ),
    # and one that is on no such way may have any
    (
        "8.7",
        _SEQ % ("X", "a X, u U {[0] X}, next T {X} OPTIONAL")
        + "U {Y} ::= SEQUENCE { b Y }\nA ::= T {INTEGER}",
        None,
    ),
    (
        "8.8",
        _SEQ % ("X", "a X, next T {X}"),
        "type T leads back to itself, and neither through what is OPTIONAL nor through a choice with an "
        "alternative that does not (X.683 8.8)",
    ),
    ("8.8", "T {X} ::= SET { a X, next T {X} }", "type T leads back to itself"),
    ("8.8", "T {X} ::= CHOICE { a X, next T {X} }\nA ::= T {INTEGER}", None),
    (
        "8.8",
        "T {X} ::= CHOICE { a SEQUENCE { x X, t T {X} }, b T {X} }",
        "type T leads back to itself",
    ),
    (
        "8.8",
        "T {X} ::= CHOICE { a SEQUENCE { x X, t T {X} OPTIONAL }, b T {X} }\nA ::= T {INTEGER}",
        None,
    ),
    (
        "8.8",
        _SEQ % ("X", "a X, u U {X}") + "U {X} ::= SEQUENCE { b X, t T {X} }",
        "type T leads back to itself",
    ),
    (
        "8.8",
        _SEQ % ("X", "a X, u U {X}")
        + "U {X} ::= SEQUENCE { b X, t T {X} OPTIONAL }\nA ::= T {INTEGER}",
        None,
    ),
    (
        "8.8",
        _SEQ % ("X", "a X, b B") + "B ::= SEQUENCE { t T {INTEGER} }",
        "type T leads back to itself",
    ),
    ("8.8", _SEQ % ("X", "a X, b B") + "B ::= SEQUENCE { t T {INTEGER} OPTIONAL }", None),
    ("8.8", "T {X} ::= [1] T {X}", "type T leads back to itself"),
    # the other kinds never, whether the spelling of the governor says that it is a type, or its definition
    *(
        (
            "8.6",
            f"v {{INTEGER : n}} {of} ::= {{a n, b v {{n}}}}\n{of} ::= SEQUENCE {{ a INTEGER, b {of} OPTIONAL }}",
            "value v is defined in terms of itself (X.683 8.6)",
        )
        for of in ("Pair", "PAIR")
    ),
    *(
        (
            "8.6",
            f"V {{INTEGER : n}} {of} ::= {{n | V {{n}}}}\n{of} ::= INTEGER",
            "type V leads back to itself",
        )
        for of in ("Num", "NUM")
    ),
    (
        "8.6",
        _KLN + "S {INTEGER : n} KLN ::= {{&n n} | S {n}}",
        "object set S is defined in terms of itself (X.683 8.6)",
    ),
    ("8.8", "T {X} ::= [1] T {X} (CONSTRAINED BY {})", "type T leads back to itself"),
    ("8.8", _SEQ % ("X", "a X, next T {X} DEFAULT {a 5}"), "type T leads back to itself"),
    # nor is a type one that is only a reference to itself, whatever a template says on the way
    *(
        ("8.8", body, f"B is defined only as a reference to itself ({way})")
        for body, way in (
            ("P {X} ::= X (CONSTRAINED BY {})\nB ::= P {B}", "B -> P{...} -> B"),
            ("P {X} ::= X (CONSTRAINED BY {})\nB ::= P {[1] B}", "B -> P{...} -> B"),
            (_KLT + "o {X} KLT ::= {&id 1, &Type X}\nB ::= o {B}.&Type", "B -> o.&Type -> B"),
            (
                _KLT + "o {X} KLT ::= {&id 1, &Type X}\nP {KLT : o} ::= o.&Type\nB ::= P {o {B}}",
                "B -> P{...} -> o.&Type -> B",
            ),
        )
    ),
    (
        "8.8",
        _KLT + "o {X} KLT ::= {&id 1, &Type X}\nB ::= SEQUENCE { COMPONENTS OF o {B}.&Type }",
        "COMPONENTS OF B includes itself",
    ),
    (
        "8.8",
        _KLT
        + "o {X} KLT ::= {&id 1, &Type X}\nB ::= SEQUENCE { COMPONENTS OF o {SEQUENCE { b B OPTIONAL }}.&Type }",
        None,
    ),
    ("8.8", "KLS {X} ::= CLASS { &v X, &o MINE }\nMINE ::= KLS {INTEGER}", "OPTIONAL"),
    (
        "8.8",
        "KLS {X} ::= CLASS { &v X, &o MINE OPTIONAL }\nMINE ::= KLS {INTEGER}\no MINE ::= {&v 1, &o {&v 2}}",
        None,
    ),
)

#: Governors, and a right side that is a dummy and nothing else (8.9 to 8.11).
GOVERNORS = (
    (
        "8.9",
        _SEQ % ("INTEGER : n, INTEGER (0..n) : m", "a INTEGER DEFAULT m"),
        "T: dummy m is governed by n, which has a governor of its own (X.683 8.9)",
    ),
    (
        "8.9",
        _KLN + _SEQ % ("KLN : S, KLN.&n ({S}) : v", "a INTEGER DEFAULT v"),
        "T: dummy v is governed by S, which has a governor of its own (X.683 8.9)",
    ),
    (
        "8.9",
        _SEQ % ("X, SEQUENCE OF X : v", "a SEQUENCE OF X DEFAULT v") + "A ::= T {INTEGER, {1, 2}}",
        None,
    ),
    (
        "8.9",
        "U {X} ::= SEQUENCE { x X }\n"
        + _SEQ % ("X, U {X} : v", "a U {X} DEFAULT v")
        + "A ::= T {INTEGER, {x 5}}",
        None,
    ),
    ("8.9", _KLT + _SEQ % ("C, C.&id : v", "a C.&id DEFAULT v") + "A ::= T {KLT, 5}", None),
    ("8.10", "T {X} ::= X", "T is assigned its dummy X alone (X.683 8.10)"),
    ("8.10", "T {INTEGER : V} ::= V", "T is assigned its dummy V alone (X.683 8.10)"),
    ("8.10", "v {INTEGER : n} INTEGER ::= n", "v is assigned its dummy n alone (X.683 8.10)"),
    (
        "8.10",
        "KLS {C} ::= C\n" + _KLN + "MINE ::= KLS {KLN}",
        "KLS is assigned its dummy C alone (X.683 8.10)",
    ),
    ("8.10", _KLN + "o {KLN : p} KLN ::= p", "o is assigned its dummy p alone (X.683 8.10)"),
    ("8.10", "T {X} ::= [0] X\nA ::= T {INTEGER}", None),
    ("8.10", "V {INTEGER : W} INTEGER ::= {W}\nA ::= V {{1..5}}", None),
    ("8.10", _KLN + "S {KLN : R} KLN ::= {R}\nA ::= SEQUENCE { a KLN.&n ({S {{{&n 1}}}}) }", None),
    ("8.11", _SEQ % ("X : X", "a X"), "T: dummy X is governed by itself (X.683 8.11)"),
    (
        "8.11",
        _SEQ % ("INTEGER (0..n) : n", "a INTEGER DEFAULT n"),
        "T: dummy n is governed by itself (X.683 8.11)",
    ),
    (
        "8.11",
        _SEQ % ("T {5} : v", "a INTEGER, b BOOLEAN DEFAULT v"),
        "T: the governor of dummy v needs T itself (X.683 8.11)",
    ),
    (
        "8.11",
        _SEQ % ("U {5} : v", "a INTEGER DEFAULT v")
        + "U {INTEGER : n} ::= SEQUENCE { t T {{}} OPTIONAL, m INTEGER DEFAULT n }",
        "needs T itself (X.683 8.11)",
    ),
    # in a constraint of it too, where that says so by an instance
    *(
        ("8.11", body, f"{name}: the governor of dummy {dummy} needs {name} itself (X.683 8.11)")
        for name, dummy, body in (
            ("T", "v", "T {INTEGER (T {2}) : v} ::= INTEGER (v)"),
            ("T", "v", "T {INTEGER (T {2}) : v} ::= INTEGER (v)\nA ::= T {1}"),
            (
                "T",
                "v",
                "T {INTEGER (U {2}) : v} ::= INTEGER (v)\nU {INTEGER (T {2}) : v} ::= INTEGER (v)",
            ),
            (
                "T",
                "v",
                "T {OCTET STRING (CONTAINING T {'00'H}) : v} ::= SEQUENCE { a OCTET STRING DEFAULT v }",
            ),
            (
                "v",
                "n",
                "v {INTEGER (0..v {1}) : n} List ::= {n n}\nList ::= SEQUENCE { n INTEGER }",
            ),
        )
    ),
    # by whatever way the type that governs it leads back, whichever is written first, used or not
    *(
        ("8.11", body, f"T: the governor of dummy {dummy} needs T itself (X.683 8.11)")
        for dummy, first, second in (
            ("v", _SEQ % ("B : v", "a B DEFAULT v"), "B ::= SEQUENCE { t T {{}} OPTIONAL }"),
            ("Vs", _SEQ % ("B : Vs", "a B (Vs)"), "B ::= SEQUENCE { t T {{{}}} OPTIONAL }"),
            (
                "v",
                "L ::= SEQUENCE { a [1] B OPTIONAL }\n" + _SEQ % ("L : v", "c L DEFAULT v"),
                "B ::= T {{}}",
            ),
            (
                "Vs",
                "L ::= SEQUENCE { a [1] B OPTIONAL }\n" + _SEQ % ("L : Vs", "c L (Vs)"),
                "B ::= CHOICE { t T {{{}}}, n NULL }",
            ),
            (
                "v",
                "L ::= SEQUENCE { a [1] B OPTIONAL }\n"
                + _SEQ % ("SEQUENCE OF L : v", "c SEQUENCE OF L DEFAULT v"),
                "B ::= T {{}}",
            ),
            (
                "v",
                _SEQ % ("U {L} : v", "c U {L} DEFAULT v") + "U {Y} ::= SEQUENCE { y Y OPTIONAL }",
                "L ::= SEQUENCE { a T {{}} OPTIONAL }",
            ),
            (
                "v",
                _SEQ % ("L : v", "a L DEFAULT v") + "L ::= SEQUENCE { COMPONENTS OF N }",
                "N ::= SEQUENCE { t T {{}} OPTIONAL }",
            ),
            (
                "v",
                _SEQ % ("a < L : v", "c INTEGER DEFAULT v"),
                "L ::= CHOICE { a INTEGER, t T {5} }",
            ),
        )
        for body in (f"{first}\n{second}", f"{second}\n{first}")
    ),
    # a dummy hides the type of its name; and what governs it here leads back only by what an instance is of
    (
        "8.11",
        _SEQ % ("X, X : v", "c X DEFAULT v") + "X ::= SEQUENCE { t T {INTEGER, 5} OPTIONAL }",
        None,
    ),
    *(
        ("8.11", body, None)
        for first, second in (
            (
                "L ::= SEQUENCE { a [1] B OPTIONAL }\n" + _SEQ % ("X, X : v", "c X DEFAULT v"),
                "B ::= T {L, {}}",
            ),
        )
        for body in (f"{first}{second}", f"{second}\n{first}")
    ),
    # nor by what another template has, whose dummy has the name of an instance of this one, or by an actual given to none
    (
        "8.11",
        "S {A : v} ::= SEQUENCE { a A DEFAULT v }\nA ::= T {{}}\n"
        + _SEQ % ("B : v", "a B DEFAULT v, t T {v} OPTIONAL")
        + "B ::= SEQUENCE { n INTEGER OPTIONAL }",
        None,
    ),
    (
        "8.11",
        _SEQ % ("X, X : v", "a X DEFAULT v, y Y OPTIONAL")
        + "Y ::= SEQUENCE { x X OPTIONAL }\nX ::= SEQUENCE { t T {INTEGER, 5} OPTIONAL }",
        None,
    ),
    # one whose governor's kind is known by the template alone may be of the type that the instance defines
    *(
        ("8.11", body, None)
        for body in (
            "P {X, X : d} ::= INTEGER { one (1) } (CONSTRAINED BY {X : d})\nT ::= P {T, 0}",
            "P {X, X : d} ::= INTEGER (0..d)\nT ::= P {T, 5}",
        )
    ),
)

#: What a value or a value set is of, and what governs it (8.12, 8.13, X.680 C.6.3 to C.6.5).
_FAR = "FAR ::= [5] INTEGER (0..99)\nfar FAR ::= 7\n"
#: A value set that nothing but its governor holds to anything.
_HOLDS = "T {Few : S} ::= OCTET STRING (CONSTRAINED BY {S})\nA ::= T {{%s}}"

ACTUALS = (
    # two actuals that are equal, of which one is of the governor's definition and the other is not (X.680 C.6.1)
    *(
        (
            "8.12",
            "A ::= SEQUENCE { i INTEGER (0..7) }\nB ::= SEQUENCE { i INTEGER }\n" + body,
            f"U[P]: the actual for {said}: the two definitions are apart at i",
        )
        for body, said in (
            (
                "a A ::= {i 1}\nb B ::= {i 1}\nP {B : v} ::= SEQUENCE { x B DEFAULT v }\nT ::= P {b}\nU ::= P {a}",
                "v: 'a' is a value of A, which is none of B",
            ),
            (
                "V A ::= {{i 1}}\nW B ::= {{i 1}}\nP {B : V} ::= SEQUENCE { x B (V) }\nT ::= P {W}\nU ::= P {V}",
                "V: contained subtype V is of type A, not a subtype of B",
            ),
        )
    ),
    (
        "8.12",
        "T {INTEGER : S} ::= OCTET STRING (CONSTRAINED BY {S})\nA ::= T {{SIZE (5)}}",
        "A[T]: the actual for S: constraint (SIZE (5)): SIZE constrains a string",
    ),
    *(
        ("8.12", "Few ::= INTEGER (0..5)\nMany ::= INTEGER (10..20)\n" + _HOLDS % given, words)
        for given, words in (
            ("3 | 5", None),
            (
                "Many",
                "the actual for S: contained subtype Many shares no value with the type that governs",
            ),
            (
                "7",
                "the actual for S: constraint (7) names 7, which the type it is applied to does not have",
            ),
        )
    ),
    # an object, and a set of them, is of the class that governs it, and an instance of a class is one with another only
    # where they have the same actuals
    *(
        ("8.12", "KLN ::= CLASS { &n INTEGER }\nKLM ::= CLASS { &n INTEGER }\n" + body, words)
        for body, words in (
            (
                "o KLM ::= {&n 5}\nT {KLN : p} ::= INTEGER (0..p.&n)\nA ::= T {o}",
                "the actual for p: o is an object of KLM, not of KLN (X.683 8.12)",
            ),
            (
                "Os KLM ::= {{&n 5}}\nT {KLN : S} ::= INTEGER (S.&n)\nA ::= T {Os}",
                "the actual for S: Os is an object set of KLM, not of KLN (X.683 8.12)",
            ),
        )
    ),
    *(
        (
            "8.12",
            "KLS {X} ::= CLASS { &x X }\nKLA ::= KLS {INTEGER}\nKLB ::= KLS {%s}\no KLA ::= {&x 5}\n"
            % actual
            + "T {KLB : p} ::= SEQUENCE { a KLB.&x DEFAULT p.&x }\nA ::= T {o}",
            words,
        )
        for actual, words in (
            ("INTEGER", None),
            ("BOOLEAN", "the actual for p: o is an object of KLA, not of KLB (X.683 8.12)"),
        )
    ),
    # and what a parameterized value is of a type is one of another only where the two map (X.680 C.5)
    *(
        (
            "8.12",
            'v {INTEGER : n} GeneralString (SIZE (0..n)) ::= "ab"\n'
            f"A ::= SEQUENCE {{ s {wanted} DEFAULT v {{5}} }}",
            words,
        )
        for wanted, words in (
            ("GeneralString (SIZE (2))", None),
            (
                "UTF8String",
                "'v' is a value of GeneralString, which is none of UTF8String (X.680 C.6.1)",
            ),
        )
    ),
    (
        "8.12",
        _SEQ % ("INTEGER : n", "a INTEGER DEFAULT n") + "A ::= T {TRUE}",
        "the actual for n: a BOOLEAN value is not a value of INTEGER",
    ),
    (
        "8.12",
        _SEQ % ("INTEGER : n", "a INTEGER DEFAULT n") + "b BOOLEAN ::= TRUE\nA ::= T {b}",
        "'b' is a value of BOOLEAN, which is none of INTEGER (X.680 C.6.1)",
    ),
    ("8.12", _FAR + _SEQ % ("INTEGER : n", "a INTEGER DEFAULT n") + "A ::= T {far}", None),
    ("8.12", _SEQ % ("INTEGER : V", "a V") + "A ::= T {{TRUE}}", "INTEGER"),
    (
        "8.12",
        _SEQ % ("INTEGER : V", "a V") + "A ::= T {BOOLEAN}",
        "BOOLEAN, not a subtype of INTEGER",
    ),
    ("8.12", _FAR + _SEQ % ("INTEGER : V", "a V") + "A ::= T {FAR}", None),
    ("8.12", _SEQ % ("INTEGER : V", "a V") + "A ::= T {INTEGER}", None),
    ("8.12", _SEQ % ("INTEGER : V", "a V") + "A ::= T {INTEGER (0..5)}", None),
    ("8.12", _SEQ % ("INTEGER : V", "a V") + "A ::= T {{INTEGER (0..5) | 9}}", None),
    (
        "8.12",
        _SEQ
        % ("REAL : V", "a V, b REAL (0 | V)")
        + "A ::= SEQUENCE { a T {{WITH COMPONENTS {..., base (2)}}}, b T {{0.5..1.5}}, "
        "c T {{WITH COMPONENTS {mantissa (1..5), base (10), exponent (0)} | 0}} }",
        None,
    ),
    # a value handed on is one the next governor has too
    (
        "8.12",
        "U {BOOLEAN : b} ::= SEQUENCE { u BOOLEAN DEFAULT b }\n"
        + _SEQ % ("INTEGER : n", "a U {n}")
        + "A ::= T {5}",
        "the actual for b: dummy n is a value of INTEGER, which is none of BOOLEAN (X.680 C.6.1)",
    ),
    (
        "8.12",
        "U {IA5String : W} ::= SEQUENCE { u W }\n"
        + _SEQ % ("INTEGER : V", "a U {V}")
        + "A ::= T {{MIN..MAX}}",
        "each value of the set is a value of INTEGER, which is none of IA5String (X.680 C.6.1)",
    ),
    # a dummy's value belongs wherever it is used
    (
        "8.13",
        _SEQ % ("REAL : n", "a INTEGER (0..n)") + "A ::= T {5}",
        "dummy n is a value of REAL, which is none of INTEGER (X.680 C.6.1)",
    ),
    (
        "8.13",
        _SEQ % ("INTEGER : n", "a REAL (0..n)") + "A ::= T {5}",
        "dummy n is a value of INTEGER, which is none of REAL (X.680 C.6.1)",
    ),
    (
        "8.13",
        _SEQ % ("REAL : n", "a OCTET STRING (SIZE (n))") + "A ::= T {5}",
        "dummy n is a value of REAL, which is none of INTEGER (X.680 C.6.1)",
    ),
    (
        "8.13",
        _SEQ % ("REAL : n", "a [n] INTEGER") + "A ::= T {5}",
        "dummy n is a value of REAL, which is none of INTEGER (X.680 C.6.1)",
    ),
    (
        "8.13",
        _SEQ % ("BOOLEAN : n", "a INTEGER DEFAULT n") + "A ::= T {TRUE}",
        "dummy n is a value of BOOLEAN, which is none of INTEGER (X.680 C.6.1)",
    ),
    (
        "8.13",
        _SEQ % ("BOOLEAN : V", "a INTEGER (V)") + "A ::= T {{TRUE}}",
        "contained subtype V is of type BOOLEAN, not a subtype of INTEGER",
    ),
    (
        "8.13",
        _SEQ % ("GeneralString : s", "a IA5String (s)") + 'A ::= T {"a"}',
        "dummy s is a value of GeneralString, which is none of IA5String (X.680 C.6.1)",
    ),
    ("8.13", _SEQ % ("PrintableString : s", "a IA5String (s)") + 'A ::= T {"a"}', None),
    (
        "8.13",
        _SEQ
        % (
            "INTEGER : n",
            "a [n] REAL (0..{mantissa n, base 10, exponent n}), b ENUMERATED { c(n) }",
        )
        + "A ::= T {5}",
        None,
    ),
    # a value set of lists, or of types with components, by the inner type constraint that says which (X.680 51.8)
    (
        "9.6",
        _SEQ
        % ("L : V", "a L (V)")
        + "L ::= SEQUENCE OF INTEGER\nA ::= T {{WITH COMPONENT (1..5)}}\n"
        "B ::= T {{WITH COMPONENT (CONSTRAINED BY {})}}\nC ::= T {{{1, 2} | {}}}",
        None,
    ),
    (
        "9.6",
        _SEQ
        % ("R : V", "a R (V)")
        + "R ::= SEQUENCE { a INTEGER OPTIONAL, b OCTET STRING, c REAL }\n"
        "A ::= T {{WITH COMPONENTS {..., a PRESENT, b (CONTAINING INTEGER ENCODED BY {2 1 2 1})}}}\n"
        "B ::= T {{WITH COMPONENTS {..., a ABSENT, c (WITH COMPONENTS {..., base (2)})}}}",
        None,
    ),
    (
        "9.6",
        _SEQ % ("L : V", "a L (V)")
        + "L ::= SEQUENCE OF INTEGER\nA ::= T {{WITH COMPONENTS {..., a PRESENT}}}",
        "WITH COMPONENTS constrains a type with components, not",
    ),
)

#: An object with a field for each way an object or a set of them comes out of another.
_HELD = (
    "KLS ::= CLASS { &n INTEGER, &o KLS OPTIONAL, &O KLS OPTIONAL }\no KLS ::= {&n 5, &o {&n 7}, &O {{&n 8} | {&n 9}}}\n"
    "ob {INTEGER : v} KLS ::= {&n v}\nOb {INTEGER : v} KLS ::= {{&n v} | {&n 2}}\n"
    "T {KLS : p} ::= INTEGER (0..p.&n)\nU {KLS : S} ::= INTEGER (S.&n)\n"
)
_VALUE_OF_N = "v {INTEGER : n} REAL ::= {mantissa n, base 2, exponent 0}\n"

#: References with actual parameters (9).
REFERENCES = (
    # one instance for what means the same, however it is written
    *(
        (
            "9.7",
            f"{given}T {{{dummy}}} ::= SEQUENCE {{ a {body} }}\nA ::= T {{{first}}}\nB ::= T {{{other}}}\n"
            f"C ::= SEQUENCE {{ a T {{{first}}}, b T {{{other}}} }}",
            None,
        )
        for given, dummy, body, first, other in (
            ("one INTEGER ::= 1\n", "INTEGER : n", "INTEGER (0..n)", "1", "one"),
            ("one INTEGER ::= 1\n", "INTEGER : V", "INTEGER (V)", "{1 | 2}", "{one | 2}"),
            (_KLN + "o KLN ::= {&n 1}\n", "KLN : p", "INTEGER (0..p.&n)", "o", "{&n 1}"),
            (_KLN + "o KLN ::= {&n 1}\n", "KLN : S", "KLN.&n ({S})", "{o}", "{{&n 1}}"),
        )
    ),
    # and one each for sets that only a number tells apart, though that is known only once the types with the instances are
    *(
        (
            "9.7",
            f"U ::= SEQUENCE {{ a A OPTIONAL, b B OPTIONAL }}\nA ::= T {{{{{first}}}}}\nB ::= T {{{{{second}}}}}\n"
            f"T {{{what} : V}} ::= SEQUENCE {{ a {what} (V) }}\nL ::= SEQUENCE OF INTEGER\nR ::= SEQUENCE {{ n INTEGER }}\n"
            "v INTEGER ::= o.&n\nw INTEGER ::= p.&n\nKLS ::= CLASS { &n INTEGER, &u U }\n"
            "o KLS ::= {&n 5, &u {}}\np KLS ::= {&n 7, &u {}}",
            None,
        )
        for what, first, second in (
            ("L", "WITH COMPONENT (0..v)", "WITH COMPONENT (0..w)"),
            ("R", "WITH COMPONENTS {n (v)}", "WITH COMPONENTS {n (w)}"),
        )
    ),
    # a name written with braces in IMPORTS is known for what it is without its module
    (
        "9.2",
        "IMPORTS T {} FROM Absent;\nA ::= T",
        "A: T is parameterized, and is written without its actual parameters (X.683 9.2)",
    ),
    # braces after a name in the syntax of a class are its actual parameters where it is a parameterized one's, and the
    # next field where it is not
    *(
        (
            "9.2",
            "KLS ::= CLASS { &v INTEGER, &Set INTEGER } WITH SYNTAX { &v &Set }\n" + body,
            None,
        )
        for body in (
            "v INTEGER ::= 5\no KLS ::= {v {1 | 2}}",
            "v {INTEGER : n, INTEGER : m} INTEGER (n..m) ::= 5\no KLS ::= {v {3, 7} {1 | 2}}",
        )
    ),
    (
        "9.1",
        "EXPORTS T {}, v {}, KLS {}, o {}, S {};\n"
        + _SEQ % ("X", "a X")
        + "v {INTEGER : n} REAL ::= {mantissa n, base 2, exponent 0}\nKLS {X} ::= CLASS { &x X }\n"
        + _KLN
        + "o {INTEGER : n} KLN ::= {&n n}\nS {KLN : p} KLN ::= {p}",
        None,
    ),
    ("9.1", "EXPORTS T;\n" + _SEQ % ("X", "a X"), None),
    (
        "9.1",
        "EXPORTS T {};\nT ::= INTEGER",
        "EXPORTS lists T {}, which is no parameterized assignment (X.683 9.1)",
    ),
    ("9.1", "EXPORTS T {X};\n" + _SEQ % ("X", "a X"), "expected ';', found '{'"),
    *(
        (
            "9.2",
            body,
            f"{name} is parameterized, and is written without its actual parameters (X.683 9.2)",
        )
        for name, body in (
            ("T", _SEQ % ("X", "a X") + "A ::= T"),
            ("T", _SEQ % ("X", "a X") + "A ::= SEQUENCE { t T }"),
            ("T", _SEQ % ("X", "a X") + "v T ::= {a 5}"),
            ("V", "V {INTEGER : n} INTEGER ::= {n}\nA ::= INTEGER (V)"),
            ("v", _VALUE_OF_N + "A ::= REAL (v)"),
            ("v", _VALUE_OF_N + "A ::= SEQUENCE { a REAL DEFAULT v }"),
            ("v", _VALUE_OF_N + "A ::= [v] INTEGER"),
            ("v", _VALUE_OF_N + "w OBJECT IDENTIFIER ::= {1 v}"),
            ("KLS", "KLS {X} ::= CLASS { &x X }\nA ::= SEQUENCE { a KLS.&x }"),
            ("KLS", "KLS {X} ::= CLASS { &x X }\nMINE ::= KLS"),
            ("KLS", "KLS {X} ::= CLASS { &x X }\nMINE ::= CLASS { &o KLS }"),
            ("KLS", "KLS {X} ::= CLASS { &x X }\nT {C} ::= SEQUENCE { a C.&x }\nA ::= T {KLS}"),
            ("o", _KLN + "o {INTEGER : n} KLN ::= {&n n}\nA ::= INTEGER (o.&n)"),
            ("o", _KLN + "o {INTEGER : n} KLN ::= {&n n}\nS KLN ::= {o}"),
            ("S", _KLN + "S {KLN : o} KLN ::= {o}\nR KLN ::= {S}"),
            (
                "S",
                _KLN
                + "S {KLN : o} KLN ::= {o}\nT {KLN : R} ::= SEQUENCE { a KLN.&n ({R}) }\nA ::= T {S}",
            ),
        )
    ),
    ("9.2", _SEQ % ("X", "a X") + "A ::= T {}", "expected"),
    (
        "9.2",
        "KLS {X} ::= NONE {X}\nMINE ::= KLS {BOOLEAN}",
        "MINE[KLS]: 'NONE' is referenced with actual parameters but is not a parameterized assignment",
    ),
    # a ParameterizedType is a DefinedType, so what COMPONENTS OF and a selection name may be one (X.680 14.1)
    (
        "9.2",
        "P {X} ::= SET { a X }\nT ::= SEQUENCE { COMPONENTS OF P {INTEGER} }",
        "T: COMPONENTS OF P{...} needs a SEQUENCE type (X.680 25.5)",
    ),
    (
        "9.2",
        "P {INTEGER : n} ::= INTEGER (0..n)\nT ::= SEQUENCE { COMPONENTS OF P {5} }",
        "T: COMPONENTS OF P{...} needs a SEQUENCE type (X.680 25.5)",
    ),
    (
        "9.2",
        "P {X} ::= CHOICE { a X }\nT ::= b < P {INTEGER}",
        "T: P{...} has no alternative 'b' (X.680 30.2)",
    ),
    (
        "9.2",
        "P {X} ::= SEQUENCE { a X, b SEQUENCE { COMPONENTS OF P {X} } OPTIONAL }\nT ::= P {INTEGER}",
        "COMPONENTS OF P{...} includes itself",
    ),
    ("9.2", "v {INTEGER : n} INTEGER ::= 5\nA ::= INTEGER (0..v {1})", "v: dummy n is not used"),
    (
        "9.2",
        "v {INTEGER : n} REAL ::= {mantissa n, base 10, exponent 0}\nA ::= T {5}",
        "'T' is referenced with actual parameters but is not a parameterized assignment",
    ),
    # each construct stands where the assignment of its kind may
    (
        "9.2",
        _SEQ % ("X", "a X")
        + "A ::= INTEGER (0..t)\nt INTEGER ::= u {5}\nu {INTEGER : n} T {INTEGER} ::= {a n}",
        "which is none of INTEGER (X.680 C.6.1)",
    ),
    (
        "9.2",
        "V {INTEGER : n} INTEGER ::= {n}\n" + _KLN + "A ::= SEQUENCE { a KLN.&n ({V {5}}) }",
        "V is a parameterized type, used where an object or object set is required (X.683 9.2)",
    ),
    (
        "9.2",
        _KLN + "S {KLN : p} KLN ::= {p}\nA ::= SEQUENCE { a S {{&n 1}} }",
        "S is a parameterized object set, used where a type is required (X.683 9.2)",
    ),
    (
        "9.2",
        _KLN + "o {INTEGER : n} KLN ::= {&n n}\nA ::= SEQUENCE { a INTEGER DEFAULT o {5} }",
        "o is a parameterized object, used where a value is required (X.683 9.2)",
    ),
    (
        "9.2",
        "KLS {X} ::= CLASS { &x X }\nA ::= SEQUENCE { a KLS {INTEGER} }",
        "KLS is a parameterized class, used where a type is required (X.683 9.2)",
    ),
    (
        "9.2",
        _SEQ % ("X", "a X")
        + "MINE ::= T {INTEGER}\no MINE ::= {a 5}\nA ::= SEQUENCE { m MINE DEFAULT o }",
        None,
    ),
    # an instance of a class is one that the module defines, whether an object is of it or not (X.681 9)
    *(
        ("9.7", f"KLS {{X}} ::= {made}\nMINE ::= KLS {{{actual}}}\nKLT ::= CLASS {{ &T }}", words)
        for made, actual, words in (
            (
                "CLASS { &a SEQUENCE { a X } DEFAULT {a 5} }",
                "BOOLEAN",
                "MINE.&a.a: an INTEGER value is not a value of BOOLEAN",
            ),
            ("CLASS { &a SEQUENCE { a X } DEFAULT {a 5} }", "INTEGER", None),
            (
                "CLASS { &a SEQUENCE { a X } OPTIONAL }",
                "KLT.&T",
                "class MINE: the type of &a holds the open type of a class's field (X.681 14.2 a)",
            ),
            (
                "CLASS { &T DEFAULT SEQUENCE { a X DEFAULT 5 } }",
                "BOOLEAN",
                "MINE.&T.a: an INTEGER value is not a value of BOOLEAN",
            ),
            (
                "CLASS { &T DEFAULT X, &v &T DEFAULT 5 }",
                "BOOLEAN",
                "MINE.&v: an INTEGER value is not a value of BOOLEAN",
            ),
            ("CLASS { &T DEFAULT X, &v &T DEFAULT 5 }", "INTEGER", None),
        )
    ),
    # everywhere a value may be written
    ("9.2", "v {INTEGER : n} INTEGER ::= w\nw INTEGER ::= 5", "v: dummy n is not used"),
    (
        "9.2",
        "KLS ::= CLASS { &n INTEGER }\no {INTEGER : n} KLS ::= {&n n}\nv {INTEGER : n} INTEGER ::= o {n}.&n\n"
        "B ::= [v {1}] INTEGER\nA ::= SEQUENCE { a B, b ENUMERATED { i(v {2}) }, c INTEGER { j(v {3}) }, d BIT STRING { k(v {4}) }, "
        "e OCTET STRING (SIZE (v {5})), f INTEGER (v {6}..v {7}), g INTEGER (v {8} | 1), h INTEGER DEFAULT v {9}, "
        "l OBJECT IDENTIFIER DEFAULT {1 v {10} m(v {11})}, p SEQUENCE OF INTEGER DEFAULT {v {12}, 1}, "
        "q INTEGER (0..7, ... ! v {13}) }",
        None,
    ),
    (
        "9.3",
        "T ::= SEQUENCE { a INTEGER }\nA ::= T {INTEGER}",
        "'T' is referenced with actual parameters but is not a parameterized assignment",
    ),
    (
        "9.3",
        "v INTEGER ::= 5\nA ::= INTEGER (v {INTEGER})",
        "'v' is referenced with actual parameters but is not a parameterized assignment",
    ),
    (
        "9.3",
        _KLN + "v INTEGER ::= 5\no KLN ::= {&n v {5}}",
        "o.&n: 'v' is referenced with actual parameters but is not a parameterized assignment",
    ),
    # but what comes after a name in the syntax of a class may be braces of the next setting
    (
        "9.3",
        "KLP ::= CLASS { &n INTEGER, &Few INTEGER OPTIONAL } WITH SYNTAX { &n [&Few] }\nv INTEGER ::= 5\n"
        "o KLP ::= { v {1 | 2} }\nA ::= INTEGER (o.&Few)",
        None,
    ),
    # as other references are, by an external name only from another module (X.680 14)
    (
        "9.4",
        _SEQ % ("X", "a X") + "A ::= M.T {INTEGER}",
        "M.T names this module, and an external reference names another (X.680 14.6)",
    ),
    (
        "9.4",
        "v {INTEGER : n} REAL ::= {mantissa n, base 10, exponent 0}\nA ::= REAL (0..M.v {1})",
        "M.v names this module, and an external reference names another (X.680 14.6)",
    ),
    (
        "9.4",
        _KLN + "S {KLN : o} KLN ::= {o}\nA ::= SEQUENCE { a KLN.&n ({M.S {{&n 1}}}) }",
        "M.S names this module, and an external reference names another (X.680 14.6)",
    ),
    (
        "9.4",
        "A ::= Gone.T {INTEGER}",
        "A: 'Gone.T' is of Gone, which is not available",
    ),
    (
        "9.5",
        "T {X} ::= INTEGER (CONSTRAINED BY {X})\nA ::= T {Gone}",
        "type 'Gone' is referenced but never assigned",
    ),
    (
        "9.6",
        _SEQ % ("X, Y", "a X, b Y") + "A ::= T {INTEGER}",
        "T takes 2 parameter(s), 1 supplied (X.683 9.6)",
    ),
    (
        "9.6",
        _SEQ % ("X", "a X") + "A ::= T {INTEGER, BOOLEAN}",
        "T takes 1 parameter(s), 2 supplied (X.683 9.6)",
    ),
    # an object, and a set of them, that another object has or an instance is
    (
        "9.5",
        _HELD
        + "A ::= SEQUENCE { a T {o.&o}, b T {ob {11}}, c U {{o.&O}}, d U {{Ob {13}}}, e U {{o.&o | ob {1}}} }",
        None,
    ),
    (
        "9.5",
        _SEQ % ("INTEGER : n", "a INTEGER DEFAULT n") + "A ::= T {{5} 6}",
        "expected '}', found '6'",
    ),
    ("9.6", _HELD + "A ::= T {o.&O}", "A[T]: the actual for p must be an object (X.683 9.6)"),
    ("9.6", _HELD + "A ::= U {o.&o}", "A[U]: the actual for S must be an object set (X.683 9.6)"),
    # the form of each is that which its parameter takes
    ("9.6", _SEQ % ("X", "a X") + "A ::= T {5}", "the actual for X must be a type (X.683 9.6)"),
    (
        "9.6",
        "v INTEGER ::= 5\n" + _SEQ % ("X", "a X") + "A ::= T {v}",
        "the actual for X must be a type (X.683 9.6)",
    ),
    (
        "9.6",
        _SEQ % ("X", "a X") + "A ::= T {{1 | 2}}",
        "the actual for X must be a type (X.683 9.6)",
    ),
    (
        "9.6",
        _SEQ % ("INTEGER : n", "a INTEGER DEFAULT n") + "A ::= T {INTEGER}",
        "the actual for n must be a value (X.683 9.6)",
    ),
    (
        "9.6",
        _SEQ % ("INTEGER : V", "a V") + "A ::= T {5}",
        "the actual for V must be a value set (X.683 9.6)",
    ),
    (
        "9.6",
        "v INTEGER ::= 5\n" + _SEQ % ("INTEGER : V", "a V") + "A ::= T {v}",
        "the actual for V must be a value set (X.683 9.6)",
    ),
    (
        "9.6",
        _SEQ % ("C", "a C.&n") + "A ::= T {INTEGER}",
        "the actual for C must be an information object class (X.683 9.6)",
    ),
    (
        "9.6",
        _KLN + _SEQ % ("X", "a X") + "A ::= T {KLN}",
        "the actual for X must be a type (X.683 9.6)",
    ),
    (
        "9.6",
        _KLN + _SEQ % ("KLN : o", "a INTEGER (o.&n)") + "A ::= T {KLN}",
        "the actual for o must be an object",
    ),
    (
        "9.6",
        _KLN + "p KLN ::= {&n 1}\n" + _SEQ % ("KLN : S", "a KLN.&n ({S})") + "A ::= T {p}",
        "the actual for S must be an object set; 'p' is not one (X.683 9.6)",
    ),
    (
        "9.6",
        _KLN + _SEQ % ("KLN : S", "a KLN.&n ({S})") + "A ::= T {INTEGER}",
        "the actual for S must be an object or object set (X.683 9.6)",
    ),
    # and what is handed on is of the kind the next one takes
    (
        "9.6",
        "U {X} ::= SEQUENCE { u X }\n" + _SEQ % ("INTEGER : n", "a U {n}") + "A ::= T {5}",
        "the actual for X must be a type, not a value (X.683 9.6)",
    ),
    (
        "9.6",
        "U {INTEGER : m} ::= SEQUENCE { u INTEGER DEFAULT m }\n"
        + _SEQ % ("X", "a U {X}")
        + "A ::= T {INTEGER}",
        "the actual for m must be a value (X.683 9.6)",
    ),
    (
        "9.6",
        "U {X} ::= SEQUENCE { u X }\n" + _SEQ % ("INTEGER : V", "a U {V}") + "A ::= T {{1..5}}",
        None,
    ),
    (
        "9.6",
        "U {INTEGER : W} ::= SEQUENCE { u W }\n"
        + _SEQ % ("X", "a U {X}")
        + "A ::= T {INTEGER (1..5)}",
        None,
    ),
    (
        "9.6",
        "U {INTEGER : W} ::= SEQUENCE { u W }\n"
        + _SEQ % ("INTEGER : V", "a U {V}")
        + "A ::= T {{1..5}}",
        None,
    ),
)

#: The structure of the standard's worked examples (Annex A), and an abstract syntax with a parameter left (10).
_LIMITS = (
    "LIMITS ::= CLASS { &most INTEGER, &size INTEGER, &part INTEGER } WITH SYNTAX { MOST &most SIZED &size PARTS &part }\n"
    "Pdu {LIMITS : lim} ::= SEQUENCE { level INTEGER (0..lim.&most), text BMPString (SIZE (0..lim.&size)), refs Refs {lim} }\n"
    "Refs {LIMITS : lim} ::= SEQUENCE OF IA5String (SIZE (0..lim.&part))\n"
    "mine LIMITS ::= {MOST 10 SIZED 2000 PARTS 100}\n"
)
_FAULTS = (
    "FAULT {Code, Code : Some} ::= CLASS { &code Some } WITH SYNTAX { CODE &code }\n"
    "NUMBERED ::= FAULT {INTEGER, {1 | 2 | 3}}\nSPELLED ::= FAULT {Spelling, {Spellings}}\n"
    "NAMED ::= FAULT {Item, {worst | bad}}\nSpelling ::= IA5String (SIZE (4))\n"
    'Spellings Spelling ::= {"E001" | "E002" | "E003"}\nItem ::= ENUMERATED { worst, bad, slight }\n'
)
_KINDS = (
    "All {TYPE-IDENTIFIER : More} TYPE-IDENTIFIER ::= {Base | More}\n"
    "Base TYPE-IDENTIFIER ::= {{INTEGER IDENTIFIED BY {1 2 1}} | {BOOLEAN IDENTIFIED BY {1 2 2}}}\n"
)
EXAMPLES = (
    (
        "A.1",
        "Signed {X} ::= SEQUENCE { data X, sign BIT STRING }\nMaybe {X} ::= CHOICE { plain [0] X, signed [1] Signed {X} }\nA ::= Maybe {INTEGER}",
        None,
    ),
    ("A.2", _LIMITS + "A ::= Pdu {mine}", None),
    (
        "A.2",
        _LIMITS
        + "syntax {LIMITS : lim} ABSTRACT-SYNTAX ::= {Pdu {lim} IDENTIFIED BY {joint-iso-itu-t example(999) 0}}\n"
        "my-syntax ABSTRACT-SYNTAX ::= syntax {mine}",
        None,
    ),
    (
        "A.4",
        'greeting {IA5String : name} IA5String ::= {"Dear ", name, "!"}\nA ::= SEQUENCE { g IA5String DEFAULT greeting {"Ada"} }',
        None,
    ),
    (
        "A.5",
        'Few {IA5String : more} IA5String ::= {"a" | "b" | more}\nMine IA5String ::= {Few {"c"}}\nA ::= Mine',
        None,
    ),
    (
        "A.5",
        'Few {IA5String : More} IA5String ::= {"a" | "b" | More}\nMine IA5String ::= {Few {{"c" | "d"}}}\nA ::= Mine',
        None,
    ),
    (
        "A.6",
        _FAULTS
        + 'Mine SPELLED ::= {{CODE "E001"} | {CODE "E002"}}\nA ::= SEQUENCE { c SPELLED.&code ({Mine}) }',
        None,
    ),
    (
        "A.6",
        _FAULTS
        + "o NAMED ::= {CODE worst}\nA ::= SEQUENCE { c NAMED.&code ({Os}) }\nOs NAMED ::= {o}",
        None,
    ),
    (
        "A.6",
        _FAULTS + 'o NUMBERED ::= {CODE "E001"}',
        "o.&code: a character string is not a value of INTEGER",
    ),
    (
        "A.7",
        _KINDS
        + "Mine TYPE-IDENTIFIER ::= {All {{{IA5String IDENTIFIED BY {1 2 3}} | {NULL IDENTIFIED BY {1 2 4}}}}}\n"
        "A ::= INSTANCE OF TYPE-IDENTIFIER ({Mine})",
        None,
    ),
    (
        "A.8",
        "BODY ::= TYPE-IDENTIFIER\n"
        "syntax {BODY : Some} ABSTRACT-SYNTAX ::= {INSTANCE OF BODY ({Some}) IDENTIFIED BY {1 2 1}}\n"
        "Mine BODY ::= {{INTEGER IDENTIFIED BY {1 2 1}} | {BOOLEAN IDENTIFIED BY {1 2 2}}}\n"
        "my-syntax ABSTRACT-SYNTAX ::= syntax {{Mine}}",
        None,
    ),
    (
        "10.2",
        _KLN
        + "Pdu {KLN : Os, INTEGER : bound} ::= SEQUENCE { o KLN.&n ({Os}), n INTEGER (0..bound) }\nMine KLN ::= {{&n 1}}\n"
        "syntax {INTEGER : bound} ABSTRACT-SYNTAX ::= {Pdu {{Mine}, bound} IDENTIFIED BY {1 2 5}}",
        None,
    ),
    (
        "10.3",
        _SEQ % ("INTEGER : a", "x INTEGER (((1..3) EXCEPT a) UNION (1..3))") + "A ::= T {2}",
        None,
    ),
)

#: What the standard forbids and the front end takes.
TOLERATED = (
    # A value outside the constraint of the type that governs it is taken wherever one is written (X.680 51.2), and so
    # one an actual is, a set some of whose values are, and a governor that has values its dummy's uses have not.
    ("8.12", _SEQ % ("INTEGER (0..5) : n", "a INTEGER DEFAULT n") + "A ::= T {9}"),
    ("C.6.4", _SEQ % ("INTEGER (0..5) : V", "a V") + "A ::= T {INTEGER (3..9)}"),
    ("8.13", _SEQ % ("INTEGER : n", "a INTEGER (0..5) DEFAULT n") + "A ::= T {9}"),
    # What only an instance can show of an assignment nothing makes one of (8.2 NOTE 2): the names in it, what its
    # dummies' values are used for, what one that is only handed on is to the assignment it is handed to.
    ("8.2", _SEQ % ("X", "a X, b Gone")),
    ("8.13", _SEQ % ("REAL : n", "a INTEGER (0..n)")),
    ("8.5", "U {C} ::= SEQUENCE { a C.&n }\n" + _SEQ % ("C", "u U {C}, c C")),
    # A dummy is used where the text names it, also where the type has an item of that name.
    ("8.6", _SEQ % ("INTEGER : a", "x ENUMERATED { a, b } DEFAULT a")),
    # What an object in braces refers to is read by its class, for an instance of it.
    (
        "8.6",
        "KLS ::= CLASS { &n INTEGER, &o KLS OPTIONAL }\no {INTEGER : n} KLS ::= {&n n, &o o {n}}",
    ),
    # What is in the braces of a value may be a component with its value; its type says which, for an instance of it.
    ("8.6", "v {INTEGER : n} List ::= {v {n}}\nList ::= SEQUENCE OF List"),
    # The lexer leaves no trace of a comment beside a dummy.
    ("8.7", _SEQ % ("X", "a X, next T { -- the same -- X} OPTIONAL") + "A ::= T {INTEGER}"),
    # A list may be empty and an extension addition absent, so either ends a recursion, as X.680 3.8.61 has it.
    ("8.8", "T {X} ::= SEQUENCE { a X, next SEQUENCE OF T {X} }\nA ::= T {INTEGER}"),
    ("8.8", "T {X} ::= SEQUENCE { a X, ..., next T {X} }\nA ::= T {INTEGER}"),
    # What 8.6 says of every parameterized value set, 8.8 takes back for one that has an end.
    (
        "8.6",
        "V {X} ::= SEQUENCE { a X, v V {X} OPTIONAL } (WITH COMPONENTS { ..., a (5) })\nA ::= V {INTEGER}",
    ),
    # An object set's braces (X.681 12.3) left out where its name alone says which it is.
    (
        "9.5",
        _KLN + _SEQ % ("KLN : S", "a KLN.&n ({S})") + "R KLN ::= {{&n 1}}\nA ::= T {R}",
    ),
    ("9.5", _HELD + "A ::= SEQUENCE { a U {o.&O}, b U {Ob {12}} }"),
    # A class is known before the types of its fields are, so that one of these leads back is no hindrance.
    (
        "8.11",
        "KLS ::= CLASS { &n INTEGER, &v L OPTIONAL }\no KLS ::= {&n 5}\nL ::= SEQUENCE { b [1] B OPTIONAL }\n"
        + _SEQ % ("KLS : p", "a INTEGER DEFAULT p.&n")
        + "B ::= T {o}",
    ),
    # Nor is what a class gives a field followed, where that governs a dummy.
    (
        "8.11",
        "KLS ::= CLASS { &n INTEGER, &v L OPTIONAL }\n"
        + _SEQ % ("KLS.&v : v", "a L DEFAULT v")
        + "L ::= SEQUENCE { t T {{}} OPTIONAL }",
    ),
    # Nor what a name in a constraint on the governor stands for: what an actual is does not depend on it.
    ("8.11", "T {INTEGER (0..v) : n} ::= INTEGER (n)\nv T {1} ::= 5"),
    ("8.11", "T {INTEGER (B) : n} ::= INTEGER (n)\nB ::= T {5}"),
    (
        "8.11",
        "T {OCTET STRING (CONTAINING B) : v} ::= SEQUENCE { a OCTET STRING DEFAULT v }\nB ::= T {'00'H}",
    ),
    # An abstract syntax's parameter is a parameter, whatever it is used for.
    (
        "10.2",
        "syntax {X} ABSTRACT-SYNTAX ::= {X IDENTIFIED BY {1 2 1}}\nmine ABSTRACT-SYNTAX ::= syntax {INTEGER}",
    ),
)

#: Notation the standard allows and the front end refuses by name.
UNREAD = (
    # an actual value of the very type its instance is to define: what the instance is depends on it, so it is read first
    *(
        (
            "8.11",
            body,
            "the actual for d: a value of P{...} is needed for the definition of that type itself",
        )
        for body in (
            "P {X, X : d} ::= INTEGER { one (1) } (CONSTRAINED BY {X : d})\nT ::= P {T, one}",
            "P {X, X : d} ::= CHOICE { a INTEGER, b X } (CONSTRAINED BY {X : d})\nT ::= P {T, a : 0}",
            "P {X, X : d} ::= CHOICE { a INTEGER, b SEQUENCE { c X DEFAULT d } }\nT ::= P {T, a : 0}",
        )
    ),
)


def _nested(count: int, link: str, last: str) -> str:
    """`count` assignments that lead one to the next, by `link` where `#` is its own number and `+` the next one's, and
    `last`, whose number is `#`."""
    links = "".join(
        link.replace("#", str(k)).replace("+", str(k + 1)) + "\n" for k in range(1, count)
    )
    return links + last.replace("#", str(count))


_DEEP = (
    # a type, a value, a value set by its name and in braces, an object set
    ("9.7", "A# {X} ::= SEQUENCE { x A+ {X} }", "A# {X} ::= SEQUENCE { x X }\nB ::= A1 {NULL}", ""),
    (
        "9.7",
        "A# {X} ::= SEQUENCE { x A+ {SEQUENCE OF X} }",
        "A# {X} ::= SEQUENCE { x X }\nB ::= A1 {NULL}",
        "",
    ),
    (
        "9.7",
        "A# {INTEGER : n} ::= SEQUENCE { x A+ {n} }",
        "A# {INTEGER : n} ::= INTEGER (0..n)\nB ::= A1 {5}",
        "",
    ),
    (
        "9.7",
        "A# {INTEGER : V} ::= SEQUENCE { x A+ {V} }",
        "A# {INTEGER : V} ::= INTEGER (V)\nB ::= A1 {{1..5}}",
        "",
    ),
    (
        "9.7",
        "A# {INTEGER : V} ::= SEQUENCE { x A+ {{V}} }",
        "A# {INTEGER : V} ::= INTEGER (V)\nB ::= A1 {{1..5}}",
        "",
    ),
    (
        "9.7",
        "A# {KLN : S} ::= SEQUENCE { x A+ {{S}} }",
        "A# {KLN : S} ::= SEQUENCE { x KLN.&n ({S}) }\nB ::= A1 {{{&n 1}}}",
        _KLN,
    ),
)
_ENDLESS = "nests 64 templates"


def _on_the_way(name: str, first: str, many: int) -> str:
    """The template `I` and, from `name`0, which is `first`, to `name`<many>, an instance of it for each one before."""
    links = "".join(f"{name}{k} ::= I {{{name}{k - 1}}}\n" for k in range(1, many + 1))
    return f"I {{X}} ::= [1] X\n{name}0 ::= {first}\n{links}"


#: Bounds of the front end's own, each at the last it takes and the first it does not.
BOUNDS = (
    *(
        (clause, extra + _nested(depth, link, last), words)
        for clause, link, last, extra in _DEEP
        for depth, words in ((64, None), (65, _ENDLESS))
    ),
    # actuals within actuals nest as the types they are do
    *(
        ("9.7", "T {X} ::= SEQUENCE { x X }\nB ::= " + "T {" * depth + "NULL" + "}" * depth, words)
        for depth, words in ((64, None), (65, _ENDLESS))
    ),
    # those on the way to what a selection is of count, though a part of the way has been gone before
    *(
        (
            "9.7",
            _on_the_way("A", "CHOICE { a NULL }", depth)
            + "".join(f"B{k} ::= a < A{k}\n" for k in range(depth + 1)),
            words,
        )
        for depth, words in ((64, None), (65, f"B65: instantiating I {_ENDLESS}"))
    ),
    # and so do as many as are behind the alternative
    *(
        (
            "9.7",
            _on_the_way("A", "CHOICE { a [0] CHOICE { b NULL }, c NULL }", 24)
            + _on_the_way("C", "CHOICE { d A24 }", 41).partition("\n")[2]
            + f"T ::= d < C41\nU ::= a < d < C{depth}",
            words,
        )
        for depth, words in ((40, None), (41, f"U: instantiating I {_ENDLESS}"))
    ),
    # a definition may be on the way twice, and is no circle for that
    *(
        (
            "9.7",
            _on_the_way("B", "C", depth)
            + f"C ::= I {{D}}\nD ::= CHOICE {{ b B{depth}, c NULL }}\nT ::= c < b < C",
            words,
        )
        for depth, words in ((62, None), (63, f"T: instantiating I {_ENDLESS}"))
    ),
    # a value's instances, and the objects' of X.681's bound
    *(
        (
            "9.7",
            _nested(
                depth,
                "v# {INTEGER : n} L ::= {n, v+ {n}}",
                "v# {INTEGER : n} L ::= {n}\nL ::= SEQUENCE { a INTEGER, l L OPTIONAL }\nB ::= SEQUENCE { l L DEFAULT v1 {3} }",
            )
            .replace("{n, v", "{a n, l v")
            .replace("::= {n}", "::= {a n}"),
            words,
        )
        for depth, words in ((64, None), (65, "value v65 is 64 instances deep"))
    ),
    # a class's
    *(
        (
            "9.7",
            _nested(
                depth,
                "K# {X} ::= K+ {X}",
                "K# {X} ::= CLASS { &x X }\nKLS ::= K1 {NULL}\nB ::= KLS.&x",
            ),
            words,
        )
        for depth, words in ((64, None), (65, "K65 is 64 instances deep"))
    ),
    # beside one another there may be as many as there are
    (
        "9.7",
        "T {INTEGER : n} ::= INTEGER (0..n)\n"
        f"B ::= SEQUENCE {{ {', '.join(f'a{k} T {{{k}}}' for k in range(200))} }}",
        None,
    ),
)

#: Each table with the tag default its modules are written under.
TABLES = (
    (PARAMETERS, "AUTOMATIC TAGS"),
    (SCOPE, "AUTOMATIC TAGS"),
    (USES, "AUTOMATIC TAGS"),
    (RECURSION, "AUTOMATIC TAGS"),
    (GOVERNORS, "AUTOMATIC TAGS"),
    (ACTUALS, "AUTOMATIC TAGS"),
    (REFERENCES, "AUTOMATIC TAGS"),
    (EXAMPLES, "EXPLICIT TAGS"),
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
    return [(f"X.683 {clause} ({k})", text) for k, (clause, text, _words) in enumerate(rules())]


def _module(
    name: str, body: str, imports: str = "", tags: str = "AUTOMATIC TAGS"
) -> tuple[str, str]:
    imported = f"IMPORTS {imports};\n" if imports else ""
    return name, f"{name} DEFINITIONS {tags} ::= BEGIN\n{imported}{body}\nEND\n"


#: A parameterized assignment of each kind, for another module.
_KINDS_OF = (
    "Num ::= INTEGER (0..7)\nfew INTEGER ::= 2\n"
    + _KLN
    + "Pair {X, INTEGER : n} ::= SEQUENCE { x X, n Num DEFAULT n, m INTEGER (few..n) }\n"
    "Few {INTEGER : n} INTEGER ::= {few | n}\nmany {INTEGER : n} REAL ::= {mantissa n, base 2, exponent few}\n"
    "KLS {X} ::= CLASS { &id Num UNIQUE, &v X }\nof {INTEGER : n} KLN ::= {&n n}\nOf {KLN : o} KLN ::= {o | {&n few}}"
)
_ALL_KINDS = "Pair%s, Few%s, many%s, KLS%s, of%s, Of%s, KLN FROM Lib"
#: What uses each, with a namesake of what they are defined with.
_USES_OF = (
    "Num ::= BOOLEAN\nfew INTEGER ::= 6\nT ::= SEQUENCE { p ~Pair {Num, few}, f INTEGER (~Few {few}), r REAL DEFAULT ~many {few}, "
    "i MINE.&id ({Mine}), v MINE.&v ({Mine}{@i}), n KLN.&n ({~of {few}}), o KLN.&n ({~Of {{&n few}}}) }\n"
    "MINE ::= ~KLS {Num}\nMine MINE ::= {{&id 1, &v TRUE}}"
)
_BOX = "Box {X} ::= SEQUENCE { x X }"
_MAYBE = "P {X} ::= SEQUENCE { a INTEGER, x X OPTIONAL }"
_INCLUDES = "T ::= SEQUENCE { COMPONENTS OF P {[5] SEQUENCE { b BOOLEAN }}, s BOOLEAN }"
#: Modules that import from one another, the last of each their user; read in any order, each says one thing.
SETS = (
    (
        "templates of each kind",
        (
            _module("Lib", _KINDS_OF),
            _module("Mine", _USES_OF.replace("~", ""), _ALL_KINDS % (("",) * 6)),
        ),
    ),
    (
        "each imported as what it is",
        (
            _module("Lib", _KINDS_OF),
            _module("Mine", _USES_OF.replace("~", ""), _ALL_KINDS % ((" {}",) * 6)),
        ),
    ),
    (
        "each by its module's name",
        (
            _module("Lib", _KINDS_OF),
            _module("Mine", _USES_OF.replace("~", "Lib."), _ALL_KINDS % ((" {}",) * 6)),
        ),
    ),
    (  # X.680 13.17
        "each by its module's name, and no IMPORTS",
        (
            _module("Lib", _KINDS_OF),
            _module("Mine", _USES_OF.replace("~", "Lib.").replace("KLN", "Lib.KLN")),
        ),
    ),
    (
        "each exported, and as what it is",
        (
            _module("Lib", "EXPORTS Pair {}, Few, many {}, KLS, of {}, Of {}, KLN;\n" + _KINDS_OF),
            _module("Mine", _USES_OF.replace("~", ""), _ALL_KINDS % ((" {}",) * 6)),
        ),
    ),
    # 9.8 and its NOTE: names mean what they do in the module that writes them, and what is written there is tagged as
    # its module says, a dummy's type as the module of the actual says
    *(
        (
            f"tags, {here} by {there}",
            (
                _module(
                    "Lib",
                    "T ::= SEQUENCE { a INTEGER, b BOOLEAN }\nWrap {X} ::= SEQUENCE { a INTEGER, b X }",
                    "",
                    f"{there} TAGS",
                ),
                _module(
                    "Mine",
                    "T ::= SET { f INTEGER, g BOOLEAN }\nA ::= Wrap {T}\nB ::= Wrap {SET { f INTEGER, g [5] CHOICE { x NULL } }}\nC ::= Wrap {[7] NULL}",
                    "Wrap FROM Lib",
                    f"{here} TAGS",
                ),
            ),
        )
        for there in ("EXPLICIT", "IMPLICIT", "AUTOMATIC")
        for here in ("EXPLICIT", "IMPLICIT", "AUTOMATIC")
    ),
    # X.680 C.3: tags are what they are by the module that they are written in, and so are two definitions one or not
    (
        "one definition, by the tag defaults of two modules",
        (
            _module(
                "Lib",
                "A ::= SEQUENCE { i [0] INTEGER, j [1] CHOICE { k [0] NULL } }\na A ::= {i 1, j k:NULL}",
                "",
                "IMPLICIT TAGS",
            ),
            _module(
                "Mine",
                "B ::= SEQUENCE { i INTEGER, j CHOICE { k NULL } }\nP {B : v} ::= SEQUENCE { x B DEFAULT v }\nT ::= P {a}\nU ::= B (A)",
                "A, a FROM Lib",
            ),
        ),
    ),
    (
        "two modules that each name a value of the other's definition",
        (
            _module(
                "Lib",
                "A ::= SEQUENCE { i INTEGER, a A OPTIONAL }\na A ::= {i 1, a {i 2}}\nT ::= SEQUENCE { x B DEFAULT a, y A DEFAULT b }",
                "B, b FROM Mine",
            ),
            _module(
                "Mine",
                "B ::= SEQUENCE { i INTEGER, a B OPTIONAL }\nb B ::= {i 3}\nT ::= SEQUENCE { x A DEFAULT b, y B DEFAULT a }",
                "A, a FROM Lib",
            ),
        ),
    ),
    # a template that hands on, and one that comes back
    (
        "a type of another module, under the name of a class here",
        (
            _module("Lib", "NUM ::= INTEGER"),
            _module(
                "Mine", _BOX + "\nNUM ::= CLASS { &n INTEGER }\nT ::= Box {Lib.NUM}", "NUM FROM Lib"
            ),
        ),
    ),
    (
        "types of one name in two modules, given to one template",
        (
            _module("Lib", "P {X} ::= SEQUENCE { x X }"),
            _module("Mine", "T ::= INTEGER\nA ::= P {T}", "P FROM Lib"),
            _module("Other", "T ::= BOOLEAN\nA ::= P {T}", "P FROM Lib"),
        ),
    ),
    (
        "templates of three modules",
        (
            _module(
                "Low",
                "few INTEGER ::= 1\nLeaf {X, INTEGER : V} ::= SEQUENCE { x X, v V, w INTEGER (V | few) }",
            ),
            _module(
                "Mid",
                "few INTEGER ::= 2\nTwig {X, INTEGER : V} ::= SEQUENCE { a Leaf {X, V}, b Leaf {X, {V | few}}, c Leaf {SEQUENCE OF X, {few}} }",
                "Leaf {} FROM Low",
            ),
            _module(
                "Mine",
                "few INTEGER ::= 3\nFew INTEGER ::= {few | 9}\nT ::= Twig {BOOLEAN, {Few}}\nU ::= Twig {BOOLEAN, Few}\nV ::= Twig {BOOLEAN, {few | 9}}",
                "Twig {} FROM Mid",
            ),
        ),
    ),
    (
        "a template that comes back",
        (
            _module(
                "Their", "Back {X} ::= SEQUENCE { b X, f Forth {X} OPTIONAL }", "Forth {} FROM Mine"
            ),
            _module(
                "Mine",
                "Forth {X} ::= SEQUENCE { f X, b Back {X} OPTIONAL }\nT ::= Forth {INTEGER}\nU ::= Back {BOOLEAN}",
                "Back {} FROM Their",
            ),
        ),
    ),
    # one instance is one type, whatever words its actual is written in, where the words mean the same
    (
        "one actual by many names",
        (
            _module("Lib", "Id {INTEGER : n} ::= INTEGER (0..n)\nfive INTEGER ::= 5"),
            _module(
                "Mine",
                "five INTEGER ::= 6\nT ::= SEQUENCE { a Id {5}, b Id {Lib.five}, c Id {five}, d Id {6} }",
                "Id, five FROM Lib",
            ),
        ),
    ),
    # an actual that is an instance, and a governor that is one
    (
        "instances of instances",
        (
            _module(
                "Lib",
                "Box {X} ::= SEQUENCE { x X }\nHeld {X, Box {X} : v} ::= SEQUENCE { b Box {X} DEFAULT v }\nUpTo {INTEGER : n} ::= INTEGER (0..n)",
            ),
            _module(
                "Mine",
                "T ::= Box {Box {UpTo {7}}}\nU ::= Held {UpTo {7}, {x 5}}\nbox Box {UpTo {7}} ::= {x 6}\nV ::= Held {UpTo {7}, box}",
                "Box, Held, UpTo FROM Lib",
            ),
        ),
    ),
    (
        "sets of REAL values, by the names of the module that writes them",
        (
            _module(
                "Lib",
                "half REAL ::= 0.25\nP {REAL : S} ::= SEQUENCE { v REAL (S) }\nQ {REAL : S} ::= SEQUENCE { w P {S} }\n"
                "R {Type} ::= SEQUENCE { t Type }\nV {REAL : n} ::= SEQUENCE { v REAL (0..n) }",
            ),
            _module(
                "Mine",
                "half REAL ::= 0.5\nM ::= INTEGER (0..7)\nFew REAL ::= {0..half}\n"
                "T ::= SEQUENCE { a P {{0..half}}, b Q {{0.125..half}}, c P {{half}}, d P {{0 | half}}, e V {half}, "
                "f R {REAL (0..half)}, g P {{WITH COMPONENTS {mantissa (M), base (2), exponent (0)}}}, h P {Few} }",
                "P, Q, R, V FROM Lib",
            ),
        ),
    ),
    (
        "sets written alike in two modules, a name of which is another number in each",
        (
            _module(
                "Lib",
                "P {L : S} ::= SEQUENCE { v L (S) }\nQ {R : S} ::= SEQUENCE { v R (S) }\n"
                "L ::= SEQUENCE OF INTEGER\nR ::= SEQUENCE { n INTEGER }",
            ),
            _module(
                "Their",
                "one INTEGER ::= 7\nC ::= P {{WITH COMPONENT (0..one)}}\nD ::= Q {{WITH COMPONENTS {n (one)}}}",
                "P, Q FROM Lib",
            ),
            _module(
                "Mine",
                "one INTEGER ::= 1\n"
                "T ::= SEQUENCE { a P {{WITH COMPONENT (0..one)}}, b Q {{WITH COMPONENTS {n (one)}}}, c C, d D }",
                "P, Q FROM Lib C, D FROM Their",
            ),
        ),
    ),
    (
        "a type handed back to the module that writes it",
        (
            _module("Lib", "Back {X} ::= SEQUENCE { f Forth {X} }", "Forth {} FROM Mine"),
            _module(
                "Mine",
                "Num ::= INTEGER (0..7)\nForth {X} ::= SEQUENCE { COMPONENTS OF X, z [9] NULL }\n"
                "T ::= Back {SEQUENCE { a Num }}",
                "Back {} FROM Lib",
            ),
        ),
    ),
    (
        "types that lead back by way of what is included",
        (
            _module(
                "Lib",
                "KLB ::= CLASS { &Type }\nmade {X} KLB ::= {&Type X}\nSame {X} ::= X (CONSTRAINED BY {})",
            ),
            _module(
                "Mine",
                "T ::= SEQUENCE { COMPONENTS OF made {SEQUENCE { t T OPTIONAL }}.&Type }\n"
                "U ::= SEQUENCE { a INTEGER, u Same {SEQUENCE { COMPONENTS OF U }} OPTIONAL }",
                "made, Same FROM Lib",
            ),
        ),
    ),
    (
        "a value in braces that is another module's",
        (
            _module(
                "Lib",
                "v {INTEGER : n} L ::= {n, few}\nfew INTEGER ::= 2\nL ::= SEQUENCE OF INTEGER",
            ),
            _module(
                "Mine",
                "few INTEGER ::= 3\nw {INTEGER : n} LL ::= {Lib.v {n}}\nLL ::= SEQUENCE OF L\n"
                "T ::= SEQUENCE { a LL DEFAULT w {few} }",
                "v, L FROM Lib",
            ),
        ),
    ),
    (
        "a type that only the parameters of a user-defined constraint name",
        (
            _module("Lib", "Box {X} ::= INTEGER (CONSTRAINED BY {X})"),
            _module("Mine", "T ::= Box {SEQUENCE { a INTEGER }}", "Box FROM Lib"),
        ),
    ),
    (  # of a module that may have been read to its end before
        "an instance that needs all of the type it is made for",
        (
            _module(
                "Lib",
                "In {X} ::= SEQUENCE { c SEQUENCE { COMPONENTS OF X } }\nQ ::= SEQUENCE { z Z }",
                "Z FROM Mine",
            ),
            _module(
                "Mine",
                "Z ::= INTEGER\nU ::= SEQUENCE { n INTEGER, p In {U} OPTIONAL }",
                "In FROM Lib",
            ),
        ),
    ),
    (  # by what is written there, which is another module's
        "an instance that has a value of the type that it is",
        (
            _module("Lib", "P {X, X : d} ::= INTEGER {one (1)} (CONSTRAINED BY {X : d})"),
            _module("Mine", "T ::= P {T, 0}", "P FROM Lib"),
        ),
    ),
    (
        "an instance for an object with a value of the type that has it",
        (
            _module(
                "Lib",
                "P {KLT : x, INTEGER : v} ::= x.&T (CONSTRAINED BY {INTEGER : v})",
                "KLT FROM Mine",
            ),
            _module(
                "Mine",
                "KLT ::= CLASS { &T }\nKLN ::= CLASS { &n INTEGER, &u U }\no KLT ::= {&T CHOICE { n NULL }}\n"
                "q KLN ::= {&n 5, &u {n 1}}\nA ::= P {o, q.&n}\nU ::= SEQUENCE { n INTEGER, a [1] A OPTIONAL }",
                "P FROM Lib",
            ),
        ),
    ),
    (
        "an exception's value of an actual that is not there yet",
        (
            _module("Lib", "T {X} ::= SEQUENCE { a INTEGER, ... ! X : 5 }"),
            _module(
                "Mine",
                "U ::= SEQUENCE { n INTEGER, t T {ENUMERATED { a (w) }} OPTIONAL }\nw INTEGER ::= o.&n\n"
                "o KLS ::= {&n 5, &u {n 1}}\nKLS ::= CLASS { &n INTEGER, &u U }",
                "T FROM Lib",
            ),
        ),
    ),
    (
        "a class with DEFAULTs by the names of its own module",
        (
            _module(
                "Lib",
                "KP {INTEGER : d} ::= CLASS { &n INTEGER DEFAULT top, &m INTEGER DEFAULT d, &T DEFAULT Local, &v Local DEFAULT TRUE }\n"
                "top INTEGER ::= 5\nLocal ::= BOOLEAN",
            ),
            _module(
                "Mine",
                "KV ::= KP {3}\nKW ::= KP {4}\no KV ::= {}\nT ::= SEQUENCE { a INTEGER (o.&n), b o.&T, c INTEGER (o.&m) }\n"
                "top BOOLEAN ::= TRUE\nLocal ::= SEQUENCE { b NULL }",
                "KP FROM Lib",
            ),
        ),
    ),
    # components and alternatives that another module writes (X.680 25.5, 30), with what its names mean there
    (
        "components and alternatives of another module's",
        (
            _module(
                "Lib",
                "Num ::= INTEGER (0..7)\nS ::= SEQUENCE { i Num, j [5] Num OPTIONAL, ..., k NULL }\nC ::= CHOICE { a [6] Num, b S }\n"
                "P {X} ::= SEQUENCE { COMPONENTS OF X, z [7] Num }\nQ {X} ::= CHOICE { a X, b [5] SEQUENCE OF X }",
                "",
                "EXPLICIT TAGS",
            ),
            _module(
                "Mine",
                "Num ::= BOOLEAN\nT ::= SEQUENCE { COMPONENTS OF S, COMPONENTS OF P {SEQUENCE { y Num }}, a a < C, b b < Q {Num} }\n"
                "U ::= SEQUENCE { COMPONENTS OF b < C, q [1] a < Q {CHOICE { n NULL }} }",
                "S, C, P, Q FROM Lib",
            ),
        ),
    ),
    (  # X.680 25.10 NOTE 1: the tag that T's automatic tagging gives it is over a dummy
        "a dummy's component that another type includes",
        (
            _module("Lib", _MAYBE),
            _module("Mine", _INCLUDES, "P FROM Lib"),
        ),
    ),
)

#: B of A ::= SEQUENCE { a [1] B OPTIONAL }, where B leads back to A: how it is written, with `%s` for the notation of
#: the type it is in the end, and what else that needs, with `%x` for the same notation where X is A.
_BACK = (
    ("C", "C ::= %s"),
    ("sel < C", "C ::= CHOICE { sel %s, other [9] NULL }"),
    ("KLF.&f", "KLF ::= CLASS { &f %s }"),
    ("KLF.&F", "KLF ::= CLASS { &F %s OPTIONAL }"),
    ("o.&Type", "o KLB ::= {&Type %s}"),
    ("sel < o.&Type", "o KLB ::= {&Type CHOICE { sel %s, other [9] NULL }}"),
    # by a template
    ("P {A}", "P {X} ::= %x"),
    ("P {%s}", "P {X} ::= X (CONSTRAINED BY {})"),
    ("P {C}\nC ::= %s", "P {X} ::= Q {X}\nQ {Y} ::= Y (CONSTRAINED BY {})"),
    ("P {P {C}}\nC ::= %s", "P {X} ::= Q {X}\nQ {Y} ::= Y (CONSTRAINED BY {})"),
    ("sel < P {A}", "P {X} ::= CHOICE { sel %x, other [9] NULL }"),
    ("sel < P {sel < P {C}}\nC ::= %s", "P {X} ::= CHOICE { sel X, other [9] NULL }"),
    ("P {CHOICE { sel %s, other [9] NULL }}", "P {X} ::= Q {X}\nQ {Y} ::= sel < Y"),
    # by way of a class, and of an object
    ("P {KLF}\nKLF ::= CLASS { &f %s }", "P {K} ::= Q {K}\nQ {KLG} ::= KLG.&f"),
    ("P {o}\no KLB ::= {&Type %s}", "P {KLB : p} ::= p.&Type"),
    ("P {{&Type %s}}", "P {KLB : p} ::= Q {p}\nQ {KLB : q} ::= q.&Type"),
    ("P {o}\no KLB ::= {&Type %s}", "P {KLB : p} ::= Q {{&Type p.&Type}}\nQ {KLB : q} ::= q.&Type"),
    ("P {made {C}}\nC ::= %s", "P {KLB : p} ::= p.&Type\nmade {X} KLB ::= {&Type X}"),
    ("P {C}\nC ::= %s", "P {X} ::= made {X}.&Type\nmade {X} KLB ::= {&Type X}"),
    (
        "P {o.&held}\no KLH ::= {&held {&Type %s}}\nKLH ::= CLASS { &held KLB }",
        "P {KLB : p} ::= p.&Type",
    ),
    (
        "sel < P {o}\no KLB ::= {&Type %s}",
        "P {KLB : p} ::= CHOICE { sel p.&Type, other [9] NULL }",
    ),
    ("P {{&Type CHOICE { sel %s, other [9] NULL }}}", "P {KLB : p} ::= sel < p.&Type"),
    # the type that leads back is one actual, and what B is another, before it or after
    ("P {A, o}\no KLB ::= {&Type %s}", "P {X, KLB : p} ::= p.&Type (CONSTRAINED BY {X})"),
    ("P {o, A}\no KLB ::= {&Type %s}", "P {KLB : p, X} ::= p.&Type (CONSTRAINED BY {X})"),
    # what leads back is with the templates
    ("P {3}", "P {INTEGER : n} ::= made {n}.&Type\nmade {INTEGER : n} KLB ::= {&id n, &Type %s}"),
    ("P {NULL}", "P {X} ::= C (CONSTRAINED BY {X})\nC ::= %s"),
)


def recursive() -> list[tuple[tuple[tuple[str, str], ...], bool]]:
    """Each way of `_BACK` in one module, and with what B needs in another, with A before B and after it, and whether the
    tag over B is EXPLICIT, as it is over an untagged CHOICE (X.680 31.2.7 c)."""
    out = []
    for body, explicit in (
        ("CHOICE { x A, y NULL }", True),
        ("SEQUENCE { x A OPTIONAL }", False),
        ("[5] CHOICE { x A, y NULL }", False),
    ):
        for use, made in _BACK:
            here, there = (
                text.replace("%s", body).replace("%x", body.replace("x A", "x X"))
                for text in ("A ::= SEQUENCE { a [1] B OPTIONAL }\nB ::= " + use, made)
            )
            there += "\nKLB ::= CLASS { &id INTEGER OPTIONAL, &Type OPTIONAL }"
            names = [line.split(" ")[0] for line in there.split("\n")]
            for way in (1, -1):
                mine, whole = (
                    "\n".join(text.split("\n")[::way]) for text in (here, f"{here}\n{there}")
                )
                out.append(((_module("Mine", whole),), explicit))
                for tags in ("AUTOMATIC TAGS", "IMPLICIT TAGS"):
                    lib = _module("Lib", there, "A FROM Mine" if "%s" in made else "", tags)
                    out.append(
                        (
                            (lib, _module("Mine", mine, f"{', '.join(names)} FROM Lib", tags)),
                            explicit,
                        )
                    )
    return out


_WHICH = "which is refused"
#: What is no type for an X that has b's tag.
_MEET = "SEQUENCE { a X OPTIONAL, b [1] INTEGER }"
#: Modules that import from one another and are none of ASN.1, whatever order they are read in: the refusal of each.
_ONE_AND_ANOTHER = (
    "A ::= SEQUENCE { i INTEGER (0..7) }\na A ::= {i 1}\nB ::= SEQUENCE { i INTEGER }"
)
NO_SETS = (
    # X.680 C.6.1: of whichever module's definitions, it is wrong where the value is named
    (
        "a value of another definition than the template's",
        (
            _module(
                "Lib",
                _ONE_AND_ANOTHER + "\nP {B : v} ::= SEQUENCE { x B DEFAULT v }\nT ::= P {{i 1}}",
            ),
            _module("Mine", "T ::= P {a}", "P {}, a FROM Lib"),
        ),
        {"Mine": "'a' is a value of A, which is none of B: the two definitions are apart at i"},
    ),
    (
        "a value of another definition than the component's",
        (
            _module("Lib", _ONE_AND_ANOTHER),
            _module(
                "Mine",
                "T ::= SEQUENCE { x B DEFAULT a }\nU ::= SEQUENCE { x A DEFAULT a }",
                "A, B, a FROM Lib",
            ),
        ),
        {"Mine": "'a' is a value of A, which is none of B: the two definitions are apart at i"},
    ),
    (
        "a value of another definition in a template, which no instance of it changes",
        (
            _module("Lib", _ONE_AND_ANOTHER + "\nP {X} ::= SEQUENCE { x X, y B DEFAULT a }"),
            _module("Mine", "T ::= P {NULL}", "P {} FROM Lib"),
        ),
        {"Mine": "'a' is a value of A, which is none of B: the two definitions are apart at i"},
    ),
    (
        "and in one of a module that imports from this one",
        (
            _module(
                "Lib",
                _ONE_AND_ANOTHER + "\nP {X} ::= SEQUENCE { x X, n N, y B DEFAULT a }",
                "N FROM Mine",
            ),
            _module("Mine", "N ::= NULL\nT ::= P {NULL}", "P {} FROM Lib"),
        ),
        {
            "Mine": "'a' is a value of A, which is none of B: the two definitions are apart at i",
            "Lib": "imports Mine (s/Mine), which is refused",
        },
    ),
    (
        "definitions that are one but for the tag defaults of their modules",
        (
            _module("Lib", "A ::= SEQUENCE { i INTEGER }\na A ::= {i 1}", "", "EXPLICIT TAGS"),
            _module(
                "Mine",
                "B ::= SEQUENCE { i INTEGER }\nT ::= SEQUENCE { x B DEFAULT a }",
                "a FROM Lib",
            ),
        ),
        {"Mine": "'a' is a value of A, which is none of B: the two definitions are apart at i"},
    ),
    (
        "no template, imported as one",
        (_module("Lib", "Box ::= NULL"), _module("Mine", "T ::= Box", "Box {} FROM Lib")),
        {
            "Mine": "module Mine: IMPORTS lists Box {}, which is no parameterized assignment (X.683 9.1)"
        },
    ),
    (
        "a template without its actuals",
        (_module("Lib", _BOX), _module("Mine", "T ::= Box", "Box FROM Lib")),
        {
            "Mine": "module Mine: Box is parameterized, and is written without its actual parameters (X.683 9.2)"
        },
    ),
    *(
        (
            f"a template without its actuals, {how}",
            (_module("Lib", made), _module("Mine", "T ::= " + use, "Box FROM Lib")),
            {
                "Mine": f"{name} is parameterized, and is written without its actual parameters (X.683 9.2)"
            },
        )
        for how, made, use, name in (
            ("by its module's name", _BOX, "Lib.Box", "T: Lib.Box"),
            ("in a component", _BOX, "SEQUENCE { b Lib.Box }", "T.b: Lib.Box"),
            ("for its components", _BOX, "SEQUENCE { COMPONENTS OF Box }", "T: Box"),
            ("for an alternative", "Box {X} ::= CHOICE { x X }", "x < Lib.Box", "T: Lib.Box"),
        )
    ),
    (
        "too many actuals",
        (_module("Lib", _BOX), _module("Mine", "T ::= Box {NULL, NULL}", "Box FROM Lib")),
        {"Mine": "T: Box takes 1 parameter(s), 2 supplied (X.683 9.6)"},
    ),
    (
        "an actual of another kind",
        (_module("Lib", _BOX), _module("Mine", "T ::= Box {5}", "Box FROM Lib")),
        {"Mine": "T[Box]: the actual for X must be a type (X.683 9.6)"},
    ),
    (
        "a template of two modules, where one of them imports from this one",
        (
            _module("Lib", "BOX {X} ::= SEQUENCE { x X }\nT ::= NUM", "NUM FROM Mine"),
            _module("Other", "BOX {X} ::= SET { x X }"),
            _module("Mine", "NUM ::= INTEGER\nMINE ::= BOX {NUM}", "BOX FROM Lib BOX FROM Other"),
        ),
        {
            "Lib": _WHICH,
            "Mine": "'BOX' is imported from Lib and from Other; write it with its module, as Lib.BOX (X.680 13)",
        },
    ),
    (
        "a template of two modules, in an object that only its class can read",
        (
            _module(
                "Lib",
                "KLR ::= CLASS { &r R } WITH SYNTAX { HAS &r }\nR ::= SEQUENCE { a INTEGER }\n"
                "v {INTEGER : x} R ::= {a x}",
            ),
            _module("Other", "v {INTEGER : x} R ::= {a x}", "R FROM Lib"),
            _module("Mine", "S KLR ::= { {HAS v {5}} }", "KLR, v FROM Lib v FROM Other"),
        ),
        {
            "Mine": "'v' is imported from Lib and from Other; write it with its module, as Lib.v (X.680 13)"
        },
    ),
    (
        "a class of another module, for a type",
        (_module("Lib", _KLN + _BOX), _module("Mine", "T ::= Box {Lib.KLN}", "Box, KLN FROM Lib")),
        {"Mine": "T[Box]: the actual for X must be a type (X.683 9.6)"},
    ),
    (
        "a class of another module, for a type, under the name of a type here",
        (
            _module("Lib", _KLN),
            _module("Mine", _BOX + "\nKLN ::= INTEGER\nT ::= Box {Lib.KLN}", "KLN FROM Lib"),
        ),
        {"Mine": "T[Box]: the actual for X must be a type (X.683 9.6)"},
    ),
    (
        "an actual that is nothing",
        (_module("Lib", _BOX), _module("Mine", "T ::= Box {Nosuch}", "Box FROM Lib")),
        {"Mine": "type 'Nosuch' is referenced but never assigned"},
    ),
    (
        "an actual that is nothing, and that only the parameters of a user-defined constraint name",
        (
            _module("Lib", "Box {X} ::= INTEGER (CONSTRAINED BY {X})"),
            _module("Mine", "T ::= Box {Nosuch}", "Box FROM Lib"),
        ),
        {"Mine": "type 'Nosuch' is referenced but never assigned"},
    ),
    (
        "an actual that is nothing, and that only an exception names",
        (
            _module("Lib", "Box {X} ::= INTEGER (0..7, ... ! X : 5)"),
            _module("Mine", "T ::= Box {Nosuch}", "Box FROM Lib"),
        ),
        {"Mine": "type 'Nosuch' is referenced but never assigned"},
    ),
    (
        "a type that is only itself",
        (
            _module("Lib", "Same {X} ::= X (CONSTRAINED BY {})"),
            _module("Mine", "T ::= Same {T}", "Same FROM Lib"),
        ),
        {"Mine": "T is defined only as a reference to itself (T -> T)"},
    ),
    # what is wrong with a template is wrong where it is written, used or not
    (
        "a template that is none",
        (
            _module("Lib", "Box {X, Y} ::= SEQUENCE { x X }"),
            _module("Mine", "T ::= Box {NULL, NULL}", "Box FROM Lib"),
        ),
        {"Lib": "Box: dummy Y is not used (X.683 8.6)", "Mine": _WHICH},
    ),
    (
        "a template that is none, and unused",
        (
            _module("Lib", "Box {X, Y} ::= SEQUENCE { x X }\nN ::= NULL"),
            _module("Mine", "T ::= N", "N FROM Lib"),
        ),
        {"Lib": "Box: dummy Y is not used (X.683 8.6)", "Mine": _WHICH},
    ),
    # what only its instance shows is the module's that makes it
    (
        "a value for a type that has none such",
        (
            _module("Lib", "Box {X} ::= SEQUENCE { x X DEFAULT 5 }"),
            _module("Mine", "T ::= Box {BOOLEAN}", "Box FROM Lib"),
        ),
        {"Mine": "T[Box].x: an INTEGER value is not a value of BOOLEAN"},
    ),
    (
        "a governor that needs its own instance",
        (
            _module(
                "Lib", "Box {Held : v} ::= SEQUENCE { x NULL, y Held DEFAULT v }", "Held FROM Mine"
            ),
            _module("Mine", "Held ::= SEQUENCE { b Box {{}} OPTIONAL }", "Box FROM Lib"),
        ),
        {"Lib": "Box: the governor of dummy v needs Box itself (X.683 8.11)", "Mine": _WHICH},
    ),
    (
        "instances without an end",
        (
            _module(
                "Lib",
                "Grow {X} ::= SEQUENCE { x X, m More {SEQUENCE OF X} OPTIONAL }",
                "More {} FROM Mine",
            ),
            _module(
                "Mine",
                "More {X} ::= Grow {X} (CONSTRAINED BY {})\nT ::= More {NULL}",
                "Grow {} FROM Lib",
            ),
        ),
        {"Lib": _WHICH, "Mine": "nests 64 templates"},
    ),
    # and so it is where that is told only once all types are there, when the module that makes the instance may have been
    # read to its end
    *(
        (
            f"{what} made wrong by what another module gives it",
            (
                _module(
                    "Lib", f"KLT ::= CLASS {{ &id INTEGER, &T }}\n{made}\nQ ::= Z", "Z FROM Mine"
                ),
                _module(
                    "Mine", f"Z ::= INTEGER\n{use}", "KLT, Made FROM Lib".replace("Made", name)
                ),
            ),
            {"Lib": _WHICH, "Mine": "'a' and 'b' share the tag [CONTEXT 1] (X.680 25.6)"},
        )
        for what, name, made, use in (
            (
                "a type",
                "Made",
                f"Made {{X}} ::= {_MEET}",
                "U ::= [1] SEQUENCE { n INTEGER, p Made {U} OPTIONAL }",
            ),
            (
                "an object",
                "made",
                f"made {{X}} KLT ::= {{&id 1, &T {_MEET}}}",
                "U ::= [1] SEQUENCE { n INTEGER, p made {U}.&T OPTIONAL }",
            ),
            (
                "an object set",
                "Made",
                f"Made {{X}} KLT ::= {{{{&id 1, &T {_MEET}}}}}",
                "U ::= [1] SEQUENCE { n KLT.&id ({Made {U}}), p KLT.&T ({Made {U}}{@n}) OPTIONAL }",
            ),
            (
                "a class",
                "MADE",
                f"MADE {{X}} ::= CLASS {{ &id INTEGER, &v {_MEET} OPTIONAL }}",
                "KLS ::= MADE {U}\nU ::= [1] SEQUENCE { n INTEGER, p KLS.&v OPTIONAL }",
            ),
        )
    ),
    (
        "a type made wrong by what the third module of a ring gives it",
        (
            _module("Lib", f"Made {{X}} ::= {_MEET}\nQ ::= SEQUENCE {{ z Z }}", "Z FROM Their"),
            _module("Their", "Z ::= SEQUENCE { y Y }", "Y FROM Mine"),
            _module(
                "Mine",
                "Y ::= INTEGER\nU ::= [1] SEQUENCE { n INTEGER, p Made {U} OPTIONAL }",
                "Made FROM Lib",
            ),
        ),
        {
            "Lib": _WHICH,
            "Their": _WHICH,
            "Mine": "'a' and 'b' share the tag [CONTEXT 1] (X.680 25.6)",
        },
    ),
    # what is inside itself by way of another module, by inclusion (X.680 25.5) and by selection (30)
    (
        "types that include one another",
        (
            _module("Lib", "B ::= SEQUENCE { b SEQUENCE { COMPONENTS OF T } }", "T FROM Mine"),
            _module("Mine", "T ::= SEQUENCE { COMPONENTS OF B }", "B FROM Lib"),
        ),
        {
            "Lib": "B.b.T.B.b: COMPONENTS OF T includes itself",
            "Mine": "T.B.b.T: COMPONENTS OF B includes itself",
        },
    ),
    (
        "alternatives selected from one another",
        (
            _module("Lib", "B ::= CHOICE { a SEQUENCE { b a < T } }", "T FROM Mine"),
            _module("Mine", "T ::= CHOICE { a a < B }", "B FROM Lib"),
        ),
        {"Lib": "a < T selects itself (X.680 30)", "Mine": "a < B selects itself (X.680 30)"},
    ),
    (
        "templates that include one another",
        (
            _module("Lib", "P {X} ::= SEQUENCE { a X, COMPONENTS OF Q {X} }", "Q FROM Mine"),
            _module(
                "Mine",
                "Q {X} ::= SEQUENCE { b X, COMPONENTS OF P {X} }\nT ::= SEQUENCE { COMPONENTS OF P {INTEGER} }",
                "P FROM Lib",
            ),
        ),
        {"Lib": _WHICH, "Mine": "T.P{...}.Q{...}: COMPONENTS OF P{...} includes itself"},
    ),
    (
        "templates that are one another",
        (
            _module("Lib", "P {X} ::= Q {X}", "Q FROM Mine"),
            _module(
                "Mine",
                "Q {X} ::= P {X}\nT ::= SEQUENCE { COMPONENTS OF P {INTEGER} }",
                "P FROM Lib",
            ),
        ),
        {"Lib": _WHICH, "Mine": "T: P{...} is defined only as a reference to itself"},
    ),
    (
        "templates that include ever others",
        (
            _module(
                "Lib",
                "P {X} ::= SEQUENCE { a SEQUENCE { COMPONENTS OF Q {SEQUENCE OF X} } }",
                "Q FROM Mine",
            ),
            _module(
                "Mine",
                "Q {X} ::= SEQUENCE { b SEQUENCE { COMPONENTS OF P {X} } }\nT ::= SEQUENCE { COMPONENTS OF P {INTEGER} }",
                "P FROM Lib",
            ),
        ),
        {"Lib": _WHICH, "Mine": "instantiating P nests 64 templates deep"},
    ),
    # an included or selected type that is wrong is wrong where it is written
    (
        "a component of nothing, included",
        (
            _module("Lib", "S ::= SEQUENCE { a INTEGER, b Nosuch }"),
            _module("Mine", "T ::= SEQUENCE { COMPONENTS OF S }", "S FROM Lib"),
        ),
        {"Lib": "type 'Nosuch' is referenced but never assigned", "Mine": _WHICH},
    ),
    (
        "an alternative of nothing, selected",
        (
            _module("Lib", "C ::= CHOICE { a z < D }\nD ::= CHOICE { b NULL }"),
            _module("Mine", "T ::= SEQUENCE { x a < C }", "C FROM Lib"),
        ),
        {"Lib": "C.a: D has no alternative 'z' (X.680 30.2)", "Mine": _WHICH},
    ),
)
