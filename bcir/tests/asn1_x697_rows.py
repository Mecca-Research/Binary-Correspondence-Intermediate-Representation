"""X.697 (02/2021) clause by clause: a type with its encoding instructions, a value of it, the one text that CANONICAL-JER
has for the value, the other texts of it that a sender may choose, and texts that are no encoding of the type.

BASIC-JER reads each text of a value (X.697 6.3, 6.5) and writes one of them; CANONICAL-JER, BCIR's profile, writes and
reads the first alone. `ROWS` is what one version of a type has, and `LATER` what a decoder makes of the text of a later
version, where CANONICAL-JER is what a `schema.Later` came in. `NO_VALUE` is what an encoder refuses, and `NO_SPELLING`
the texts of values that CANONICAL-JER has none for.
`SCHEMAS` is what the restrictions of clauses 14 to 19 say of a type with its final instructions, whatever the value.

An instruction stands at a place: `T` is the type of that name, `T.a` its component `a`, for a NAME, `T/a` the type of
that component, and `T/*` the element of a list.
"""

from __future__ import annotations

import json
from base64 import b64encode
from decimal import Decimal
from typing import NamedTuple

from bcir.asn1 import schema
from bcir.asn1.codec import NULL, Oid, RelativeOid
from bcir.asn1.jer import (
    Array,
    Base64,
    JerInstructions,
    Name,
    NameKeyword,
    Not,
    ObjectAs,
    Text,
    Unwrapped,
)
from bcir.asn1.schema import Contained, resolve
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_loan import LENT, TYPES


class Row(NamedTuple):
    clause: str
    body: str  # of a module in which T is the type
    value: object
    text: str  # CANONICAL-JER's
    others: tuple[str, ...] = ()  # and what else is an encoding of the value
    refused: tuple[tuple[str, str], ...] = ()  # and what is none of the type, with why
    at: tuple = ()  # where an instruction stands, and the instruction


class NoValue(NamedTuple):
    clause: str
    body: str
    value: object
    why: str
    at: tuple = ()


class NoSpelling(NamedTuple):
    clause: str
    body: str
    text: str
    value: object  # which BASIC-JER reads
    why: str  # CANONICAL-JER refuses it
    at: tuple = ()


class Schema(NamedTuple):
    clause: str
    body: str
    at: tuple
    why: str = ""  # it is refused; empty for one that conforms


class Later(NamedTuple):
    clause: str
    body: str
    later: str  # the module's body in a later version
    value: object  # of that version
    text: str
    read: object  # what the earlier version reads there
    at: tuple = ()


def _added(name: str | None) -> schema.Later:
    return schema.Later("CANONICAL-JER", name)


def types(body: str, tags: str = "AUTOMATIC TAGS") -> dict:
    return compile_module(f"M DEFINITIONS {tags} ::= BEGIN\n{body}\nEND", "x697").module.types


def at_place(named: dict, place: str):
    """The type, or with a `.` the component, that `place` is."""
    of, _dot, component = place.partition(".")
    first, *below = of.split("/")
    kind = named[first]
    for step in below:
        kind = resolve(kind)
        kind = kind.element if step == "*" else _part(kind, step).type
    return _part(resolve(kind), component) if component else kind


def _part(kind, name: str):
    parts = kind.components if hasattr(kind, "components") else kind.alternatives
    for part in parts:
        for member in part.group or (part,):
            if member.name == name:
                return member
    raise KeyError(name)


def instructed(
    named: dict, at: tuple, instructions: JerInstructions | None = None
) -> JerInstructions | None:
    """The final instructions that are left of those `at` their places, with what `instructions` has."""
    if not at:
        return instructions
    instructions = instructions or JerInstructions()
    for place, instruction in at:
        instructions.assign(at_place(named, place), instruction)
    return instructions


_NULL = "got the JSON token null"
_MANY = "appears more than once in one object"
_ARRAY = (("T", Array()),)
_MAP = (("T", ObjectAs()),)
_B64 = (("T", Base64()),)
_BARE = (("T", Unwrapped()),)

_IN, _INNER = "CONTAINING SEQUENCE { t UTCTime }", '{"t":"261228123400Z"}'


def _hexed(text: str) -> str:
    return f'"{text.encode().hex().upper()}"'


def _based(text: str) -> str:
    return f'"{b64encode(text.encode()).decode()}"'


_KINDS = """T ::= CHOICE { n INTEGER, s UTF8String, b BOOLEAN, z NULL, l SEQUENCE { e INTEGER },
    p SEQUENCE { x INTEGER }, q SET { r INTEGER OPTIONAL } }"""
_NULLABLE = "C ::= CHOICE { i INTEGER, n NULL }"
_SOME = "C (WITH COMPONENTS {..., n ABSENT})"
_NULLABLE_BARE = (("C", Unwrapped()),)


def _spread(text: str) -> str:
    """The same JSON value with white space around each of its tokens."""
    return json.dumps(json.loads(text), ensure_ascii=False, indent=4, separators=(" ,", " : "))


_LOAN = TYPES.replace("Loan ::=", "T ::=", 1)
_LENT_TEXT = (
    '{"reader":{"given":"Ada","middle":"K","family":"Lind"},"shelf":"Maps","ticket":83,"taken":"20260917",'
    '"surety":{"given":"Bo","middle":"T","family":"Lind"},"books":['
    '{"author":{"given":"Cai","middle":"T","family":"Lind"},"printed":"18980414"},'
    '{"author":{"given":"Dia","middle":"B","family":"Moor"},"printed":"19630926"}]}'
)
# The same record with each of the six instructions in it.
_TOLD = """T ::= SET { reader Person, shelf VisibleString, ticket INTEGER, taken Day, surety Person,
      as ENUMERATED { member, visitor }, books SEQUENCE OF Book DEFAULT {}, way Way, seal OCTET STRING, fines Fines }
    Book ::= SET { author Person, printed Day }
    Person ::= SEQUENCE { given VisibleString, middle VisibleString, family VisibleString }
    Day ::= VisibleString (SIZE (8))
    Way ::= CHOICE { foot ENUMERATED { walks, runs }, bus Line, other INTEGER }
    Line ::= SEQUENCE { number UTF8String, stop UTF8String }
    Fines ::= SET OF SEQUENCE { year VisibleString, cents INTEGER }"""
_TOLD_AT = (
    ("Person", Array()),
    ("Line", Array()),
    ("T.taken", Name("taken on")),
    ("T.surety", Name("vouched for by")),
    ("T.way", Name("came by")),
    ("Book.printed", Name("printed on")),
    ("T/as", Text((("member", "#"), ("visitor", "@")))),
    ("Way", Unwrapped()),
    ("T/seal", Base64()),
    ("Fines", ObjectAs()),
)
_TOLD_VALUE = {
    **LENT,
    "as": 0,
    "way": ("bus", {"number": "12", "stop": "Quay"}),
    "seal": bytes.fromhex("0102030405FFEE88AACC"),
    "fines": [{"year": "2025", "cents": 40}, {"year": "2026", "cents": 0}],
}
_TOLD_TEXT = (
    '{"reader":["Ada","K","Lind"],"shelf":"Maps","ticket":83,"taken on":"20260917","vouched for by":["Bo","T","Lind"],'
    '"as":"#","books":[{"author":["Cai","T","Lind"],"printed on":"18980414"},'
    '{"author":["Dia","B","Moor"],"printed on":"19630926"}],"came by":["12","Quay"],"seal":"AQIDBAX/7oiqzA==",'
    '"fines":{"2025":40,"2026":0}}'
)

_TENTH = "REAL (0 | WITH COMPONENTS { mantissa (-32768..32767), base (10), exponent (-38..38) })"
_MARKED = f"T ::= SEQUENCE {{ depth {_TENTH}, mark Mark, ... }}"
_MARK = "Mark ::= SEQUENCE { buoy INTEGER OPTIONAL, lit BOOLEAN, note UTF8String }"
_MARK_AT = (("Mark.buoy", Name("_1_")), ("Mark.lit", Name("_2_")), ("Mark.note", Name("_3_")))
_MARKED_AS = {"depth": Decimal("-3.1415"), "mark": {"lit": True, "note": "Hej"}}
_TALLY = "T ::= SET OF SEQUENCE { key UTF8String, tally SEQUENCE { sum INTEGER, shut BOOLEAN OPTIONAL } }"
_TALLIED = [
    {"key": "AB", "tally": {"sum": 4515, "shut": False}},
    {"key": "JH", "tally": {"sum": 916}},
    {"key": "XD", "tally": {"sum": -3716, "shut": True}},
]
_COINS = "T ::= ENUMERATED { half-crown, penny }"
_CAPITALS, _UPPER = (
    Text((("ALL", word),)) for word in (NameKeyword.CAPITALIZED, NameKeyword.UPPERCASED)
)
_SEEN = "T ::= CHOICE { heard SEQUENCE { far BOOLEAN }, seen UniversalString }"
_ANY = """T ::= CHOICE { whole INTEGER, none NULL, flag BOOLEAN, words UTF8String, many SEQUENCE OF INTEGER,
      state SEQUENCE { w ENUMERATED { on } OPTIONAL } }"""
_TWINS = """T ::= CHOICE { bill SEQUENCE { sum INTEGER, paid BOOLEAN, late BOOLEAN OPTIONAL },
      fine SEQUENCE { sum INTEGER, paid BOOLEAN OPTIONAL, late BOOLEAN } }"""

#: Each way to make a type of A, or to name it, and D, which is written as A is and is another type.
_USES = """T ::= SEQUENCE { a A, b B, c C, d D, e A (SIZE (1)), f F, g a < G, h CL.&f ({S}), i P {1}, j A (CONTAINING NULL) }
    A ::= OCTET STRING
    B ::= A
    C ::= [5] A
    D ::= OCTET STRING
    F A ::= { '01'H }
    G ::= CHOICE { a A }
    P {INTEGER:n} ::= A (SIZE (n))
    CL ::= CLASS { &f A } WITH SYNTAX { &f }
    S CL ::= { {'01'H} }"""
_USED = {**dict.fromkeys("abcdefghi", b"\x01"), "j": Contained(NULL)}
_USED_TEXT = (
    '{"a":"AQ==","b":"AQ==","c":"AQ==","d":"01","e":"AQ==","f":"AQ==","g":"AQ==","h":"AQ==","i":"AQ==",'
    '"j":"bnVsbA=="}'
)
#: A type, a constraint on it, an instruction, a value, and its text without the instruction and with it.
_MADE = (
    ("OCTET STRING", "SIZE (1)", Base64(), b"\x01", '"01"', '"AQ=="'),
    ("SET OF SEQUENCE { k UTF8String, v INTEGER }", "SIZE (1)", ObjectAs(), [{"k": "x", "v": 1}], '[{"k":"x","v":1}]',
     '{"x":1}'),
    ("ENUMERATED { up, down }", "up", Text((("up", "U"),)), 0, '"up"', '"U"'),
    ("SEQUENCE { p INTEGER, q INTEGER OPTIONAL }", "WITH COMPONENTS {..., q ABSENT}", Array(), {"p": 1}, '{"p":1}', "[1]"),
    ("CHOICE { n INTEGER, s UTF8String }", "WITH COMPONENTS {n}", Unwrapped(), ("n", 1), '{"n":1}', "1"),
)  # fmt: skip


def _made(told: str, bare: str, which: str) -> str:
    """The text of three values, of which those that `which` names have an instruction's."""
    return "{" + ",".join(f'"{name}":{told if name in which else bare}' for name in "abc") + "}"


_TOLD_ONE = """T ::= SEQUENCE { i CL.&id ({S}), v CL.&V ({S}{@i}) }
    CL ::= CLASS { &id INTEGER UNIQUE, &V } WITH SYNTAX { ID &id IS &V }
    S CL ::= { {ID 1 IS INTEGER} | {ID 2 IS SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL }} }"""

_OPEN = """CL ::= CLASS { &id INTEGER UNIQUE, &V } WITH SYNTAX { ID &id IS &V }
s CL ::= { ID 1 IS INTEGER }
S CL ::= { s }"""

#: What the examples of Annexes A and B show, each with a type and a value of our own that are built as theirs are.
EXAMPLES = (
    Row("A.3", _LOAN, LENT, _LENT_TEXT, (_spread(_LENT_TEXT), _LENT_TEXT.replace(':"M', ':"\\u004d')), (
        (_LENT_TEXT.replace('{"author":{"given":"Dia"', '{author:{"given":"Dia"'), "ECMA-404"),
        (_LENT_TEXT.replace('"ticket":83', '"ticket":"83"'), "a JSON number (21)"),
    )),
    Row("A.3", _LOAN, {**LENT, "books": []}, _LENT_TEXT[: _LENT_TEXT.index(',"books"')] + "}", (
        _LENT_TEXT[: _LENT_TEXT.index(',"books"')] + ',"books":[]}',
        _LENT_TEXT[: _LENT_TEXT.index(',"books"')] + ',"books":null}',
    )),
    Row("B.3", _TOLD, _TOLD_VALUE, _TOLD_TEXT, (_spread(_TOLD_TEXT),), (
        (_TOLD_TEXT.replace('"#"', '"member"'), "not an enumeration identifier"),
        (_TOLD_TEXT.replace('"taken on"', '"taken"'), "matches no component"),
        (_TOLD_TEXT.replace('["12","Quay"]', '{"bus":["12","Quay"]}'), "produces a JSON object with the members ['bus'] (31.2)"),
        (_TOLD_TEXT.replace('["Ada","K","Lind"]', '{"given":"Ada","middle":"K","family":"Lind"}'), "a JSON array (27.2.1)"),
        (_TOLD_TEXT.replace('{"2025":40,"2026":0}', '[{"year":"2025","cents":40}]'), "a JSON object (30.3.1)"),
        (_TOLD_TEXT.replace("AQIDBAX/7oiqzA==", "0102030405FFEE88AACC!"), "is not Base64"),
    ), _TOLD_AT),
    Row("A.4", f"T ::= {_TENTH}", Decimal("14.56"), "14.56", ("0.145600e2", "1456e-2", "14.560"), (
        ('{"base10Value":14.56}', "every number of this type is base 10"),
        ('"NaN"', "NOT-A-NUMBER is no value of"),
    )),
    *(
        Row("A.4", f"T ::= {kind}", "Mixed 90(/)", '"Mixed 90(/)"', ('"Mixed 90(\\/)"', '"\\u004dixed 90(/)"'))
        for kind in ("VisibleString", "IA5String", "BMPString", "UTF8String", "UniversalString", "PrintableString")
    ),
    Row("A.4", "T ::= DATE-TIME", "2026-12-28T23:59:59", '"2026-12-28T23:59:59"', (), (
        ('"2026-12-28T25:59:59"', "DATE-TIME"),  # a TIME value is refused by name (`NO_VALUE`)
    )),
    Row("A.4", "T ::= SEQUENCE (SIZE (1..16)) OF INTEGER", [1, 2, 3], "[1,2,3]", (" [ 1 , 2 , 3 ] ",)),
    Row("A.4", f"{_MARKED}\n{_MARK}", _MARKED_AS, '{"depth":-3.1415,"mark":{"lit":true,"note":"Hej"}}',
        ('{"mark":{"note":"Hej","lit":true},"depth":-31415e-4}',)),
    Row("B.4", f"{_MARKED}\n{_MARK}", _MARKED_AS, '[-3.1415,{"_2_":true,"_3_":"Hej"}]',
        ('[-3.1415,{"_3_":"Hej","_1_":null,"_2_":true}]',), (
        ('[-3.1415,{"_3_":"Hej","lit":true}]', "matches no component"),
    ), (("T", Array()), *_MARK_AT)),
    Row("B.4", _COINS, 0, '"Half-crown"', (), (('"half-crown"', "not an enumeration identifier"),), (("T", _CAPITALS),)),
    Row("B.4", _COINS, 0, '"HALF-CROWN"', (), (('"Half-crown"', "not an enumeration identifier"),),
        (("T", _CAPITALS), ("T", _UPPER))),
    Row("B.4", _COINS, 0, '"half-crown"', (), (('"Half-crown"', "not an enumeration identifier"),),
        (("T", _CAPITALS), ("T", Not(Text)))),
    Row("B.4", _TALLY, _TALLIED, '[{"key":"AB","tally":{"sum":4515,"shut":false}},{"key":"JH","tally":{"sum":916}},'
        '{"key":"XD","tally":{"sum":-3716,"shut":true}}]',
        ('[{"tally":{"sum":916,"shut":null},"key":"JH"},{"key":"XD","tally":{"sum":-3716,"shut":true}},'
         '{"key":"AB","tally":{"sum":4515,"shut":false}}]',)),
    Row("B.4", _TALLY, _TALLIED, '{"AB":{"sum":4515,"shut":false},"JH":{"sum":916},"XD":{"sum":-3716,"shut":true}}',
        ('{"XD":{"shut":true,"sum":-3716},"AB":{"sum":4515,"shut":false},"JH":{"sum":916,"shut":null}}',), (
        # The annex prints each pair of its map as an object, which no JSON object has for a member (30.3.1).
        ('{{"AB":{"sum":4515,"shut":false}},{"JH":{"sum":916}}}', "ECMA-404"),
    ), _MAP),
    Row("B.5", _SEEN, ("seen", "vole"), '{"seen":"vole"}', (), (('"vole"', "a JSON object (31.3.1)"),)),
    Row("B.5", _SEEN, ("seen", "vole"), '"vole"', (), (('{"seen":"vole"}', "matches no component"),), _BARE),
    *(
        Row("B.5", _ANY, value, text, (f"{text} ",), (("1.5", "no fractional part"),), _BARE)
        for value, text in (
            (("whole", 14), "14"),
            (("none", NULL), "null"),
            (("flag", True), "true"),
            (("words", "X.6"), '"X.6"'),
            (("many", [-13, 16]), "[-13,16]"),
            (("state", {"w": 0}), '{"w":"on"}'),
        )
    ),
    Row("B.5", _TWINS, ("bill", {"sum": 77, "paid": False}), '{"bill":{"sum":77,"paid":false}}',
        ('{"bill":{"sum":77,"late":null,"paid":false}}',)),
    Row("B.5", _TWINS, ("fine", {"sum": 154, "paid": True, "late": False}),
        '{"fine":{"sum":154,"paid":true,"late":false}}'),
    Row("B.5", _TWINS, ("bill", {"sum": 77, "paid": False}), '{"sum":77,"paid":false}', (), (),
        (*_BARE, ("T/fine", Array()))),
    Row("B.5", _TWINS, ("fine", {"sum": 154, "paid": True, "late": False}), "[154,true,false]", (), (
        ("[154,true]", "mandatory component 'late' is missing"),
    ), (*_BARE, ("T/fine", Array()))),
)  # fmt: skip


ROWS = (
    # 7.6.2: half of a surrogate pair is no character, in what this version does not name too.
    Row("7.6.2", "T ::= SEQUENCE { a INTEGER, ... }", {"a": 1}, '{"a":1}', (), (
        ('{"a":1,"l":"\\ud800"}', "UTF-8"),
        ('{"a":1,"\\uDC00":1}', "UTF-8"),
        ('{"a":1,"l":[{"k":["","\\uD83Dx"]}]}', "UTF-8"),
        ('{"a":1,"l":"\\ude00\\ud83d"}', "UTF-8"),
    )),
    # 20 to 23 and 26: the scalars, each a JSON value of its own kind.
    Row("20", "T ::= BOOLEAN", True, "true", (), (("1", "true or false (20)"), ('"true"', "true or false (20)"))),
    Row("20", "T ::= BOOLEAN", False, "false", (), (("null", "true or false (20)"), ("False", "ECMA-404"))),
    Row("21", "T ::= INTEGER (0..9)", 5, "5", (), (
        ("5.0", "no fractional part"),
        ("5e0", "no fractional part"),
        ("05", "ECMA-404"),
        ("+5", "ECMA-404"),
        ('"5"', "a JSON number (21)"),
        ("true", "a JSON number (21)"),
    )),
    Row("21", "T ::= INTEGER", -(10**30), "-1" + "0" * 30, (), (("-1e30", "no fractional part"),)),
    *(
        Row("22.2", body, 3, '"dark-red"', ('"dark\\u002dred"',), refused)
        for body, refused in (
            ("T ::= ENUMERATED { dark-red(3), blue(0) }",
             (("3", "a JSON string (22.1)"), ('"DARK-RED"', "not an enumeration identifier"))),
            ("T ::= ENUMERATED { dark-red(3), blue(0), ..., green(7) }",
             (("3", "a JSON string (22.1)"), ('{"dark-red":3}', "a JSON string (22.1)"))),
        )
    ),
    Row("22.2", "T ::= ENUMERATED { dark-red(3), blue(0), green(7) }", 3, '"darkRed"', (), (
        ('"dark-red"', "not an enumeration identifier"),  # 18.1.4: the new string and no other
        ('"GREEN"', "not an enumeration identifier"),
    ), (("T", Text((("green", "gr"), ("ALL", NameKeyword.LOWERCAMELCASED)))),)),
    Row("23.2", "T ::= REAL", float("-inf"), '"-INF"', ('"\\u002dINF"',), (
        ('"-Infinity"', "Table 2"),
        ("-Infinity", "not a JSON token"),
        ('"MINUS-INFINITY"', "Table 2"),
    )),
    Row("23.2", "T ::= REAL", float("nan"), '"NaN"', (), (("NaN", "not a JSON token"), ('"nan"', "Table 2"))),
    Row("23.3", "T ::= REAL", 14.5, "14.5", ("14.50", "145e-1", "1.45E+1", "0.145e2"), (
        ('"14.5"', "Table 2"),
        ("14.", "ECMA-404"),
        (".5", "ECMA-404"),
        ("[14.5]", "a JSON number (23.3)"),
    )),
    Row("23.4", "T ::= REAL", Decimal("14.5"), '{"base10Value":14.5}', (
        '{"base10Value":145e-1}',
        '{ "base10Value" : 14.50 }',
        '{"base1\\u0030Value":14.5}',
    ), (
        ('{"base10Value":"14.5"}', "a JSON number"),
        ('{"base10value":14.5}', "exactly one member"),
        ('{"base10Value":14.5,"base":10}', "exactly one member"),
        ('{"base10Value":14.5,"base10Value":14.5}', _MANY),
        ("{}", "exactly one member"),
    )),
    Row("23.1.4", "T ::= REAL (WITH COMPONENTS {..., base (10)})", Decimal("14.5"), "14.5", ("1.45e1",), (
        ('{"base10Value":14.5}', "every number of this type is base 10"),
        ('"INF"', "PLUS-INFINITY is no value of"),  # a component list has none of these (X.680 21.5)
        ("0", "0 is no value of"),
    )),
    Row("23.1.4", "T ::= REAL (0 | NOT-A-NUMBER | WITH COMPONENTS {..., mantissa (1..9), base (10)})", Decimal(5),
        "5", ("5.0", "0.5e1"), (('"-0"', "-0 is no value of"), ('"INF"', "PLUS-INFINITY is no value of"))),
    Row("23.1.5", "T ::= REAL (1.5 | WITH COMPONENTS {..., base (10)})", float("inf"), '"INF"', (), (  # 7.2.5
        ('{"base10Value":0}', "23.1.2"),
    )),
    Row("23.1.2", "T ::= REAL (WITH COMPONENTS {..., base (2)})", 14.5, "14.5", ("1.45e1",), (
        ('{"base10Value":14.5}', "every number of this type is base 2"),
    )),
    Row("26", "T ::= NULL", NULL, "null", (" null ",), (("0", "null (26)"), ("{}", "null (26)"), ('""', "null (26)"))),
    # 24.2.1 and 25.3: pairs of hexadecimal digits of either case, and nothing between them.
    Row("25.3", "T ::= OCTET STRING", b"\xab\xcd", '"ABCD"', ('"abcd"', '"aBCd"', '"\\u0041BCD"'), (
        ('"AB CD"', "even number"),
        ('" "', "even number"),
        ('"ABC"', "even number"),
        ('"ABCG"', "even number"),
        ('"\\uff21BCD"', "even number"),
        ("[171,205]", "a JSON string (25.3)"),
    )),
    Row("25.3", "T ::= OCTET STRING", b"", '""', (), (("null", _NULL),)),
    # 24.2: a string for a length that is fixed, and 24.3's object for one that is not.
    Row("24.2", "T ::= BIT STRING (SIZE (10))", BitString(b"\x55\x40", 6), '"5540"', ('"\\u0035540"',), (
        ('{"value":"5540","length":10}', "24.1 a)"),
        ('"5541"', "a padding bit is set"),
        ('"55"', "cannot carry"),
        ('"554000"', "cannot carry"),
        ('"55 40"', "even number"),
    )),
    Row("24.3", "T ::= BIT STRING", BitString(b"\x55\x40", 6), '{"value":"5540","length":10}', (
        '{"length":10,"value":"5540"}',
        '{"value":"5540","length":10 }',
    ), (
        ('"5540"', "24.3 object form"),
        ('{"value":"5541","length":10}', "a padding bit is set"),
        ('{"value":"554000","length":10}', "does not match"),
        ('{"value":"55","length":10}', "does not match"),
        ('{"value":"5540"}', '"value" and "length"'),
        ('{"value":"5540","length":10,"bits":10}', '"value" and "length"'),
        ('{"value":"5540","length":10,"length":10}', _MANY),
        ('{"value":"5540","length":10.0}', "no fractional part"),
        ('{"value":"5540","length":"10"}', "a JSON number"),
    )),
    # 24.1 a) asks for the effective size constraint (7.2.3 to 7.2.8). Constraints one after another are each
    # asked on its own: an extensible one that comes last is not seen, and the marker of an earlier one says nothing.
    *(
        Row("7.2.3", f"T ::= BIT STRING {size}", BitString(b"\xa0", 4), '"A0"', ('"a0"',), (
            ('{"value":"A0","length":4}', "24.1 a)"),
        ))
        for size in (
            "(SIZE (4)) (SIZE (4, ...))",
            "(SIZE (4, ...)) (SIZE (4..8))",
            "(SIZE (4, ..., 5)) (SIZE (0..8))",
            "(SIZE (4) ^ ('1010'B | '11'B))",  # 7.2.4: what is not seen is left out of an intersection
            "(SIZE (4..8) ^ SIZE (0..4))",
            "((SIZE (4)) EXCEPT '1111'B)",  # 7.2.6
        )
    ),
    *(
        Row("7.2.3", f"T ::= BIT STRING {size}", BitString(b"\xa0", 4), '{"value":"A0","length":4}', (), (
            ('"A0"', "24.3 object form"),
        ))
        for size in (
            "(SIZE (4, ...))",
            "(SIZE (4..8)) (SIZE (4, ...))",
            "(SIZE (4) | '1010'B)",  # 7.2.5: a union with a part that is not seen is not seen
            "(SIZE (4 | 5))",
            "('1010'B)",
            "",
        )
    ),
    # 24.2.2: the 0 bits at the end of a value with named bits are those that its size asks for.
    Row("24.2.2", "T ::= BIT STRING { a(0), b(2) } (SIZE (4)) (SIZE (4, ...))", BitString(b"\xa0", 4), '"A0"'),
    Row("24.2.2", "T ::= BIT STRING { a(0), b(2) }", BitString(b"\xa0", 5), '{"value":"A0","length":3}', (
        '{"value":"A0","length":4}',
        '{"value":"A000","length":12}',
    )),
    # A number of bits outside of the effective size constraint, which is one range (7.2.8), no sender writes.
    Row("24.2.2", "T ::= BIT STRING { a(0), b(2) } (SIZE (2 | 5..8))", BitString(b"\xa0", 3), '{"value":"A0","length":5}', (
        '{"value":"A0","length":3}',
    ), (
        ('{"value":"A000","length":12}', "12 bits, and the effective size constraint is SIZE (2..8)"),
        ('{"value":"80","length":1}', "1 bits, and the effective size constraint is SIZE (2..8)"),
    )),
    # A SIZE with a marker is not seen (7.2.2 g), so the text is the one that a version with other additions has.
    Row("24.2.2", "T ::= BIT STRING { a(0), b(2) } (SIZE (4, ...))", BitString(b"\xa0", 4), '{"value":"A0","length":3}', (
        '{"value":"A0","length":4}',
        '{"value":"A000","length":12}',
    )),
    Row("24.2.2", "T ::= BIT STRING { a(0), b(2) } (SIZE (6..8)) (SIZE (7, ...))", BitString(b"\xa0", 1),
        '{"value":"A0","length":6}', ('{"value":"A0","length":7}',)),
    # 25.2: Base64 with lines of any length. What no sender writes is refused: a character that is neither in the
    # alphabet nor a line break, though RFC 2045 has its own decoders pass over it, and bits after the last octet
    # that are not zero.
    Row("25.2", "T ::= OCTET STRING", b"\x01\x02\x03\x04", '"AQIDBA=="', (
        '"AQID\\r\\nBA=="',
        '"A\\nQ\\nIDBA=\\n=\\r"',
        '"\\u0041QIDBA=="',
    ), (
        ('"AQID BA=="', "is not Base64"),
        ('"AQID\\tBA=="', "is not Base64"),
        ('"AQIDBA="', "is not Base64"),
        ('"AQIDBA"', "is not Base64"),
        ('"AQIDBB=="', "is not Base64"),  # its last four bits are not zero
        ('"AQIDBA==AQ=="', "is not Base64"),
        ('"AQ-_"', "is not Base64"),  # another alphabet's two characters
        ('"01020304="', "is not Base64"),
    ), _B64),
    Row("25.2", "T ::= OCTET STRING", b"", '""', ('"\\n"',), (('"="', "is not Base64"),), _B64),
    # 24.1 b), 24.4, 25.1 b) and 25.4: what a string contains, or the octets of its text, which is any text of
    # it. The value has DER's octets of it, which a time that does not say how far it is from UTC has none of
    # (X.690 11.7.1): BCIR refuses that one, where X.697 lets it be.
    Row("25.4", f"T ::= OCTET STRING ({_IN})", Contained({"t": "261228123400Z"}), f'{{"containing":{_INNER}}}', (
        f'{{"containing": {_INNER}}}',
        '{"containing":{"t":"2612281234Z"}}',
        _hexed(_INNER),
        _hexed(_INNER.replace(":", " : ")),
    ), (
        (f'{{"containing":{_INNER},"containing":{_INNER}}}', _MANY),
        (f'{{"contents":{_INNER}}}', 'named "containing"'),
        (_INNER, 'named "containing"'),
        (_hexed(_INNER[1:]), "no JER encoding of what the string contains"),
        (_hexed(_INNER.replace("t", "u")), "matches no component"),
    )),
    Row("25.2", f"T ::= OCTET STRING ({_IN})", Contained({"t": "261228123400Z"}), _based(_INNER), (
        _based(_INNER.replace(":", " : ")),
        _based(_INNER)[:9] + "\\n" + _based(_INNER)[9:],
    ), (
        (f'{{"containing":{_INNER}}}', "a JSON string (25.2)"),  # 25.1 a) comes first
        (_hexed(_INNER), "is not Base64"),
    ), _B64),
    Row("24.4", f"T ::= BIT STRING ({_IN})", Contained({"t": "261228123400Z"}), f'{{"containing":{_INNER}}}', (
        f'{{"value":{_hexed(_INNER)},"length":{8 * len(_INNER)}}}',
    ), (
        (f'{{"value":{_hexed(_INNER + " ")},"length":{8 * len(_INNER) + 7}}}', "whole octets (X.682 11.4)"),
        (_hexed(_INNER), "24.3 object form"),
    )),
    Row("24.3", f"T ::= BIT STRING ({_IN} ENCODED BY {{2 1 2 1}})", Contained({"t": "261228123400Z"}),
        '{"value":"300F800D3236313232383132333430305A","length":136}', (), (
        (f'{{"containing":{_INNER}}}', '"value" and "length"'),
    )),
    # 23.1.2: zero is a number whatever the base, and Table 2's string is the only minus zero.
    Row("23.1.2", "T ::= REAL", 0.0, "0", ("0.0", "0e9", "-0", "-0.0"), (
        ('{"base10Value":0}', "23.1.2"),
        ('{"base10Value":-0}', "23.1.2"),
        ('{"base10Value":0.0e5}', "23.1.2"),
        ('"0"', "Table 2"),
    )),
    Row("23.2", "T ::= REAL", -0.0, '"-0"', (), (('{"base10Value":"-0"}', "a JSON number"),)),
    # 38.1: the characters themselves. 38.2: the octets that BER has for them, as 25.3 has octets.
    Row("38.1", "T ::= UTF8String", "\u00e9\n\U0001f600", '"\u00e9\\n\U0001f600"', (
        '"\\u00e9\\u000A\\ud83d\\ude00"',
        '"\u00E9\\n\\uD83D\\uDE00"',
    ), (
        ('"\u00e9\n\U0001f600"', "ECMA-404"),  # a control character is escaped
        ("'x'", "ECMA-404"),
        ("5", "a JSON string (38.1)"),
    )),
    Row("25.4", "T ::= OCTET STRING (CONTAINING GeneralizedTime)", Contained("20261228123400Z"),
        '{"containing":"20261228123400Z"}', ('{"containing":"202612281434+02"}',),
        (('{"containing":"20261228123400"}', "11.7.1"),)),
    Row("38.1", "T ::= NumericString", "1 2", '"1 2"', ('"\\u0031 2"',), (('"1-2"', "NumericString"),)),
    Row("38.2", "T ::= GraphicString", "ab", '"6162"', ('"\\u0036162"',), (('"ab c"', "even number"),)),
    Row("38.2", "T ::= ObjectDescriptor", "abc", '"616263"', (), (('"abc"', "even number"),)),  # 7.4.5, X.680 48.3
    Row("38.2", "T ::= TeletexString", "\u00e9z", '"E97A"', ('"e97a"',), (('"\u00e9z"', "even number"),)),
    # 34, 35 and 40: the notation of X.680.
    # Between two items of either may be white-space (X.680 12.1.4), and none is around them.
    Row("34", "T ::= OID-IRI", "/ISO/Reg-Auth", '"/ISO/Reg-Auth"', (
        '"\\/ISO\\/Reg-Auth"', '"/ISO / Reg-Auth"', '"/ ISO\\n/\\tReg-Auth"',
    ), (
        ('"ISO"', "OID-IRI"),
        ('" /ISO/Reg-Auth"', "OID-IRI"),
        ('"/ISO/Reg-Auth "', "OID-IRI"),
        ('"/ISO/Reg Auth"', "OID-IRI"),
        ('"/ISO/\\u000bReg-Auth"', "OID-IRI"),  # white-space of a module, and not of a JSON text
        ('"/ISO/40"', "a number is 0..39 (X.660 7.6)"),
    )),
    Row("35", "T ::= RELATIVE-OID-IRI", "a/7", '"a/7"', ('"a\\/7"', '"a / 7"'), (
        ('"/a/7"', "RELATIVE-OID-IRI"),
        ('" a/7"', "RELATIVE-OID-IRI"),
        ('"a/7\\n"', "RELATIVE-OID-IRI"),
    )),
    Row("40", "T ::= DATE", "2026-12-28", '"2026-12-28"', ('"2026\\u002d12-28"',), (
        ('"2026-13-28"', "DATE"),
        ('"20261228"', "DATE"),
        ("20261228", "a JSON string (40)"),
    )),
    Row("40", "T ::= DURATION", "P1Y3D", '"P1Y3D"', ('"P1Y0M3D"',), (('"1Y3D"', "DURATION"),)),
    Row("40", "T ::= UTCTime", "261228123400Z", '"261228123400Z"', ('"2612281234Z"', '"2612281434+0200"'),
        (('"2612281234"', "47.3"),)),
    Row("40", "T ::= SEQUENCE { a INTEGER, t GeneralizedTime }", {"a": 1, "t": "20261228123400.5Z"},
        '{"a":1,"t":"20261228123400.5Z"}', ('{"a":1,"t":"20261228123400.50Z"}', '{"a":1,"t":"20261228123400,5+00"}'),
        (('{"a":1,"t":"20261328123400Z"}', "46.3"),)),
    Row("40", 'T ::= SEQUENCE { a INTEGER, t GeneralizedTime DEFAULT "2026122812" }', {"a": 1, "t": "2026122812"},
        '{"a":1}', ('{"a":1,"t":"2026122812"}',)),  # a DEFAULT that is left out needs no text (27.3.4)
    # 36, 39: the sequence of X.680 36.5 and 44.5, whose descriptor is absent from every value (27.3.4).
    *(
        Row(clause, f"T ::= {kind}", {"identification": value, data: b"\x0a"},
            f'{{"identification":{{{text}}},"{data}":"0A"}}', (
            f'{{"{data}":"0a","identification":{{{text}}}}}',
            f'{{"identification":{{{text}}},"data-value-descriptor":null,"{data}":"0A"}}',
            f'{{"identification":{{{text}}},"{data}":"0A","data-value-descriptor":null}}',
        ), (
            (f'{{"identification":{{{text}}},"data-value-descriptor":"6162","{data}":"0A"}}', "matches no component"),
            (f'{{"identification":{{{text}}},"descriptor":null,"{data}":"0A"}}', "matches no component"),
            (f'{{"identification":{{{text}}}}}', f"mandatory component {data!r} is missing"),
            (f'{{"identification":{{{text}}},"{data}":null}}', _NULL),
            (f'{{"identification":{{{text},{text}}},"{data}":"0A"}}', "exactly one member"),
            (f'{{"{data}":"0A"}}', "mandatory component 'identification' is missing"),
        ))
        for clause, kind, data in (
            ("36", "EMBEDDED PDV", "data-value"),
            ("36", "[1] EMBEDDED PDV", "data-value"),
            ("39", "CHARACTER STRING", "string-value"),
        )
        for value, text in (
            (("syntaxes", {"abstract": Oid((1, 2, 3)), "transfer": Oid((2, 1, 7))}),
             '"syntaxes":{"abstract":"1.2.3","transfer":"2.1.7"}'),
            (("syntax", Oid((1, 2, 3))), '"syntax":"1.2.3"'),
            (("presentation-context-id", -5), '"presentation-context-id":-5'),
            (("context-negotiation", {"presentation-context-id": 1, "transfer-syntax": Oid((2, 1, 7))}),
             '"context-negotiation":{"presentation-context-id":1,"transfer-syntax":"2.1.7"}'),
            (("transfer-syntax", Oid((2, 1, 7))), '"transfer-syntax":"2.1.7"'),
            (("fixed", NULL), '"fixed":null'),
        )
    ),
    # 37: the sequence of X.691 29.1, with what 29.2 to 29.11 say of it.
    Row("37.1", "T ::= EXTERNAL", {
        "direct-reference": Oid((2, 1, 1)), "indirect-reference": 3, "data-value-descriptor": "abc",
        "encoding": ("octet-aligned", b"\x01\x02"),
    }, '{"direct-reference":"2.1.1","indirect-reference":3,"data-value-descriptor":"616263","encoding":'
        '{"octet-aligned":"0102"}}', (
        '{"encoding":{"octet-aligned":"0102"},"data-value-descriptor":"616263","indirect-reference":3,'
        '"direct-reference":"joint-iso-itu-t.asn1(1).basic-encoding(1)"}',
    ), (
        ('{"direct-reference":"2.1.1","encoding":{"octet-aligned":"0102","arbitrary":null}}', "exactly one member"),
        ('{"direct-reference":"2.1.1","data-value":"0102"}', "matches no component"),
        ('{"direct-reference":"2.1.1","encoding":{"single-ASN1-type":5}}', "41 encodes an open type AS"),
    )),
    Row("37.1", "T ::= EXTERNAL", {"indirect-reference": 3, "encoding": ("arbitrary", BitString(b"\xa0", 5))},
        '{"indirect-reference":3,"encoding":{"arbitrary":{"value":"A0","length":3}}}', (
        '{"direct-reference":null,"indirect-reference":3,"data-value-descriptor":null,"encoding":'
        '{"arbitrary":{"length":3,"value":"a0"}}}',
    ), (
        ('{"encoding":{"arbitrary":{"value":"A0","length":3}}}', "a direct-reference, an indirect-reference or both"),
        ('{"direct-reference":null,"encoding":{"octet-aligned":""}}', "an indirect-reference or both"),
        ('{"indirect-reference":3,"encoding":{"arbitrary":{"value":"A0","length":8}}}', "X.691 29.7"),
        ('{"indirect-reference":3,"encoding":{"arbitrary":{"value":"","length":0}}}', "X.691 29.7"),
        ('{"indirect-reference":3,"encoding":{"arbitrary":"A0"}}', "24.3 object form"),
    )),
    # 28 and 30.2: the order is a sequence-of's value, and in a set-of the sender's.
    Row("28", "T ::= SEQUENCE OF INTEGER", [3, 1, 2], "[3,1,2]", ("[3, 1, 2]",), (
        ("[3,1,null]", _NULL),
        ('{"0":3}', "a JSON array (28)"),
        ("[3,1,2,]", "ECMA-404"),
    )),
    Row("30.2", "T ::= SET OF INTEGER", [1, 10, 2], "[1,10,2]", ("[2,1,10]", "[10,2,1]"), (("1", "a JSON array"),)),
    # 31.3: one member, which is the alternative's name.
    Row("31.3", "T ::= CHOICE { a INTEGER, b NULL }", ("b", NULL), '{"b":null}', ('{"\\u0062":null}',), (
        ('{"a":1,"b":null}', "exactly one member"),
        ('{"b":null,"b":null}', "exactly one member"),
        ("{}", "exactly one member"),
        ('{"c":1}', "matches no alternative"),
        ("null", "a JSON object (31.3.1)"),
    )),
    # 31.2: the alternative's JSON value and nothing beside it. 19.2.2 has one alternative for each kind of
    # value, and 19.2.3 tells two that are objects apart by their members' names.
    *(
        Row("31.2", _KINDS, value, text, (f" {text} ",), (
            ('{"y":1}', "no alternative of this unwrapped choice produces a JSON object with the members ['y']"),
            ('{"n":1}', "produces a JSON object with the members ['n']"),
            ('{"x":1,"r":2}', "produces a JSON object with the members ['r', 'x']"),
            ('{"x":1,"x":1}', _MANY),
        ), (*_BARE, ("T/l", Array())))
        for value, text in (
            (("n", 5), "5"),
            (("s", "5"), '"5"'),
            (("b", False), "false"),
            (("z", NULL), "null"),
            (("l", {"e": 5}), "[5]"),
            (("p", {"x": 5}), '{"x":5}'),
            (("q", {"r": 5}), '{"r":5}'),
            (("q", {}), "{}"),
        )
    ),
    Row("31.2", _KINDS, ("q", {}), "{}", ('{"r":null}',), (), (*_BARE, ("T/l", Array()))),  # 27.3.4
    Row("31.2", "T ::= CHOICE { b BOOLEAN }", ("b", True), "true", (), (
        ("1", "produces the JSON number 1 (31.2)"),
        ('{"b":true}', "produces a JSON object with the members ['b'] (31.2)"),
    ), _BARE),
    # With an extension marker, a value of a kind that an alternative has is that one's, for 19.2.2 and 19.2.3 let no
    # version have it for another: but of an object the names tell it, where that one's type is as 19.2.3 has it.
    Row("31.2", "T ::= CHOICE { n INTEGER, l SEQUENCE OF NULL, p SEQUENCE { x INTEGER, y NULL OPTIONAL }, ... }",
        ("p", {"x": 5}), '{"x":5}', (), (
            ("1.5", "no fractional part"),
            ("[1]", "null (26"),
            ('{"x":"5"}', "a JSON number (21)"),
            ('{"y":null,"x":[]}', "a JSON number (21)"),
        ), _BARE),
    Row("31.2", "T ::= CHOICE { p SEQUENCE { x INTEGER, ... }, ... }", ("p", {"x": 5}), '{"x":5}', (), (
        ('{"y":5}', "'x' is missing"),
    ), _BARE),
    Row("31.2", "T ::= CHOICE { p SET OF SEQUENCE { k UTF8String, v INTEGER }, ... }", ("p", []), "{}", (), (
        ('{"y":true}', "a JSON number (21)"),
    ), (*_BARE, ("T/p", ObjectAs()))),
    *(  # which have the members of a SEQUENCE, and are of none of the types that 19.2.3 names
        Row("31.2", f"T ::= CHOICE {{ p {kind}, ... }}",
            ("p", {"identification": ("fixed", NULL), data: b"\x0a"}),
            f'{{"identification":{{"fixed":null}},"{data}":"0A"}}', (), (
            ('{"y":true}', "matches no component"),
        ), _BARE)
        for kind, data in (("EMBEDDED PDV", "data-value"), ("CHARACTER STRING", "string-value"))
    ),
    Row("31.2", "T ::= CHOICE { u CHOICE { n INTEGER, s UTF8String }, b BOOLEAN }", ("u", ("s", "x")), '"x"', (), (
        ("null", "produces the JSON token null"),
    ), (*_BARE, ("T/u", Unwrapped()))),
    Row("31.2", "T ::= CHOICE { r REAL (MINUS-INFINITY | NOT-A-NUMBER), n INTEGER }", ("r", float("-inf")),
        '"-INF"', (), (('"INF"', "PLUS-INFINITY is no value of"), ("1.5", "no fractional part")), _BARE),
    Row("31.2", "T ::= CHOICE { r REAL (WITH COMPONENTS {..., base (10)}), s UTF8String }", ("r", Decimal("1.5")),
        "1.5", (), (("0", "0 is no value of"),), _BARE),
    Row("31.2", "T ::= CHOICE { r REAL (WITH COMPONENTS {..., base (10)}), s UTF8String }", ("s", "INF"), '"INF"',
        (), (), _BARE),
    # 14.2 and 27.3.4: null is no value of a type whose constraint leaves the alternative out that has it.
    Row("27.3.4", f"T ::= SEQUENCE {{ c {_SOME} OPTIONAL, d INTEGER }}\n{_NULLABLE}", {"d": 1}, '{"d":1}', (
        '{"c":null,"d":1}',
    ), (), _NULLABLE_BARE),
    Row("27.3.4", f"T ::= SEQUENCE {{ c C OPTIONAL, d INTEGER }}\n{_NULLABLE}", {"c": ("n", NULL), "d": 1},
        '{"c":null,"d":1}', (), (), _NULLABLE_BARE),
    Row("27.3.4", f"T ::= SEQUENCE {{ c C OPTIONAL, d INTEGER }}\n{_NULLABLE}", {"c": ("n", NULL), "d": 1},
        '{"c":{"n":null},"d":1}', (), (('{"c":{"n":null,"i":1},"d":1}', "exactly one member"),)),
    Row("27.3.4", f"T ::= SEQUENCE {{ c C OPTIONAL, d INTEGER }}\n{_NULLABLE}", {"d": 1}, '{"d":1}', (
        '{"c":null,"d":1}',
    )),
    Row("27.2.1", f"T ::= SEQUENCE {{ c {_SOME} OPTIONAL, d INTEGER }}\n{_NULLABLE}", {"d": 1}, "[null,1]", (), (),
        (*_NULLABLE_BARE, *_ARRAY)),
    # 16.1: a new name, or the identifier in another case.
    Row("16.1.4", "T ::= SEQUENCE { a INTEGER, b BOOLEAN }", {"a": 1, "b": True}, '{"b":1,"a":true}', (
        '{"a":true,"b":1}',
    ), (('{"a":1,"b":true}', "true or false (20)"),), (("T.a", Name("b")), ("T.b", Name("a")))),
    Row("16.1.5", "T ::= SEQUENCE { a-bC1-d INTEGER, b-bC1-d INTEGER, c-bC1-d INTEGER, d-bC1-d INTEGER, e-bC1-d INTEGER }",
        dict.fromkeys(("a-bC1-d", "b-bC1-d", "c-bC1-d", "d-bC1-d", "e-bC1-d"), 0),
        '{"A-bC1-d":0,"BBC1D":0,"C-BC1-D":0,"dBC1D":0,"e-bc1-d":0}', (), (), (
        ("T.a-bC1-d", Name(NameKeyword.CAPITALIZED)),
        ("T.b-bC1-d", Name(NameKeyword.UPPERCAMELCASED)),
        ("T.c-bC1-d", Name(NameKeyword.UPPERCASED)),
        ("T.d-bC1-d", Name(NameKeyword.LOWERCAMELCASED)),
        ("T.e-bC1-d", Name(NameKeyword.LOWERCASED)),
    )),
    *(
        Row("16.1.4", body, ("b", True), '{"":true}', (), refused, (("T.b", Name("")),))
        for body, refused in (
            ("T ::= CHOICE { a INTEGER, b BOOLEAN }", (('{"b":true}', "'b' matches no alternative"),)),
            ("T ::= CHOICE { a INTEGER, ..., [[b BOOLEAN]] }", (('{"":1}', "true or false (20)"),)),
        )
    ),
    # A type inside itself has the JSON that it has outside, and so has one that is not the outermost.
    Row("27.3.1", "T ::= SEQUENCE { n INTEGER, r R OPTIONAL }\nR ::= SEQUENCE { b BOOLEAN, r R OPTIONAL }",
        {"n": 1, "r": {"b": True, "r": {"b": True, "r": {"b": False}}}},
        '{"n":1,"r":{"b":true,"r":{"b":true,"r":{"b":false}}}}', (
            '{"r":{"r":{"r":{"r":null,"b":false},"b":true},"b":true},"n":1}',
        ), (('{"n":1,"r":{"b":true,"r":{"b":true,"r":{"n":2}}}}', "'n' matches no component"),)),
    # A component at its DEFAULT is left out, or is there in the words that a TEXT has for it.
    Row("27.3.2", "T ::= SEQUENCE { e E DEFAULT up, n INTEGER }\nE ::= ENUMERATED { up, down }", {"n": 1}, '{"n":1}', (
        '{"e":"U","n":1}',
        '{"e":null,"n":1}',
    ), (('{"e":"up","n":1}', "'up' is no"),), (("E", Text((("up", "U"),))),)),
    # An instruction on a component whose type is the one that it stands in is one on that type.
    Row("27.2.1", "T ::= SEQUENCE { a INTEGER, t T OPTIONAL }", {"a": 1, "t": {"a": 2}}, "[1,[2]]", (
        "[1,[2,null]]",
    ), (('{"a":1,"t":[2]}', "a JSON array (27.2.1)"),), (("T/t", Array()),)),
    Row("16.1.3", "T ::= SEQUENCE { a N }\nN ::= INTEGER", {"a": 1}, '{"a":1}', (), (), (("N", Name("x")),)),
    # 9.9: each use of a type has its instructions, under another name, a tag, a constraint or a table.
    Row("9.9", _USES, _USED, _USED_TEXT, (), (
        *((_USED_TEXT.replace(f'"{name}":"AQ=="', f'"{name}":"01"'), "is not Base64") for name in "abcefghi"),
        (_USED_TEXT.replace('"d":"01"', '"d":"AQ=="'), "even number"),
        (_USED_TEXT.replace('"bnVsbA=="', '{"containing":null}'), "a JSON string (25.2)"),
    ), (("A", Base64()),)),
    # 13.1.2 and 13.2: what a tag or a constraint makes of a type is given its own instructions, or has those of the
    # type taken off, whichever is assigned first; and that is nothing to the type.
    *(
        Row(clause, f"T ::= SEQUENCE {{ a A, b B, c C }}\nA ::= {of}\nB ::= A ({put_on})\nC ::= [1] B",
            dict.fromkeys("abc", value), _made(told, bare, which), (), (), at)
        for of, put_on, one, value, bare, told in _MADE
        for clause, which, at in (
            ("9.9", "abc", (("A", one),)),
            ("13.1.2", "bc", (("B", one),)),
            ("13.1.2", "c", (("C", one),)),
            ("13.2", "a", (("A", one), ("B", Not(type(one))))),
            ("13.2", "a", (("B", Not(type(one))), ("A", one))),
            ("13.2", "ac", (("A", one), ("B", Not(type(one))), ("C", one))),
        )
    ),
    Row("13.3.2", "T ::= SEQUENCE { a A, b B, c C }\nA ::= ENUMERATED { up, down }\nB ::= A (up)\nC ::= [1] B",
        dict.fromkeys("abc", 0), '{"a":"U","b":"V","c":"V"}', (), (),
        (("B", Text((("up", "V"),))), ("A", Text((("up", "U"),))))),
    # An instruction is given to what is built and not to a place in the text (LangRef 17.2). What COMPONENTS OF or a
    # selection takes from another type, and each instance of a parameterized type, is built anew and given its own.
    *(
        Row("X.680 25.5", "T ::= SEQUENCE { q Q, COMPONENTS OF Q }\nQ ::= SEQUENCE { o OCTET STRING }",
            {"q": {"o": b"\x01"}, "o": b"\x01"}, text, (), (), ((f"{of}.o", Name("x")), (f"{of}/o", Base64())))
        for of, text in (("Q", '{"q":{"x":"AQ=="},"o":"01"}'), ("T", '{"q":{"o":"01"},"x":"AQ=="}'))
    ),
    Row("X.680 30.1", "T ::= SEQUENCE { s a < C, c C }\nC ::= CHOICE { a OCTET STRING, b NULL }",
        {"s": b"\x01", "c": ("a", b"\x01")}, '{"s":"01","c":{"a":"AQ=="}}', (), (), (("C/a", Base64()),)),
    Row("X.683 9.7", "T ::= SEQUENCE { p P {INTEGER}, q P {BOOLEAN}, r P {INTEGER} }\nP {V} ::= SEQUENCE { v V }",
        {"p": {"v": 1}, "q": {"v": True}, "r": {"v": 2}}, '{"p":{"x":1},"q":{"v":true},"r":{"x":2}}', (), (),
        (("T/p.v", Name("x")),)),
    # 32 and 33: a name before a number says nothing, and X.660 has the few that stand alone.
    Row("32", "T ::= OBJECT IDENTIFIER", Oid((1, 0, 8601, 1)), '"1.0.8601.1"', (
        '"iso.standard.8601.calendar-date(1)"',
        '"iso(1).standard(0).8601.anything-at-all(1)"',
        '"iso.0.8601.1"',
        '"1.standard.8601.1"',
        '"other(1).name(0).x(8601).y(1)"',
    ), (
        ('"iso.standard.8601.calendar-date"', "XMLObjectIdentifierValue"),
        ('"iso.member.8601.1"', "XMLObjectIdentifierValue"),
        ('"iso.standard.8601.x (1)"', "XMLObjectIdentifierValue"),
        ('"iso. standard.8601.1"', "XMLObjectIdentifierValue"),
        ('"iso.standard.8601.X(1)"', "XMLObjectIdentifierValue"),
        ('"iso.standard.8601.x-(1)"', "XMLObjectIdentifierValue"),
        ('"iso.standard.8601.x(01)"', "XMLObjectIdentifierValue"),
        ('"iso.standard.8601.(1)"', "XMLObjectIdentifierValue"),
        ('"iso standard 8601 1"', "XMLObjectIdentifierValue"),
        ('"{1 0 8601 1}"', "XMLObjectIdentifierValue"),
        ('"iso.standard..1"', "XMLObjectIdentifierValue"),
        ('""', "XMLObjectIdentifierValue"),
        ('"iso"', "at least two components"),
        ("[1,0,8601,1]", "a JSON string (32)"),
    )),
    Row("32", "T ::= OBJECT IDENTIFIER", Oid((0, 0, 24, 660)), '"0.0.24.660"', (
        '"itu-t.recommendation.x.660"',
        '"itu-t(0).recommendation.x.660"',
        '"itu-r(0).recommendation(0).x(24).660"',
        '"ccitt.recommendation.x(24).660"',
    ), (
        ('"itu-r.recommendation.x.660"', "XMLObjectIdentifierValue"),  # a name given later (X.660 A.6.2)
        ('"itu-t.r-recommendation.24.660"', "written with its number, r-recommendation(5) (X.660 A.3.2)"),
        ('"itu-r(0).recommendation.24.660"', "recommendation(0), beneath 'itu-r'"),  # A.6.2
        ('"ccitt(0).data.24.660"', "written with its number, data(9) (X.660 A.3.2)"),
        ('"joint-iso-itu-t.country.840"', "written with its number, country(16) (X.660 A.5.5)"),
        ('"itu-t.question.x.660"', "XMLObjectIdentifierValue"),  # the letters are recommendations'
        ('"itu-t.recommendation.x.x"', "XMLObjectIdentifierValue"),
    )),
    Row("32", "T ::= OBJECT IDENTIFIER", Oid((2, 5, 4)), '"2.5.4"', (
        '"joint-iso-itu-t.5.4"',
        '"joint-iso-ccitt.ds(5).4"',
    ), (('"joint-iso-itu-t.ds.4"', "XMLObjectIdentifierValue"),)),
    Row("33", "T ::= RELATIVE-OID", RelativeOid((1, 0, 3)), '"1.0.3"', ('"iso(1).standard(0).3"',), (
        ('"iso.standard.3"', "XMLRelativeOIDValue"),
        ('"iso.0.3"', "XMLRelativeOIDValue"),
        ('""', "XMLRelativeOIDValue"),
    )),
    # 27.3.3: the members in any order, each once.
    Row("27.3.3", "T ::= SEQUENCE { a UTF8String, b INTEGER }", {"a": "\u00e9\U0001f600", "b": 1},
        '{"a":"\u00e9\U0001f600","b":1}', ('{"a":"\u00e9\U0001f600", "b":1}', '{"b":1,"a":"\u00e9\U0001f600"}')),
    Row("27.3.3", "T ::= SEQUENCE { a INTEGER, b BOOLEAN }", {"a": 1, "b": True}, '{"a":1,"b":true}', (
        '{"b":true,"a":1}',
        '{"\\u0061":1,"b":true}',
    ), (
        ('{"a":1,"b":true,"b":true}', _MANY),
        ('{"a":1,"b":true,"c":1}', "matches no component"),
        ('{"a":1}', "mandatory component 'b' is missing"),
        ('[1,true]', "a JSON object (27.3.1)"),
    )),
    Row("29", "T ::= SET { a INTEGER, b BOOLEAN }", {"a": 1, "b": True}, '{"a":1,"b":true}', (
        '{"b":true,"a":1}',
    ), (('{"a":1,"a":1,"b":true}', _MANY),)),
    # 27.3.4: a component marked OPTIONAL or DEFAULT that is absent may be a member that is null, but for a
    # type that has null for a value.
    Row("27.3.4", "T ::= SEQUENCE { a INTEGER OPTIONAL, b BOOLEAN DEFAULT TRUE, c INTEGER }",
        {"b": True, "c": 1}, '{"c":1}', (
        '{"a":null,"c":1}',
        '{"b":null,"c":1}',
        '{"c":1,"b":null,"a":null}',
        '{"c":1,"b":true}',
    ), (('{"c":null}', _NULL), ('{"a":null,"a":null,"c":1}', _MANY))),
    Row("27.3.4", "T ::= SET { a INTEGER OPTIONAL, ..., [[b INTEGER OPTIONAL, c INTEGER]], d INTEGER }", {}, "{}", (
        '{"a":null}',
        '{"a":null,"b":null}',
    ), (('{"c":null}', _NULL), ('{"d":null}', _NULL))),
    Row("27.3.4", "T ::= SEQUENCE { n NULL OPTIONAL, m NULL DEFAULT NULL }", {"n": NULL, "m": NULL}, '{"n":null}', (
        '{"n":null,"m":null}',
    )),
    Row("27.3.4", "T ::= SEQUENCE { n NULL OPTIONAL, m NULL DEFAULT NULL }", {"m": NULL}, "{}", ('{"m":null}',)),
    # 27.2: the extension root in its order, whatever stands between its two parts, and then the additions; an
    # absent component is null, and nulls at the end may be left out, a mandatory NULL's too.
    Row("27.2.1", "T ::= SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL, c UTF8String }", {"a": 1, "c": "x"},
        '[1,null,"x"]', (), (
        ('[1,"x"]', "true or false"),
        ("[1,null]", "mandatory component 'c' is missing"),
        ('[1,null,"x",null]', "4 elements for 3 component(s)"),
        ('[1,null,"x",2]', "4 elements for 3 component(s)"),
        ('{"a":1,"c":"x"}', "a JSON array (27.2.1)"),
    ), _ARRAY),
    Row("27.2.1", "T ::= SEQUENCE { a INTEGER, ..., b BOOLEAN, [[c INTEGER, d INTEGER OPTIONAL]], ..., e UTF8String }",
        {"a": 1, "b": True, "c": 3, "e": "x"}, '[1,"x",true,3]', ('[1,"x",true,3,null]',), (
        ('[1,true,3,null,"x"]', "a JSON string"),
    ), _ARRAY),
    # An element after those that this version names is an addition of a later one, and says that the mandatory
    # additions before it are there; a null one may be a component that is absent.
    Row("27.2.1", "T ::= SEQUENCE { a INTEGER, ..., b BOOLEAN }", {"a": 1}, "[1]", ("[1,null]",), (
        ("[1,null,5]", "a later version is present without 'b'"),
        ("[1,null,null,[]]", "a later version is present without 'b'"),
    ), _ARRAY),
    Row("27.2.2", "T ::= SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL, c INTEGER DEFAULT 5 }", {"a": 1, "c": 5}, "[1]", (
        "[1,null]",
        "[1,null,null]",
        "[1,null,5]",
    ), (("[]", "mandatory component 'a' is missing"), ("[null]", _NULL)), _ARRAY),
    Row("27.2.2", "T ::= SEQUENCE { a INTEGER, n NULL, m NULL }", {"a": 1, "n": NULL, "m": NULL}, "[1]", (
        "[1,null]",
        "[1,null,null]",
    ), (("[1,0]", "the JSON token null (26)"), ("[1,null,null,null]", "4 elements")), _ARRAY),
    Row("27.2.2", "T ::= SEQUENCE { n NULL }", {"n": NULL}, "[]", ("[null]",), (("{}", "a JSON array"),), _ARRAY),
    # 30.3: a map has one member for each item, so that two items of one key repeat a name.
    Row("30.3.1", "T ::= SET OF SEQUENCE { k UTF8String, v INTEGER }",
        [{"k": "a", "v": 1}, {"k": "a", "v": 1}, {"k": "a", "v": 2}, {"k": "b", "v": 0}],
        '{"a":1,"a":1,"a":2,"b":0}', ('{"b":0,"a":2,"a":1,"a":1}',), (
        ('[{"k":"a","v":1}]', "a JSON object (30.3.1)"),
        ('{"a":null}', _NULL),
    ), _MAP),
    Row("30.3.1", "T ::= SET OF Pair\nPair ::= SEQUENCE { k ENUMERATED {on, off}, v SEQUENCE { a INTEGER } }",
        [{"k": 0, "v": {"a": 1}}, {"k": 0, "v": {"a": 2}}], '{"on":{"a":1},"on":{"a":2}}', (), (
        ('{"on":{"a":1,"a":1}}', _MANY),
        ('{"up":{"a":1}}', "not an enumeration identifier"),
    ), _MAP),
    Row("30.3.1", "T ::= SET OF SEQUENCE { k UTF8String, v INTEGER }", [], "{}", (), (("[]", "a JSON object"),), _MAP),
    # 41: the JSON of the value in it, of the type that a component beside it tells, wherever that comes; and no
    # octets of it. X.697 does not name INSTANCE OF, which has the JSON of its SEQUENCE (X.681 C.7).
    Row("41", _TOLD_ONE, {"i": 1, "v": Contained(5)}, '{"i":1,"v":5}', ('{"v":5,"i":1}',), (
        ('{"i":1,"v":true}', "a JSON number (21)"),
        ('{"i":1,"v":"020105"}', "a JSON number (21)"),
        ('{"i":1,"v":{"INTEGER":5}}', "a JSON number (21)"),
        ('{"i":3,"v":5}', "41 encodes an open type AS"),
        ('{"v":5}', "mandatory component 'i' is missing"),
    )),
    Row("41", _TOLD_ONE, {"i": 2, "v": Contained({"a": 5})}, '{"i":2,"v":{"a":5}}', (
        '{"v":{"b":null,"a":5},"i":2}',
    ), (
        ('{"i":2,"v":5}', "a JSON object"),
        ('{"i":2,"v":{"a":5,"b":7}}', "true or false (20)"),
    )),
    # and of the type that a constraint on it names (13.3.3, X.680 51.6)
    Row("41", f"T ::= SEQUENCE {{ v CL.&V (D), l SEQUENCE OF CL.&V (BOOLEAN), n CL.&V (INTEGER) OPTIONAL }}\n"
        f"D ::= SEQUENCE {{ a INTEGER, b BOOLEAN OPTIONAL }}\n{_OPEN}",
        {"v": Contained({"a": 5}), "l": [Contained(True), Contained(False)], "n": Contained(7)},
        '{"v":{"a":5},"l":[true,false],"n":7}', ('{"n":7,"l":[true,false],"v":{"b":null,"a":5}}',), (
        ('{"v":5,"l":[]}', "a JSON object"),
        ('{"v":{"b":true},"l":[]}', "mandatory component 'a' is missing"),
        ('{"v":{"a":5},"l":[1]}', "true or false (20)"),
        ('{"v":"3003800105","l":[]}', "a JSON object"),
    )),
    Row("41", "T ::= INSTANCE OF CL ({S})\nCL ::= TYPE-IDENTIFIER\nS CL ::= { {INTEGER IDENTIFIED BY {1 2 3}} }",
        {"type-id": Oid((1, 2, 3)), "value": Contained(5)}, '{"type-id":"1.2.3","value":5}', (
        '{"value":5,"type-id":"iso.member-body.3"}',
    ), (
        ('{"type-id":"1.2.4","value":5}', "41 encodes an open type AS"),
        ('{"type-id":"1.2.3","value":"020105"}', "a JSON number (21)"),
    )),
    *EXAMPLES,
)  # fmt: skip

_D = "D ::= SEQUENCE { a INTEGER, ... }"
_D2 = "D ::= SEQUENCE { a INTEGER, ..., b INTEGER OPTIONAL, c NULL OPTIONAL }"

LATER = (
    # A component is not at its DEFAULT where only what a later version put into it says that it is another
    # value (`JerRules`): the version that wrote it, wrote it.
    Later("27.3.2", f"T ::= SEQUENCE {{ d D DEFAULT {{a 5}}, e INTEGER }}\n{_D}",
          f"T ::= SEQUENCE {{ d D DEFAULT {{a 5}}, e INTEGER }}\n{_D2}",
          {"d": {"a": 5, "b": 1}, "e": 1}, '{"d":{"a":5,"b":1},"e":1}', {"d": {"a": 5}, "e": 1}),
    Later("27.3.2", f"T ::= SEQUENCE {{ d D DEFAULT {{a 5}}, e INTEGER }}\n{_D}",
          f"T ::= SEQUENCE {{ d D DEFAULT {{a 5}}, e INTEGER }}\n{_D2}",
          {"d": {"a": 5, "c": NULL}, "e": 1}, '{"d":{"a":5,"c":null},"e":1}', {"d": {"a": 5}, "e": 1}),
    Later("27.3.2", f"T ::= SEQUENCE {{ l SEQUENCE OF D DEFAULT {{{{a 5}}}} }}\n{_D}",
          f"T ::= SEQUENCE {{ l SEQUENCE OF D DEFAULT {{{{a 5}}}} }}\n{_D2}",
          {"l": [{"a": 5, "b": 1}]}, '{"l":[{"a":5,"b":1}]}', {"l": [{"a": 5}]}),
    # 27.2.1: what a later version has in an array comes after the components that this one names.
    Later("27.2.1", "T ::= SEQUENCE { a INTEGER, ... }",
          "T ::= SEQUENCE { a INTEGER, ..., b BOOLEAN OPTIONAL, c UTF8String OPTIONAL }",
          {"a": 1, "c": "x"}, '[1,null,"x"]', {"a": 1}, _ARRAY),
    Later("27.2.1", "T ::= SEQUENCE { a INTEGER, ..., b BOOLEAN, ..., z INTEGER OPTIONAL }",
          "T ::= SEQUENCE { a INTEGER, ..., b BOOLEAN, c INTEGER, ..., z INTEGER OPTIONAL }",
          {"a": 1, "b": True, "c": 3}, "[1,null,true,3]", {"a": 1, "b": True}, _ARRAY),
    Later("27.2.1", "T ::= SEQUENCE { d D DEFAULT {a 5} }\nD ::= SEQUENCE { a INTEGER, ... }",
          "T ::= SEQUENCE { d D DEFAULT {a 5} }\nD ::= SEQUENCE { a INTEGER, ..., b INTEGER OPTIONAL }",
          {"d": {"a": 5, "b": 1}}, '{"d":[5,1]}', {"d": {"a": 5}}, (("D", Array()),)),
    # 27.3.2: its members stand where its encoder has them, before the second part of the root.
    Later("27.3.2", "T ::= SEQUENCE { a INTEGER, ..., ..., z INTEGER }",
          "T ::= SEQUENCE { a INTEGER, ..., b UTF8String, c SEQUENCE { d SET OF INTEGER }, ..., z INTEGER }",
          {"a": 1, "b": "/\n", "c": {"d": [1, 2]}, "z": 2}, '{"a":1,"b":"/\\n","c":{"d":[1,2]},"z":2}',
          {"a": 1, "z": 2}),
    # X.680 6: an item is the string that stands for it, and an alternative its name and the text of its value.
    Later("22.2", "T ::= ENUMERATED { off, ... }", "T ::= ENUMERATED { off, ..., high-up }", 1, '"high-up"',
          _added("high-up")),
    Later("22.2", "T ::= SEQUENCE OF ENUMERATED { off, ... }", "T ::= SEQUENCE OF ENUMERATED { off, ..., high-up }",
          [0, 1], '["Off","High-up"]', [0, _added("High-up")],
          (("T/*", Text((("ALL", NameKeyword.CAPITALIZED),))),)),
    Later("31.3", "T ::= CHOICE { a INTEGER, ... }",
          "T ::= CHOICE { a INTEGER, ..., b SEQUENCE { c UTF8String, d SET OF INTEGER } }",
          ("b", {"c": "/\n", "d": [1, 2]}), '{"b":{"c":"/\\n","d":[1,2]}}',
          (_added("b"), b'{"c":"/\\n","d":[1,2]}')),
    # 31.2: nothing names one there, which is of a kind of JSON value that no alternative of this version has.
    *(
        Later("31.2", f"T ::= SEQUENCE {{ c C OPTIONAL, d INTEGER }}\nC ::= CHOICE {{ {ours}, ... }}",
              f"T ::= SEQUENCE {{ c C OPTIONAL, d INTEGER }}\nC ::= CHOICE {{ {ours}, ..., z {more} }}",
              {"c": ("z", value), "d": 1}, f'{{"c":{text},"d":1}}',
              {"c": (_added(None), text.encode()), "d": 1}, _NULLABLE_BARE)
        for ours, more, value, text in (
            ("i INTEGER", "UTF8String", "5", '"5"'),
            ("i INTEGER", "NULL", NULL, "null"),  # 27.3.4 lets nobody write that for a c that is not there
            ("i INTEGER", "SEQUENCE { x INTEGER }", {"x": 5}, '{"x":5}'),
            ("i SEQUENCE { x INTEGER }", "SEQUENCE { y INTEGER }", {"y": 5}, '{"y":5}'),  # 19.2.3: told by the names
            ("i SEQUENCE { x INTEGER }", "SEQUENCE { x INTEGER, y INTEGER }", {"x": 4, "y": 5}, '{"x":4,"y":5}'),
        )
    ),
    # 27.2.2: a null at the end of an array may be left out, and it is that alternative's value all the same.
    Later("27.2.2", "T ::= SEQUENCE { d INTEGER, c C }\nC ::= CHOICE { i INTEGER, ... }",
          "T ::= SEQUENCE { d INTEGER, c C }\nC ::= CHOICE { i INTEGER, ..., z NULL }",
          {"d": 1, "c": ("z", NULL)}, "[1]", {"d": 1, "c": (_added(None), b"null")},
          (*_NULLABLE_BARE, *_ARRAY)),
)  # fmt: skip

_ON = "T ::= ENUMERATED { off, on }"
_PAIRS = "T ::= SET OF SEQUENCE { k UTF8String, v INTEGER }"
_TEN = "T ::= REAL (WITH COMPONENTS {..., base (10)})"
_LEFT_OUT = f"T ::= SEQUENCE {{ c {_SOME} OPTIONAL }}\n{_NULLABLE}"

NO_VALUE = (
    # What a string or an open type holds has its DER in a value, and there is none of a time without a canonical text: BCIR
    # refuses that one, as the decoder does, where X.697 lets it be.
    NoValue(
        "24.4", "T ::= BIT STRING (CONTAINING GeneralizedTime)", Contained("202612281234"), "11.7.1"
    ),
    NoValue(
        "25.4",
        "T ::= OCTET STRING (CONTAINING SEQUENCE { t GeneralizedTime })",
        Contained({"t": "9999123123-01"}),
        "11.7.1",
    ),
    NoValue(
        "41",
        "T ::= SEQUENCE { i CL.&id ({S}), v CL.&V ({S}{@i}) }\nCL ::= CLASS { &id INTEGER UNIQUE, &V }\n"
        "S CL ::= { {&id 1, &V GeneralizedTime} }",
        {"i": 1, "v": Contained("202612281234")},
        "11.7.1",
    ),
    # An item is its identifier or its number, and nothing that a number compares equal to.
    NoValue("22.2", _ON, True, "expected int or str, got bool"),
    NoValue("22.2", _ON, 1.0, "expected int or str, got float"),
    NoValue("22.2", _ON, 2, "names no enumeration item"),
    NoValue("22.2", _ON, "up", "not an enumeration identifier"),
    # A name that the type has not is refused in each form of a SEQUENCE.
    NoValue(
        "27.3.1",
        "T ::= SEQUENCE { a INTEGER, ... }",
        {"a": 1, "zz": 2},
        "unknown component(s) ['zz']",
    ),
    NoValue(
        "27.2.1",
        "T ::= SEQUENCE { a INTEGER, ... }",
        {"a": 1, "zz": 2},
        "unknown component(s) ['zz']",
        _ARRAY,
    ),
    NoValue(
        "27.2.1",
        "T ::= SEQUENCE { a INTEGER, n NULL }",
        {"a": 1},
        "component 'n' is mandatory",
        _ARRAY,
    ),
    NoValue("30.3.2", _PAIRS, [{"k": "a", "v": 1, "zz": 2}], "unknown component(s) ['zz']", _MAP),
    NoValue("30.3.2", _PAIRS, [{"k": "a"}], "component 'v' is mandatory", _MAP),
    NoValue("24.2.1", "T ::= BIT STRING", BitString(b"\x41", 6), "a padding bit is set"),
    NoValue(
        "24.2",
        "T ::= BIT STRING (SIZE (10))",
        BitString(b"\x55", 0),
        "8 bits, and the effective size constraint is SIZE (10)",
    ),
    NoValue(
        "24.3",
        "T ::= BIT STRING (SIZE (2..4))",
        BitString(b"\x80", 7),
        "is SIZE (2..4) (X.697 24.1)",
    ),
    NoValue(
        "24.3",
        "T ::= BIT STRING (SIZE (2..4))",
        BitString(b"\xf8", 3),
        "is SIZE (2..4) (X.697 24.1)",
    ),
    NoValue(
        "24.3",
        "T ::= BIT STRING { a(0), e(4) } (SIZE (2..4))",
        BitString(b"\x08", 3),
        "is SIZE (2..4)",
    ),
    NoValue(
        "24.2",
        "T ::= BIT STRING (SIZE (4)) (SIZE (4, ...))",
        BitString(b"\xa0", 3),
        "5 bits, and the effective size constraint is SIZE (4)",
    ),
    NoValue(
        "37.2",
        "T ::= EXTERNAL",
        {"encoding": ("octet-aligned", b"")},
        "an indirect-reference or both",
    ),
    NoValue(
        "37.2",
        "T ::= EXTERNAL",
        {"indirect-reference": 1, "encoding": ("arbitrary", BitString(b"\x01", 0))},
        "is in octet-aligned, and arbitrary has 8 bits (X.691 29.7)",
    ),
    NoValue(
        "37.2",
        "T ::= EXTERNAL",
        {"indirect-reference": 1, "encoding": ("single-ASN1-type", b"\x02\x01\x07")},
        "41 encodes an open type AS its contained type",
    ),
    NoValue(
        "36",
        "T ::= EMBEDDED PDV",
        {"identification": ("fixed", NULL), "data-value": b"", "data-value-descriptor": "a"},
        "unknown component(s) ['data-value-descriptor']",
    ),
    # 41: octets are an open type's value where a component tells their type, and are of that type.
    NoValue("41", _TOLD_ONE, {"i": 3, "v": b"\x02\x01\x05"}, "41 encodes an open type AS"),
    NoValue("41", _TOLD_ONE, {"i": 1, "v": b"\x01\x01\xff"}, "expected INTEGER"),
    # 40: the values of TIME are those of property settings, which no rail of BCIR has.
    NoValue("40", "T ::= TIME", "2026-12-28T23:59:59", "built from X.680 38 property settings"),
    # What JER sees of a REAL's constraint tells its JSON (23.1), and a value that it leaves out has that of another.
    NoValue("23.1.4", _TEN, 14.5, "is not base 10"),
    NoValue("23.1.4", _TEN, float("inf"), "PLUS-INFINITY is no value of"),
    NoValue("23.1.4", _TEN, 0.0, "0 is no value of"),
    NoValue(
        "19.2.2",
        "T ::= CHOICE { r REAL (PLUS-INFINITY), n INTEGER }",
        ("r", 1.5),
        "is no value of",
        _BARE,
    ),
    # A null that is no value of the type says that the component is absent.
    NoValue(
        "27.3.4", _LEFT_OUT, {"c": ("n", NULL)}, "says that the component is absent", _NULLABLE_BARE
    ),
    NoValue(
        "27.2.1",
        _LEFT_OUT,
        {"c": ("n", NULL)},
        "says that the component is absent",
        (*_NULLABLE_BARE, *_ARRAY),
    ),
    # X.680 6: what a later version added has a string that is no item's here and a name that is no alternative's, as
    # the final instructions have those; and where nothing names one (31.2), a value that is no alternative's.
    *(
        NoValue(clause, body, value, why, at)
        for clause, body, value, why, at in (
            (
                "22.2",
                "T ::= ENUMERATED { off, ... }",
                _added("Off"),
                "one that this version has a name for",
                (("T", Text((("ALL", NameKeyword.CAPITALIZED),))),),
            ),
            (
                "31.3",
                "T ::= CHOICE { a INTEGER, ... }",
                (_added("b"), b"1"),
                "one that this version has a name for",
                (("T.a", Name("b")),),
            ),
            (
                "31.2",
                "T ::= CHOICE { i INTEGER, ... }",
                (_added(None), b"5"),
                "a value of 'i', which this version has",
                _BARE,
            ),
            (
                "31.2",
                "T ::= CHOICE { i SEQUENCE { x INTEGER, y NULL OPTIONAL }, ... }",
                (_added(None), b'{"x":"5"}'),
                "a value of 'i', which this version has",
                _BARE,
            ),
            (
                "31.2",
                "T ::= CHOICE { i INTEGER, ... }",
                (_added("z"), b'"5"'),
                "by its value alone here",
                _BARE,
            ),
            (
                "31.2",
                "T ::= CHOICE { i INTEGER }",
                (_added(None), b'"5"'),
                "no extension marker",
                _BARE,
            ),
        )
    ),  # fmt: skip
)


def _both(*names: str) -> tuple:
    return tuple((name, Unwrapped()) for name in ("T", *names))


SCHEMAS = (
    # 6.6 and 13.2: the final instructions alone are held to a restriction.
    Schema("13.2", "T ::= SEQUENCE { n NULL OPTIONAL }", (*_ARRAY, ("T", Not(Array)))),
    Schema("13.2", "T ::= INTEGER", (*_MAP, *_B64, *_BARE, *((("T", Not(one))) for one in (ObjectAs, Base64, Unwrapped)))),
    Schema("13.3.2", "T ::= ENUMERATED { a, b }", (("T", Text((("a", "b"),))), ("T", Text((("a", "c"),))))),
    # 9.9: a type that is made of one with instructions is held to them, unless they are taken off it.
    Schema("9.9", "T ::= SEQUENCE { s S }\nS ::= [1] N\nN ::= SEQUENCE { n NULL OPTIONAL }", (("N", Array()),), "'n' is a NULL"),
    Schema("13.2", "T ::= SEQUENCE { s S }\nS ::= [1] N\nN ::= SEQUENCE { n NULL OPTIONAL }",
           (("N", Array()), ("S", Not(Array)))),
    # 14.2: a sequence type, whose components that may be absent are never null.
    Schema("14.2", "T ::= SET { a INTEGER }", _ARRAY, "14.2 restricts ARRAY to a sequence type; got SET"),
    Schema("14.2", "T ::= SEQUENCE OF INTEGER", _ARRAY, "to a sequence type; got SEQUENCE OF"),
    Schema("14.2", "T ::= EMBEDDED PDV", _ARRAY, "to a sequence type; got EMBEDDED PDV"),
    Schema("14.2", "T ::= SEQUENCE { a INTEGER, n NULL, ... }", _ARRAY),
    Schema("14.2", "T ::= SEQUENCE { n NULL OPTIONAL }", _ARRAY, "14.2 forbids a component that produces the JSON token null"),
    Schema("14.2", "T ::= SEQUENCE { n NULL DEFAULT NULL }", _ARRAY, "'n' is a NULL"),
    Schema("14.2", "T ::= SEQUENCE { a INTEGER, ..., n NULL }", _ARRAY, "'n' is a NULL"),
    Schema("14.2", "T ::= SEQUENCE { a INTEGER, ..., [[b INTEGER, n NULL]] }", _ARRAY, "'n' is a NULL"),
    Schema("14.2", f"T ::= SEQUENCE {{ c C OPTIONAL }}\n{_NULLABLE}", _ARRAY),
    Schema("14.2", f"T ::= SEQUENCE {{ c C OPTIONAL }}\n{_NULLABLE}", (*_ARRAY, *_NULLABLE_BARE), "'c' has a NULL in it"),
    Schema("14.2", f"T ::= SEQUENCE {{ c C }}\n{_NULLABLE}", (*_ARRAY, *_NULLABLE_BARE)),
    Schema("14.2", f"T ::= SEQUENCE {{ c {_SOME} OPTIONAL }}\n{_NULLABLE}", (*_ARRAY, *_NULLABLE_BARE)),
    Schema("14.2", f"T ::= SEQUENCE {{ c CHOICE {{ s UTF8String, c C }} OPTIONAL }}\n{_NULLABLE}",
           (*_ARRAY, *_NULLABLE_BARE, ("T/c", Unwrapped())), "'c' has a NULL in it"),
    Schema("14.2", "T ::= SEQUENCE { c CHOICE { i INTEGER, ... } OPTIONAL }", _ARRAY),
    Schema("14.2", "T ::= SEQUENCE { c CHOICE { i INTEGER, ... } OPTIONAL }", (*_ARRAY, ("T/c", Unwrapped())),
           "an extensible choice that is UNWRAPPED as an optional or extension component"),
    Schema("14.2", "T ::= SEQUENCE { c CHOICE { i INTEGER, ... } }", (*_ARRAY, ("T/c", Unwrapped()))),
    Schema("14.2", f"T ::= SEQUENCE {{ i CL.&id ({{S}}), v CL.&V ({{S}}{{@i}}) }}\n{_OPEN}", _ARRAY),
    Schema("14.2", f"T ::= SEQUENCE {{ i CL.&id ({{S}}), v CL.&V ({{S}}{{@i}}) OPTIONAL }}\n{_OPEN}", _ARRAY,
           "14.2 forbids an open type"),
    # 15.2
    Schema("15.2", "T ::= UTF8String", _B64, "15.2 restricts BASE64 to an octetstring type"),
    Schema("15.2", "T ::= BIT STRING", _B64, "15.2 restricts BASE64 to an octetstring type"),
    Schema("15.2", "T ::= OCTET STRING (CONTAINING INTEGER)", _B64),
    # 16.2: of all the names of a type's components, given or not, in whatever form they are written or not.
    Schema("16.2", "T ::= SEQUENCE { a INTEGER, b INTEGER }", (("T.b", Name("a")),), "16.2 has no two components"),
    Schema("16.2", "T ::= SEQUENCE { a INTEGER, b INTEGER }", (("T.b", Name("a")), ("T.a", Name("b")))),
    Schema("16.2", "T ::= SEQUENCE { a INTEGER, b INTEGER }", (*_ARRAY, ("T.b", Name("a"))), "are both 'a'"),
    Schema("16.2", "T ::= SET { red-one INTEGER, ..., redOne INTEGER }",
           (("T.red-one", Name(NameKeyword.LOWERCAMELCASED)),), "'red-one' and 'redOne' of T are both 'redOne'"),
    Schema("16.2", "T ::= SEQUENCE { a INTEGER, ..., [[b INTEGER, c INTEGER]] }", (("T.c", Name("a")),), "are both 'a'"),
    Schema("16.2", "T ::= CHOICE { a INTEGER, b INTEGER }", (("T.b", Name("a")),), "'a' and 'b' of T are both 'a'"),
    Schema("16.2", "T ::= CHOICE { a INTEGER, b BOOLEAN }", (*_BARE, ("T.b", Name("a"))), "are both 'a'"),
    # 17.2: a set-of of pairs, whose first component is one of the eight types with JSON strings for names.
    Schema("17.2", "T ::= SEQUENCE OF SEQUENCE { k UTF8String, v INTEGER }", _MAP, "17.2 restricts OBJECT to a set-of type"),
    Schema("17.2", "T ::= SET OF SET { k UTF8String, v INTEGER }", _MAP, "to be a sequence type; got SET"),
    Schema("17.2", "T ::= SET OF CHARACTER STRING", _MAP, "to be a sequence type; got CHARACTER STRING"),
    Schema("17.2", "T ::= SET OF SEQUENCE { k UTF8String, v INTEGER, ... }", _MAP, "without an extension marker"),
    Schema("17.2", "T ::= SET OF SEQUENCE { k UTF8String }", _MAP, "exactly two components"),
    Schema("17.2", "T ::= SET OF SEQUENCE { k UTF8String, v INTEGER, w INTEGER }", _MAP, "exactly two components"),
    Schema("17.2", "T ::= SET OF SEQUENCE { k UTF8String, v INTEGER OPTIONAL }", _MAP, "OPTIONAL or DEFAULT"),
    Schema("17.2", "T ::= SET OF SEQUENCE { k UTF8String DEFAULT \"\", v INTEGER }", _MAP, "OPTIONAL or DEFAULT"),
    *(
        Schema("17.2", f"T ::= SET OF SEQUENCE {{ k {key}, v INTEGER }}", _MAP, why)
        for of, why in (
            ((
                "IA5String", "ISO646String", "VisibleString (SIZE (1))", "NumericString", "PrintableString",
                "BMPString", "UniversalString", "UTF8String", "ENUMERATED { a, ... }",
            ), ""),
            ((
                "INTEGER", "GraphicString", "TeletexString", "ObjectDescriptor", "UTCTime", "DATE", "OCTET STRING",
                "OBJECT IDENTIFIER", "OID-IRI",
            ), "17.2 restricts the first component"),
        )
        for key in of
    ),
    # A type that a definition has in itself is that type (the element here is a reference to T).
    Schema("17.2", "T ::= SEQUENCE { k UTF8String, v SET OF T }", (("T/v", ObjectAs()),)),
    # 18.2: an enumerated type, whose items stay apart.
    Schema("18.2.1", "T ::= INTEGER { a(0) }", (("T", Text((("a", "b"),))),), "18.2.1 restricts TEXT"),
    Schema("18.2.3", "T ::= ENUMERATED { a, b }", (("T", Text((("a", "b"),))),), "18.2.3 forbids two identical strings"),
    Schema("18.2.3", "T ::= ENUMERATED { a, b }", (("T", Text((("a", "b"), ("b", "a")))),)),
    Schema("18.2.3", "T ::= ENUMERATED { a, ..., aB, ab }", (("T", Text((("ALL", NameKeyword.LOWERCASED),))),), "18.2.3"),
    Schema("18.1.5", "T ::= ENUMERATED { a, ..., aB, ab }", (("T", Text((("ab", "x"), ("ALL", NameKeyword.LOWERCASED)))),)),
    Schema("18.1.1", "T ::= ENUMERATED { a, b }", (("T", Text((("c", "d"),))),), "not an enumeration identifier"),
    # 19.2.1 and 19.2.2: a choice, with one alternative for each kind of JSON value but the object, by the values
    # that the constraints JER sees leave (7.2).
    Schema("19.2.1", "T ::= SEQUENCE { a INTEGER }", _BARE, "19.2.1 restricts UNWRAPPED to a choice type"),
    *(
        Schema("19.2.2", f"T ::= CHOICE {{ a {a}, b {b} }}", (*_BARE, *more), why)
        for a, b, more, why in (
            ("INTEGER", "INTEGER", (), "19.2.2 admits at most one alternative of an UNWRAPPED choice producing a JSON number"),
            ("BOOLEAN (TRUE)", "BOOLEAN (FALSE)", (), "producing a JSON false"),  # neither is seen
            ("NULL", "CHOICE { n NULL }", (("T/b", Unwrapped()),), "producing a JSON null"),
            ("NULL", "CHOICE { n NULL }", (), ""),
            ("SET OF INTEGER", "SEQUENCE OF INTEGER", (), "producing a JSON array"),
            ("SET OF SEQUENCE { k UTF8String, v INTEGER }", "SEQUENCE OF INTEGER", (("T/a", ObjectAs()),), ""),
            ("SEQUENCE { a INTEGER }", "SEQUENCE OF INTEGER", (("T/a", Array()),), "producing a JSON array"),
            ("OBJECT IDENTIFIER", "DATE", (), "producing a JSON string"),
            ("BIT STRING (SIZE (8))", "OCTET STRING", (), "producing a JSON string"),
            ("BIT STRING", "OCTET STRING", (), ""),
            ("BIT STRING (SIZE (8, ...))", "OCTET STRING", (), ""),
            ("BIT STRING (SIZE (8))", "SEQUENCE { a INTEGER }", (), ""),
            ("OCTET STRING (CONTAINING INTEGER)", "SEQUENCE { a INTEGER }", (("T/a", Base64()),), ""),
            ("REAL", "INTEGER", (), "producing a JSON number"),
            ("REAL (0)", "INTEGER", (), "producing a JSON number"),
            ("REAL (-0 | PLUS-INFINITY)", "INTEGER", (), ""),
            ("REAL (-0 | PLUS-INFINITY)", "UTF8String", (), "producing a JSON string"),
            ("REAL (0 | 1.5)", "UTF8String", (), "producing a JSON string"),  # 1.5 is not seen (7.2.1 b)
            ("REAL ((WITH COMPONENTS {..., base (2)}) EXCEPT 1.5)", "UTF8String", (), ""),  # 7.2.6
            ("REAL (PLUS-INFINITY, ...)", "INTEGER", (), "producing a JSON number"),
            ("REAL (PLUS-INFINITY | MINUS-INFINITY) (PLUS-INFINITY, ...)", "INTEGER", (), ""),  # 7.2.3
            ("REAL (WITH COMPONENTS {..., base (2)})", "UTF8String", (), ""),
            ("REAL (WITH COMPONENTS {..., base (2)})", "INTEGER", (), "producing a JSON number"),
            ("REAL (WITH COMPONENTS {..., base (2..10)})", "UTF8String", (), ""),
            ("REAL (WITH COMPONENTS {..., mantissa (1..9)})", "UTF8String", (), "producing a JSON string"),
            ("REAL (PLUS-INFINITY | WITH COMPONENTS {..., base (2)})", "UTF8String", (), "producing a JSON string"),
        )
    ),
    # 19.2.3: two that are objects are sequence or set types without a marker, one of them with a name to tell it by.
    *(
        Schema("19.2.3", f"T ::= CHOICE {{ a {a}, b {b} }}", (*_BARE, *more), why)
        for a, b, more, why in (
            ("SEQUENCE { p INTEGER }", "SET { q INTEGER }", (), ""),
            ("SEQUENCE { p INTEGER }", "SEQUENCE { p INTEGER, q INTEGER }", (), ""),
            ("SEQUENCE { p INTEGER }", "SEQUENCE { q INTEGER OPTIONAL }", (), ""),
            ("SEQUENCE { p INTEGER }", "SEQUENCE { p INTEGER, q INTEGER OPTIONAL }", (), "'a' and 'b' of T have no such one"),
            ("SEQUENCE { p INTEGER OPTIONAL }", "SEQUENCE { q INTEGER DEFAULT 1 }", (), "have no such one"),
            ("SEQUENCE { p INTEGER }", "SEQUENCE { p INTEGER }", (), "have no such one"),
            ("SEQUENCE { p INTEGER }", "SEQUENCE { p INTEGER }", (("T/b.p", Name("q")),), ""),
            ("SEQUENCE { p INTEGER }", "SEQUENCE { q INTEGER }", (("T/b.q", Name("p")),), "have no such one"),
            ("SEQUENCE { p INTEGER }", "SEQUENCE { p INTEGER }", (("T/b", Array()),), ""),
            ("SEQUENCE { p INTEGER, ... }", "SEQUENCE { q INTEGER }", (), "'a' of T is of SEQUENCE with an extension marker"),
            ("SEQUENCE { p INTEGER, ... }", "INTEGER", (), ""),
            ("SEQUENCE { p INTEGER }", "REAL", (), "'b' of T is of REAL"),
            ("SEQUENCE { p INTEGER }", "REAL (WITH COMPONENTS {..., base (10)})", (), ""),
            ("SEQUENCE { p INTEGER }", "BIT STRING", (), "'b' of T is of BIT STRING"),
            ("SEQUENCE { p INTEGER }", "OCTET STRING (CONTAINING INTEGER)", (), "'b' of T is of OCTET STRING"),
            ("SEQUENCE { p INTEGER }", "OCTET STRING (CONTAINING INTEGER ENCODED BY {2 1 1})", (), ""),
            ("SEQUENCE { p INTEGER }", "CHOICE { q INTEGER }", (), "'b' of T is of CHOICE"),
            ("SEQUENCE { p INTEGER }", "CHOICE { q INTEGER }", (("T/b", Unwrapped()),), ""),
            ("SEQUENCE { p INTEGER }", "CHOICE { q SET { q INTEGER } }", (("T/b", Unwrapped()),), "'b' of T is of CHOICE"),
            ("SEQUENCE { p INTEGER }", "SET OF SEQUENCE { k UTF8String, v INTEGER }", (("T/b", ObjectAs()),),
             "'b' of T is of SET OF"),
            ("SEQUENCE { p INTEGER }", "EMBEDDED PDV", (), "'b' of T is of EMBEDDED PDV"),
            # B.5: each has all the names of the other, in a component that may be absent there.
            ("SEQUENCE { p INTEGER, q NULL, r NULL OPTIONAL }", "SEQUENCE { p INTEGER, q NULL OPTIONAL, r NULL }", (),
             "have no such one"),
        )
    ),
    # 19.2.4: what this version does not know the JSON of.
    Schema("19.2.4", f"T ::= CHOICE {{ v CL.&V, n INTEGER }}\n{_OPEN}", _BARE, "19.2.4 forbids an open type"),
    Schema("19.2.4", "T ::= CHOICE { c CHOICE { i INTEGER, ... }, s UTF8String }", _both("T/c"),
           "19.2.4 forbids an open type and an extensible choice that is UNWRAPPED"),
    Schema("19.2.4", "T ::= CHOICE { c CHOICE { i INTEGER, ... }, s UTF8String }", _BARE),
    Schema("19.2.4", "T ::= CHOICE { c CHOICE { i INTEGER }, s UTF8String, ... }", _both("T/c")),
    # A type is asked wherever it stands in what is encoded (13.3.3), and each only once.
    Schema("6.6", "T ::= SEQUENCE { l SEQUENCE OF CHOICE { x SET { y OCTET STRING (CONTAINING Bad) } } OPTIONAL }\nBad ::= NULL",
           (("Bad", Array()),), "14.2 restricts ARRAY to a sequence type; got NULL"),
    Schema("6.6", f"T ::= SEQUENCE {{ v CL.&V (Bad) }}\nBad ::= SEQUENCE {{ n NULL OPTIONAL }}\n{_OPEN}", (("Bad", Array()),),
           "'n' is a NULL"),
    Schema("6.6", f"T ::= SEQUENCE {{ v CL.&V (INTEGER, ..., Bad) }}\nBad ::= SEQUENCE {{ n NULL OPTIONAL }}\n{_OPEN}", (("Bad", Array()),),
           "'n' is a NULL"),
    Schema("6.6", f"T ::= SEQUENCE {{ i CL.&id ({{S}}), v CL.&V ({{S}}{{@i}}) }}\n{_OPEN.replace('INTEGER }', 'Bad }')}\nBad ::= NULL",
           (("Bad", Array()),), "14.2 restricts ARRAY to a sequence type; got NULL"),
    Schema("6.6", "T ::= CHOICE { n INTEGER, t T }", _BARE, "producing a JSON number"),  # 5 is n:5, and t:n:5
    Schema("6.6", "T ::= SEQUENCE { t T OPTIONAL, l SEQUENCE OF T }", (("T/l/*", Array()),)),
)  # fmt: skip

_LOCAL = "202612281234"  # it does not say how far it is from UTC, and X.690 11.7.1 has UTC alone

NO_SPELLING = (
    NoSpelling("40", "T ::= GeneralizedTime", f'"{_LOCAL}"', _LOCAL, "11.7.1"),
    NoSpelling("40", "T ::= SEQUENCE { a INTEGER, t GeneralizedTime }", f'{{"a":1,"t":"{_LOCAL}"}}',
               {"a": 1, "t": _LOCAL}, "11.7.1"),
    NoSpelling("40", "T ::= SET OF GeneralizedTime", f'["{_LOCAL}","20261228123456Z"]',
               [_LOCAL, "20261228123456Z"], "11.7.1"),
    NoSpelling("40", "T ::= GeneralizedTime", '"9999123123-01"', "9999123123-01", "11.7.1"),  # in the year 10000
)  # fmt: skip

__all__ = ["LATER", "NO_SPELLING", "NO_VALUE", "ROWS", "SCHEMAS", "instructed", "types"]
