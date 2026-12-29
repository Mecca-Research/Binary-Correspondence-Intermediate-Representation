"""Random schemas for the rails that write a value as a text (`test_asn1_jer_peer`, `test_asn1_xer_peer`) and for what
goes from one version of a type to another (`test_asn1_later_versions`), each in two versions.

A type is drawn as a function of the version, 1 or 2: the later one has every component of the earlier and may add to an
extensible SEQUENCE or SET what X.680 25 lets it add, and where `versions` is asked for `every` addition, alternatives to
an extensible CHOICE and items to an extensible ENUMERATED. What decides a text in one of the rails alone is drawn for
both: a name before a list's type, a type by its name or without one, tags that order a SET in another way than its
definition.
"""

from __future__ import annotations

import dataclasses
import itertools

from bcir.asn1.constraints import OfType
from bcir.asn1.schema import (
    DER,
    Choice,
    Contained,
    OpenType,
    Primitive,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    flat_components,
    resolve,
    string_octets,
)
from bcir.frontends.asn1 import ast, parse_module, print_module

#: Leaf types with a DEFAULT of each that may have one; at a `+` the later version has `_ITEMS`.
_GROWS = ("ENUMERATED { one(1), two(2), ..., three(3)+ }", "two")
_ITEMS = ", four(4), six(6)"
_LEAVES = (
    ("BOOLEAN", "TRUE"),
    ("INTEGER", "5"),
    ("INTEGER (0..255)", "0"),
    ("NULL", None),
    ("REAL", "{mantissa 5, base 2, exponent -1}"),
    ("REAL (WITH COMPONENTS {..., base (10)})", "{mantissa 14, base 10, exponent -1}"),
    ("REAL (WITH COMPONENTS {..., base (2)})", "{mantissa 3, base 2, exponent 0}"),
    ("REAL (0 | PLUS-INFINITY)", "PLUS-INFINITY"),
    ("ENUMERATED { red, green, blue(7) }", "green"),
    _GROWS,
    ("BIT STRING", "'101'B"),
    ("BIT STRING (SIZE (12))", "'A0F'H"),
    ("BIT STRING (SIZE (0..9))", "''B"),
    ("BIT STRING (SIZE (8)) (SIZE (8, ...))", "'0F'H"),
    ("BIT STRING { x(0), y(3) }", "{y}"),
    ("BIT STRING { x(0), y(3) } (SIZE (2 | 4..9))", "{x}"),
    ("BIT STRING { x(0) } (SIZE (8))", "{x}"),
    ("OCTET STRING", "'00FF'H"),
    ("OCTET STRING (SIZE (4))", None),
    ("OBJECT IDENTIFIER", "{2 1 7}"),
    ("RELATIVE-OID", None),
    ("UTF8String", '"a""b"'),
    ("IA5String", '"x"'),
    ("VisibleString (SIZE (0..4))", '""'),
    ("NumericString", '"1 2"'),
    ("PrintableString", None),
    ("BMPString", None),
    ("UniversalString", None),
    ("TeletexString", None),
    ("VideotexString", None),
    ("GraphicString", None),
    ("GeneralString", None),
    ("ObjectDescriptor", None),
    ("UTCTime", '"010203040506Z"'),
    ("GeneralizedTime", '"20010203040506Z"'),
    ("DATE", '"2001-02-03"'),
    ("TIME-OF-DAY", None),
    ("DATE-TIME", None),
    ("DURATION", '"P1Y2M"'),
    ("TIME", None),
    ("OID-IRI", None),
    ("RELATIVE-OID-IRI", None),
    ("EMBEDDED PDV", None),
    ("CHARACTER STRING", None),
    ("Octets", "'0102'H"),
    ("Octets (SIZE (0..2))", "''H"),
    ("Short", None),
    ("Level", "down"),
    ("Level (up)", None),
    ("Top", "up"),
    ("Map", None),
    ("Few", "{}"),
    ("Pair", None),
    ("Half", "{x 5}"),
    ("Either", None),
    ("Either (WITH COMPONENTS {n})", "n:5"),
    ("p < Picked", "{x 5}"),
    ("l < Picked", "down"),
    ("n < Picked", "5"),
    ("HAS.&fix", "up"),
    ("has.&V", "{x 5}"),
)
#: Types with a name, and what a tag or a constraint makes of them: in JER with the final instructions of the first until
#: they are given their own (X.697 9.9, 13.1.2). In XER an item of a list has the name of the first under a tag alone, and
#: that of the built-in type under a constraint (X.680 26.10).
_NAMED = """Octets ::= OCTET STRING
Short ::= [5] Octets (SIZE (1))
Level ::= ENUMERATED { up, down(4) }
Top ::= [APPLICATION 1] Level (up)
Map ::= SET OF SEQUENCE { key UTF8String, held INTEGER }
Few ::= Map (SIZE (0..1))
Pair ::= SEQUENCE { x INTEGER, y BOOLEAN OPTIONAL }
Half ::= [6] Pair (WITH COMPONENTS {..., y ABSENT})
Either ::= CHOICE { n INTEGER, s UTF8String }
Picked ::= CHOICE { p Pair, l [7] Level, n INTEGER }"""
NAMES = tuple(line.split(" ::= ")[0] for line in _NAMED.splitlines())
#: What a type is taken from that has no name where it is used (X.681 14.10, 15.6).
_TAKEN = """HAS ::= CLASS { &fix Top, &V }
has HAS ::= { &fix up, &V [8] Half }"""
_KEYS = ("UTF8String", "IA5String", "ENUMERATED { red, green }", "NumericString")
#: What a string is encoded by that contains a value: the rule of the string itself, DER, or CANONICAL-JER.
_WITHIN = ("", "", " ENCODED BY {2 1 1}", " ENCODED BY {2 1 7}")
#: Open types, of a type that the component beside them tells, before it or after it, one of them by two names, or that a
#: constraint on them names (X.680 51.6), also where the table beside it has no such row; and what `{more}` is.
_TOLD = """CL ::= CLASS {{ &id INTEGER, &V }} WITH SYNTAX {{ ID &id IS &V }}
S CL ::= {{ {{ID 1 IS Pair}} | {{ID 2 IS {more}}} | {{ID 3 IS Either}} | {{ID 4 IS Level}} | {{ID 5 IS REAL}} | {{ID 4 IS Grade}} }}
Grade ::= Level
Told ::= SEQUENCE {{ i CL.&id ({{S}}), v CL.&V ({{S}}{{@i}}) }}
Asked ::= SET {{ v [2] EXPLICIT CL.&V ({{S}}{{@i}}), i [1] CL.&id ({{S}}) }}
HOLDS ::= TYPE-IDENTIFIER
O HOLDS ::= {{ {{Pair IDENTIFIED BY {{1 2 3}}}} | {{UTF8String IDENTIFIED BY {{1 2 4}}}} }}
One ::= INSTANCE OF HOLDS ({{O}})
Said ::= SEQUENCE {{ s CL.&V ({more}), t [5] CL.&V (Grade) OPTIONAL, u SET OF CL.&V ([4] Either) }}
Alone ::= CL.&V (Grade)
X CL ::= {{ S, ... }}
Else ::= SEQUENCE {{ i CL.&id ({{X}}), v CL.&V ({{X}}{{@i}}) (Level) }}
"""


class _Draw:
    """What a schema is made of, drawn from `r`: each type a pair of the notation, as a function of the version, and a
    DEFAULT's notation or None. Open types are among them where `told`."""

    def __init__(self, r, told: bool, every: bool) -> None:
        self.r = r
        self.told = told
        self.every = every

    def leaf(self):
        if self.told and self.r.random() < 0.1:
            name = self.r.choice(("Told", "Asked", "One", "Said", "Alone", "Else", "CL.&V (Pair)"))
            return (lambda _version: name), None
        grows = self.every and self.r.random() < 0.15
        notation, default = _GROWS if grows else self.r.choice(_LEAVES)
        items = {2: _ITEMS} if self.every else {}
        return (lambda version: notation.replace("+", items.get(version, ""))), default

    def type(self, depth: int):
        r = self.r
        if depth > 2 or r.random() < 0.35:
            return self.leaf()
        shape = r.randrange(9)
        if shape < 3:
            return self.components(depth, "SET" if shape == 2 else "SEQUENCE"), None
        if shape == 3:
            return self.choice(depth), None
        if shape == 4:
            key, (held, _default) = r.choice(_KEYS), self.type(depth + 1)
            return (lambda v: f"SET OF SEQUENCE {{ key {key}, held {held(v)} }}"), None
        inner, default = self.type(depth + 1)
        if shape == 5:
            of, name = r.choice(("SEQUENCE", "SET")), r.choice(("", "", "item ", "a-b2 "))
            return (lambda v: f"{of} OF {name}{inner(v)}"), default and f"{{{name}{default}}}"
        if shape == 6:
            string, after = r.choice(("OCTET", "BIT")), r.choice(_WITHIN)
            return (lambda v: f"{string} STRING (CONTAINING {inner(v)}{after})"), None
        if shape == 7:
            return (lambda _version: "R"), None
        return self.leaf()

    def components(self, depth: int, keyword: str):
        r = self.r
        names = iter(r.sample("abcdefghijklmnopqrstuvwxyz", 26))
        # A SET's own tags: of the root in any order, and of the additions as X.680 27.3 has them.
        tagged = keyword == "SET" and r.random() < 0.5
        roots, additions = iter(r.sample(range(40), 26)), itertools.count(100)

        def component(tags):
            notation, default = self.type(depth + 1)
            mark = r.randrange(4)
            after = (
                " OPTIONAL" if mark == 0 else f" DEFAULT {default}" if mark == 1 and default else ""
            )
            name = f"{next(names)} [{next(tags)}]" if tagged else next(names)
            return lambda v: f"{name} {notation(v)}{after}"

        def addition():
            if r.random() < 0.6:
                return component(additions)
            group = [component(additions) for _ in range(r.randint(1, 3))]
            return lambda v: f"[[ {', '.join(one(v) for one in group)} ]]"

        root = [component(roots) for _ in range(r.randint(0, 4))]
        if r.random() < 0.45:
            return lambda v: f"{keyword} {{ {', '.join(one(v) for one in root)} }}"
        added = {version: [addition() for _ in range(r.randrange(3))] for version in (1, 2)}
        after = [component(roots) for _ in range(r.randint(1, 2))] if r.random() < 0.4 else []

        def written(version: int) -> str:
            parts = [one(version) for one in root] + ["..."]
            parts += [one(version) for of in range(1, version + 1) for one in added[of]]
            if after:
                parts += ["...", *(one(version) for one in after)]
            return f"{keyword} {{ {', '.join(parts)} }}"

        return written

    def choice(self, depth: int):
        r = self.r
        alternatives = [self.type(depth + 1)[0] for _ in range(r.randint(1, 3))]
        marked, added = r.random() < (0.7 if self.every else 0.3), []
        if marked and self.every:
            added = [self.type(depth + 1)[0] for _ in range(r.randint(1, 3))]

        def written(version: int) -> str:
            parts = [f"a{n} {one(version)}" for n, one in enumerate(alternatives)]
            if marked:
                parts.append("...")
            if version == 2:
                parts += [f"b{n} {one(version)}" for n, one in enumerate(added)]
            return f"CHOICE {{ {', '.join(parts)} }}"

        return written


def versions(r, told: bool = False, every: bool = False) -> tuple[str, str]:
    """A module with the types T, R, which has itself in it, and `NAMES`, in its two versions."""
    draw = _Draw(r, told, every)
    top = draw.components(0, "SEQUENCE") if r.random() < 0.7 else draw.type(0)[0]
    more, _default = draw.type(1)
    return tuple(
        f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nT ::= {top(v)}\n"
        f"R ::= SEQUENCE {{ v {more(v)} OPTIONAL, next SEQUENCE OF R, last CHOICE {{ r R, n NULL }} OPTIONAL }}\n"
        f"{_NAMED}\n{_TAKEN}\n{_TOLD.format(more=more(v)) if told else ''}END"
        for v in (1, 2)
    )


def later_version(text: str) -> str:
    """The module `text` as a next version of it may be: with one alternative more in each CHOICE that is written in it with
    an extension marker, and one item more in each such ENUMERATED (X.680 6)."""
    module = parse_module(text, "earlier")
    more = ast.SequenceType((ast.ComponentNode("first", ast.Builtin("INTEGER")),
                             ast.ComponentNode("second", ast.Builtin("BOOLEAN"), optional=True)))  # fmt: skip

    def of(part):
        if isinstance(part, (tuple, list)):
            return type(part)(map(of, part))
        if not dataclasses.is_dataclass(part):
            return part
        held = {field.name: getattr(part, field.name) for field in dataclasses.fields(part)}
        if isinstance(part, ast.Builtin) and part.name == "ENUMERATED" and part.extensible:
            numbers = [item.number for item in (*part.named, *part.extension_named)]
            number = max(numbers) + 7 if all(isinstance(n, int) for n in numbers) else None
            held["extension_named"] += (ast.NamedNumber("laterItem", number),)
        if isinstance(part, ast.ChoiceType) and ast.ExtensionMarker() in part.alternatives:
            each = list(part.alternatives)
            tagged = module.tag_default != "AUTOMATIC" or any(
                isinstance(getattr(one, "type", None), ast.Tagged) for one in each
            )
            marker = ast.ExtensionMarker()
            last = len(each) - (each.count(marker) == 2 and each[-1] == marker)
            kind = ast.Tagged("", 9999, more) if tagged else more
            each.insert(last, ast.ComponentNode("laterAlternative", kind))
            held["alternatives"] = tuple(each)
        return dataclasses.replace(part, **{name: of(inner) for name, inner in held.items()})

    return print_module(of(module))


def told_type(kind: OpenType, beside: dict):
    """The type that the components `beside` an open type tell it (X.682 10.19), and the type reference that each of the
    selected objects has it by (X.681 14.12); or, where they select none, what a type constraint says (X.680 51.6)."""
    pairs = [(field, beside[path[0]]) for field, path in zip(kind.governing_fields, kind.governing)]
    rows = kind.table.select(pairs) if pairs else ()
    if not rows and isinstance(kind.constraint, OfType):
        return kind.constraint.type, [kind.constraint.reference]
    (told,) = {id(row[kind.field]): row[kind.field] for row in rows}.values()
    return told, [row.names[kind.field] for row in rows]


def known(kind, value, leaf=lambda _kind, value: value):
    """`value`, which a version of `kind` has that may be a later one, less each component that `kind` does not name, and as
    a peer has it: a string's contents where the rule of the string itself has them, and the octets where another rule
    does. What has no parts is as `leaf` has it of its type and itself, and an alternative that `kind` does not name stays
    as it is."""
    kind = resolve(kind)
    if isinstance(kind, OpenType) and isinstance(value, Contained) and not kind.governing:
        return Contained(known(told_type(kind, {})[0], value.value, leaf))
    if isinstance(kind, Primitive) and isinstance(value, Contained):
        if kind.encoded_by is not None:
            return string_octets(kind, value, DER)
        return Contained(known(kind.contains, value.value, leaf))
    if isinstance(kind, (SequenceOf, SetOf)):
        return [known(kind.element, each, leaf) for each in value]
    if isinstance(kind, Choice):
        name, inner = value
        alt = kind.named().get(name)
        return value if alt is None else (name, known(alt.type, inner, leaf))
    if isinstance(kind, (Sequence, Set)):
        found = {}
        for comp in flat_components(kind.components):
            if comp.name not in value:
                continue
            of, inner = resolve(comp.type), value[comp.name]
            if isinstance(of, OpenType) and isinstance(inner, Contained):
                found[comp.name] = Contained(known(told_type(of, value)[0], inner.value, leaf))
            else:
                found[comp.name] = known(of, inner, leaf)
        return found
    return leaf(kind, value)
