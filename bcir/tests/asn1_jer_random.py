"""Random schemas for the JER rail, each in two versions, with random final encoding instructions, and texts that are near
to being the encoding of a value (`test_asn1_jer_peer`).

A type is drawn as a function of the version, 1 or 2: the later one has every component of the earlier and may add to an
extensible SEQUENCE or SET what X.680 25 lets it add. An instruction that the restrictions of X.697 14 to 19 forbid is not
kept, so that the final ones are legal in both versions.
"""

from __future__ import annotations

from typing import NamedTuple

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
from bcir.asn1.schema import (
    Asn1Type,
    Choice,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    flat_components,
    resolve,
)
from bcir.asn1.tags import Asn1Error, Universal
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_jer_peer import Members, Number

#: Leaf types with a DEFAULT of each that may have one.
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
    ("ENUMERATED { one(1), two(2), ..., three(3) }", "two"),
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
)
#: Types with a name, and what a tag or a constraint makes of them, which has their final instructions until it is
#: given its own (9.9, 13.1.2).
_NAMED = """Octets ::= OCTET STRING
Short ::= [5] Octets (SIZE (1))
Level ::= ENUMERATED { up, down(4) }
Top ::= [APPLICATION 1] Level (up)
Map ::= SET OF SEQUENCE { key UTF8String, held INTEGER }
Few ::= Map (SIZE (0..1))
Pair ::= SEQUENCE { x INTEGER, y BOOLEAN OPTIONAL }
Half ::= [6] Pair (WITH COMPONENTS {..., y ABSENT})
Either ::= CHOICE { n INTEGER, s UTF8String }"""
_NAMES = tuple(line.split(" ::= ")[0] for line in _NAMED.splitlines())
_KEYS = ("UTF8String", "IA5String", "ENUMERATED { red, green }", "NumericString")


def _leaf(r):
    notation, default = r.choice(_LEAVES)
    return (lambda _version: notation), default


def _type(r, depth: int):
    """(the notation as a function of the version, a DEFAULT's notation or None)."""
    if depth > 2 or r.random() < 0.35:
        return _leaf(r)
    shape = r.randrange(9)
    if shape < 3:
        return _components(r, depth, "SET" if shape == 2 else "SEQUENCE"), None
    if shape == 3:
        return _choice(r, depth), None
    if shape == 4:
        key, (held, _default) = r.choice(_KEYS), _type(r, depth + 1)
        return (lambda v: f"SET OF SEQUENCE {{ key {key}, held {held(v)} }}"), None
    inner, default = _type(r, depth + 1)
    if shape == 5:
        of = r.choice(("SEQUENCE", "SET"))
        return (lambda v: f"{of} OF {inner(v)}"), None if default is None else "{" + default + "}"
    if shape == 6:
        string, after = (
            r.choice(("OCTET", "BIT")),
            r.choice(("", "", " ENCODED BY {2 1 1}", " ENCODED BY {2 1 7}")),
        )
        return (lambda v: f"{string} STRING (CONTAINING {inner(v)}{after})"), None
    if shape == 7:
        return (lambda _version: "R"), None
    return _leaf(r)


def _components(r, depth: int, keyword: str):
    names = iter(r.sample("abcdefghijklmnopqrstuvwxyz", 26))

    def component():
        notation, default = _type(r, depth + 1)
        mark = r.randrange(4)
        after = " OPTIONAL" if mark == 0 else f" DEFAULT {default}" if mark == 1 and default else ""
        name = next(names)
        return lambda v: f"{name} {notation(v)}{after}"

    def addition():
        if r.random() < 0.6:
            return component()
        group = [component() for _ in range(r.randint(1, 3))]
        return lambda v: f"[[ {', '.join(one(v) for one in group)} ]]"

    root = [component() for _ in range(r.randint(0, 4))]
    if r.random() < 0.45:
        return lambda v: f"{keyword} {{ {', '.join(one(v) for one in root)} }}"
    added = {
        1: [addition() for _ in range(r.randrange(3))],
        2: [addition() for _ in range(r.randrange(3))],
    }
    after = [component() for _ in range(r.randint(1, 2))] if r.random() < 0.4 else []

    def written(version: int) -> str:
        parts = [one(version) for one in root] + ["..."]
        parts += [one(version) for of in range(1, version + 1) for one in added[of]]
        if after:
            parts += ["...", *(one(version) for one in after)]
        return f"{keyword} {{ {', '.join(parts)} }}"

    return written


def _choice(r, depth: int):
    alternatives = [_type(r, depth + 1)[0] for _ in range(r.randint(1, 3))]
    marked = ", ..." if r.random() < 0.3 else ""
    return lambda v: (
        f"CHOICE {{ {', '.join(f'a{n} {one(v)}' for n, one in enumerate(alternatives))}{marked} }}"
    )


class Drawn(NamedTuple):
    """A type `T` in its two versions, the notation of each, and the final instructions of both."""

    notation: tuple[str, str]
    kinds: tuple[Asn1Type, Asn1Type]
    instructions: JerInstructions


def drawn(r) -> Drawn:
    top = _components(r, 0, "SEQUENCE") if r.random() < 0.7 else _type(r, 0)[0]
    more, _default = _type(r, 1)
    notation = tuple(
        f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nT ::= {top(v)}\n"
        f"R ::= SEQUENCE {{ v {more(v)} OPTIONAL, next SEQUENCE OF R, last CHOICE {{ r R, n NULL }} OPTIONAL }}\n"
        f"{_NAMED}\nEND"
        for v in (1, 2)
    )
    versions = [compile_module(text, "drawn").module.types for text in notation]
    kinds = tuple(types["T"] for types in versions)
    # By way of the types with names first, which T meets in one place in version 1 and may meet in an earlier one in
    # version 2.
    targets = []
    for types in versions:
        found: dict[str, object] = {}
        for name in (*_NAMES, "R"):
            _targets(types[name], name, found)
        targets.append(_targets(types["T"], "", found))
    return Drawn(notation, kinds, _instructed(r, kinds, *targets))


def _targets(kind: Asn1Type, at: str, found: dict[str, object]) -> dict[str, object]:
    """What an instruction can stand on in `kind` and not in `found`, by a path that every version of it has. A type
    under a constraint has the components of the type that it is made of, which are written once (12.1.3)."""
    kind = resolve(kind) if isinstance(kind, Reference) else kind
    if any(kind is one for one in found.values()):
        return found
    found[at] = kind
    if isinstance(kind, (Sequence, Set, Choice)):
        parts = kind.alternatives if isinstance(kind, Choice) else kind.components
        for comp in flat_components(parts):
            written = comp.origin or comp
            if not any(written is one for one in found.values()):
                found[f"{at}/{comp.name}#"] = written
            _targets(comp.type, f"{at}/{comp.name}", found)
    elif isinstance(kind, (SequenceOf, SetOf)):
        _targets(kind.element, f"{at}[]", found)
    elif isinstance(kind, Primitive) and kind.contains is not None:
        _targets(kind.contains, f"{at}{{}}", found)
    return found


_WORDS = ("a", "n m", "é", "x\ny", 'q"', "", "/", "\U0001f600", "_B", "10")


def _some(r, target):
    """An instruction that a type or a component like `target` may have, or None."""
    if not isinstance(target, Asn1Type):  # a component
        return Name(r.choice((*NameKeyword, *_WORDS)))
    if isinstance(target, Sequence):
        return Array()
    if isinstance(target, SetOf):
        return ObjectAs()
    if isinstance(target, Choice):
        return Unwrapped()
    if isinstance(target, Primitive) and target.universal == Universal.OCTET_STRING:
        return Base64()
    if isinstance(target, Primitive) and target.universal == Universal.ENUMERATED:
        names = [name for name, _number in target.enum_items()]
        changes = [(name, r.choice((*NameKeyword, *_WORDS))) for name in names if r.random() < 0.5]
        if r.random() < 0.5:
            changes.append(("ALL", r.choice(tuple(NameKeyword))))
        return Text(tuple(changes))
    return None


def _instructed(r, kinds, earlier: dict, later: dict) -> JerInstructions:
    instructions = JerInstructions()
    if r.random() < 0.2:
        return instructions
    for at, target in later.items():
        one = _some(r, target) if r.random() < 0.5 else None
        if one is None:
            continue
        on = [target] + ([earlier[at]] if at in earlier else [])
        # What the target has until now, which may be from the type that it is made of, and is legal.
        category = type(one)
        before = instructions.get(target, category) or Not(category)
        one = one if r.random() < 0.85 else Not(category)
        for each in on:
            instructions.assign(each, one)
        try:
            for kind in kinds:
                instructions.hold(kind)
        except Asn1Error:
            for each in on:
                instructions.assign(each, before)
    return instructions


def whence(kind: Asn1Type, instructions: JerInstructions) -> set[str]:
    """Where the final instructions of the types in `kind` come from: "itself", what a type "is made of" (9.9), or from
    "neither", for it has taken off what the other has (13.2)."""
    found = set()
    for target in _targets(kind, "", {}).values():
        parent = getattr(target, "parent", None)
        for category in (Array, Base64, ObjectAs, Text, Unwrapped) if parent is not None else ():
            its, of = instructions.get(target, category), instructions.get(parent, category)
            if its is not of:
                found.add("neither" if its is None else "itself")
            elif its is not None:
                found.add("is made of")
    return found


# --- texts that may be none ---------------------------------------------------------------


def _places(item, of=None, at=None) -> list:
    """(what holds it, where, the value) for each JSON value in `item`."""
    found = [(of, at, item)]
    if isinstance(item, list):
        for index, inner in enumerate(item):
            found += _places(inner[1] if isinstance(item, Members) else inner, item, index)
    return found


def _other(r, item):
    if isinstance(item, Number) and r.random() < 0.7:
        return Number(
            r.choice(
                (f"{item}.5", f"{item}e1", f"{item}.0", f"-{item}".replace("--", ""), "7", "0")
            )
        )
    if isinstance(item, str) and not isinstance(item, Number) and r.random() < 0.7:
        at = r.randrange(len(item) + 1)
        return r.choice((
            item[:at] + r.choice("0aZ =\n.é\x00*") + item[at:], item[:at] + item[at + 1 :], item.lower(), item + item,
        ))  # fmt: skip
    return r.choice(
        (
            None,
            True,
            False,
            Number("1"),
            Number("-0"),
            "",
            "00",
            "x",
            [],
            [None],
            Members(),
            Members([("x", None)]),
        )
    )


def changed(item, r):
    """The JSON value `item` with one thing in it another: a value, or the parts of an object or an array."""
    of, at, inner = r.choice(_places(item))
    if isinstance(inner, list) and r.random() < 0.7:
        parts = type(inner)(inner)
        names = [name for name, _each in inner] if isinstance(inner, Members) else []
        for _ in range(r.randint(1, 2)):
            what = r.randrange(5)
            if what == 0 and parts:
                del parts[r.randrange(len(parts))]
            elif what == 1 and parts:
                parts.insert(r.randrange(len(parts) + 1), r.choice(parts))
            elif what == 2:
                one = (
                    r.choice((*names, "zz", "data-value-descriptor")),
                    r.choice((None, Number("1"))),
                )
                parts.insert(
                    r.randrange(len(parts) + 1), one if isinstance(inner, Members) else one[1]
                )
            elif what == 3 and parts and isinstance(inner, Members):
                place = r.randrange(len(parts))
                parts[place] = (r.choice((*names, "zz")), parts[place][1])
            elif parts:
                place = r.randrange(len(parts))
                parts[place] = (parts[place][0], None) if isinstance(inner, Members) else None
    else:
        parts = _other(r, inner)
    if of is None:
        return parts
    whole = type(of)(of)
    whole[at] = (of[at][0], parts) if isinstance(of, Members) else parts
    return _put(item, of, whole)


def _put(item, old, new):
    """`item` with the container `new` where `old` stands in it."""
    if item is old:
        return new
    if isinstance(item, Members):
        return Members([(name, _put(inner, old, new)) for name, inner in item])
    if isinstance(item, list):
        return [_put(inner, old, new) for inner in item]
    return item


def cut(text: str, r) -> bytes:
    """The octets of `text` with one of them gone, another, or one more."""
    octets = bytearray(text.encode())
    at = r.randrange(len(octets) + 1)
    octets[at : at + r.randrange(2)] = r.choice(
        (b"", b"\x80", b'"', b",", b"0", b"}", b"]", b" ", b"\\", b"n")
    )
    return bytes(octets)
