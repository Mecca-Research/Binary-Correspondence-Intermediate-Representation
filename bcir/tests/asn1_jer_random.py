"""Random schemas for the JER rail, each in two versions (`asn1_random_schemas`), of which the later one adds to each kind
of type that can have more, with random final encoding instructions, and texts that are near to being the encoding of a
value (`test_asn1_jer_peer`).

An instruction that the restrictions of X.697 14 to 19 forbid is not kept, so that the final ones are legal in both
versions.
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
from bcir.tests.asn1_random_schemas import NAMES, versions


class Drawn(NamedTuple):
    """A type `T` in its two versions, the notation of each, and the final instructions of both."""

    notation: tuple[str, str]
    kinds: tuple[Asn1Type, Asn1Type]
    instructions: JerInstructions


def drawn(r) -> Drawn:
    notation = versions(r, every=True)
    named = [compile_module(text, "drawn").module.types for text in notation]
    kinds = tuple(types["T"] for types in named)
    # By way of the types with names first, which T meets in one place in version 1 and may meet in an earlier one in
    # version 2.
    targets = []
    for types in named:
        found: dict[str, object] = {}
        for name in (*NAMES, "R"):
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


def _for(target, one):
    """The instruction `one` as the version of `target` has it: a TEXT for the items that this names."""
    if not isinstance(one, Text):
        return one
    names = {name for name, _number in target.enum_items()} | {"ALL"}
    return Text(tuple(change for change in one.changes if change[0] in names))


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
            instructions.assign(each, _for(each, one))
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
