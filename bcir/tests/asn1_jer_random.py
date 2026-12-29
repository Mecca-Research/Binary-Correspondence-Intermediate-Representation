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
    earlier, later = named
    targets, asked = {}, set()
    for name in (*NAMES, "R", "T"):
        _targets(later[name], earlier[name], targets, asked)
    return Drawn(notation, kinds, _instructed(r, kinds, targets.values()))


def _targets(kind: Asn1Type, earlier: Asn1Type | None, found: dict, asked: set) -> dict:
    """What an instruction can stand on in `kind`, by its `id` and besides what is in `found`, each with what `earlier`, the
    version of `kind` before it, has in its place: in each place, for it may be that only the later version has the first
    of them. A type under a constraint has the components of the type that it is made of, which are written once
    (12.1.3)."""
    kind, earlier = (resolve(of) if isinstance(of, Reference) else of for of in (kind, earlier))
    if (id(kind), id(earlier)) in asked:
        return found
    asked.add((id(kind), id(earlier)))
    _stands(found, kind, earlier)
    before = _parts(earlier)
    for at, (of, written) in _parts(kind).items():
        its, theirs = before.get(at, (None, None))
        if written is not None:
            _stands(found, written, theirs)
        _targets(of, its, found, asked)
    return found


def _stands(found: dict, target, earlier) -> None:
    _target, places = found.setdefault(id(target), (target, []))
    if earlier is not None and not any(earlier is one for one in places):
        places.append(earlier)


def _parts(kind: Asn1Type | None) -> dict[str, tuple]:
    """The types that `kind` is made of, each with the component that it is of, if it is of one, by its name."""
    if isinstance(kind, (Sequence, Set, Choice)):
        parts = kind.alternatives if isinstance(kind, Choice) else kind.components
        return {comp.name: (comp.type, comp.origin or comp) for comp in flat_components(parts)}
    if isinstance(kind, (SequenceOf, SetOf)):
        return {"": (kind.element, None)}
    if isinstance(kind, Primitive) and kind.contains is not None:
        return {"": (kind.contains, None)}
    return {}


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


def _instructed(r, kinds, targets) -> JerInstructions:
    instructions = JerInstructions()
    if r.random() < 0.2:
        return instructions
    for target, places in targets:
        one = _some(r, target) if r.random() < 0.5 else None
        if one is None:
            continue
        on = [target, *places]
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
    for target, _places in _targets(kind, None, {}, set()).values():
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
