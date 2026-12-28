"""The identity of a type: one digest for each type and all that are one with it, and for no other.

Which two types are one `schema.one_type` says: those made of the same, under the same tags and constraints, whatever
they are called and wherever they are written. A certificate names the schema that it is for, and another process has to
find the same name for it. So there is the same answer as a digest here, which holds besides what the schema's own
encoding instructions make of each type (`Asn1Type.final_instructions`).

`repr` is no such name. It names a type that a reference leads to and does not show it, so a component of `T` and one of
`T (WITH COMPONENTS {..., n ABSENT})` read alike in it, and it says nothing of the names of bits. And it shows where the
text of a module enters a circle of types, which another order of the same definitions changes.

A type that does not lead back to itself is told by what it is and the digests of its parts. One that does has no such
digest to begin with. Its parts are sorted by what they are, and then by the sorts of their own parts for as long as
that tells any apart: those of one sort then have the same in every place they lead to. The identity is that of the
sorts and of what leads from each to which, numbered in the order in which the type comes to them.
"""

from __future__ import annotations

import enum
import hashlib
from dataclasses import is_dataclass

from .codec import Asn1Null
from .schema import Asn1Type, Component, _NoDefault, made_of, tag_over, under_tags
from .tags import Asn1Error


def schema_identity(kind: Asn1Type) -> str:
    """The identity of `kind`, a SHA-256 in hexadecimal: that of another type exactly if the two are one
    (`schema.one_type`) and have the same final encoding instructions, each in itself and in the same place in it."""
    if "_identity" not in kind.__dict__:
        kind.__dict__["_identity"] = _identity(*_graph(kind))
    return kind.__dict__["_identity"]


def _identity(texts: list[str], parts: list[tuple[int, ...]]) -> str:
    """The identity of thing 0 of those that `texts` and `parts` have (`_graph`)."""
    told = _told_by_their_parts(texts, parts)
    if told[0] is not None:
        return told[0]
    # What is left leads to a circle. Each has a text of its own, with the digests of the parts that do not.
    left = [number for number, digest in enumerate(told) if digest is None]
    own = {
        number: _digest(texts[number], *(told[part] or "" for part in parts[number]))
        for number in left
    }
    on = {number: [part for part in parts[number] if told[part] is None] for number in left}
    sort = _sorted(own, on)
    order, first, said = {sort[0]: 0}, [0], []
    for number in first:  # which grows
        for part in on[number]:
            if sort[part] not in order:
                order[sort[part]] = len(order)
                first.append(part)
        said.append(f"{own[number]}{[order[sort[part]] for part in on[number]]}")
    return _digest("in a circle", *said)


def _sorted(own: dict[int, str], on: dict[int, list[int]]) -> dict[int, int]:
    """The sort of each thing of `own`, whose texts tell some of them apart, and `on` has what each leads to: two are of
    one sort if they have one text and lead to things of one sort in each place. A sort is split by what leads to
    another, and what is split off, if it is the smaller part, is all that has to be looked at again (Hopcroft's
    algorithm), so the work is in proportion to what there is and the logarithm of it."""
    into: dict[int, list[tuple[int, int]]] = {number: [] for number in own}
    for number, of in on.items():
        for at, part in enumerate(of):
            into[part].append((at, number))
    by_text: dict[str, set[int]] = {}
    for number, text in own.items():
        by_text.setdefault(text, set()).add(number)
    sorts = list(by_text.values())
    sort = {number: k for k, alike in enumerate(sorts) for number in alike}
    todo = set(range(len(sorts)))
    while todo:
        leading: dict[int, set[int]] = {}
        for part in sorts[todo.pop()]:
            for at, number in into[part]:
                leading.setdefault(at, set()).add(number)
        # Each place by itself: what one of them splits the next may split again.
        for found in leading.values():
            split: dict[int, set[int]] = {}
            for number in found:
                split.setdefault(sort[number], set()).add(number)
            for k, some in split.items():
                if len(some) == len(sorts[k]):
                    continue
                sorts[k] -= some
                new = len(sorts)
                sorts.append(some)
                sort.update(dict.fromkeys(some, new))
                todo.add(new if k in todo or len(some) <= len(sorts[k]) else k)
    return sort


def _told_by_their_parts(texts: list[str], parts: list[tuple[int, ...]]) -> list[str | None]:
    """The digest of each thing that leads to no circle, and None for each that does."""
    told: list[str | None] = [None] * len(texts)
    waits = [len(of) for of in parts]
    within: list[list[int]] = [[] for _ in texts]
    for number, of in enumerate(parts):
        for part in of:
            within[part].append(number)
    ready = [number for number, count in enumerate(waits) if not count]
    while ready:
        number = ready.pop()
        told[number] = _digest(texts[number], *(told[part] for part in parts[number]))
        for around in within[number]:
            waits[around] -= 1
            if not waits[around]:
                ready.append(around)
    return told


def _digest(*texts: str) -> str:
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()


def _graph(kind: Asn1Type) -> tuple[list[str], list[tuple[int, ...]]]:
    """All that is in a type, each thing once, the type first: of each what it is itself, as a text of one line, and the
    numbers of the parts that it is made of, in their order."""
    numbers: dict[tuple, int] = {}
    things: list[tuple] = []  # kept, since each goes by its identity

    def numbered(one, over: tuple = ()) -> int:
        tags, one = under_tags(one, over) if isinstance(one, Asn1Type) else ((), one)
        place = id(one), tags
        if place not in numbers:
            numbers[place] = len(things)
            things.append((one, tags))
        return numbers[place]

    numbered(kind)
    texts, parts = [], []
    for one, tags in things:  # which grows
        what, made = made_of(one)
        said, of = [_text(what)], []
        if isinstance(one, Asn1Type):
            said.append(_text(tags))
            made = (*made, *one.final_instructions().values())  # one at most: X.697 14 to 19
        elif isinstance(one, Component):
            made = (*made, *(one.instructions or {}).values())
            of.append(numbered(one.type, tag_over(one)))
        for part in made:
            if isinstance(part, (Asn1Type, tuple, list, dict)) or is_dataclass(part):
                said.append("*")
                of.append(numbered(part))
            else:
                said.append(_text(made_of(part)[0]))
        texts.append(" ".join(said))
        parts.append(tuple(of))
    return texts, parts


def _text(what) -> str:
    """What a thing is itself (`made_of`), as a text that no other has and no process or version of Python changes."""
    if isinstance(what, tuple):
        return f"({' '.join(map(_text, what))})"
    if isinstance(what, type):
        return what.__name__
    if isinstance(what, enum.Enum):
        return f"{type(what).__name__}.{what.name}"
    if isinstance(what, str):
        return ascii(what)  # what `repr` shows of a character changes with the version of Unicode
    if isinstance(what, int):
        return hex(what)
    if isinstance(what, bytes):
        return f"x{what.hex()}"
    if what is None or isinstance(what, (_NoDefault, Asn1Null)):
        return type(what).__name__
    raise Asn1Error(f"a {type(what).__name__} in a type has no text to know it by")


__all__ = ["schema_identity"]
