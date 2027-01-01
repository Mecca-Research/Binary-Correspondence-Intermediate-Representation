"""Texts that are near to being the XER of a value (`test_asn1_xer_peer`): one element, one tag, one character or one
octet of an encoding is another, there twice, or gone."""

from __future__ import annotations

from typing import NamedTuple

from bcir.tests.asn1_xer_peer import parts


class Element(NamedTuple):
    name: str
    #: What is in it, a text or an element each, or None of an empty-element tag.
    inside: list | None


def tree(text: str) -> list:
    """The elements that `text` has side by side and the texts beside them."""
    found: list = []
    elements, after = parts(text)
    for part in elements:
        found += (
            part.before,
            Element(part.name, None if part.inside is None else tree(part.inside)),
        )
    return [each for each in (*found, after) if each != ""]


def spelt(items: list) -> str:
    return "".join(
        each
        if isinstance(each, str)
        else f"<{each.name}/>"
        if each.inside is None
        else f"<{each.name}>{spelt(each.inside)}</{each.name}>"
        for each in items
    )


#: Names that decide something in some type: a value, a type, a control character, and one of a later version.
_NAMES = (
    "true",
    "false",
    "NULL",
    "INTEGER",
    "SEQUENCE",
    "nul",
    "NOT-A-NUMBER",
    "zz",
    "Zz",
    "a",
    "b",
    "one",
    "red",
)
_TEXTS = (
    "",
    " ",
    "0",
    "5",
    "00",
    "1",
    "-0",
    "AF",
    "x",
    "1.0E0",
    "P1Y",
    "&lt;",
    "&amp",
    "\x01",
    "&#48;",
    "{",
    "é",
)


def _places(items: list) -> list[tuple[list, int]]:
    """(what holds it, where) for each element and each text, however deep."""
    found = []
    for at, each in enumerate(items):
        found.append((items, at))
        if isinstance(each, Element) and each.inside is not None:
            found += _places(each.inside)
    return found


def _copied(items: list) -> list:
    return [
        each
        if isinstance(each, str) or each.inside is None
        else Element(each.name, _copied(each.inside))
        for each in items
    ]


def _other_text(text: str, r) -> str:
    at = r.randrange(len(text) + 1)
    return r.choice(
        (
            text[:at] + r.choice("0aZ1 .-+\n&T") + text[at:],
            text[:at] + text[at + 1 :],
            text.lower(),
            text + text,
            f" {text}",
            r.choice(_TEXTS),
        )
    )


def _other_element(one: Element, names: tuple, r) -> list:
    """What stands for `one` in another text."""
    inside = one.inside
    return r.choice(
        (
            [],
            [one, one],
            [Element(r.choice(names), inside)],
            [Element(r.choice(names), None), one],
            [one, Element(r.choice(names), [r.choice(_TEXTS)])],
            [Element(r.choice(names), [one])],
            inside or [r.choice(_TEXTS)],
            [Element(one.name, None if inside is not None else [])],
            [Element(one.name, [r.choice(_TEXTS)])],
            [Element(one.name, [*(inside or []), r.choice(_TEXTS)])],
        )
    )


def changed(text: str, r) -> str:
    """`text`, an encoding, with one thing in it another."""
    whole = _copied(tree(text))
    places = _places(whole)
    held, at = r.choice(places)
    each = held[at]
    if isinstance(each, str):
        held[at] = _other_text(each, r)
    elif r.random() < 0.2 and len(held) > 1:
        other = r.randrange(len(held))
        held[at], held[other] = held[other], held[at]
    else:
        names = tuple(h[i].name for h, i in places if isinstance(h[i], Element)) + _NAMES
        held[at : at + 1] = _other_element(each, names, r)
    return spelt(whole)


def cut(text: str, r) -> bytes:
    """The octets of `text` with one of them gone, another, or one more."""
    octets = bytearray(text.encode())
    at = r.randrange(len(octets) + 1)
    octets[at : at + r.randrange(2)] = r.choice(
        (
            b"",
            b"\x80",
            b"<",
            b">",
            b"/",
            b"&",
            b"0",
            b" ",
            b"\x00",
            b"_",
            b"-",
            b".",
            b"a",
            b"\xc2\xa0",
            b"<a/>",
        )
    )
    return bytes(octets)
