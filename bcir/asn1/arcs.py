"""The names that X.660 gives arcs of the object identifier tree, and the notation of a text rule that
may use them.

A rule of text writes an OBJECT IDENTIFIER as X.680's `XMLObjectIdentifierValue` (32.3; X.697 32), whose
components are apart by full stops: a number, `name(number)`, or a name alone. The last is for the arcs
that X.660 names itself, in its Annex A and nowhere else (X.680 32.7), so a reader needs no more than
that table; and some that it names have their number beside the name all the same (`number_needed`). A
RELATIVE-OID has the first two (33.3): nothing says there where in the tree it begins. The value notation
has the same table (32.3).

An OID-IRI and a RELATIVE-OID-IRI are written as Unicode labels apart by solidi (34.3, 35.3; X.697 34, 35),
which are the value but for the white-space that may be between them (`xml_iri`)."""

from __future__ import annotations

import re
from string import ascii_lowercase

from .tags import Asn1Error
from .values import decimal_integer, is_number_form

#: The names of arcs, by the arcs before them (X.660 A.2.3, A.2.4, A.3.2, A.3.3.1, A.4.2, A.5.4 and A.5.5).
ARC_NAMES: dict[tuple[int, ...], dict[str, int]] = {
    (): {"itu-t": 0, "ccitt": 0, "iso": 1, "joint-iso-itu-t": 2, "joint-iso-ccitt": 2},
    (0,): {
        "recommendation": 0,
        "question": 1,
        "administration": 2,
        "network-operator": 3,
        "identified-organization": 4,
        "r-recommendation": 5,
        "data": 9,
    },
    (0, 0): {letter: number for number, letter in enumerate(ascii_lowercase, 1)},
    (1,): {
        "standard": 0,
        "registration-authority": 1,
        "member-body": 2,
        "identified-organization": 3,
    },
    (2,): {"country": 16, "registration-procedures": 17},
    (2, 17): {
        "module": 1,
        "document-types": 2,
        "asn-1": 3,
        "international-md": 5,
        "international-organization": 6,
    },
}

#: `name`, or `name(number)`: an `identifier` of X.680 12.3 and what may follow it at once.
_NAMED = re.compile(r"([a-z](?:-?[A-Za-z0-9])*)(?:\(([0-9]+)\))?")

#: A solidus with the white-space beside it, of the four characters that X.693 8.1.4 and ECMA-404 have for that, but
#: for what is before the first label.
_SOLIDUS = re.compile("(?:(?<=[^\t\n\r ])[\t\n\r ]+)?/[\t\n\r ]*")


def arc_number(name: str, above) -> int | None:
    """The number of the arc that X.660 calls `name` beneath the arcs `above`, or None."""
    return ARC_NAMES.get(tuple(above), {}).get(name) if len(above) < 3 else None


def number_needed(name: str, above, root: str | None) -> str | None:
    """Why the arc that X.660 calls `name` beneath the arcs `above` does not go by that alone, or None where it
    does. Of each table of arcs but those beneath joint-iso-itu-t it says whether the names may. `root` is what the
    first of the arcs was called before its number, if it was: a name of the root's arcs that X.660 did not give
    them at first, as `itu-r` for 0, lets no name beneath it stand alone."""
    if len(above) == 1 and name in ("r-recommendation", "data"):
        return " (X.660 A.3.2)"
    if above and above[0] == 2:
        return f" (X.660 {'A.5.5' if name == 'country' else 'A.5.4'})"
    if root is not None and ARC_NAMES[()].get(root) != above[0]:
        return (
            f", beneath {root!a}, a name that arc of the root did not have at first (X.660 A.6.2)"
        )
    return None


def xml_arcs(where: str, text: str, *, relative: bool = False) -> tuple[int, ...]:
    """The arcs of an `XMLObjectIdentifierValue`, or with `relative` of an `XMLRelativeOIDValue`. The
    name before a number says nothing of the value and may be any (X.680 32.10). What the arcs are
    together is `values.oid_violation`'s to judge."""
    arcs: list[int] = []
    root = None
    for part in text.split("."):
        named = _NAMED.fullmatch(part)
        number = named[2] if named else part
        if number is not None and is_number_form(number):
            if named and not arcs:
                root = named[1]
            arcs.append(decimal_integer(number))
            continue
        known = None
        if named and number is None and not relative:
            known = arc_number(part, arcs)
        if known is not None and (why := number_needed(part, arcs, root)):
            raise Asn1Error(f"{where}: {part!a} is written with its number, {part}({known}){why}")
        if known is None:
            what = "XMLRelativeOIDValue" if relative else "XMLObjectIdentifierValue"
            raise Asn1Error(
                f"{where}: {part!a:.80} is no component of an {what}: a number, name(number)"
                + (
                    " (X.680 33.3)"
                    if relative
                    else ", or a name alone where X.660 gives the arc one (X.680 32.3, 32.7)"
                )
            )
        arcs.append(known)
    return tuple(arcs)


def xml_iri(text: str) -> str:
    """The characters of an `XMLIRIValue` or an `XMLRelativeIRIValue` whose labels and solidi may have white-space
    between them, as any two lexical items have where a production does not forbid it (X.680 12.1.4): those of 34.3
    and 35.3 do not, and those of an object identifier do. The value has none (X.690 8.21.2)."""
    return _SOLIDUS.sub("/", text)


__all__ = ["arc_number", "number_needed", "xml_arcs", "xml_iri"]
