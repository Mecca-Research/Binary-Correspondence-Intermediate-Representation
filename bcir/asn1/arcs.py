"""The names that X.660 gives arcs of the object identifier tree, and the notation of a text rule that
may use them.

A rule of text writes an OBJECT IDENTIFIER as X.680's `XMLObjectIdentifierValue` (32.3; X.697 32), whose
components are apart by full stops: a number, `name(number)`, or a name alone. The last is for the arcs
that X.660 names itself, in its Annex A and nowhere else (X.680 32.7), so a reader needs no more than
that table. A RELATIVE-OID has the first two (33.3): nothing says there where in the tree it begins."""

from __future__ import annotations

import re
from string import ascii_lowercase

from .tags import Asn1Error
from .values import decimal_integer, is_number_form

#: The arcs whose names stand alone, by the arcs before them (X.660 A.2.3, A.2.4, A.3.2, A.3.3.1 and
#: A.4.2). It names two more under 0, `r-recommendation` and `data`, and lets neither stand without its
#: number, and no more a name that was given to an arc of the root later, as `itu-r` was (A.6.2).
ARC_NAMES: dict[tuple[int, ...], dict[str, int]] = {
    (): {"itu-t": 0, "ccitt": 0, "iso": 1, "joint-iso-itu-t": 2, "joint-iso-ccitt": 2},
    (0,): {
        "recommendation": 0,
        "question": 1,
        "administration": 2,
        "network-operator": 3,
        "identified-organization": 4,
    },
    (0, 0): {letter: number for number, letter in enumerate(ascii_lowercase, 1)},
    (1,): {
        "standard": 0,
        "registration-authority": 1,
        "member-body": 2,
        "identified-organization": 3,
    },
}

#: `name`, or `name(number)`: an `identifier` of X.680 12.3 and what may follow it at once.
_NAMED = re.compile(r"([a-z](?:-?[A-Za-z0-9])*)(?:\(([0-9]+)\))?")


def xml_arcs(where: str, text: str, *, relative: bool = False) -> tuple[int, ...]:
    """The arcs of an `XMLObjectIdentifierValue`, or with `relative` of an `XMLRelativeOIDValue`. The
    name before a number says nothing of the value and may be any (X.680 32.10). What the arcs are
    together is `values.oid_violation`'s to judge."""
    arcs: list[int] = []
    for part in text.split("."):
        named = _NAMED.fullmatch(part)
        number = named[2] if named else part
        if number is not None and is_number_form(number):
            arcs.append(decimal_integer(number))
            continue
        known = None
        if named and number is None and not relative and len(arcs) < 3:
            known = ARC_NAMES.get(tuple(arcs), {}).get(part)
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


__all__ = ["ARC_NAMES", "xml_arcs"]
