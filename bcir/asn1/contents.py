"""The encoding rules by their object identifiers, for a string whose contents constraint names one:
`OCTET STRING (CONTAINING T ENCODED BY oid)` (X.682 11.6).

Each gives a `schema.Carrier`: a value's complete encoding by the rule, and the value of one. The
identifiers are those the standards register, and `None` is what a rule has that BCIR does not
implement (CER, EXTENDED-XER) or that is no encoding rule at all: an encoder refuses a value for such
a string by name, and a decoder leaves the octets as they are.
"""

from __future__ import annotations

from functools import lru_cache

from .schema import BER, DER, Carrier


@lru_cache(maxsize=1)
def _rules() -> dict[tuple[int, ...], Carrier]:
    from . import BER_OID, DER_OID, gser, jer, oer, per, xer

    rules = {DER_OID: DER.contents, BER_OID: BER}
    for rail in (per, oer, xer, jer, gser):
        rules.update(rail.CARRIERS)
    return rules


def named(oid: tuple[int, ...]) -> Carrier | None:
    """The encoding rule with the object identifier `oid`, or None."""
    return _rules().get(tuple(oid))
