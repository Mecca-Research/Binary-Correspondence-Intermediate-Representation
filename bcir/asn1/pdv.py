"""EXTERNAL, EMBEDDED PDV and CHARACTER STRING, as the SEQUENCEs that encode them.

X.690 and X.691 give none of the three an encoding of its own. Each is the encoding of a
SEQUENCE under the type's universal tag:

    EMBEDDED PDV      [UNIVERSAL 11]  X.680 36.5's associated type  (X.690 8.17, X.691 28.3)
    CHARACTER STRING  [UNIVERSAL 29]  X.680 44.5's associated type  (X.690 8.24, X.691 31.3)
    EXTERNAL          [UNIVERSAL 8]   X.690 8.18.1's own SEQUENCE   (X.691 29.1)

So the front end lowers each to that SEQUENCE, and the codecs carry a value of one as the dict of
its components. Three things about them are not the SEQUENCE's, and are here:

* **EXTERNAL is two types.** X.680 37.5's associated type, which the value notations write, is not
  8.18.1's, "for historical reasons" (its NOTE). A value here is 8.18.1's: Table 2 says which of
  the two references an `identification` becomes, and at least one is there
  (`reference_violation`). A rule that writes X.680's type refuses an EXTERNAL by name. Which of
  its alternatives holds the data is a sender's option in BER and in DER, and is told in the rules
  that take X.691 29.2 to 29.11 over (`alignment_violation`). Every rail asks for both, of what it
  is given and of what it has read (`external_violation`).
* **The descriptor of the other two is gone.** X.680 constrains `data-value-descriptor` to be
  absent, and X.691 28.3 and 31.3 encode the type with it removed, so it is no component here. A
  rule that can write an absent component names it all the same (`NEVER_PRESENT`).
* **A constraint can change what PER writes.** An inner type constraint that fixes the
  identification leaves only the data value (28.1 a, 31.1 a). The front end refuses one by name,
  where dropping it would write the other form.
"""

from __future__ import annotations

from dataclasses import replace

from .schema import Asn1Type, Carrier, Choice, Component, OpenType, Primitive, Sequence
from .tags import Asn1Error, TagClass, Universal
from .values import BitString

_OID = Primitive(int(Universal.OBJECT_IDENTIFIER), "OBJECT IDENTIFIER")
_INTEGER = Primitive(int(Universal.INTEGER), "INTEGER")
_OCTETS = Primitive(int(Universal.OCTET_STRING), "OCTET STRING")

#: X.680 36.5, 44.5. The clause writes it in an environment of AUTOMATIC TAGS.
_IDENTIFICATION = Choice(
    (
        Component(
            "syntaxes",
            Sequence(
                (Component("abstract", _OID, tag=0), Component("transfer", _OID, tag=1)),
                "syntaxes",
            ),
            tag=0,
        ),
        Component("syntax", _OID, tag=1),
        Component("presentation-context-id", _INTEGER, tag=2),
        Component(
            "context-negotiation",
            Sequence(
                (
                    Component("presentation-context-id", _INTEGER, tag=0),
                    Component("transfer-syntax", _OID, tag=1),
                ),
                "context-negotiation",
            ),
            tag=3,
        ),
        Component("transfer-syntax", _OID, tag=4),
        Component("fixed", Primitive(int(Universal.NULL), "NULL"), tag=5),
    ),
    "identification",
)


def _own(universal: Universal, name: str, *components: Component) -> Sequence:
    tag = (TagClass.UNIVERSAL, int(universal), False)
    return Sequence(components, name, tags=(tag,))


EMBEDDED_PDV = _own(
    Universal.EMBEDDED_PDV,
    "EMBEDDED PDV",
    Component("identification", _IDENTIFICATION, tag=0, explicit=True),
    Component("data-value", _OCTETS, tag=2),
)
CHARACTER_STRING = _own(
    Universal.CHARACTER_STRING,
    "CHARACTER STRING",
    Component("identification", _IDENTIFICATION, tag=0, explicit=True),
    Component("string-value", _OCTETS, tag=2),
)
#: X.690 8.18.1 and X.691 29.1, in an environment of EXPLICIT TAGS.
EXTERNAL = _own(
    Universal.EXTERNAL,
    "EXTERNAL",
    Component("direct-reference", _OID, optional=True),
    Component("indirect-reference", _INTEGER, optional=True),
    Component(
        "data-value-descriptor",
        Primitive(int(Universal.OBJECT_DESCRIPTOR), "ObjectDescriptor"),
        optional=True,
    ),
    Component(
        "encoding",
        Choice(
            (
                Component(
                    "single-ASN1-type",
                    OpenType("ABSTRACT-SYNTAX.&Type", field="&Type"),
                    tag=0,
                    explicit=True,
                ),
                Component("octet-aligned", _OCTETS, tag=1),
                Component("arbitrary", Primitive(int(Universal.BIT_STRING), "BIT STRING"), tag=2),
            ),
            "encoding",
        ),
    ),
)

_BY_UNIVERSAL = {kind.tags[0][1]: kind for kind in (EXTERNAL, EMBEDDED_PDV, CHARACTER_STRING)}


def associated_type(universal: int) -> Sequence | None:
    """A new SEQUENCE for the type of this universal number, or None for any other number. New,
    since a type model names a type by its identity; its component list is the one above."""
    kind = _BY_UNIVERSAL.get(int(universal))
    return None if kind is None else replace(kind)


def pdv_name(kind: Asn1Type) -> str | None:
    """The name of the one of the three that `kind` is, under whatever tags a module gave it, or
    None. Its component list says so, being that type's own: the universal tag does not, since
    `[1] IMPLICIT EXTERNAL` has none and an INSTANCE OF has EXTERNAL's (X.681 C.7), and neither
    do equal components, which a module may write in a SEQUENCE of its own."""
    if isinstance(kind, Sequence):
        for known in _BY_UNIVERSAL.values():
            if kind.components is known.components:
                return known.name
    return None


def refuse_pdv(kind: Asn1Type, reason: str, names=("EXTERNAL", "EMBEDDED PDV", "CHARACTER STRING")):
    """Refuse `kind` when it is one of `names`, for a rule whose standard this compiler has not
    read for it or that writes another type than the one modelled here."""
    name = pdv_name(kind)
    if name in names:
        raise Asn1Error(f"{kind.name}: {reason.format(name)}")


#: The component that X.680 36.5 and 44.5 have, and that their constraint leaves out of every value.
NEVER_PRESENT = {
    "EMBEDDED PDV": "data-value-descriptor",
    "CHARACTER STRING": "data-value-descriptor",
}


def external_violation(kind: Asn1Type, value, rule: Carrier | None = None) -> str | None:
    """Why `value` is no EXTERNAL that `rule` writes, or None, which it is for every other type; without
    a `rule`, why it is not one that each of them writes."""
    return reference_violation(kind, value) or alignment_violation(kind, value, rule)


def alignment_violation(kind: Asn1Type, value, rule: Carrier | None = None) -> str | None:
    """X.691 29.7, which X.696 26.2, X.693 8.4.2 and X.697 37.2 apply as well: data that is a whole number
    of octets is in `octet-aligned`, and `arbitrary` has what is not (29.8). It is asked of every sender,
    so a BASIC decoder refuses the other too.

    X.690 lets a sender choose (8.18.6, 8.18.7), and neither clause 10 nor clause 11 takes that away: BER
    and DER keep the alternative that the value names, on both sides, and DER has two encodings here for
    what X.680 calls one value."""
    if rule is not None and rule.tlv and not rule.text:
        return None
    if pdv_name(kind) != "EXTERNAL" or not isinstance(value, dict):
        return None
    encoding = value.get("encoding")
    if not (isinstance(encoding, tuple) and len(encoding) == 2 and encoding[0] == "arbitrary"):
        return None
    if not isinstance(encoding[1], BitString) or encoding[1].bit_length % 8:
        return None
    return (
        f"{kind.name}: the data of an EXTERNAL that is a whole number of octets is in octet-aligned, "
        f"and arbitrary has {encoding[1].bit_length} bits (X.691 29.7)"
    )


def reference_violation(kind: Asn1Type, value) -> str | None:
    """X.690 8.18.4: every `identification` an EXTERNAL can have gives it a direct-reference, an
    indirect-reference or both (Table 2)."""
    if pdv_name(kind) != "EXTERNAL" or not isinstance(value, dict):
        return None
    if "direct-reference" in value or "indirect-reference" in value:
        return None
    return (
        f"{kind.name}: an EXTERNAL has a direct-reference, an indirect-reference or both "
        f"(X.690 8.18.4, Table 2)"
    )


__all__ = [
    "CHARACTER_STRING",
    "EMBEDDED_PDV",
    "EXTERNAL",
    "NEVER_PRESENT",
    "alignment_violation",
    "associated_type",
    "external_violation",
    "pdv_name",
    "reference_violation",
    "refuse_pdv",
]
