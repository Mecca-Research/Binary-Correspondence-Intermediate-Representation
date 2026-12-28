"""The objects of the built-in encoding object sets: Rec. ITU-T X.692 (02/2021) 18.2.

The seven sets say what X.691 and X.690 say of the ASN.1 type that a structure comes from. Where one of them encodes a
place and all that is beneath it, one operation does so with BCIR's own encoder and decoder of those rules (`per`,
`schema`): `PerLeaf`, `BerLeaf`.

Values are those of the rules of text (`schema.TEXT`): an open type's, and a string's that contains a value, are octets
of BER whatever rule the message has.

A structure that no type generated has none to ask. 18.2.3 has a set applied to it all the same, "to specify the
corresponding encodings": `Corresponding` makes the type that its classes are named after. Refused by name, since the
structure does not say it: which item of its enumeration an #ENUMERATED is (PER encodes the index); the order of
alternatives, or of the components of a #SET, whose tags are not all different; and what class a textual tag has, and
whether it is explicit, which only BER, CER and DER ask."""

from __future__ import annotations

from dataclasses import dataclass

from . import per
from .codec import Strictness
from .constraints import Size, ValueRange
from .ecn_codec import Op, Reader, Spot, Way, Writer
from .ecn_generated import _CLASS_OF, _PDV_UNIVERSAL
from .ecn_notation import EcnError, Range
from .ecn_transforms import bits_of
from .pdv import _BY_UNIVERSAL
from .per import BitReader, BitWriter, PerRules, PerVariant
from .schema import (
    BER,
    DER,
    TEXT,
    Choice,
    Component,
    OpenType,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    _apply_tag,
    _strip_tag,
    as_contained,
    as_octets,
    finished,
    flat_components,
    resolve,
)
from .tags import Universal
from .tlv import decode_tlv, encode_tlv

#: The variant and the rules of each set of PER.
PER = {
    "PER-BASIC-ALIGNED": (PerVariant.ALIGNED, PerRules.BASIC),
    "PER-BASIC-UNALIGNED": (PerVariant.UNALIGNED, PerRules.BASIC),
    "PER-CANONICAL-ALIGNED": (PerVariant.ALIGNED, PerRules.CANONICAL),
    "PER-CANONICAL-UNALIGNED": (PerVariant.UNALIGNED, PerRules.CANONICAL),
}
#: How deep a structure without an ASN.1 type may be: a bound of BCIR's own.
MAX_LEVELS = 100

_UNIVERSAL = {name: universal for universal, name in _CLASS_OF.items()}


# --- types -------------------------------------------------------------------------------------------------------------


def holds_octets(kind) -> bool:
    """Whether a value of the type can have octets of another one in it: an open type's, or what a string contains."""
    seen, waiting = set(), [kind]
    while waiting:
        one = resolve(waiting.pop())
        if id(one) in seen:
            continue
        seen.add(id(one))
        if isinstance(one, OpenType) or getattr(one, "contains", None) is not None:
            return True
        if isinstance(one, (SequenceOf, SetOf)):
            waiting.append(one.element)
        elif isinstance(one, Choice):
            waiting += [alt.type for alt in one.alternatives]
        elif isinstance(one, (Sequence, Set)):
            waiting += [comp.type for comp in flat_components(one.components)]
    return False


def _limited(r: Range | None) -> ValueRange | None:
    return None if r is None else ValueRange(r.low, r.high)


def primitive_type(name: str, bounds: Range | None = None, size: Range | None = None):
    """The type that a built-in class for a field is named after, with the bounds or the size of the place."""
    if name in _PDV_UNIVERSAL or name == "#EXTERNAL":
        return _BY_UNIVERSAL[_PDV_UNIVERSAL.get(name, Universal.EXTERNAL)]
    if name == "#OPEN-TYPE":
        return OpenType()
    universal = _UNIVERSAL[name]
    limits = _limited(bounds) if size is None else Size(_limited(size))
    return Primitive(int(universal), name[1:].replace("-", " "), constraint=limits)


class Corresponding:
    """The ASN.1 types that structures correspond to which none generated. `found` leads to the place where the set has
    its object; `tags` says whether a textual tag has a meaning for the rules: only the order that its number gives."""

    def __init__(self, found, tags: bool, numbered: bool):
        self.found, self.tags, self.numbered = found, tags, numbered
        self._made: dict[int, object] = {}
        self._kept: list = []

    def of(self, node, deep: int = 0):
        """The type of a place, and the number of the tag before it."""
        at, number = self.found(node), None
        while at.element is not None:
            if not self.tags:
                raise EcnError(
                    f"BER, CER and DER ask for more than the number of the tag {at.cls}({at.number}), which no ASN.1 "
                    f"type gave (X.692 18.2.3)"
                )
            number = at.number if number is None else number
            at = self.found(at.element)
        return (at.kind if at.kind is not None else self._of(at, deep)), number

    def _of(self, at, deep: int):
        held = self._made.get(id(at))
        if held is not None:
            return held
        name = at.cls.name
        if name not in _UNIVERSAL and at.parts is None:
            return primitive_type(name)
        if at.parts is None:
            if name == "#ENUMERATED" and self.numbered:
                raise EcnError(
                    "PER encodes the index of an item, and no enumeration is known for this #ENUMERATED "
                    "(X.692 18.2.3, X.691 14)"
                )
            return primitive_type(name, at.bounds, at.size)
        if deep > MAX_LEVELS:
            raise EcnError(f"a structure is more than {MAX_LEVELS} deep: a bound of BCIR's own")
        called, registry = f"{at.cls}", {}
        self._made[id(at)] = Reference(called, registry)
        self._kept.append(at)
        kind = registry[called] = self._constructed(at, deep + 1)
        self._made[id(at)] = kind
        return kind

    def _constructed(self, at, deep: int):
        if at.cls.name in ("#SEQUENCE-OF", "#SET-OF"):
            element, _ = self.of(at.parts[0].node, deep)
            limits = None if at.size is None else Size(_limited(at.size))
            made = SequenceOf if at.cls.name == "#SEQUENCE-OF" else SetOf
            return made(element, constraint=limits)
        parts = []
        for part in at.parts:
            kind, number = self.of(part.node, deep)
            there = part.optional is not None
            parts.append(Component(part.name, kind, tag=number, optional=there))
        if at.cls.name == "#SEQUENCE":
            return Sequence(tuple(parts))
        self._ordered(at, parts)
        return Set(tuple(parts)) if at.cls.name == "#SET" else Choice(tuple(parts))

    @staticmethod
    def _ordered(at, parts) -> None:
        """That each has a tag of its own, by which X.691 21 and 23.2 order them."""
        tags = [part.outer_tag() for part in parts]
        if None in tags or len({(t.cls, t.number) for t in tags}) < len(tags):
            raise EcnError(
                f"the order of the parts of {at.cls} is that of their tags, and they have not each one of its own "
                f"(X.692 18.2.3, X.691 21, 23.2)"
            )


# --- operations -----------------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class Leaf(Op):
    """All that a built-in set says of a place and of what is beneath it, `kind` being its type. `opened` is the same,
    part by part, where a reference leads beneath it."""

    kind: object = None
    #: What the plan opens it by.
    place: tuple = ()
    opened: Op | None = None
    #: Whether its values have octets of others in them.
    holds: bool = False

    def beneath(self, i: int) -> tuple[Op, ...]:
        return self.opened.beneath(i)

    def encode(self, run: Writer, value, pos: int, way: Way, spot: Spot) -> str:
        if self.opened is not None:
            return self.opened.encode(run, value, pos, way, spot)
        return self._written(value, pos)

    def decode(self, run: Reader, pos: int, end: int, way: Way, spot: Spot) -> tuple[object, int]:
        if self.opened is not None:
            return self.opened.decode(run, pos, end, way, spot)
        return self._read(run, pos, end)

    def same(self, given, read) -> bool:
        """Two values are one exactly when their DER is one."""
        if self.opened is not None:
            return self.opened.same(given, read)
        return DER.encode(self.kind, given) == DER.encode(self.kind, read)


class View(BitReader):
    """The bits of a message between two positions, for a decoder of PER. Its positions are those of the message, which
    count from the alignment point."""

    __slots__ = ("_run", "_end")

    def __init__(self, run: Reader, pos: int, end: int, variant: PerVariant):
        super().__init__(b"", variant)
        self.pos, self._run, self._end = pos, run, end

    @property
    def _limit(self) -> int:
        return self._end

    def get_bit(self) -> int:
        return self.get_bits(1)

    def _between(self, start: int, end: int) -> int:
        return int(self._run.bits(start, end) or "0", 2)


def _text(bits: list[int]) -> str:
    return bytes(bits).translate(per._DIGITS).decode("ascii")


@dataclass(eq=False)
class PerLeaf(Leaf):
    variant: PerVariant = PerVariant.UNALIGNED
    rules: PerRules = PerRules.BASIC

    @property
    def complete(self) -> bool:
        return bool(self.place)

    def _written(self, value, pos: int) -> str:
        if self.holds:
            value = as_contained(self.kind, value, TEXT)
        writer, lead = BitWriter(self.variant), pos % 8
        writer.bits = [0] * lead
        per._encode(writer, self.kind, value, self.rules)
        return _text(writer.bits[lead:])

    def _read(self, run: Reader, pos: int, end: int) -> tuple[object, int]:
        reader = View(run, pos, end, self.variant)
        value = per._decode(reader, self.kind, self.rules)
        if self.holds:
            rule = per.carrier(self.variant, self.rules)
            value = as_contained(self.kind, finished(self.kind, value, rule), rule)
            value = as_octets(self.kind, value, TEXT)
        return value, reader.pos


@dataclass(eq=False)
class BerLeaf(Leaf):
    """`component` is the one of a SEQUENCE, a SET or a CHOICE that the value is for, whose tags are in its encoding."""

    component: Component | None = None
    strict: bool = False

    def _written(self, value, pos: int) -> str:
        tlv = self.kind.encode(value)
        if self.component is not None:
            tlv = _apply_tag(self.component, tlv)
        return bits_of(encode_tlv(tlv))

    def _read(self, run: Reader, pos: int, end: int) -> tuple[object, int]:
        from .der import require_der

        data, first = run.octets(pos)
        tlv, stop = decode_tlv(data, first)
        after = pos + 8 * (stop - first)
        if after > end:
            raise EcnError(f"{self.name}: its encoding is longer than what it stands in")
        if self.strict:
            require_der(tlv, schema=True)
        if self.component is not None:
            wanted = self.component.outer_tag()
            if wanted is not None and (tlv.tag.cls, tlv.tag.number) != (wanted.cls, wanted.number):
                raise EcnError(f"{self.name}: {tlv.tag} stands where {wanted} is (X.690 8.1.2)")
            tlv = _strip_tag(self.component, tlv)
        strictness = Strictness.DER if self.strict else Strictness.BER
        value = self.kind.decode(tlv, strictness=strictness)
        return finished(self.kind, value, BER) if self.holds else value, after


__all__ = ["PER", "BerLeaf", "Corresponding", "Leaf", "PerLeaf", "holds_octets", "primitive_type"]
