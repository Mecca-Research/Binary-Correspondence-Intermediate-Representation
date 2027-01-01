"""The objects of the built-in encoding object sets: Rec. ITU-T X.692 (02/2021) 18.2.

The seven sets say what X.691 and X.690 say of the ASN.1 type that a structure comes from. Where one of them encodes a
place and all that is beneath it, one operation does so with BCIR's own encoder and decoder of those rules (`per`,
`schema`, `cer`): `PerLeaf`, `BerLeaf`, `CerLeaf`. Where another object encodes a part of what PER has around it, or a
reference leads to one, `PerParts`, `PerChoice` and `PerList` write and read what X.691 says of the constructor alone,
with the same functions, and have the parts from their own operations; so do `PerOpen` for an open type and
`ecn_codec.Containing` for a string, and where components around a place tell a type in it. BER, CER and DER have a length
before all that is in a constructor, and are refused there by name.

Values are those of the rules of text (`schema.TEXT`): an open type's, and a string's that contains a value, are octets
of BER whatever rule the message has. Those that are no encoding of the type that is told are refused, to write and to
read, for what they stand for could not be said in BER; where nothing tells the type they are the message's own.

A structure that no type generated has none to ask. 18.2.3 has a set applied to it all the same, "to specify the
corresponding encodings": `Corresponding` makes the type that its classes are named after. Refused by name, since the
structure does not say it: which item of its enumeration an #ENUMERATED is (PER encodes the index); the order of
alternatives, or of the components of a #SET, whose textual tags are not all different, or one of which is an untagged
#CHOICE; and what class a textual tag has, and whether it is explicit, which only BER, CER and DER ask."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from . import cer, per
from .admit import _Walk
from .codec import NULL, Strictness
from .constraints import Size, ValueRange
from .der import require_der
from .ecn_codec import (
    MISSING,
    Alternatives,
    Concatenation,
    Member,
    OfTold,
    Op,
    Reader,
    Repetition,
    Sized,
    Spot,
    Wanted,
    Whole,
    Writer,
    _within,
    further,
    in_octets,
)
from .ecn_generated import _CLASS_OF, _PDV_UNIVERSAL
from .ecn_notation import EcnError, Range
from .ecn_transforms import bits_of, octets_of
from .layout import layout
from .pdv import _BY_UNIVERSAL
from .per import BitReader, BitWriter, PerRules, PerVariant
from .schema import (
    DER,
    TEXT,
    BoundReached,
    Carrier,
    Choice,
    Component,
    Later,
    OpenType,
    OtherSyntax,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    Way,
    _apply_tag,
    _strip_tag,
    additions_violation,
    as_contained,
    as_octets,
    choice_parts,
    derived,
    finished,
    flat_components,
    hold_later,
    later_octets,
    require_items,
    resolve,
)
from .tags import Universal
from .tlv import Asn1Error, Tlv, decode_tlv, encode_tlv
from .values import value_shown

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


def own_tags(at) -> tuple:
    """The tags of the ASN.1 type that a place is of, or whose values it has by a mapping of fields. The first of them is
    the one that stands before the place in a structure (11.3.4.1 e)."""
    kind = at.kind if at.source is None else at.source
    return () if kind is None else kind.tags


def unknown_tag(tag) -> EcnError:
    """What BER, CER and DER cannot encode: a tag that only a structure has, with its number and without its class."""
    return EcnError(
        f"BER, CER and DER ask for more than the number of the tag {tag.cls}({tag.number}), and no ASN.1 type gave it a "
        f"class here (X.692 18.2.3)"
    )


class Corresponding:
    """The ASN.1 types that structures correspond to which none generated. `found` leads to the place where the set has
    its object; `tags` says whether a textual tag has a meaning for the rules: only the order that its number gives."""

    def __init__(self, found, tags: bool, numbered: bool):
        self.found, self.tags, self.numbered = found, tags, numbered
        #: The types among them that a module of ASN.1 has, by their identity.
        self.given: dict[int, object] = {}
        self._made: dict[int, object] = {}
        self._kept: list = []

    def of(self, node, deep: int = 0):
        """The type of a place, and the number of the tag before it that this type does not have."""
        at, number = self.found(node), None
        while at.element is not None:
            if not own_tags(at.element):
                if not self.tags:
                    raise unknown_tag(at)
                number = at.number if number is None else number
            at = self.found(at.element)
        kind = at.kind if at.kind is not None else self._of(at, deep)
        if at.source is not None and own_tags(at) != kind.tags:
            kind = derived(kind, tags=own_tags(at))
        if at.kind is not None:
            self.given[id(kind)] = kind
        return kind, number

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
        if deep >= MAX_LEVELS:
            raise EcnError(f"a structure is more than {MAX_LEVELS} deep: a bound of BCIR's own")
        called, registry = f"{at.cls}", {}
        self._made[id(at)] = Reference(called, registry)
        self._kept.append(at)
        kind = registry[called] = self._constructed(at, lambda node: self.of(node, deep + 1))
        self._made[id(at)] = kind
        return kind

    def opened(self, at):
        """The type of a constructor whose parts the set may leave to other objects. All that counts of what they are is
        their tags, where these give an order."""
        return at.kind if at.kind is not None else self._constructed(at, self._leading)

    def _constructed(self, at, tell):
        """The type of a constructor, `tell` saying the type of a part and the number of the tag before it."""
        if at.cls.name in ("#SEQUENCE-OF", "#SET-OF"):
            element, _ = tell(at.parts[0].node)
            limits = None if at.size is None else Size(_limited(at.size))
            made = SequenceOf if at.cls.name == "#SEQUENCE-OF" else SetOf
            return made(element, constraint=limits)
        parts, bare = [], False
        for part in at.parts:
            one, node = part.component, part.node
            if one is not None and one.tag is not None and node.element is not None:
                node = node.element  # the ASN.1 component has the tag, and its class as well
            kind, number = tell(node)
            bare |= kind is None
            if one is None:
                one = Component(part.name, None, optional=part.optional is not None)
            # A tag of the text stands before any class, a #CHOICE and an open type too (X.680 31.2.7).
            how = {} if number is None else {"tag": number, "explicit": True}
            if kind is None:
                kind, how["explicit"] = OpenType(), True
            parts.append(replace(one, type=kind, extension=False, group=None, **how))
        if at.cls.name == "#SEQUENCE":
            return Sequence(tuple(parts))
        parts = tuple(self._ordered(at, parts, bare))
        return Set(parts) if at.cls.name == "#SET" else Choice(parts)

    @staticmethod
    def _leading(node):
        """A type with the universal tag of what the names of a place lead to, one without any for an open type or a
        #CHOICE, or None for a class that no type has, and the number of the tag before it."""
        way, name = Way(), ""
        while node is not None and way.on(node.cls):
            if node.element is not None:
                if own_tags(node.element):
                    return node.element.kind or node.element.source, None
                return primitive_type("#NULL"), node.number  # any type that a tag can stand before
            if node.kind is not None:
                return node.kind, None
            name = node.cls.name if node.cls.builtin else ""
            if name in ("#SEQUENCE", "#SEQUENCE-OF"):
                return Sequence(()), None
            if name in ("#SET", "#SET-OF"):
                return Set(()), None
            if name in _UNIVERSAL or name == "#EXTERNAL":
                return primitive_type(name), None
            node = node.beneath() if node.parts is None else None
        return OpenType() if name in ("#ALTERNATIVES", "#CHOICE", "#OPEN-TYPE") else None, None

    def _ordered(self, at, parts, bare: bool) -> list:
        """The parts with the tags by which X.691 21 and 23.2 order them. Where the text has none, and those of the
        classes are not all different or a class has none, a type with such parts has automatic ones: they number the
        parts as they stand (X.680 25.7, 29.5)."""
        tags = [part.outer_tag() for part in parts]
        known = [(tag.cls, tag.number) for tag in tags if tag is not None]
        twice = len(set(known)) < len(known)
        if self.tags and (bare or twice) and all(part.tag is None for part in parts):
            return [replace(part, tag=i, explicit=True) for i, part in enumerate(parts)]
        if None in tags or twice:
            raise EcnError(
                f"the order of the parts of {at.cls} is that of their tags, and they have not each one of its own "
                f"(X.692 18.2.3, X.691 21, 23.2)"
            )
        return parts


# --- operations -----------------------------------------------------------------------------------------------------------


class _Bounds(_Walk):
    """What holds a value to the bounds of classes, and passes over the types `given`: whether a value of one of them is
    outside a constraint that its rules do not see is no more asked here than where the type is encoded by itself."""

    def __init__(self, given: dict[int, object]):
        super().__init__(DER)
        self.given = given

    def check(self, kind, value, path: str, around) -> None:
        if id(kind) not in self.given:
            super().check(kind, value, path, around)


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
    #: Where its bounds are those of classes, to which nothing but this holds a value where the rules do not see them, the
    #: types in it that ASN.1 has given, by their identity.
    bounded: dict[int, object] | None = None

    @property
    def carries(self) -> bool:
        return self._empty() is MISSING

    def _empty(self):
        """The value that nobody has to give: that of a null, and a structure's before its parts have theirs."""
        if isinstance(self.kind, (Sequence, Set)):
            return {}
        null = isinstance(self.kind, Primitive) and self.kind.universal == Universal.NULL
        return NULL if null else MISSING

    def beneath(self, i: int) -> tuple[Op, ...]:
        return self.opened.beneath(i)

    def alike(self, other: Op) -> bool:
        """What a type is called says nothing to a built-in set."""
        return type(other) is type(self)

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        if value is MISSING:
            value = self._empty()
        if self.opened is not None:
            return self.opened.encode(run, value, pos, way, spot)
        bits = self._written(value, pos)
        self._hold(value)
        return bits

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        if self.opened is not None:
            return self.opened.decode(run, pos, end, way, spot)
        value, after = self._read(run, pos, end)
        self._hold(value)
        return value, after

    def _hold(self, value) -> None:
        """A value to the bounds of its classes."""
        if self.bounded is not None:
            walk = _Bounds(self.bounded)
            walk.check(self.kind, value, "", None)
            if walk.out:
                raise EcnError(f"{self.name}: {walk.out[0][0].removeprefix('<root>: ')}")

    def takes(self, value) -> None:
        if self.opened is None:
            self._written(value, 0)
            self._hold(value)

    def _given(self, value):
        """A value for an encoder, with what it contains as `Contained`."""
        value = _contained(self.name, self.kind, value, TEXT)
        in_octets(self.name, as_octets, self.kind, value, TEXT)
        return value

    def _shown(self, value, rule: Carrier):
        """A value that a decoder of `rule` gave, a whole message, with the octets of BER in it."""
        value = _contained(self.name, self.kind, finished(self.kind, value, rule), rule)
        return in_octets(self.name, as_octets, self.kind, value, TEXT)

    def same(self, given, read) -> bool:
        """Two values are one exactly when their DER is one."""
        if given is MISSING:
            given = self._empty()
        if self.opened is not None:
            return self.opened.same(given, read)
        try:
            return DER.encode(self.kind, given) == DER.encode(self.kind, read)
        except OtherSyntax:  # what a later version added is written in the syntax that it came in
            return self._written(given, 0) == self._written(read, 0)


class _Unreadable(Exception):
    """What a value has in it is no encoding of what the type says is there: the type's name, and the refusal."""


def _strictly(rule: Carrier | None) -> Carrier | None:
    """`rule`, whose refusal of what is contained nobody takes for another way to have it. A rule whose encodings are
    whole octets has such in a bit string too (X.682 11.4, X.691 11.1.4): bits that are none are no encoding, as any
    others that it does not read."""
    if rule is None:
        return None

    def strictly(read):
        def decode(kind, given):
            try:
                return read(kind, given)
            except Asn1Error as error:
                raise _Unreadable(getattr(kind, "name", kind), error) from None

        return None if read is None else decode

    def in_octets(kind, given):
        if given.unused:
            raise Asn1Error(
                f"{given.bit_length} bits are no whole octets, which an encoding by {rule.name} has"
            )
        return rule.decode(kind, bytes(given.octets))

    bits = rule.decode_bits
    if bits is None and rule.read is None:
        bits = in_octets
    return rule._replace(
        decode=strictly(rule.decode), decode_bits=strictly(bits), contents=_strictly(rule.contents)
    )


def _contained(name: str, kind, value, rule: Carrier):
    """`value` with what it contains as `Contained`, which it has in the octets of `rule`. The octets of an open type stay
    where nothing tells the type: they are those of the message's own rule, to read and to write."""
    try:
        return as_contained(kind, value, _strictly(rule))
    except _Unreadable as unreadable:
        of, error = unreadable.args
        if isinstance(error, BoundReached):
            raise error from None
        raise EcnError(
            f"{name}: what it contains is no encoding by {rule.name} of {of}: {error}"
        ) from None


class View(BitReader):
    """The bits of a message between two positions, for a decoder of PER. Its positions are those of the message, which
    count from the alignment point."""

    __slots__ = ("_run",)

    def __init__(self, run: Reader, pos: int, end: int, variant: PerVariant):
        super().__init__(b"", variant, end)
        self.pos, self._run = pos, run

    def get_bit(self) -> int:
        return self.get_bits(1)

    def _between(self, start: int, end: int) -> int:
        return int(self._run.bits(start, end) or "0", 2)


def _text(bits: list[int]) -> str:
    return bytes(bits).translate(per._DIGITS).decode("ascii")


def _filled(variant: PerVariant) -> int:
    """How many bits a complete encoding within a bit string is a multiple of."""
    return 8 if variant is PerVariant.ALIGNED else 1


@dataclass(eq=False)
class PerLeaf(Leaf):
    variant: PerVariant = PerVariant.UNALIGNED
    rules: PerRules = PerRules.BASIC

    @property
    def complete(self) -> int:
        return _filled(self.variant) if self.place else 0

    def sized(self, parts: list[Sized]) -> Sized:
        bits = layout(self.kind, "uper" if self.variant is PerVariant.UNALIGNED else "aper")
        return Sized(bits.min_bits if bits.min_bits == bits.max_bits else None)

    def _written(self, value, pos: int) -> str:
        if self.holds:
            value = self._given(value)
        writer, lead = BitWriter(self.variant), pos % 8
        writer.bits = [0] * lead
        per._encode(writer, self.kind, value, self.rules)
        return _text(writer.bits[lead:])

    def _read(self, run: Reader, pos: int, end: int) -> tuple[object, int]:
        reader = View(run, pos, end, self.variant)
        value = per._decode(reader, self.kind, self.rules)
        if self.holds:
            value = self._shown(value, per.carrier(self.variant, self.rules))
        return value, reader.pos


@dataclass(eq=False)
class BerLeaf(Leaf):
    """BER and DER. `component` is the one of a SEQUENCE, a SET or a CHOICE that the value is for, whose tags are in its
    encoding."""

    component: Component | None = None
    strict: bool = False

    def _written(self, value, pos: int) -> str:
        tlv = self._tree(value)
        if self.component is not None:
            tlv = _apply_tag(self.component, tlv)
        return bits_of(self._octets(tlv))

    def _read(self, run: Reader, pos: int, end: int) -> tuple[object, int]:
        data, first = run.octets(pos)
        tlv, stop = decode_tlv(data, first)
        after = pos + 8 * (stop - first)
        if after > end:
            raise EcnError(f"{self.name}: its encoding is longer than what it stands in")
        if self.component is not None:
            wanted = self.component.outer_tag()
            if wanted is not None and (tlv.tag.cls, tlv.tag.number) != (wanted.cls, wanted.number):
                raise EcnError(f"{self.name}: {tlv.tag} stands where {wanted} is (X.690 8.1.2)")
        return self._value(tlv), after

    def _bare(self, tlv: Tlv) -> Tlv:
        return tlv if self.component is None else _strip_tag(self.component, tlv)

    def _tree(self, value) -> Tlv:
        return self.kind.encode(value)

    def _octets(self, tlv: Tlv) -> bytes:
        return encode_tlv(tlv)

    def _value(self, tlv: Tlv):
        if self.strict:
            require_der(tlv, schema=True)
        strictness = Strictness.DER if self.strict else Strictness.BER
        return self.kind.decode(self._bare(tlv), strictness=strictness)


@dataclass(eq=False)
class CerLeaf(BerLeaf):
    def _tree(self, value) -> Tlv:
        return cer.tree(self.kind, self._given(value))

    def _octets(self, tlv: Tlv) -> bytes:
        return cer.octets(tlv)

    def _value(self, tlv: Tlv):
        cer.hold_lengths(tlv)
        value = cer.value_of(self.kind, self._bare(tlv))
        return self._shown(value, cer.CER) if self.holds else value


# --- the constructors of PER, part by part ------------------------------------------------------------------------------


def _coded(variant: PerVariant, pos: int, fn, *args) -> str:
    """The bits that `fn(writer, *args)` writes from the position `pos` on."""
    writer, lead = BitWriter(variant), pos % 8
    writer.bits = [0] * lead
    fn(writer, *args)
    return _text(writer.bits[lead:])


def _enclosed(writer: BitWriter, octets: bytes) -> None:
    """An open type: the octets of a complete encoding, their number before them (X.691 11.2)."""

    def emit(start: int, stop: int) -> None:  # behind the number, which ends on an octet
        writer.put_octets(octets[start:stop])

    per._encode_length_and_payload(writer, len(octets), 0, None, emit)


def _from_enclosed(reader: BitReader) -> str:
    """The bits of the encoding in an open type."""
    chunks: list[bytes] = []

    def consume(count: int) -> None:
        chunks.append(reader.get_octets(count))

    per._decode_length_and_payload(reader, 0, None, consume)
    return bits_of(b"".join(chunks))


@dataclass(eq=False)
class Addition:
    """An extension addition: the parts that it has, one or those of a version bracket, and the encoding that stands in
    an open type for it (X.691 19.9)."""

    parts: tuple[int, ...]
    whole: Whole
    bracket: bool = False


class _Opened:
    """What the constructors of PER have in common where another object encodes a part, or a reference leads to one."""

    @property
    def complete(self) -> int:
        return _filled(self.variant)

    def _put_enclosed(self, run: Writer, whole: Whole, value, pos: int) -> str:
        return _coded(self.variant, pos, _enclosed, octets_of(run.complete(whole, value)))

    def _take_enclosed(self, run: Reader, whole: Whole, bits: str, name: str):
        value, used = run.complete(whole, bits)
        if used < len(bits):
            raise EcnError(
                f"{name}: {(len(bits) - used) // 8} octets stand behind it in its open type (X.691 11.2)"
            )
        return value


@dataclass(eq=False)
class PerOpen(_Opened, OfTold, Op):
    """X.691 11.2: an open type, `types` having the complete encoding of each type that stands in it."""

    kind: object = None
    types: dict[tuple[int, tuple], object] = field(default_factory=dict)
    variant: PerVariant = PerVariant.UNALIGNED

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        whole, inner = self._given(value)
        if whole is None:
            return _coded(self.variant, pos, _enclosed, inner)
        return self._put_enclosed(run, whole, inner, pos)

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        reader = View(run, pos, end, self.variant)
        bits = _from_enclosed(reader)

        def read(whole: Whole):
            return self._take_enclosed(run, whole, bits, self.name)

        return self._unread(read, lambda: octets_of(bits)), reader.pos


#: The rule of this rail's values where a DEFAULT may not be written.
_CANONICAL = TEXT._replace(omits="CANONICAL-PER omits it (X.691 19.5)", tlv=False)


@dataclass(eq=False)
class _Sent:
    """The octets by BER of the component `name` of `values`, taken only when they are compared with others."""

    kind: object
    values: dict
    name: str

    def __eq__(self, octets) -> bool:
        return TEXT.encode(self.kind, self.values[self.name]) == octets


@dataclass(eq=False)
class PerParts(_Opened, Concatenation):
    """X.691 19 and 21: `root` are the parts of the extension root in the order of their encodings. The bitmap has a bit
    for each that is `mapped`."""

    kind: object = None
    variant: PerVariant = PerVariant.UNALIGNED
    rules: PerRules = PerRules.BASIC
    root: tuple[int, ...] = ()
    additions: tuple[Addition, ...] = ()

    def _sequence(self) -> list[tuple[int, Member]]:
        return [(i, self.members[i]) for i in self.root]

    @property
    def _mapped(self) -> list[int]:
        return [i for i in self.root if self.members[i].mapped]

    def sized(self, parts: list[Sized]) -> Sized:
        return Sized() if self.kind.extensible or self._mapped else super().sized(parts)

    def _supplied(self, i: int, value: dict) -> bool:
        """X.691 19.5: whether an optional component is written. BASIC-PER writes a composite one at its DEFAULT."""
        member, comp = self.members[i], self.members[i].component
        if member.name not in value:
            return False
        if comp is None or (self.rules is PerRules.BASIC and per._is_composite(comp.type)):
            return True
        return not member.is_default(value[member.name])

    def _of_a_version(self, value: dict) -> dict:
        """The value without the additions that some version cannot have there: those with a mandatory one lacking beside
        them in their bracket, or before them in a SEQUENCE (X.680 25.13, 25.15). They are at their DEFAULT."""
        lacking, out = False, value
        for one in self.additions:
            parts = [self.members[i].component for i in one.parts]
            there = [comp.optional or comp.has_default or comp.name in value for comp in parts]
            missing = not all(there)
            if lacking or missing:
                names = {comp.name for comp in parts}
                out = {name: held for name, held in out.items() if name not in names}
            lacking |= missing and isinstance(self.kind, Sequence)
        return out

    def _all(self, way: Wanted, run: Writer, value: dict, at: int) -> str:
        violation = additions_violation(self.kind, value, rule=TEXT)
        if violation:
            raise EcnError(f"{self.name}: {violation}")
        value = self._of_a_version(value)
        later = [any(self._supplied(i, value) for i in one.parts) for one in self.additions]
        sent = {i: self._supplied(i, value) for i in self._mapped}
        out = "1" if any(later) else "0" if self.kind.extensible else ""
        out += _coded(self.variant, at + len(out), per._encode_presence, list(sent.values()))
        for i in self.root:
            member = self.members[i]
            given = value.get(member.name, MISSING)
            if sent.get(i, True):
                out += self._member(run, member, given, at + len(out), further(way, i))
            else:
                self._gone(run, member)
            self._now(run, member, given)
        if any(later):
            out += _coded(self.variant, at + len(out), per._encode_additions_present, later)
        for one, there in zip(self.additions, later):
            members = [self.members[i] for i in one.parts]
            part = {member.name: value[member.name] for member in members if member.name in value}
            if there:
                given = part if one.bracket else part[members[0].name]
                out += self._put_enclosed(run, one.whole, given, at + len(out))
            for member in members:
                self._now(run, member, part.get(member.name, MISSING))
        return out

    def _members_of(self, way: Wanted, run: Reader, at: int, end: int) -> tuple[dict, int, bool]:
        reader = View(run, at, end, self.variant)
        extended = self.kind.extensible and reader.get_bit()
        mapped, found = self._mapped, {}
        there = dict(zip(mapped, per._decode_presence(reader, len(mapped), self.name)))
        at = reader.pos
        for i in self.root:
            member = self.members[i]
            if there.get(i, True):
                found[i], at = self._read(run, member, at, end, further(way, i))
                self._not_default(member, found[i], there.get(i, False))
            else:
                self._gone(run, member)
            self._now(run, member, found.get(i, MISSING))
        later = False
        if extended:
            reader.pos = at
            later = self._read_additions(run, reader, found)
            at = reader.pos
        return found, at, later

    def _finished(self, out: dict, later: bool) -> dict:
        out = super()._finished(out, later)
        violation = additions_violation(self.kind, out, later, TEXT)
        if violation:
            raise EcnError(f"{self.name}: {violation}")
        return out

    def _not_default(self, member: Member, value, told: bool) -> None:
        """X.691 19.5. One with an open type whose type is not told yet is asked once more by `_sent`."""
        if told and self.rules is PerRules.CANONICAL and member.is_default(value):
            raise EcnError(f"{member.op.name}: its DEFAULT is written (X.691 19.5)")

    def _sent(self, out: dict) -> tuple:
        """X.691 19.5, of what was read where a DEFAULT may stand."""
        if self.rules is not PerRules.CANONICAL:
            return (TEXT,)
        there = {
            one.name: _Sent(one.component.type, out, one.name)
            for one in self.members
            if one.has_default and out[one.name] is not one.component.default
        }
        return _CANONICAL, there

    def _read_additions(self, run: Reader, reader: View, found: dict) -> bool:
        """X.691 19.7 to 19.9: the additions there are, into `found`; whether one of a later version was there."""
        flags = per._decode_additions_present(reader)
        canonical = self.rules is PerRules.CANONICAL
        if canonical and not any(flags):
            raise EcnError(
                f"{self.name}: the extension bit is set, and no addition is there (X.691 19.6)"
            )
        for number, flag in enumerate(flags):
            bits = _from_enclosed(reader) if flag else None
            if number >= len(self.additions):
                continue
            one = self.additions[number]
            if flag:
                value = self._take_enclosed(run, one.whole, bits, self.name)
                self._into(found, one, value)
            for i in one.parts:
                self._now(run, self.members[i], found.get(i, MISSING))
        return any(flags[len(self.additions) :])

    def _into(self, found: dict, one: Addition, value) -> None:
        """What an extension addition has, into the values by the numbers of their components."""
        if not one.bracket:
            found[one.parts[0]] = value
            self._not_default(self.members[one.parts[0]], value, True)
            return
        for i in one.parts:
            if self.members[i].name in value:
                found[i] = value[self.members[i].name]
        lacking = all(i not in found or self.members[i].is_default(found[i]) for i in one.parts)
        if self.rules is PerRules.CANONICAL and lacking:
            raise EcnError(
                f"{self.name}: a version bracket without a component is there (X.691 19.5, 19.9)"
            )


@dataclass(eq=False)
class PerChoice(_Opened, Alternatives):
    """X.691 23: the alternatives of the `root` in the order of their numbers, and those that were added, each with the
    encoding that stands in an open type."""

    kind: object = None
    variant: PerVariant = PerVariant.UNALIGNED
    rules: PerRules = PerRules.BASIC
    root: tuple[int, ...] = ()
    additions: tuple[Addition, ...] = ()

    @property
    def syntax(self) -> str:
        return per.carrier(self.variant, self.rules).name

    def sized(self, parts: list[Sized]) -> Sized:
        """The index before the alternative is a bit field where nothing is aligned (X.691 11.5.7)."""
        index, (bits, bare) = (len(self.root) - 1).bit_length(), super().sized(parts)
        if self.kind.extensible or self.variant is not PerVariant.UNALIGNED or bits is None:
            return Sized(None, bare and not index and not self.kind.extensible)
        return Sized(index + bits, bare and not index)

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        name, inner = choice_parts(self, value)
        if isinstance(name, Later):  # an alternative that this version has no type for
            hold_later(self.kind, name, self.syntax, int, range(len(self.additions)))
            octets = per._held_open(self.kind, later_octets(self.kind, inner))
            out = self._numbered(name.key, at)
            return out + _coded(self.variant, at + len(out), _enclosed, octets)
        i, inner = self._chosen_of(value)
        out = ""
        if i in self.root:
            out = "0" if self.kind.extensible else ""
            most = len(self.root) - 1
            if most:
                index = self.root.index(i)
                out += _coded(self.variant, at + len(out), per._encode_constrained, index, 0, most)
            op = self.members[i].op
            return out + _within(
                self, run, way, spot, self._chosen, run, op, inner, at + len(out), i
            )
        number = next(n for n, one in enumerate(self.additions) if one.parts == (i,))
        out = self._numbered(number, at)
        return out + self._put_enclosed(run, self.additions[number].whole, inner, at + len(out))

    def _numbered(self, number: int, at: int) -> str:
        """The bits before the open type of an addition, `number` being its own among them (X.691 23.8)."""
        return "1" + _coded(self.variant, at + 1, per._encode_normally_small, number)

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        reader = View(run, at, end, self.variant)
        if self.kind.extensible and reader.get_bit():
            number = per._decode_normally_small(reader)
            bits = _from_enclosed(reader)
            if number >= len(self.additions):
                octets = per._held_open(self.kind, octets_of(bits))
                return (Later(self.syntax, number), octets), reader.pos
            one = self.additions[number]
            value = self._take_enclosed(run, one.whole, bits, self.name)
            return (self.members[one.parts[0]].name, value), reader.pos
        index, most = 0, len(self.root) - 1
        if most:
            index = per._decode_constrained(reader, 0, most)
        i = self.root[index]
        member = self.members[i]
        value, after = _within(self, run, way, spot, self._read, run, member.op, reader.pos, end, i)
        return (member.name, value), after

    def same(self, given, read) -> bool:
        later = isinstance(read[0], Later)
        return choice_parts(self, given) == read if later else super().same(given, read)


@dataclass(eq=False)
class PerList(_Opened, Repetition):
    """X.691 20: the number of the elements before them, unless the type fixes it. Nothing refers to what is in one: only
    a flag may, and it ends the list that it is in (17.2.5, 22.7.2.7)."""

    kind: object = None
    variant: PerVariant = PerVariant.UNALIGNED
    rules: PerRules = PerRules.BASIC

    def sized(self, parts: list[Sized]) -> Sized:
        """X.691 20.5: nothing stands before the elements where their number is fixed, and less than 65,536: a greater one is
        no bound of a length (11.9.4.1)."""
        (each, bare), (low, high, extensible) = parts[0], per._size_bounds(self.kind)
        if low != high or extensible:
            return Sized()
        return Sized(None if each is None else low * each, bare and low > 0)

    def _parts(self, way: Wanted, run: Writer, value, at: int, spot: Spot) -> str:
        items = require_items(self, value)
        lower, upper, extensible = per._size_bounds(self.kind)
        base = at - at % 8

        def emit(writer: BitWriter, start: int, stop: int) -> None:
            for item in items[start:stop]:
                bits = run.element(self.op, item, base + len(writer.bits))
                writer.bits.extend(map(int, bits))

        def fill(writer: BitWriter) -> None:
            low, high = lower, upper
            if per._size_extension_bit(writer, self.kind, len(items), extensible):
                low, high = 0, None
            per._encode_length_and_payload(
                writer, len(items), low, high, lambda start, stop: emit(writer, start, stop)
            )

        return _coded(self.variant, at, fill)

    def _parts_of(
        self, way: Wanted, run: Reader, at: int, end: int, last: int | None
    ) -> tuple[object, int]:
        reader, out = View(run, at, end, self.variant), []
        lower, upper, extensible = per._size_bounds(self.kind)
        extended = bool(extensible and reader.get_bit())
        if extended:
            lower, upper = 0, None

        def consume(count: int) -> None:
            for _ in range(count):
                value, reader.pos = run.element(self.op, reader.pos, end)
                out.append(value)

        per._decode_length_and_payload(reader, lower, upper, consume)
        per._size_verdict(self.kind, len(out), extended, "component(s)")
        return out, reader.pos


__all__ = [
    "PER",
    "Addition",
    "BerLeaf",
    "CerLeaf",
    "Corresponding",
    "Leaf",
    "PerChoice",
    "PerLeaf",
    "PerList",
    "PerOpen",
    "PerParts",
    "holds_octets",
    "primitive_type",
]
