"""The canonical encoding rules: Rec. ITU-T X.690 (02/2021) clause 9, for the encoding object set that X.692 18.2 names
after them. No other part of BCIR writes them.

CER has clause 11 in common with DER, and clause 9 of its own. What is constructed has the indefinite form of the length
(9.1). A string of more than 1000 contents octets is a series of them (9.2). A SET's components stand in one order,
whichever alternative an untagged CHOICE among them has (9.3). And a SET OF is ordered by encodings (11.6) that differ
from those of DER.

`value_of` has DER's rail read an encoding, which holds it to clause 11: it gives that the tree of DER for the one that
it was given, and holds this one to clause 9 on the way. An open type of which no table tells the type has the octets of
its encoding by CER for its value, as in each other rule of BCIR's."""

from __future__ import annotations

from .codec import Strictness
from .der import _STRING_TAGS, der_violations
from .length import encode_length
from .pdv import external_violation
from .schema import (
    DER,
    Carrier,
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
    _each,
    _matches_any,
    _sorted_set_of,
    _strip_tag,
    _with_own_tags,
    _without_own_tags,
    additions_violation,
    choice_parts,
    flat_components,
    has_open_default,
    holds_default,
    opened,
    placed,
    require_components,
    require_items,
    resolve,
    string_octets,
    through,
    typed_value,
    unknown_components,
)
from .tags import Tag, TagClass, Universal, encode_tag
from .tlv import Asn1Error, Tlv, decode_one
from .values import set_of_key, set_of_order_break

#: 9.2: the most contents octets of a string in one primitive encoding, and how many each but the last of a series has.
LONGEST = 1000

_BITS = Tag(TagClass.UNIVERSAL, Universal.BIT_STRING, False)
_OCTETS = Tag(TagClass.UNIVERSAL, Universal.OCTET_STRING, False)


def octets(tlv: Tlv) -> bytes:
    """The encoding of a tree, each length as 9.1 has it."""
    if not tlv.constructed:
        return encode_tag(tlv.tag) + encode_length(len(tlv.content)) + tlv.content
    return encode_tag(tlv.tag) + b"\x80" + b"".join(map(octets, tlv.children)) + b"\0\0"


def _series(number: int, contents: bytes) -> list[Tlv]:
    """The encodings that a longer string is a series of (9.2). Each of a BIT STRING begins with the number of its unused
    bits, and only the last has any (8.6.4)."""
    if number != Universal.BIT_STRING:
        parts = [contents[at : at + LONGEST] for at in range(0, len(contents), LONGEST)]
        return [Tlv(_OCTETS, part) for part in parts]
    step = LONGEST - 1
    parts = [contents[at : at + step] for at in range(1, len(contents), step)]
    unused = [b"\0"] * (len(parts) - 1) + [contents[:1]]
    return [Tlv(_BITS, first + part) for first, part in zip(unused, parts)]


def _in_parts(tlv: Tlv, number: int) -> Tlv:
    """A string as 9.2 has it, `number` being that of its type."""
    if number not in _STRING_TAGS or len(tlv.content) <= LONGEST:
        return tlv
    return Tlv(Tag(tlv.tag.cls, tlv.tag.number, True), b"", _series(number, tlv.content))


def _in_one(tlv: Tlv, number: int) -> Tlv:
    """The string that `_in_parts` made this of, which nothing else is taken for."""
    if number not in _STRING_TAGS:
        return tlv
    contents = tlv.content
    if tlv.constructed:
        parts = [part.content for part in tlv.children]
        if number == Universal.BIT_STRING:
            parts = [part[:1] for part in parts[-1:]] + [part[1:] for part in parts]
        contents = b"".join(parts)
    one = Tlv(Tag(tlv.tag.cls, tlv.tag.number, False), contents)
    made = _in_parts(one, number)
    wanted, there = ([(part.tag, part.content) for part in of.children] for of in (made, tlv))
    if made.constructed != tlv.constructed or wanted != there:
        raise Asn1Error(
            f"{tlv.tag}: a string is one primitive encoding of at most {LONGEST} contents octets, or a series of such, "
            f"each but the last of {LONGEST} (X.690 9.2)",
            tlv.offset,
        )
    return one


def _place(comp: Component) -> tuple[int, int]:
    """Where 9.3 puts a component of a SET: by its tag, an untagged CHOICE by the least one in it. X.691 21 leaves the
    alternatives out that were added; 9.3 does not. An open type without a tag is alone in its SET (X.681 14.2)."""
    return min(((int(tag.cls), tag.number) for tag in comp.expected_tags()), default=(0, 0))


# --- writing -----------------------------------------------------------------------------------------------------------


def tree(kind, value) -> Tlv:
    """The encoding of a value. What it contains is there as `Contained`, and in octets of CER where no type is told."""
    if isinstance(kind, Reference):
        tlv = through("CER", kind, tree, kind.resolved(), value)
    elif isinstance(kind, (Sequence, Set)):
        tlv = Tlv(kind.untagged_tag(), b"", _parts(kind, value))
    elif isinstance(kind, (SequenceOf, SetOf)):
        children = [tree(kind.element, item) for item in require_items(kind, value)]
        if isinstance(kind, SetOf):
            children.sort(key=lambda child: set_of_key(octets(child)))
        tlv = Tlv(kind.untagged_tag(), b"", children)
    elif isinstance(kind, Choice):
        chosen, inner = choice_parts(kind, value)
        alt = kind.named().get(chosen)
        if alt is None:
            raise Asn1Error(f"{kind.name}: {chosen!r} is not an alternative")
        tlv = _apply_tag(alt, tree(alt.type, inner))
    elif isinstance(kind, OpenType):
        known = typed_value(kind, value)
        if known is not None:
            tlv = tree(*known)
        else:
            tlv = decode_one(getattr(value, "given", value))
            hold_lengths(tlv)
            _of_no_type(tlv)
    else:
        tlv = kind.encode(string_octets(kind, value, CER))
        if kind.tags:
            tlv = _without_own_tags(kind, tlv)
        tlv = _in_parts(tlv, kind.universal)
    return _with_own_tags(kind, tlv) if kind.tags else tlv


def _parts(kind, value) -> list[Tlv]:
    """The components of a SEQUENCE or a SET that are written."""
    flat = flat_components(kind.components)
    unknown = unknown_components(flat, require_components(kind, value))
    if unknown:
        raise Asn1Error(f"{kind.name}: unknown component(s) {unknown}")
    value = placed(kind, value, CER)
    violation = additions_violation(kind, value, rule=CER)
    violation = violation or external_violation(kind, value, DER)
    if violation:
        raise Asn1Error(violation)
    parts = []
    for comp in flat:
        if comp.name in value:
            if not holds_default(comp, value[comp.name], CER):
                parts.append(comp)
        elif not (comp.optional or comp.has_default):
            raise Asn1Error(f"{kind.name}: component {comp.name!r} is mandatory")
    if isinstance(kind, Set):
        parts.sort(key=_place)
    return [_apply_tag(comp, tree(comp.type, value[comp.name])) for comp in parts]


# --- reading -----------------------------------------------------------------------------------------------------------


def hold_lengths(tlv: Tlv) -> None:
    """9.1, of an encoding and of all that is in it."""
    waiting = [tlv]
    while waiting:
        one = waiting.pop()
        if one.constructed != one.indefinite or one.non_minimal_length:
            raise Asn1Error(
                f"{one.tag}: a constructed encoding has the indefinite form of the length, and a primitive one the "
                f"fewest octets for it (X.690 9.1)",
                one.offset,
            )
        waiting += one.children


def _of_no_type(tlv: Tlv) -> Tlv:
    """DER's tree of what no type is known for: an addition of a later version, or an open type's value. It is held to
    what its tags say of clauses 9 and 11."""
    plain = _untold(tlv)
    bad = der_violations(plain, schema=True)
    if bad:
        raise Asn1Error(f"{tlv.tag}, of which no type is known: {bad[0]}", bad[0].offset)
    return plain


def _untold(tlv: Tlv) -> Tlv:
    if tlv.tag.is_universal and tlv.tag.number in _STRING_TAGS:
        return _in_one(tlv, tlv.tag.number)
    children = [_untold(child) for child in tlv.children]
    if tlv.tag.number == Universal.SET:
        children = _sorted_set_of(children)  # the type gives those of a SET their order (9.3)
    return Tlv(tlv.tag, tlv.content, children, offset=tlv.offset)


def _plain(kind, tlv: Tlv) -> Tlv:
    """DER's tree of an encoding of `kind`. In the place of an open type's is an OCTET STRING of its octets (`_bare`)."""
    if kind.tags:
        tlv = _without_own_tags(kind, tlv)
    if isinstance(kind, Reference):
        tlv = through("CER", kind, _plain, kind.resolved(), tlv)
    elif isinstance(kind, Primitive):
        tlv = _in_one(tlv, kind.universal)
    elif isinstance(kind, OpenType):
        _of_no_type(tlv)
        tlv = Tlv(_OCTETS, octets(tlv))
    elif isinstance(kind, Choice):
        alt = next((alt for alt in kind.alternatives if _matches_any(tlv, alt)), None)
        tlv = _of_no_type(tlv) if alt is None else _beneath(alt, tlv)
    elif isinstance(kind, (SequenceOf, SetOf)):
        children = [_plain(kind.element, child) for child in tlv.children]
        if isinstance(kind, SetOf):
            at = set_of_order_break(map(octets, tlv.children))
            if at is not None:
                raise Asn1Error(
                    f"{kind.name}: element {at} is before one that comes first (X.690 11.6)",
                    tlv.children[at].offset,
                )
            children = _sorted_set_of(children)
        tlv = Tlv(tlv.tag, tlv.content, children, offset=tlv.offset)
    else:
        tlv = Tlv(tlv.tag, tlv.content, _components(kind, tlv), offset=tlv.offset)
    return _with_own_tags(kind, tlv) if kind.tags else tlv


def _beneath(comp: Component, tlv: Tlv) -> Tlv:
    return _apply_tag(comp, _plain(comp.type, _strip_tag(comp, tlv)))


def _components(kind, tlv: Tlv) -> list[Tlv]:
    """The components of a SEQUENCE or a SET as DER has them. Which of them may be there, DER's rail says."""
    flat, children, at, last = flat_components(kind.components), [], 0, None
    ordered = isinstance(kind, Sequence)
    for child in tlv.children:
        found = next((i for i in range(at, len(flat)) if _matches_any(child, flat[i])), None)
        if found is None:
            children.append(_of_no_type(child))
            continue
        children.append(_beneath(flat[found], child))
        if ordered:
            at = found + 1
            continue
        place = _place(flat[found])
        if last is not None and place < last:
            raise Asn1Error(
                f"{kind.name}: {flat[found].name!r} stands behind a component of a greater tag (X.690 9.3)",
                child.offset,
            )
        last = place
    if not ordered:
        children.sort(key=lambda child: (int(child.tag.cls), child.tag.number))
    return children


def _bare(kind, value):
    """The value that DER's rail read, with the octets themselves in its open types, which `_plain` wrapped."""
    kind = resolve(kind)
    if isinstance(kind, OpenType):
        return decode_one(value).content
    if isinstance(kind, (SequenceOf, SetOf, Choice)):
        return _each(kind, value, _bare)
    if not isinstance(kind, (Sequence, Set)):
        return value
    out, there = dict(value), {}
    for comp in flat_components(kind.components):
        if comp.name in out and out[comp.name] is not comp.default:
            out[comp.name] = _bare(comp.type, out[comp.name])
            if has_open_default(kind, comp):  # which DER's rail could not compare
                there[comp.name] = octets(tree(comp.type, out[comp.name]))
    return opened(kind, out, CER, there)


def value_of(kind, tlv: Tlv):
    """The value of an encoding whose lengths `hold_lengths` has seen, with the octets of CER where it contains another."""
    return _bare(kind, kind.decode(_plain(kind, tlv), strictness=Strictness.DER))


def _of_octets(kind, data: bytes):
    tlv = decode_one(data)
    hold_lengths(tlv)
    return value_of(kind, tlv)


CER = Carrier(
    "CER",
    lambda kind, value: octets(tree(kind, value)),
    _of_octets,
    omits="CER shall not encode it (X.690 11.5)",
)

__all__ = ["CER", "LONGEST", "hold_lengths", "octets", "tree", "value_of"]
