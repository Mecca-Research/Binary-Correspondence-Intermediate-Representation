"""Values of one structure for those of another: Rec. ITU-T X.692 (02/2021) 17.4 and clause 19.

An object by `USE #Target MAPPING ... WITH ...` encodes a value of its class, the source, as the value of the target that
the mapping has for it. `mapped` makes of the text of such an object the place of the target and a pair of functions,
`there` from the source to the target and `back`; `Mapping` is the operation that has them around the one for the target.

A value that is mapped to nothing cannot be encoded, and a target's value that nothing is mapped to is no encoding: both
are refused (17.4.7, 19.1.6). So is a value on either side that is none of its class, whose bounds, size and characters
the mapping holds. Two values that would have one encoding are an error of the specification wherever the text itself
says them (19.1.6, NOTE 2)."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import takewhile

from .codec import NULL, Oid
from .constraints import _per_seen
from .ecn_builtin import own_tags
from .ecn_codec import (
    MISSING,
    Op,
    Others,
    Reader,
    Shown,
    Spot,
    Wanted,
    Wrapped,
    Writer,
    bits_text,
    bitstring,
)
from .ecn_defined import read
from .ecn_notation import Atom, Cursor, EcnError, Group, definitive_identifier, write_items
from .ecn_spec import Mapped, _untagged, constructed
from .ecn_structure import BUILT, Node, Part
from .ecn_transforms import Kind, Source, Transform, bits_of, chain, octets_of
from .schema import (
    Component,
    OpenType,
    Primitive,
    Way,
    choice_parts,
    require_components,
    require_items,
    resolve,
    unknown_components,
)
from .tags import Universal
from .values import BitString, real_key, text_violation, value_shown

#: How many alternatives and components may stand within one another in the order of values: a bound of BCIR's own.
MAX_NESTED = 64


# --- places and their values ----------------------------------------------------------------------------------------


def _down(node: Node | None) -> Iterator[Node]:
    """A place, and one after the other those that its tags stand before and its names lead to."""
    way = Way()
    while node is not None:
        yield node
        if node.element is not None:
            node = node.element
        elif way.on(node.cls):
            node = node.beneath()
        else:
            raise EcnError(f"{node.cls} is defined by names alone, without an end (X.692 16.1)")


def ended(node: Node) -> Node:
    """The place with the last class that its names lead to: its bounds, its size and its characters are there."""
    *_, end = _down(node)
    return end


def numbers_of(end: Node) -> frozenset[int] | None:
    """The numbers of an enumeration, None for any other integer."""
    if isinstance(end.kind, Primitive) and end.kind.universal == Universal.ENUMERATED:
        return frozenset(number for _, number in end.kind.enum_items())
    return None


@dataclass(frozen=True)
class Characters:
    """The characters that a class has: those of its ASN.1 type, whose tag number is `universal`, or any where it has no
    type; and of these the `letters` of its effective alphabet, or all."""

    universal: int | None
    letters: frozenset[str] | None

    @classmethod
    def of(cls, end: Node) -> Characters:
        letters = None if end.alphabet is None else frozenset(end.alphabet)
        return cls(end.kind.universal if isinstance(end.kind, Primitive) else None, letters)

    def problem(self, text: str) -> str | None:
        """What is wrong with a text."""
        problem = None if self.universal is None else text_violation(self.universal, text)
        if problem is None and self.letters is not None and not self.letters.issuperset(text):
            wrong = next(c for c in text if c not in self.letters)
            problem = f"{wrong!a} is no character of its class"
        return problem


#: What a value of each category is here, and how many bits, octets or characters it has.
_VALUES = {
    "integer": (int, None),
    "boolean": (bool, None),
    "bitstring": (BitString, lambda value: value.bit_length),
    "octetstring": ((bytes, bytearray), len),
    "characterstring": (str, len),
    "null": (type(NULL), None),
    "objectidentifier": (tuple, None),
    "real": ((float, Decimal), None),
    "repetition": ((list, tuple), len),
    "time": (str, None),
}
#: The categories whose values transforms take and give (19.4.5).
_TRANSFORMED = ("bitstring", "boolean", "characterstring", "integer", "octetstring")


class Limits:
    """What a value has to be for a place: one of its category, within the bounds, the size and the characters that its
    class has."""

    def __init__(self, node: Node):
        end = ended(node)
        self.category = end.cls.category()
        self.low = self.high = None
        self.numbers, self.characters = numbers_of(end), Characters.of(end)
        limits = end.bounds if self.category == "integer" else end.size
        if limits is not None:
            self.low, self.high = limits.low, limits.high
        #: What tells these limits from others.
        self.all = self.category, self.numbers or (self.low, self.high)
        if self.category == "characterstring":
            self.all += (self.characters,)

    def hold(self, value) -> None:
        wanted, size = _VALUES.get(self.category, (object, None))
        if not isinstance(value, wanted) or (isinstance(value, bool) and wanted is int):
            raise EcnError(
                f"a value of the category {self.category} is needed, and {type(value).__name__} is given"
            )
        number = value if self.category == "integer" else None if size is None else size(value)
        if number is None:
            return
        if (self.low is not None and number < self.low) or (
            self.high is not None and number > self.high
        ):
            what = value_shown(value) if size is None else f"a size of {number}"
            raise EcnError(f"{what} is outside the bounds of its class")
        if self.numbers is not None and number not in self.numbers:
            raise EcnError(f"{value_shown(number)} is no value of its type")
        problem = self.characters.problem(value) if self.category == "characterstring" else None
        if problem:
            raise EcnError(problem)


def _key(value):
    """What tells a value from others: its type as well, as TRUE is 1 for a table, and of a REAL what it stands for."""
    if isinstance(value, (float, Decimal)):
        return "real", real_key(value)
    if isinstance(value, bytearray):
        value = bytes(value)
    return type(value), value


# --- the operation --------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class Mapping(Wrapped, Op):
    """17.4: in the place of a value that of another structure which `values` has for it, by `op`. Whatever tells the
    end or the presence of the place tells it of that structure, and is told the value that was mapped."""

    op: Op | None = None
    values: object = None
    #: What stands for a value that nobody gives, as a null and a structure need none.
    empty: object = MISSING

    @property
    def carries(self) -> bool:
        return self.empty is MISSING

    def _asked(self, fn, value):
        try:
            return fn(value)
        except EcnError as error:
            raise EcnError(f"{self.name}: {error}") from None

    def _there(self, value):
        return self._asked(self.values.there, self.empty if value is MISSING else value)

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        return self.op.encode(run, self._there(value), pos, (), spot)

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        value, after = self.op.decode(run, pos, end, (), spot)
        return self._asked(self.values.back, value), after

    def same(self, given, read) -> bool:
        return self.op.same(self._there(given), self._there(read))

    def takes(self, value) -> None:
        self.op.takes(self._there(value))

    def shows(self) -> Shown | None:
        """17.4.8."""
        return self.op.shows()

    def beneath(self, i: int) -> tuple[Op, ...]:
        raise EcnError(
            f"{self.name}: a reference leads into it, where the values of another structure stand (X.692 17.4)"
        )


# --- tags (19.1.3 to 19.1.5) ----------------------------------------------------------------------------------------


def _tags(node: Node) -> list[int | None]:
    """The numbers of the tags that a place begins with."""
    return [at.number for at in _down(node) if at.element is not None]


def numbered(node: Node, numbers: list[int | None], what: str) -> Node:
    """The place of a target with the tags that it begins with: the first of them get the numbers of the source's, and
    each other one has a number of its own."""
    steps, given = [], list(numbers)
    for at in _down(node):
        number = given.pop(0) if given and at.element is not None else None
        if None not in (number, at.number) and number != at.number:
            raise EcnError(
                f"{what} has the tag number {at.number}, and what is mapped to it has {number} (X.692 19.1.3, 19.3.10)"
            )
        steps.append((at, at.number if number is None else number))
        if at.element is not None and steps[-1][1] is None:
            raise EcnError(
                f"{what} begins with a tag that has no number, and nothing is mapped to it "
                f"(X.692 19.1.4, 19.3.11, 19.5.14, 19.6.4)"
            )
    if given:
        raise EcnError(
            f"{what} begins with no tag, and what is mapped to it has one (X.692 19.1.3, 19.3.10)"
        )
    made = None
    for at, number in reversed(steps):
        if at.element is not None:
            if made is not None or number != at.number:
                made = Node(at.cls, number=number, element=made or at.element, kind=at.kind)
        elif made is not None:
            made, lower = at.at(at.cls), made
            made._next = lower
    return made or node


# --- values that the text says (19.2) -------------------------------------------------------------------------------

#: Table 5: for each category the lexical items that a value of it begins with; `{` is a group in braces.
_SAID = {
    "bitstring": ("bstring", "hstring"),
    "boolean": ("word",),
    "characterstring": ("cstring", "{"),
    "integer": ("number",),
    "null": ("word",),
    "objectidentifier": ("{",),
    "octetstring": ("bstring", "hstring"),
    "real": ("number", "realnumber", "word", "{"),
    "time": ("cstring",),
}
#: The ASN.1 types of the categories whose classes are all of one.
_TYPES = {
    "bitstring": "BIT STRING",
    "boolean": "BOOLEAN",
    "integer": "INTEGER",
    "null": "NULL",
    "octetstring": "OCTET STRING",
    "real": "REAL",
}


def _named_after(node: Node) -> str:
    """The first built-in class that a place is of, behind its tags."""
    return next(at.cls.name for at in _down(node) if at.cls.builtin and at.element is None)


def _type_of(node: Node, category: str) -> str:
    """The ASN.1 type whose value notation a class has (19.2.2): that of its category, or the one that a string or a time
    is named after. The characters of #CHARS itself are those of a UTF8String."""
    if category in _TYPES:
        return _TYPES[category]
    name = _named_after(node)
    return {"#CHARS": "UTF8String"}.get(name, name[1:])


def _told(said: tuple, node: Node) -> list:
    """The values that some texts say of a class, by the front end of ASN.1: each is the DEFAULT of a component."""
    from ..frontends.asn1 import Asn1SemanticError, Asn1SyntaxError, compile_module

    category = ended(node).cls.category()
    if category not in _SAID:
        raise EcnError(f"{node.cls} is of a category without a value notation here (X.692 19.2.4)")
    for one in said:
        first = one[1:] if one[0] == Atom("punct", "-") else one
        if len(first) != 1 or not any(
            (first[0].open if isinstance(first[0], Group) else first[0].kind) == kind
            for kind in _SAID[category]
        ):
            raise EcnError(f"{write_items(one)} is no value of {node.cls} (X.692 19.2.4)")
    if category == "objectidentifier":
        if any(at.cls is BUILT["#RELATIVE-OID"] for at in _down(node)):
            raise EcnError(
                f"{node.cls} has relative object identifiers, and the form for its values is that of whole ones "
                f"(X.692 19.2.4)"
            )
        return [Oid(definitive_identifier(Cursor(one))) for one in said]
    kind = _type_of(node, category)
    parts = ", ".join(f"v{i} {kind} DEFAULT {write_items(one)}" for i, one in enumerate(said))
    try:
        made = compile_module(
            f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN V ::= SEQUENCE {{ {parts} }} END"
        )
    except (Asn1SyntaxError, Asn1SemanticError) as error:
        raise EcnError(f"{error} (X.692 19.2.4)") from None
    return [one.default for one in made.module.types["V"].components]


class _Listed:
    """19.2: each value that is mapped with its own."""

    def __init__(self, ones: list, others: list, source: Node, target: Node):
        self.limits, ends = Limits(source), Limits(target)
        self.forward, self.backward = {}, {}
        for one, other in zip(ones, others):
            ends.hold(other)  # 19.2.7
            for table, key, value in ((self.forward, one, other), (self.backward, other, one)):
                if _key(key) in table:
                    raise EcnError(f"{value_shown(key)} is mapped twice (X.692 19.1.6)")
                table[_key(key)] = value

    def there(self, value):
        self.limits.hold(value)
        return self._found(self.forward, value, "to")

    def back(self, value):
        out = self._found(self.backward, value, "from")
        self.limits.hold(out)
        return out

    @staticmethod
    def _found(table: dict, value, how: str):
        try:
            return table[_key(value)]
        except (KeyError, TypeError):  # no table has a tuple with a list in it
            raise EcnError(f"{value_shown(value)} is mapped {how} nothing (X.692 19.2.6)") from None

    @property
    def count(self) -> int:
        return len(self.forward)

    def results(self):
        return self.forward.values()


# --- transforms (19.4) ----------------------------------------------------------------------------------------------

#: From a value of a category to what a transform has for it, and back. An octetstring is a bitstring for most of them.
_FORMS = {
    "bitstring": (bits_text, bitstring),
    "octetstring": (bits_of, octets_of),
}


def _as_it_is(value):
    return value


class _Transformed:
    """19.4: what a list of transforms makes of each value."""

    def __init__(self, transforms: tuple, source: Node, target: Node):
        self.limits, category = Limits(source), ended(target).cls.category()
        for one, node in ((self.limits.category, source), (category, target)):
            if one not in _TRANSFORMED:
                raise EcnError(f"{node.cls} is of no category that transforms have (X.692 19.4.5)")
        steps = tuple(read(one).transform for one in transforms)
        kind = self._source(steps[0])
        bounds = (self.limits.low, self.limits.high) if kind.name == "integer" else (None, None)
        self.chain = chain(steps, Source(kind, bounds, ended(source).alphabet, True))
        result = self.chain.result
        if not self._fits(result, category):
            raise EcnError(
                f"the transforms make {result}, and {target.cls} is of the category {category} (X.692 24.2.7)"
            )
        plain = _as_it_is, _as_it_is
        self._from, self._from_back = (
            plain if kind.name == "octetstring" else _FORMS.get(self.limits.category, plain)
        )
        self._to_back, self._to = (
            plain if result.name == "octetstring" else _FORMS.get(category, plain)
        )

    def _source(self, first: Transform) -> Kind:
        """24.2.7: what the first transform gets."""
        category, low = self.limits.category, self.limits.low
        size = low if low is not None and low == self.limits.high else 0
        if category == "bitstring":
            return Kind(category, size=size)
        if category == "octetstring" and first.name != "OCTETS-TO-COMPOSITE-BITS":
            return Kind("bitstring", size=8 * size)
        return Kind(category)

    @staticmethod
    def _fits(result: Kind, category: str) -> bool:
        """24.2.7: whether what the last transform makes are values of the target."""
        if result.many:
            return False
        if category == "octetstring" and result.name == "bitstring":
            sizes = [result.size] if result.codes is None else [len(code) for code in result.codes]
            return not any(size == 0 or size % 8 for size in sizes)
        return result.name == category

    def there(self, value):
        self.limits.hold(value)
        return self._to(self.chain.apply(self._from(value)))

    def back(self, value):
        out = self._from_back(self.chain.back(self._to_back(value)))
        self.limits.hold(out)
        return out


# --- values in their order (19.5) -----------------------------------------------------------------------------------


def _starts(counts: list[int | None]) -> tuple[list[int], int | None]:
    """How many values stand before each part of an order, and how many there are, None for no end. Behind a part
    without an end nothing has a place (19.5.4.2 b)."""
    starts, count = [], 0
    for one in counts:
        if count is None:
            raise EcnError(
                "an alternative has values without an end, and is not the last one (X.692 19.5.4.2)"
            )
        starts.append(count)
        count = None if one is None else count + one
    return starts, count


class _Numbers:
    """The integers of some ranges, which rise. None stands for no end."""

    def __init__(self, ranges: tuple[tuple[int, int | None], ...]):
        if any(low is None for low, _ in ranges):
            raise EcnError(
                "integers without a least one have no order from a first value on (X.692 19.5.10)"
            )
        self.ranges = ranges
        counts = [None if high is None else high - low + 1 for low, high in ranges]
        self.starts, self.count = _starts(counts)

    def at(self, rank: int) -> int:
        i = bisect_right(self.starts, rank) - 1
        return self.ranges[i][0] + rank - self.starts[i]

    def rank(self, value) -> int | None:
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        i = bisect_right(self.ranges, value, key=lambda one: one[0]) - 1
        if i < 0 or (self.ranges[i][1] is not None and value > self.ranges[i][1]):
            return None
        return self.starts[i] + value - self.ranges[i][0]


class _Row:
    """A few values in their order (19.5.5)."""

    def __init__(self, values: tuple):
        self.values, self.count = values, len(values)
        self.ranks = {_key(value): i for i, value in enumerate(values)}

    def at(self, rank: int):
        return self.values[rank]

    def rank(self, value) -> int | None:
        try:
            return self.ranks.get(_key(value))
        except TypeError:  # a list or a dict
            return None


class _Chosen:
    """The values of the alternatives, one after the other (19.5.7)."""

    def __init__(self, names: tuple[str, ...], orders: list):
        self.names, self.orders = names, orders
        self.numbers = {name: i for i, name in enumerate(names)}
        self.starts, self.count = _starts([one.count for one in orders])

    def at(self, rank: int) -> tuple:
        i = bisect_right(self.starts, rank) - 1
        return self.names[i], self.orders[i].at(rank - self.starts[i])

    def rank(self, value) -> int | None:
        pair = isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str)
        i = self.numbers.get(value[0]) if pair else None
        inner = None if i is None else self.orders[i].rank(value[1])
        return None if inner is None else self.starts[i] + inner


class _Single:
    """The values of the only component of a concatenation (19.5.8)."""

    def __init__(self, name: str, order):
        self.name, self.order, self.count = name, order, order.count

    def at(self, rank: int) -> dict:
        return {self.name: self.order.at(rank)}

    def rank(self, value) -> int | None:
        if not isinstance(value, dict) or set(value) - {self.name}:
            return None
        return self.order.rank(value.get(self.name, NULL))  # a null needs no value


def _order_of(node: Node, held: dict, target: bool, deep: int = 0):
    """The values of a structure in their order. Those of a constructor are counted once, wherever it stands: `held`."""
    end = ended(node)
    category = end.cls.category()
    if category == "null":
        return _Row((NULL,))
    if category == "boolean":
        return _Row((True, False))
    if category == "integer":
        numbers, limits = numbers_of(end), end.bounds
        if numbers is not None:
            return _Numbers(tuple((n, n) for n in sorted(numbers)))
        if isinstance(end.kind, Primitive):
            return _Numbers(_per_seen(end.kind.constraint, "value").held)
        return _Numbers(((None, None) if limits is None else (limits.low, limits.high),))
    if category == "real":
        raise EcnError(
            f"{node.cls} has no end of its values: no constraint of a REAL is visible here (X.692 19.5.4.1, 11.3.4.3)"
        )
    parts = end.parts
    alone = category == "concatenation" and len(parts) == 1 and parts[0].optional is None
    if category != "alternatives" and not alone:
        raise EcnError(f"{node.cls} has no order of values (X.692 19.5.3)")
    if id(parts) not in held:
        if deep == MAX_NESTED:
            raise EcnError(
                f"structures stand more than {MAX_NESTED} deep within one another: a bound of BCIR's own"
            )
        held[id(parts)] = None
        for part in parts if target else ():
            numbered(part.node, [], part.name)
        orders = [_order_of(part.node, held, target, deep + 1) for part in parts]
        names = tuple(part.name for part in parts)
        held[id(parts)] = _Single(names[0], orders[0]) if alone else _Chosen(names, orders)
    if held[id(parts)] is None:
        raise EcnError(
            f"{node.cls} stands within itself, and has no order of values (X.692 19.5.4)"
        )
    return held[id(parts)]


class _Ordered:
    """19.5.9: the value in the place that the other one has in its own order."""

    def __init__(self, source, target):
        self.source, self.target = source, target

    @staticmethod
    def _moved(one, other, value, what: str):
        rank = one.rank(value)
        if rank is None:
            raise EcnError(f"{value_shown(value)} is no value of {what} (X.692 19.5.6)")
        if other.count is not None and rank >= other.count:
            raise EcnError(
                f"{value_shown(value)} is value {value_shown(rank + 1)} in its order, where the other has {other.count} "
                f"(X.692 19.5.11, 19.5.12)"
            )
        return other.at(rank)

    def there(self, value):
        return self._moved(self.source, self.target, value, "the source")

    def back(self, value):
        return self._moved(self.target, self.source, value, "the target")


def _names(node: Node) -> list:
    """The classes that a place is of, by name, behind its tags: until a structure is written out."""
    return [at.cls for at in takewhile(lambda one: not one.built, _down(_untagged(node)))]


def same_class(one: Node, other: Node) -> bool:
    """17.1.7: whether two places have one class: the same name, or names that lead to the same one."""
    names = set(_names(one))
    return any(cls in names for cls in _names(other))


class _Same:
    """19.5.13: each value itself, where the target has nothing else but one of the source's class. `names` lead to it,
    each with whether it is that of an alternative."""

    def __init__(self, source: Node, names: tuple[tuple[str, bool], ...]):
        self.limits, self.names = Limits(source), names

    @classmethod
    def of(cls, source: Node, target: Node) -> _Same | None:
        names, way, at = [], Way(), target
        while not same_class(at, source):
            end = ended(at)
            category, parts = end.cls.category(), end.parts or ()
            alone = len(parts) == 1 and parts[0].optional is None and way.on(parts[0])
            if not alone or category == "repetition":
                return None
            names.append((parts[0].name, category == "alternatives"))
            at = parts[0].node
        return cls(source, tuple(names))

    def there(self, value):
        self.limits.hold(value)
        for name, chosen in reversed(self.names):
            value = (name, value) if chosen else {name: value}
        return value

    def back(self, value):
        for name, chosen in self.names:
            value = value[1] if chosen else value[name]
        self.limits.hold(value)
        return value


# --- fields (19.3) --------------------------------------------------------------------------------------------------


def others_of(parts: tuple[Part, ...], given) -> Others:
    """What nobody gives a value of the components `parts` of a concatenation: all but those with the names `given`."""
    left = [part for part in parts if part.name not in given]
    may = tuple(part.name for part in left if part.optional is not None)
    return Others(_nulls_of(left, {}, 0), may)


def _nulls_of(parts, made: dict[int, object], deep: int) -> dict:
    """The values that components have although nobody gives them one: NULL, and a structure with those of its own."""
    out = {part.name: _null_of(part.node, made, deep) for part in parts if part.optional is None}
    return {name: value for name, value in out.items() if value is not MISSING}


def _null_of(node: Node, made: dict[int, object], deep: int):
    """The same of one component. `made` has what was found, for structures may name one another any number of times."""
    if id(node) not in made:
        end, value = ended(node), MISSING
        category = end.cls.category()
        if category == "null":
            value = NULL
        elif category == "concatenation" and deep < MAX_NESTED:
            value = _nulls_of(end.parts, made, deep + 1)
        made[id(node)] = value
    return made[id(node)]


class _Held:
    """What a place of the source has for values, where that of the target takes others too (17.4.7, 19.3.13): `limits` of
    its own, and `parts`, the same of what stands within it, by name, that of a list being its only one."""

    def __init__(self, category: str, limits: Limits | None, parts: dict[str | None, _Held]):
        self.name, self.category, self.limits, self.parts = category, category, limits, parts

    @classmethod
    def of(cls, one: Node, other: Node) -> _Held | None:
        """None where both have the same values. What names lead to on both sides is of one definition; what the text has
        written out on both sides is looked into."""
        mine, own = ended(one), ended(other)
        pairs = () if same_class(one, other) else zip(mine.parts, own.parts)
        return cls.among(one, other, {a.name: (a.node, b.node) for a, b in pairs})

    @classmethod
    def among(cls, one: Node, other: Node, pairs: dict) -> _Held | None:
        """The same, with the places on both sides of the parts that `one` has."""
        limits, parts = Limits(one), {name: cls.of(*pair) for name, pair in pairs.items()}
        parts = {name: held for name, held in parts.items() if held is not None}
        if limits.all == Limits(other).all:
            return cls(limits.category, None, parts) if parts else None
        return cls(limits.category, limits, parts)

    def hold(self, value) -> None:
        if self.limits is not None:
            self.limits.hold(value)
        if not self.parts:
            return
        if self.category == "repetition":
            items = require_items(self, value)
            within = [(None, held, one) for held in self.parts.values() for one in items]
        else:
            given = value
            if self.category == "alternatives":
                name, inner = choice_parts(self, value)
                given = {name: inner} if isinstance(name, str) else {}
            else:
                require_components(self, value)
            within = [(n, held, given[n]) for n, held in self.parts.items() if n in given]
        for name, held, one in within:
            try:
                held.hold(one)
            except EcnError as error:
                raise EcnError(f"{name}: {error}" if name else str(error)) from None


class _Fields:
    """19.3: the values of the source's components in those of the target that are called like them, beside `others`. Of a
    list each element is that of the component `only`. `held` has what the source's values are where the target's may be
    others, and holds them to that in both directions."""

    def __init__(
        self,
        source: Node,
        given: tuple[Part, ...],
        others: Others,
        only: bool,
        held: _Held | None = None,
    ):
        self.name, self.given, self.others, self.held = str(source.cls), given, others, held
        self.only = given[0].name if only else None

    def there(self, value):
        if self.held is not None:
            self.held.hold(value)
        if self.only is not None:
            return [{**self.others.nulls, self.only: one} for one in require_items(self, value)]
        extra = unknown_components(self.given, require_components(self, value))
        if extra:
            raise EcnError(f"{extra[0]!a} is no component of {self.name}")
        return {**self.others.nulls, **value}

    def back(self, value):
        for one in [value] if self.only is None else value:
            self.others.without(one)
        if self.only is not None:
            out = [one[self.only] for one in value]
        else:
            out = {part.name: value[part.name] for part in self.given if part.name in value}
        if self.held is not None:
            self.held.hold(out)
        return out


def _by_fields(source: Node, target: Node) -> tuple[Node, _Fields]:
    """The target with what goes to its components from those of the source, and what takes the values there."""
    for node in (source, target):
        if len(_tags(node)) > 1:
            raise EcnError(f"{node.cls} begins with two tags (X.692 19.3.4)")
    one, other = constructed(source)[1], constructed(target)[1]
    kinds = one.cls.category(), other.cls.category()
    if kinds not in (("concatenation",) * 2, ("repetition",) * 2):
        raise EcnError(
            f"{source.cls} is a structure by {one.cls}, and {target.cls} by {other.cls}: fields are mapped from a "
            f"concatenation to another one, or from a repetition (X.692 19.3.5)"
        )
    only = kinds[0] == "repetition"
    at = _element_of(other, target) if only else other
    if at.kind is not None:
        raise EcnError(
            f"{target.cls} has the components of an ASN.1 type, and fields are mapped to a structure that a module "
            f"defines (X.692 17.4.2)"
        )
    given = {part.name: part for part in one.parts}
    for name in given:
        if name is None:
            raise EcnError(
                f"what {source.cls} repeats has no identifier, and goes to no field (X.692 19.3.8)"
            )
        if all(part.name != name for part in at.parts):
            raise EcnError(f"{name} is no field at the top of {target.cls} (X.692 19.3.8)")
    if only and one.kind is not None:
        name, part = one.parts[0].name, one.parts[0]
        given = {name: Part(name, part.node, None, Component(name, one.kind.element))}
    fields = {part.name: _field(given[part.name], part) for part in at.parts if part.name in given}
    held = _Held.among(one, other, {n: (given[n].node, to.node) for n, to in fields.items()})
    values = _Fields(source, tuple(given.values()), others_of(at.parts, given), only, held)
    made = _copied(at, tuple(fields.get(part.name, part) for part in at.parts), one)
    if only:
        part = other.parts[0]
        made = _copied(other, (Part(part.name, _instead(part.node, at, made)),), one)
    return _instead(target, other, made), values


def _element_of(repeated: Node, target: Node) -> Node:
    """19.3.3, 19.3.5: the concatenation that the target repeats."""
    node = repeated.parts[0].node
    if _tags(node):
        raise EcnError(f"what {target.cls} repeats begins with a tag (X.692 19.3.4)")
    at = constructed(node)[1]
    if at.cls.category() != "concatenation":
        raise EcnError(f"{target.cls} repeats {node.cls}, which is no concatenation (X.692 19.3.5)")
    return at


def _copied(at: Node, parts: tuple[Part, ...], one: Node) -> Node:
    """The structure `at` of the text with other parts, which have the values of those of `one`."""
    made = Node(at.cls, size=at.size, parts=parts)
    made.source, made.written = one.kind, at.written
    return made


def _instead(node: Node, old: Node, new: Node) -> Node:
    """The place `node`, whose tags and names lead to `old`, with `new` in the place of that."""
    for at in reversed(list(takewhile(lambda one: one is not old, _down(node)))):
        if at.element is not None:
            new = Node(at.cls, number=at.number, element=new)
        else:
            lower, new = new, at.at(at.cls)
            new._next, new.source = lower, lower.source
    return new


def _field(one: Part, other: Part) -> Part:
    """A component of the target with what goes to it from the one of the source that is called like it."""
    if (one.optional is None) != (other.optional is None):
        raise EcnError(f"{one.name} is optional on one side alone (X.692 19.3.9)")
    mine, component = one.node, one.component
    node = numbered(other.node, [] if mine.element is None else [mine.number], one.name)
    if mine.element is None and node.element is not None and component is not None:
        component = replace(component, tag=None)  # 19.3.11: the tag is the one that the target has
    at = _untagged(node)
    made = _with(_untagged(mine), at, one.name)
    if made is not at:
        node = made if node is at else Node(node.cls, number=node.number, element=made)
    return Part(other.name, node, other.optional, component)


def _written(part: Part) -> tuple:
    """How a component of a structure is written, but for what it is of."""
    node, optional = part.node, part.optional
    tag = None if node.element is None else (node.cls, node.number)
    return part.name, tag, None if optional is None else optional.cls


def _with(one: Node, other: Node, name: str) -> Node:
    """19.3.12: the place of a field, of the class that the source has there, or written as that is but for bounds. What
    its values have and no text says goes with them: what a string contains (19.3.15), the items of an enumeration, and
    the types that others tell for an open type."""
    if one.parts is not None and one.cls is other.cls:
        if list(map(_written, one.parts)) == list(map(_written, other.parts)):
            return _copied(other, tuple(map(_field, one.parts, other.parts)), one)
    if not same_class(one, other):
        raise EcnError(f"{name} is not of the same class on both sides (X.692 19.3.12)")
    mine, own = ended(one), ended(other)
    if mine.kind is None:
        return other
    kind = mine.kind
    if own.kind is not None:  # of the same name, and that has a type
        return other if own_tags(mine) == own_tags(own) else other.having(kind)
    if isinstance(kind, OpenType):
        return Node(other.cls, kind=kind, types=mine._shared(3))
    if mine.contents is not None:
        if own.size is not None:
            raise EcnError(
                f"{name} has a size, and what goes there is a string with contents, which has none (X.682 11.3)"
            )
        return Node(other.cls, kind=kind, encoded_by=mine.encoded_by, contents=mine._shared(2))
    if numbers_of(mine) and _named_after(other) == "#ENUMERATED":
        if own.bounds in (None, mine.bounds):
            return other.typed(kind)
    return other.having(kind) if kind.tags else other


# --- integers over fields and bits (19.6, 19.7) ---------------------------------------------------------------------


class _Distributed:
    """19.6: integers over the fields of a structure, each range with its field, and `rest` the one for all others."""

    def __init__(self, data: tuple, source: Node, target: Node):
        self.limits, end = Limits(source), ended(target)
        category, parts = end.cls.category(), end.parts
        if self.limits.category != "integer":
            raise EcnError(f"{source.cls} is of no integer category (X.692 19.6.3)")
        self.chosen = category == "alternatives"
        if not self.chosen and (
            category != "concatenation" or any(part.optional is None for part in parts)
        ):
            raise EcnError(
                f"{target.cls} is no structure of alternatives, nor one whose components are all optional (X.692 19.6.4)"
            )
        self._apart(target)
        fields = {part.name: part.node for part in parts}
        for _, name in data:
            if name not in fields:
                raise EcnError(f"{name} is no field at the top of {target.cls} (X.692 19.6.5)")
            if ended(fields[name]).cls.category() != "integer":
                raise EcnError(f"{name} is of no integer category (X.692 19.6.5)")
        self.fields = frozenset(name for _, name in data)
        self.rest = data[-1][1] if data[-1][0] is None else None
        self.ranges = sorted((*ends, name) for ends, name in data if ends is not None)

    @staticmethod
    def _apart(target: Node) -> None:
        """19.6.4: that no two fields of the whole structure have one name, and that each tag in it has its number."""
        names, seen, waiting = set(), set(), [target]
        while waiting:
            at = ended(waiting.pop())
            if at.parts is None or (id(at.parts) in seen and at.parts[0].name is None):
                continue  # a structure with names that stands there twice has each of them twice
            seen.add(id(at.parts))
            for part in at.parts:
                numbered(part.node, [], part.name or "an element")
                if part.name in names:
                    raise EcnError(
                        f"two fields of the structure are called {part.name} (X.692 19.6.4)"
                    )
                if part.name is not None:
                    names.add(part.name)
                waiting.append(part.node)

    def _field(self, value: int) -> str | None:
        i = bisect_right(self.ranges, value, key=lambda one: one[0]) - 1
        return self.rest if i < 0 or value > self.ranges[i][1] else self.ranges[i][2]

    def there(self, value):
        self.limits.hold(value)
        name = self._field(value)
        if name is None:
            raise EcnError(f"{value_shown(value)} is mapped to no field (X.692 19.6.9)")
        return (name, value) if self.chosen else {name: value}

    def back(self, value):
        there = [value] if self.chosen else [one for one in value.items() if one[0] in self.fields]
        if len(there) != 1 or there[0][0] not in self.fields:
            raise EcnError("not one field is there that values are mapped to (X.692 19.6.13)")
        name, number = there[0]
        if self._field(number) != name:
            raise EcnError(
                f"{value_shown(number)} stands in the field {name}, and is not mapped to it (X.692 19.6.11)"
            )
        self.limits.hold(number)
        return number


class _ToBits:
    """19.7: integers, one by one or in ranges, for bitstrings."""

    def __init__(self, data: tuple, source: Node, target: Node):
        self.limits, bits = Limits(source), Limits(target)
        if self.limits.category != "integer" or bits.category != "bitstring":
            raise EcnError(
                f"{source.cls} is mapped to {target.cls}, and not an integer to a bitstring (X.692 19.7.2, 19.7.3)"
            )
        self.forward, by_size = [], {}
        for (low, high), (first, _) in data:
            bits.hold(bitstring(first))  # 19.7.19
            start = int(first, 2) if first else 0
            self.forward.append((low, high, start, len(first)))
            by_size.setdefault(len(first), []).append((start, start + high - low, low))
        self.forward.sort()
        self.backward = {size: sorted(ranges) for size, ranges in by_size.items()}
        for ranges in self.backward.values():
            if any(b[0] <= a[1] for a, b in zip(ranges, ranges[1:])):
                raise EcnError("two integers are mapped to one bitstring (X.692 19.1.6)")

    def there(self, value):
        self.limits.hold(value)
        i = bisect_right(self.forward, value, key=lambda one: one[0]) - 1
        if i < 0 or value > self.forward[i][1]:
            raise EcnError(f"{value_shown(value)} is mapped to no bitstring (X.692 19.7.9)")
        return self._bits(value, *self.forward[i])

    @staticmethod
    def _bits(value: int, low: int, high: int, start: int, size: int) -> BitString:
        return bitstring(f"{start + value - low:0{size}b}" if size else "")

    def back(self, value):
        bits = bits_text(value)
        number, ranges = int(bits, 2) if bits else 0, self.backward.get(len(bits), [])
        i = bisect_right(ranges, number, key=lambda one: one[0]) - 1
        if i < 0 or number > ranges[i][1]:
            raise EcnError(f"no integer is mapped to the bits {value_shown(bits)} (X.692 19.7.9)")
        out = ranges[i][2] + number - ranges[i][0]
        self.limits.hold(out)
        return out

    @property
    def count(self) -> int:
        return sum(high - low + 1 for low, high, _, _ in self.forward)

    def results(self) -> Iterator[BitString]:
        for low, high, start, size in self.forward:
            for value in range(low, high + 1):
                yield self._bits(value, low, high, start, size)


# --- the text of an object ------------------------------------------------------------------------------------------


def _values(body: Mapped, node: Node):
    """What maps the values of the place `node` to those of the target, one by one."""
    target = body.target
    if body.kind == "transforms":
        return _Transformed(body.data, node, target)
    if body.kind == "distribution":
        return _Distributed(body.data, node, target)
    if body.kind == "bits":
        return _ToBits(body.data, node, target)
    if body.kind == "values":
        ones, others = zip(*body.data)
        return _Listed(_told(ones, node), _told(others, target), node, target)
    if body.kind == "ordered":
        try:
            return _Ordered(_order_of(node, {}, False), _order_of(target, {}, True))
        except EcnError:
            same = _Same.of(node, target)
            if same is None:
                raise
            return same
    raise AssertionError(body.kind)


def mapped(body: Mapped, node: Node) -> tuple[Node, object, object]:
    """The place of the target of a mapping whose source is the place `node`, what maps the values, and what stands for
    a value that nobody gives."""
    if body.kind == "fields":
        place, values = _by_fields(node, body.target)
    else:
        place, values = body.target, _values(body, node)
    if isinstance(values, (_Listed, _ToBits)):
        place = place.at(place.cls)
        place.among = values
    category = ended(node).cls.category()
    empty = NULL if category == "null" else {} if category == "concatenation" else MISSING
    return numbered(place, _tags(node), str(place.cls)), values, empty


__all__ = [
    "MAX_NESTED",
    "Characters",
    "Limits",
    "Mapping",
    "ended",
    "mapped",
    "numbers_of",
    "same_class",
]
