"""C for a specification in ECN: the tables of `runtime/c/bcir_ecn_codec.c` (Rec. ITU-T X.692 (02/2021)).

`plan` makes the operations of a codec as `ecn_plan` does, but for one thing: each constructor that a set of PER encodes,
and each string whose contents have a type, is planned part by part. `generate` writes every operation of such a plan as a
table. The runtime goes through the tables as `ecn_codec` goes through the operations and by the same rules, so what a
clause says stands in these two, and here only how an operation is written down.

What this module has no table for is refused by name (`NotGenerated`):

* the options of an encoder (17.7) and an order that is random (22.10.4), as an encoder would have to try them out;
* open types (23.10, X.691 11.2);
* the built-in sets of BER, DER and CER (18.2) and, by the four of PER, what a later version may add (X.691 14.3, 19.1,
  23.5, and any extensible constraint), named bits (X.691 16.2), and the types REAL, OBJECT IDENTIFIER and those of time
  and of the strings that X.691 30.6 has, but for UTF8String;
* contents by the rules after ENCODED BY, where no object has others in their place (22.11.2.2), whichever rules those
  are: the Python rail has the octets of such contents as the value, and the runtime the value itself;
* a string that contains itself and nothing else: it has no value (X.680 3.8.61), and so no shape of one;
* values of the categories real, objectidentifier and time, and the characters of GeneralString and its like;
* a DEFAULT in which the order of a SET OF or the zeros at the end of named bits mean nothing;
* numbers beyond 64 bits, and bitstrings beyond 64 bits in a transform or where they tell their own end;
* strings whose elements have more than `MAX_CODES` codes that no rule makes.

The four sets of PER (18.2) are the same tables. The ALIGNED variant is a mark on what begins an octet (X.691 11.1.4):
a number or a length of an octet or more (11.5.7, 11.9), and the bits, octets and characters that 16, 17 and 30.5 align.
CANONICAL-PER is two marks. One is on a SET OF, whose elements stand in the order of their encodings (22.1). The other
is on a structure, none of whose components is there at its DEFAULT (19.5). Where the standard can be read in two ways,
the tables have what `per` and `ecn_builtin` have:

* 11.5.7.4 has a number of more than 64K values in as few octets as hold it, and leaves their number to "other
  clauses", of which only 13.2.6 a) says how it is encoded. That is taken wherever 11.5.7.4 is asked for: for the item
  of an enumeration (14.2) and the alternative of a choice (23.6) too.
* 22.1 compares the encodings of the elements as octets, the shorter one with zeros behind it. Each element is encoded
  by itself, as a complete encoding without its last filling (11.1), so what it aligns is aligned from its own first
  bit, and stands in the set with the zeros that its place there asks for. Elements that are the same so are in
  either order.
* 11.1.4 has zeros before an octet. A decoder refuses any other bit there, under BASIC-PER too.
* 19.5 says of BASIC-PER that a DEFAULT of a type with parts may be written. An encoder writes it where the value has
  it, and leaves out one of a simple type; a decoder takes a simple one that is written, under BASIC-PER.
* A set in order is planned only where the Python rail has one operation for the set and all that is in it. Where an
  object of the specification encodes something within the set, `ecn_builtin` refuses the plan, and so does this module,
  in its words. A DEFAULT that is written is refused when the structure has been read where the Python rail has the
  structure as one, and at once where it has each component by itself; the tables say which (`canonical`).
* What takes no bits is counted as the Python rail counts it, for the bound that every message has and for one that a
  caller sets (`ecn_codec.Bounds`, `bcir_ecn_bounds`): each element that is read, and within a type that the Python
  rail has as one operation the elements of lists and the characters of strings alone, as `per` counts them. The
  tables say where that is (`as_one`). What a string contains the Python rail reads once it has read the type that
  it has as one, and the runtime where the string stands: a message that is beyond a bound and refused besides is
  refused by both, and each says what it meets first.

The shape of the values comes from the plan as well (`Shape`). It says in which order the runtime has the components of a
structure, and gives a value of the Python rail in the form that the runtime has. A set in order is read in the order of
its encoding, which `Shape.in_order` says.

The tables of a codec end with how much scratch memory the runtime takes for it at the most (`_Needs`): what is at work
at once, and what lasts of a message for each octet and of a value for each of its values. The runtime's
`bcir_ecn_decode_scratch` and `bcir_ecn_encode_scratch` add these numbers up for a caller, ahead of a call."""

from __future__ import annotations

import heapq
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from functools import cached_property
from typing import NamedTuple

from . import per
from .cgen import CSource, _c_ident
from .codec import NULL
from .ecn_bcir import ChecksumAlgorithm, Coverage
from .ecn_builtin import PER, BerLeaf, PerChoice, PerLeaf, PerList, PerOpen, PerParts
from .ecn_classes import CONSTRUCTOR, STRING_CLASS
from .ecn_codec import (
    MISSING,
    Alternatives,
    Around,
    Blank,
    Both,
    Box,
    Checksum,
    Codec,
    Concatenation,
    Containing,
    Held,
    Member,
    Number,
    Op,
    Open,
    Options,
    Placed,
    Pointer,
    Presence,
    Repetition,
    Replaced,
    Shown,
    Sized,
    String,
    Tag,
    Tagged,
    Told,
    Truth,
    Want,
    Whole,
    bits_text,
)
from .ecn_defined import (
    CONTAINER,
    FLAG_SET,
    FLAG_USED,
    HANDLE,
    SET,
    USED,
    Align,
    Handle,
    Pattern,
)
from .ecn_mappings import (
    Characters,
    Limits,
    Mapping,
    _Chosen,
    _Distributed,
    _Fields,
    _Held,
    _Listed,
    _Numbers,
    _Ordered,
    _Row,
    _Same,
    _Single,
    _ToBits,
    _Transformed,
)
from .ecn_notation import EcnError
from .ecn_plan import Planner
from .ecn_transforms import Chain, Step
from .layout import layout
from .per import PerRules, PerVariant
from .schema import Choice, Primitive, SequenceOf, SetOf, Sequence, Set, resolve
from .tags import Universal
from .tlv import Asn1Error
from .values import BitString, type_characters

#: How many codes there may be for the elements of a string, or for one that tells its own end.
MAX_CODES = 1 << 12
#: How many components a structure may have where PER has a bitmap for some of them: one of 64K bits begins otherwise
#: (X.691 19.3).
MAX_BITMAP = (1 << 16) - 1
_LOW, _HIGH = -(1 << 63), (1 << 63) - 1


class NotGenerated(EcnError):
    """What the Python rail encodes, and the runtime has no table for."""


# --- the plan --------------------------------------------------------------------------------------------------------


class _Planner(Planner):
    """The planner of the Python rail, by which no set of PER encodes a constructor or contents as one. A constructor
    that the Python rail has one operation for, with all that is in it, is `as_one` here. The rules of such a one are
    those of `per` itself, which differ from the constructors of `ecn_builtin` under CANONICAL-PER: the elements of a
    SET OF stand in the order of their encodings (X.691 22.1), where `ecn_builtin` refuses the set, and a DEFAULT that is
    written (19.5) is refused once the structure is read, and not at once."""

    def _standard(self, found, at, encodings, name, component, inside, alone):
        parts = at.cls.category() in CONSTRUCTOR or at.contents is not None
        if found.rule in PER and parts:
            op = self._opened(found, at, encodings, name, component, inside)
            opened = inside is not None or self._late(found, at) or not self._uniform(at, encodings)
            op.as_one = not opened
            return op
        return super()._standard(found, at, encodings, name, component, inside, alone)

    def _per_element(self, op, at, encodings, inside):
        """The elements of a list of PER, also of one that has them in the order of their encodings: that is refused
        in the end, unless the Python rail has the list in one operation."""
        if not _in_order(op):
            return super()._per_element(op, at, encodings, inside)
        op.op = self._element(op, at, encodings, inside)
        self._checks.append(
            lambda: op.as_one or Planner._per_element(self, op, at, encodings, inside)
        )

    def _open_beneath(self) -> None:
        """`Planner._open_beneath`: what a reference leads beneath is encoded part by part on the Python rail too."""
        waiting, seen = list(self._framed), set()
        while waiting:
            op, want = waiting.pop()
            if not want.next or (id(op), id(want)) in seen:
                continue
            seen.add((id(op), id(want)))
            for one in self._stand(op, (PerParts, PerChoice, PerList), (Tagged, Held)):
                one.as_one = False
            for i, inner in want.next.items():
                waiting += [(one, inner) for one in op.beneath(i)]
        super()._open_beneath()


def _in_order(op: Op) -> bool:
    """X.691 22.1: whether the elements of a list stand in the order of their encodings."""
    return isinstance(op, PerList) and isinstance(op.kind, SetOf) and op.rules is PerRules.CANONICAL


def plan(spec, cls, encodings) -> Codec:
    """The codec for the values of the structure `cls` by the objects of a set, all of whose operations are plain ones."""
    return _Planner(spec).codec(cls, encodings)


# --- values ----------------------------------------------------------------------------------------------------------


class Tree(NamedTuple):
    """A value as the runtime has it. `form` and `count` are those of the header. `content` is a number, the octets that
    the bits stand in, the numbers of the characters, or the trees of the parts, or the name of an array that has them."""

    form: str
    count: int = 0
    content: object = None
    by_default: bool = False


NOTHING = Tree("NOTHING")


def _scalar(value) -> Tree:
    """A value without parts, by what it is."""
    if value is MISSING:
        return NOTHING
    if value is NULL:
        return Tree("NULL")
    if isinstance(value, bool):
        return Tree("BOOLEAN", 0, int(value))
    if isinstance(value, int):
        return Tree("INTEGER", 0, _in_64(value, "a value"))
    if isinstance(value, BitString):
        return Tree("BITS", value.bit_length, bytes(value.octets))
    if isinstance(value, (bytes, bytearray)):
        return Tree("OCTETS", len(value), bytes(value))
    if isinstance(value, str):
        return Tree("TEXT", len(value), tuple(map(ord, value)))
    raise NotGenerated(f"the runtime has no form for a value of the type {type(value).__name__}")


def _in_64(value: int, what: str) -> int:
    if not _LOW <= value <= _HIGH:
        raise NotGenerated(f"the runtime has no numbers beyond 64 bits, and {what} has one")
    return value


class Shape:
    """The form of the values of a place. `names` are those of the components of a structure, or of the alternatives, and
    `parts` the shapes of these, or the one of a list's elements. `defaults` has for each component what stands for it
    where it is absent. A list that is `in_order` is read in the order of its elements' encodings, whatever order it
    was given in (X.691 22.1)."""

    def __init__(
        self,
        form: str,
        names: tuple = (),
        parts: Callable[[], Iterable[Shape]] = tuple,
        defaults: tuple = (),
        in_order: bool = False,
    ):
        self.form, self.names, self._parts, self.defaults = form, names, parts, defaults
        self.in_order = in_order

    @cached_property
    def parts(self) -> tuple[Shape, ...]:
        return tuple(self._parts())

    def part(self, name) -> Shape:
        return self.parts[self.names.index(name)]

    def tree(self, value, full: bool = False) -> Tree:
        """A value of the Python rail as the runtime has it, one of another kind than its place has by what it is itself.
        In a `full` one a component that is absent has its DEFAULT, and any that is at its DEFAULT is marked."""
        if isinstance(value, dict) and self.form == "PARTS":
            if not set(value) <= set(self.names):
                raise NotGenerated("the runtime has no components but those of the structure")
            out = []
            for i, (name, part) in enumerate(zip(self.names, self.parts)):
                default = self.defaults[i] if full else MISSING
                mine = NOTHING if default is MISSING else part.tree(default, True)
                given = part.tree(value[name], full) if name in value else mine
                out.append(given._replace(by_default=default is not MISSING and given == mine))
            return Tree("PARTS", len(out), tuple(out))
        if isinstance(value, (list, tuple)) and self.form == "LIST":
            return Tree("LIST", len(value), tuple(self.parts[0].tree(one, full) for one in value))
        pair = isinstance(value, tuple) and len(value) == 2
        if pair and self.form == "CHOSEN" and value[0] in self.names:
            i = self.names.index(value[0])
            return Tree("CHOSEN", i, (self.parts[i].tree(value[1], full),))
        return _scalar(value)


class _Contents(Shape):
    """That of what a string contains (22.11), in any form in which the Python rail has it."""

    def __init__(self, op: Containing, inner: Shape):
        super().__init__(
            inner.form, inner.names, lambda: inner.parts, inner.defaults, inner.in_order
        )
        self._op, self._inner = op, inner

    def tree(self, value, full: bool = False) -> Tree:
        return self._inner.tree(value if value is MISSING else self._op._within(value), full)


#: The form of the values of each category, and of each type that PER-BASIC-UNALIGNED encodes itself.
_FORMS = {
    "alternatives": "CHOSEN",
    "bitstring": "BITS",
    "boolean": "BOOLEAN",
    "characterstring": "TEXT",
    "concatenation": "PARTS",
    "integer": "INTEGER",
    "null": "NULL",
    "octetstring": "OCTETS",
    "repetition": "LIST",
}
_OF_TYPES = {
    Universal.BIT_STRING: "BITS",
    Universal.BOOLEAN: "BOOLEAN",
    Universal.ENUMERATED: "INTEGER",
    Universal.INTEGER: "INTEGER",
    Universal.NULL: "NULL",
    Universal.OCTET_STRING: "OCTETS",
    Universal.UTF8_STRING: "TEXT",
    **dict.fromkeys(per._KNOWN_MULTIPLIER, "TEXT"),
}


_NOT_OPEN = "BCIR writes no tables for open types (X.692 23.10)"
#: In the place of the shape of an operation whose shape is being worked out.
_IN_WORK = object()


def _form(category: str, name: str) -> str:
    if category not in _FORMS:
        raise NotGenerated(f"{name}: the runtime has no values of the category {category}")
    return _FORMS[category]


def _called(universal: int) -> str:
    """The name of a type as ASN.1 writes it."""
    return STRING_CLASS.get(universal, Universal(universal).name.replace("_", " ")).lstrip("#")


def _type_form(op: PerLeaf) -> str:
    """The form of the values of a type that a set of PER encodes."""
    kind = resolve(op.kind)
    if not isinstance(kind, Primitive):
        raise NotGenerated(f"{op.name}: {_NOT_OPEN}")
    if kind.universal not in _OF_TYPES:
        raise NotGenerated(
            f"{op.name}: BCIR writes no tables for the type {_called(kind.universal)} by PER"
        )
    return _OF_TYPES[kind.universal]


def _defaults(components: Iterable) -> tuple:
    return tuple(
        MISSING if one is None or not one.has_default else one.default for one in components
    )


class Shapes:
    """The shape of the values of each operation of a plan."""

    def __init__(self):
        self._made: dict[int, Shape] = {}

    def of(self, op: Op) -> Shape:
        made = self._made.get(id(op))
        if made is _IN_WORK:
            # The parts of a structure and the elements of a list are asked when they are needed, so that a structure
            # within itself has a shape. What a string contains is the value itself here, which has no shape where the
            # string contains nothing but itself. X.680 3.8.61 leaves it to the writer of a module that a type has a
            # value.
            raise NotGenerated(
                f"{op.name}: it contains itself and nothing else, so that it has no value (X.680 3.8.61): BCIR "
                f"writes no tables for it"
            )
        if made is None:
            self._made[id(op)] = _IN_WORK
            made = self._made[id(op)] = self._shape(op)
        return made

    def _shape(self, op: Op) -> Shape:
        _row(op)
        if isinstance(op, (Tag, Checksum)) or (isinstance(op, Blank) and op.value is MISSING):
            return Shape("NOTHING")
        if isinstance(op, Blank):
            return Shape("NULL")
        if isinstance(op, Number):
            return Shape("INTEGER")
        if isinstance(op, Truth):
            return Shape("BOOLEAN")
        if isinstance(op, String):
            return Shape(_form(op.category, op.name))
        if isinstance(op, PerLeaf):
            return Shape(_type_form(op))
        if isinstance(op, (Concatenation, Alternatives)):
            form = "PARTS" if isinstance(op, Concatenation) else "CHOSEN"
            return Shape(
                form,
                tuple(member.name for member in op.members),
                lambda: (self.of(member.op) for member in op.members),
                _defaults(member.component for member in op.members),
            )
        if isinstance(op, Repetition):
            return Shape("LIST", parts=lambda: (self.of(op.op),), in_order=_in_order(op))
        if isinstance(op, Containing) and op.whole is not None:
            return _Contents(op, self.of(op.whole.op))
        if isinstance(op, Mapping):
            return self._source(op)
        made = self.of(op.op)
        for name in op.names if isinstance(op, Replaced) else ():
            made = made.part(name)
        return made

    def _source(self, op: Mapping) -> Shape:
        """The shape of the values that are mapped (17.4)."""
        values, target = op.values, self.of(op.op)
        if isinstance(values, _Fields):
            if values.only is not None:
                each = target.parts[0].part
                return Shape("LIST", parts=lambda: (each(values.only),), in_order=target.in_order)
            return Shape(
                "PARTS",
                tuple(part.name for part in values.given),
                lambda: (target.part(part.name) for part in values.given),
                _defaults(part.component for part in values.given),
            )
        if isinstance(values, _Ordered):
            return self._ordered(values.source)
        if isinstance(values, _Same):
            for name, _ in values.names:
                target = target.part(name)
            return target
        return Shape(_form(values.limits.category, op.name))

    def _ordered(self, order) -> Shape:
        if isinstance(order, _Numbers):
            return Shape("INTEGER")
        if isinstance(order, _Row):
            return Shape(_scalar(order.values[0]).form)
        if isinstance(order, _Single):
            return Shape("PARTS", (order.name,), lambda: (self._ordered(order.order),), (MISSING,))
        return Shape("CHOSEN", order.names, lambda: map(self._ordered, order.orders))


def _row(op: Op) -> tuple:
    """What writes the table of an operation, by the first row of `_KINDS` that fits."""
    for row in _KINDS:
        if isinstance(op, row[0]):
            return row
    what = next(text for kinds, text in _NONE if isinstance(op, kinds))
    raise NotGenerated(f"{op.name}: {what}")


def _of_a_version(op, what: str, clause: str) -> NotGenerated:
    return NotGenerated(
        f"{op.name}: BCIR writes no tables for {what} that has an extension marker (X.691 {clause})"
    )


# --- what the whole plan says -----------------------------------------------------------------------------------------


def _parts_of(op: Op) -> tuple[Op, ...]:
    """The operations that one leads to."""
    if isinstance(op, String):
        return ()
    if isinstance(op, Containing) and op.whole is not None:
        return op.op, op.whole.op
    return op.made_of()


class _Plan:
    """The operations of a codec, each with its number, and what the tables have to know of all of them together: the
    numbers of the structures that something refers to and the slots of the components in them, the constructors that may
    stand within themselves, and of which elements an encoder has to keep something."""

    def __init__(self, whole: Whole):
        self.ops: list[Op] = [whole.op]
        self.number = {id(whole.op): 0}
        for op in self.ops:
            _row(op)
            for one in _parts_of(op):
                if id(one) not in self.number:
                    self.number[id(one)] = len(self.ops)
                    self.ops.append(one)
        self.keys: dict[object, int] = {}
        #: The slots of what is wanted, from the first one on, and how many a structure has in which something is.
        self.slots: dict[int, tuple[int, int]] = {}
        self.size: dict[object, int] = {}
        for op in self.ops:
            for key, want in _frames(op):
                if want is not None and id(want) not in self.slots and self._numbered(want):
                    self.size[key] = max(self.size.get(key, 0), self.slots[id(want)][1])
        loops = self._loops()
        numbers: dict[int, int] = {}
        for op in self.ops:
            if id(op) in loops and op.body is not None:
                numbers.setdefault(id(op.body), len(numbers) + 1)
        self.within = {id(op): numbers.get(id(op.body), 0) for op in self.ops}
        self.noted = self._noted(whole.op)
        #: Which determinants an encoder goes by, and the fields that it sets for some of them.
        own = [one for op in self._written(whole.op) for one in _told_by(op)]
        self.own = {id(one) for one in own}
        self.set = {id(one.want) for one in own if one.by in _SETS}

    # References (17.5.15).

    def _numbered(self, root: Want) -> int:
        """Slots for all that is asked for: that of a component, and behind it those of what is beneath it."""
        at, begun = 0, {}
        waiting = [(root, False)]
        while waiting:
            want, done = waiting.pop()
            if done:
                self.slots[id(want)] = begun[id(want)], at - begun[id(want)]
                continue
            begun[id(want)] = at
            at += want.used
            waiting.append((want, True))
            waiting += [(one, False) for _, one in sorted(want.next.items(), reverse=True)]
        return at

    def key_of(self, frame) -> int:
        """The number of a structure, also of one that no constructor of the plan has: that is never there."""
        return self.keys.setdefault(frame, len(self.keys) + 1)

    def sets(self, told: Told) -> bool:
        """Whether an encoder gives a field its value for this determinant, or, where only a decoder goes by it, for one
        of its own (17.6)."""
        return told.by in _SETS if id(told) in self.own else id(told.want) in self.set

    @staticmethod
    def _written(first: Op) -> list[Op]:
        """The operations that an encoder goes by."""
        out, seen = [first], {id(first)}
        for op in out:
            for one in (op.op,) if isinstance(op, Both) else _parts_of(op):
                if id(one) not in seen:
                    seen.add(id(one))
                    out.append(one)
        return out

    # Constructors within themselves.

    def _loops(self) -> set[int]:
        """The operations that lead to themselves: the strongly connected components of the plan (Tarjan)."""
        index: dict[int, int] = {}
        low: dict[int, int] = {}
        stack: list[Op] = []
        on: set[int] = set()
        loops: set[int] = set()
        work: list[tuple[Op, Iterator[Op]]] = []

        def begin(op: Op) -> None:
            index[id(op)] = low[id(op)] = len(index)
            stack.append(op)
            on.add(id(op))
            work.append((op, iter(_parts_of(op))))

        begin(self.ops[0])
        while work:
            op, rest = work[-1]
            one = next(rest, None)
            if one is None:
                work.pop()
                if work:
                    above = id(work[-1][0])
                    low[above] = min(low[above], low[id(op)])
                if low[id(op)] == index[id(op)]:
                    group = [stack.pop()]
                    while group[-1] is not op:
                        group.append(stack.pop())
                    on.difference_update(map(id, group))
                    if len(group) > 1:
                        loops.update(map(id, group))
            elif id(one) not in index:
                begin(one)
            elif id(one) in on:
                low[id(op)] = min(low[id(op)], index[id(one)])
                if one is op:
                    loops.add(id(op))
        return loops

    # What an encoder keeps of an element from one time over the value to the next.

    def _noted(self, first: Op) -> set[int]:
        """The operations whose elements something refers to, whose place in their space the time before has told, that
        contain a complete encoding, or in which there is such an element."""
        states: dict[tuple, int] = {(id(first), frozenset()): 0}
        elements: list[tuple[Op, tuple[Want, ...]]] = [(first, ())]
        above: list[list[int]] = [[]]
        marked: list[int] = []
        for n, (op, wants) in enumerate(elements):
            marks, children = _element(op, wants)
            if marks:
                marked.append(n)
            for one, inner in children:
                state = id(one), frozenset(map(id, inner))
                if state not in states:
                    states[state] = len(elements)
                    elements.append((one, inner))
                    above.append([])
                above[states[state]].append(n)
        seen = set(marked)
        while marked:
            for n in above[marked.pop()]:
                if n not in seen:
                    seen.add(n)
                    marked.append(n)
        return {id(elements[n][0]) for n in seen}


#: What the records of `bcir_ecn_codec.c` take at the most, in octets, where a pointer has 64 bits: a frame, a value,
#: what is kept of a run, of an element and of a component that something asks for, what leads to one, and any other.
#: The runtime holds its own records to these numbers, so what is counted here is no less than what it takes.
_FRAME, _VALUE, _RUN, _NODE, _SLOT, _WAY, _POINTER, _RECORD = 456, 32, 336, 184, 96, 24, 8, 96
#: The octets of the characters that a field is told, or that a list of transforms gives: 64 of them.
_SPELLED = 256
#: How often a structure may be entered that is within itself already, and once more: `MAX_LEVELS` of the runtime.
_LEVELS = 64


class _Needs:
    """How much scratch memory the runtime takes at the most for the codec of a plan, in octets: the numbers of
    `bcir_ecn_needs`, which `bcir_ecn_decode_scratch` and `bcir_ecn_encode_scratch` work with.

    All that the runtime takes is what is at work at once, which is given back, and what lasts until a call ends. An
    operation at work takes no more than `_at_work` says, and the operations at work at once are on one way through the
    plan; where the plan leads back into itself, the runtime allows no more than `_LEVELS` times around. What lasts is
    counted for each operation once, by `_kept`, where it stands once in a value. What can stand there any number of
    times is an element of a list, or a structure within itself: each such time takes bits of its own, no fewer than
    `_least` finds, or it is an element without bits, which the runtime counts for the whole message; an encoder has a
    value for each. The octets of strings are counted by their elements, and what is kept of whole encodings by the
    octets of these. How deep a decoder is within a structure is another count: a message that is cut has nothing of
    what stands behind the next level, so a level pays with the bits that stand before it (`_lap`)."""

    def __init__(self, plan: _Plan, whole: Whole):
        self.plan, self.ops = plan, plan.ops
        self.told = sum(1 for op in self.ops for _ in _told_by(op))
        self.texts = any(
            one.category == "characterstring" for op in self.ops for one in _told_by(op)
        )
        self.loops = plan._loops()
        self._sures: dict[int, int] = {}
        #: What an operation leads to each time that it is at work; of these the elements of a list, and what leads
        #: back into a structure that the plan is within already.
        self.parts: dict[int, list[Op]] = {}
        self.elements: dict[int, list[Op]] = {}
        self.back: dict[int, list[Op]] = {}
        for op in self.ops:
            parts = [op.op, op.other] if isinstance(op, Both) else list(_parts_of(op))
            back = [one for one in parts if id(op) in self.loops and plan.within[id(one)]]
            self.parts[id(op)] = parts
            self.back[id(op)] = back
            self.elements[id(op)] = [
                one for one in parts if _is_list(op) and one is op.op and not _among(one, back)
            ]
        units = {
            id(one): one for op in self.ops for one in (*self.elements[id(op)], *self.back[id(op)])
        }
        least = self._fewest({id(op): self._least(op) for op in self.ops})
        read = self._over(lambda op, parts: self._kept(op, False) + self._all(op, parts), True)
        write = self._over(lambda op, parts: self._kept(op, True) + self._all(op, parts), True)
        at_work = self._over(lambda op, parts: self._at_work(op) + max(parts, default=0), False)
        first, again = whole.op, [units[one] for one in units if one in self.loops]
        run = _FRAME + _RUN + len(plan.keys) * _POINTER + 64
        standing = self.told * (_RECORD + _SPELLED)
        #: An element of a list is a value, and one more where the list stands for the fields of a structure.
        cell = _VALUE * (1 + any(isinstance(op, Mapping) for op in self.ops))
        none = [one for one in units.values() if not least[id(one)]]
        rate = max(
            (
                -(-(read[id(one)] + cell) // least[id(one)])
                for one in units.values()
                if least[id(one)]
            ),
            default=0,
        )
        rate += sum(
            (read[id(one)] + cell) * (_LEVELS + 2 if id(one) in self.loops else 1) for one in none
        )
        data, empty = self._data()
        #: What is kept or copied whole is part of what is around it, and may stand in itself as often as the plan:
        #: the bits that are turned round, the octets of a string that contains an encoding, and that encoding.
        turns = self._often(lambda op: getattr(op, "reversal", "")) + bool(whole.outer.reversal)
        strings = self._often(lambda op: isinstance(op, Containing))
        contents = strings + self._often(_in_order)
        #: What an encoder has for each value: what it keeps of an element; what it reads back of one, where
        #: something is in the plan that PER alone does not say; a value for each field that a list stands for; where
        #: each element of a list begins, for a pattern that ends it; and of a set in order each element by itself.
        every = max((write[id(one)] for one in units.values()), default=0)
        if any(not isinstance(op, _OF_PER) for op in self.ops):
            every += max((read[id(one)] for one in units.values()), default=0) + cell
        every += _VALUE * any(isinstance(op, Mapping) for op in self.ops)
        every += 2 * _POINTER * any(_is_list(op) and not isinstance(op, PerList) for op in self.ops)
        every += _RECORD * any(_in_order(op) for op in self.ops)
        self.deep = at_work[id(first)] + run + max(read.values())
        self.again = max((at_work[id(one)] for one in again), default=0) * max(plan.within.values())
        self.lap = self._lap()
        self.read = read[id(first)] + standing + 2 * _VALUE + 64
        self.read_each = 8 * rate + data * (1 + strings) + turns
        self.read_empty = max(
            [read[id(one)] + cell for one in none if self._may_be_empty(one)] + [empty]
        )
        self.write = write[id(first)] + self.read + standing
        self.write_each = every
        self.write_octet = contents + turns + data * (1 + strings) + 2

    def _often(self, which) -> int:
        """How often the operations that `which` picks may stand within one another: each once, and one that the plan
        leads back into as often as the runtime lets it."""
        return sum(_LEVELS + 2 if id(op) in self.loops else 1 for op in self.ops if which(op))

    def _over(self, of, once: bool) -> dict[int, int]:
        """For each operation what `of` makes of it and of what it leads to: without what leads back into the plan, and
        with `once` without the elements of lists too. The plan leads nowhere twice then."""
        out: dict[int, int] = {}
        begun: set[int] = set()
        waiting = [(op, False) for op in reversed(self.ops)]
        while waiting:
            op, done = waiting.pop()
            if id(op) in out:
                continue
            cut = self.back[id(op)] + (self.elements[id(op)] if once else [])
            parts = [one for one in self.parts[id(op)] if not _among(one, cut)]
            if not done:
                if id(op) in begun:
                    raise _NotTold(op.name)
                begun.add(id(op))
                waiting.append((op, True))
                waiting += [(one, False) for one in parts if id(one) not in out]
                continue
            out[id(op)] = of(op, [out[id(one)] for one in parts])
        return out

    def _lap(self) -> int:
        """The fewest bits of one time around the plan: on the lightest way that leads back to where it began, what
        stands before each part that the way goes through (`_before`). A decoder is within a structure as often as the
        bits that it has read pay for, also where the message is cut and what stands behind never comes."""
        before = {id(op): self._before(op) for op in self.ops if id(op) in self.loops}
        far = float("inf")
        best = far
        for start in self.ops:
            if id(start) not in self.loops or not best:
                continue
            reached = {id(start): 0}
            waiting: list[tuple[int, int, Op]] = [(0, 0, start)]
            while waiting:
                bits, _, op = heapq.heappop(waiting)
                if bits > reached[id(op)] or bits >= best:
                    continue
                for one in self.parts[id(op)]:
                    if id(one) not in self.loops:
                        continue
                    more = bits + before[id(op)].get(id(one), 0)
                    if one is start:
                        best = min(best, more)
                    elif more < reached.get(id(one), far):
                        reached[id(one)] = more
                        heapq.heappush(waiting, (more, len(reached), one))
        return 0 if best == far else int(best)

    def _before(self, op: Op) -> dict[int, int]:
        """For the parts of an operation no more bits than stand before each where a decoder comes to it. Of a
        structure of PER these are the bits that say which components are there, and the components that stand before
        it and are always there; of a choice the bits that say the alternative, of a list those that say how many
        elements it has. Nothing else is counted on: what an object of a specification encodes stands where that
        says, and what a string contains stands in the string."""
        if isinstance(op, PerParts):
            out: dict[int, int] = {}
            bits = self._least(op)
            for _, member in op._sequence():
                out.setdefault(id(member.op), bits)  # the first place at which it stands
                if member.optional is None and not member.mapped:
                    bits += self._sure(member.op)
            return out
        if isinstance(op, (PerChoice, PerList)):
            return dict.fromkeys(map(id, self.parts[id(op)]), self._least(op))
        return {}

    def _sure(self, op: Op) -> int:
        """No more bits than a type always has that PER encodes: its own, and of a structure those of the components
        that are always there. What leads back into itself has none to count on."""
        held = self._sures.get(id(op))
        if held is not None:
            return held
        self._sures[id(op)] = 0
        bits = self._least(op) if isinstance(op, (PerLeaf, PerParts, PerChoice, PerList)) else 0
        if isinstance(op, PerParts):
            there = (one for one in op.members if one.optional is None and not one.mapped)
            bits += sum(self._sure(member.op) for member in there)
        elif isinstance(op, PerChoice):
            bits += min((self._sure(member.op) for member in op.members), default=0)
        self._sures[id(op)] = bits
        return bits

    @staticmethod
    def _all(op: Op, parts: list[int]) -> int:
        """What the parts of an operation take together: one of its alternatives, and each of its components."""
        return max(parts, default=0) if isinstance(op, (Alternatives, Both)) else sum(parts)

    def _fewest(self, own: dict[int, int]) -> dict[int, int]:
        """The fewest bits of an operation with what it always leads to, where `own` has its own: nothing of what may
        be absent, of the elements of a list, or of what leads back into the plan."""
        out: dict[int, int] = {}
        begun: set[int] = set()

        def always(op: Op) -> list[list[Op]]:
            """The operations of which each is there, or one of each list."""
            back = self.back[id(op)]
            if isinstance(op, Alternatives):
                return [[member.op for member in op.members]]
            if isinstance(op, Concatenation):
                there = [
                    [member.op]
                    for member in op.members
                    if member.optional is None and not member.mapped
                ]
                return [one for one in there if not _among(one[0], back)]
            if isinstance(op, Both):
                return [[op.op, op.other]]
            if isinstance(op, Tagged):
                return [[op.tag], [op.op]]
            if isinstance(op, (Held, Replaced, Mapping, Containing)) and op.op is not None:
                return [[op.op]]
            return []

        waiting = [(op, False) for op in reversed(self.ops)]
        while waiting:
            op, done = waiting.pop()
            if id(op) in out:
                continue
            groups = always(op)
            inner = [one for group in groups for one in group if not _among(one, self.back[id(op)])]
            if not done:
                if id(op) in begun:
                    raise _NotTold(op.name)
                begun.add(id(op))
                waiting.append((op, True))
                waiting += [(one, False) for one in inner if id(one) not in out]
                continue
            bits = own[id(op)]
            for group in groups:
                if any(_among(one, self.back[id(op)]) for one in group):
                    continue
                bits += min(out[id(one)] for one in group)
            out[id(op)] = bits
        return out

    @staticmethod
    def _least(op: Op) -> int:
        """No more bits than an operation takes besides what it leads to."""
        if isinstance(op, PerLeaf):  # the ALIGNED variant has no fewer, wherever its zeros stand
            try:
                return layout(op.kind, "uper").min_bits
            except Asn1Error:
                return 0
        if isinstance(op, PerParts):
            return sum(1 for member in op.members if member.mapped)
        if isinstance(op, PerChoice):
            return min(len(op.root) - 1, 255).bit_length()
        if isinstance(op, PerList):
            low, high = per._size_root(op.kind)  # a list of one size has no bits for it
            return 8 if high is None else (high - low).bit_length()
        if isinstance(op, (Number, Blank, Truth)):
            return op.fixed or 0
        return 0

    def _members(self, op: Op) -> int:
        """How many components, alternatives or fields an operation has to do with."""
        inner = getattr(op, "op", None)
        own = len(getattr(op, "members", ())) + len(getattr(op, "heads", ()))
        if isinstance(op, (Replaced, Mapping)) and inner is not None:
            names = getattr(getattr(op, "values", None), "names", ())
            own += 8 + 2 * len(getattr(inner, "members", ())) + 3 * len(names)
        return own

    def _at_work(self, op: Op) -> int:
        """What an operation takes while it is at work, and gives back: three frames at the most, for the element, for
        the operation and for one that is tried or has a handle; a value that is made for it, and what is compared or
        looked through of its value; what leads to the components that are asked for, and the structures that are there
        for them; a bit, a pointer and a value for each component; and a run where it contains an encoding. What has
        no parts has no frame of its own."""
        ways = (len(self.plan.keys) + 2) * _WAY
        if isinstance(op, _LEAVES):
            return 2 * _FRAME + 2 * _VALUE + _RECORD + ways + 64
        frames = _frames(op)
        slots = sum(self.plan.size[key] for key, _ in frames if key in self.plan.size)
        out = 3 * _FRAME + 4 * _VALUE + 3 * _RECORD + ways
        out += len(frames) * (_POINTER + _WAY) + slots * _SLOT
        out += self._members(op) * (1 + _POINTER + _VALUE) + 64
        if isinstance(op, Containing) or _in_order(op):
            out += _FRAME + _RUN + len(self.plan.keys) * _POINTER + 2 * _RECORD
        if isinstance(op, Mapping):
            out += _SPELLED
        return out

    def _kept(self, op: Op, writes: bool) -> int:
        """What lasts of an operation: for a decoder the values that it makes, for an encoder what it keeps of an
        element from one time over the value to the next."""
        run = self.told * (_RECORD + _SPELLED) if isinstance(op, Containing) else 0
        if writes:
            noted = id(op) in self.plan.noted
            kept = _NODE + (_SPELLED if self.texts else 0) if noted else 0
            return kept if isinstance(op, PerLeaf) else run + _RECORD + kept
        if isinstance(
            op, PerLeaf
        ):  # its value is the element's, and a string's octets end on an eighth one
            return 8 if _type_form(op) in ("BITS", "OCTETS", "TEXT") else 0
        out = run + (self._members(op) + 2) * _VALUE + _RECORD
        return out + (_SPELLED if isinstance(op, Mapping) else 0)

    def _data(self) -> tuple[int, int]:
        """The octets that the elements of strings take for each octet of a message, and for an element without bits
        where there can be one."""
        rate, empty = 1, 0
        for op in self.ops:
            each, bits = 0, 8
            if isinstance(op, PerLeaf):
                kind = resolve(op.kind)
                if _type_form(op) == "TEXT":
                    each = 4
                    if kind.universal != Universal.UTF8_STRING:
                        alphabet = per._alphabet_of(kind)
                        bits = per.char_bits_for(kind.universal, alphabet, op.variant)[0]
            elif isinstance(op, String):
                each = 4 if op.category == "characterstring" else 1
                sizes = [len(code) for code, _, _ in _Tables._codes(op)] if op.op.chain else []
                bits = min(sizes) if sizes else op.op.width or 0
            if each and not bits:
                empty = max(empty, each)
            if each:
                rate = max(rate, -(-8 * each // max(bits, 1)))
        return rate, empty

    @staticmethod
    def _may_be_empty(op: Op) -> bool:
        """Whether an operation may take no bits at all, as far as the plan says: what has a size of its own does not."""
        seen: set[int] = set()

        def sized(one: Op) -> Sized:
            if id(one) in seen:
                return Sized()
            seen.add(id(one))
            return one.sized([sized(part) for part in one.made_of()])

        return not sized(op).bits

    def text(self) -> str:
        names = ("deep", "again", "lap", "read", "read_each", "read_empty", "write", "write_each")
        return _struct("needs", **{name: getattr(self, name) for name in (*names, "write_octet")})


#: The operations that have no parts, and so no frame but that of their element, or of one that is tried.
_LEAVES = (PerLeaf, Number, Blank, Truth, Checksum)
#: The operations of a set of PER. An encoder that has no others never reads back what it wrote: no handle, no
#: checksum and no end of a container is in its way.
_OF_PER = (PerLeaf, PerParts, PerChoice, PerList, Containing)


class _NotTold(Exception):
    """A plan of which the memory is not told: it leads back into itself where nothing is counted."""


def _among(op: Op, ops: list[Op]) -> bool:
    return any(op is one for one in ops)


def _is_list(op: Op) -> bool:
    return isinstance(op, Repetition) and not isinstance(op, String)


def _frames(op: Op) -> list[tuple[object, Want | None]]:
    """The structures that are there while an operation is at work, and what is wanted of each."""
    out = [*getattr(op, "frames", ()), *((key, want) for key, want, _ in getattr(op, "heads", ()))]
    if isinstance(op, Replaced) and op.flag is not None:
        out.append(op.flag)
    return out


#: The determinants whose field an encoder sets.
_SETS = (SET, FLAG_SET)


def _told_by(op: Op) -> Iterator[Told]:
    """The determinants of an operation: of its place and its space, of its elements or alternatives, and of whether its
    components are there."""
    pads, starts = getattr(op, "pads", None), [getattr(op, "start", None)]
    found = [getattr(op, name, None) for name in ("told", "by", "flag")]
    found.append(None if pads is None else pads.unused)
    heads = (member for _, _, member in getattr(op, "heads", ()))
    for member in (*getattr(op, "members", ()), *heads):
        if member.optional is not None:
            found.append(member.optional.by)
            starts.append(member.optional.start)
    found += [start.told for start in starts if start is not None]
    return (one for one in found if isinstance(one, Told))


def _element(op: Op, wants: tuple[Want, ...]) -> tuple[bool, list[tuple[Op, tuple[Want, ...]]]]:
    """Whether something is kept of an element itself, and the elements in it with what is wanted of each."""
    marks, children = any(want.used for want in wants), []
    following: Op | None = op
    while following is not None:
        op, following = following, None
        if hasattr(op, "frames"):
            own = tuple(want for _, want in op.frames if want is not None)
            marks |= any(want.used for want in own)
            wants += own
            marks |= getattr(op, "pads", None) is not None
            children += [(member.op, (want,)) for _, want, member in getattr(op, "heads", ())]
            if isinstance(op, Repetition):
                parts = [] if isinstance(op, String) else [op.op]
                marks |= _in_order(op)
            else:
                parts = [member.op for member in op.members]
            for i, one in enumerate(parts):
                children.append((one, tuple(want.next[i] for want in wants if i in want.next)))
        elif isinstance(op, (Tagged, Held, Both, Replaced, Mapping, Containing)):
            following = op.op
            if isinstance(op, Containing) and op.whole is not None:
                marks = True
                children.append((op.whole.op, ()))
            elif isinstance(op, Mapping):
                wants = ()
            elif isinstance(op, Replaced):
                wants = () if op.flag is None else (op.flag[1],)
    return marks, children


# --- the text ---------------------------------------------------------------------------------------------------------

#: The members of the header's structures that have fewer than 64 bits, all of them without a sign.
_NARROW = {
    8: """align.any blank.filled box.fixed box.option box.reversal box.sure chain.count chain.reversible checksum.how
        checksum.octets checksum.whole chosen.aligned chosen.led code.count code.size contents.as_one contents.octets
        gone.side limits.form limits.least limits.most link.chosen list.aligned list.ends list.known list.most
        list.sorted mapping.chosen mapping.each mapping.how mapping.to member.eager member.given member.mapped
        member.whole number.backwards number.is_signed number.tag op.carries op.frames op.kind op.noted order.endless
        order.how pads.left pair.size pair.to_size parts.as_one parts.bitmap parts.canonical pattern.any pattern.other
        per.aligned per.bits per.form per.least per.most per.octets per.on_octet replaced.whole row.size step.flag
        step.op step.text string.form string.turned string.width told.by told.form told.sets value.form value.mark
        want.used whole.ignore whole.reversal whole.strict""",
    16: """codec.keys codec.withins frame.key frame.slots head.key op.within replaced.absent replaced.key
        replaced.layers told.key told.slot want.first want.slots want.ways""",
    32: """align.unit bits.size bounds.empty box.unit handle.positions handle.spans handle.unit held.at held.parts layer.at
        layer.parts layer.strays letters.ranges limits.numbers mapping.count mapping.given mapping.parts mapping.rest
        mapping.strays member.gones member.number order.parts pads.aside parts.heads parts.members per.codes
        needs.lap per.numbers pointer.unit share.part step.count step.pad step.size string.backs string.codes
        way.part whole.unit""",
}
_BITS = {member: bits for bits, members in _NARROW.items() for member in members.split()}


def _number(value: int) -> str:
    """An integer constant that has the value."""
    if -(1 << 31) < value < 1 << 31:
        return str(value)
    if value == _LOW:
        return "(-INT64_C(9223372036854775807) - 1)"
    return f"INT64_C({value})" if value <= _HIGH else f"UINT64_C({value})"


def _quoted(text: str) -> str:
    plain = "".join(
        chr(octet) if 32 <= octet < 127 and octet not in b'"\\?' else f"\\{octet:03o}"
        for octet in text.encode("utf-8", "backslashreplace")
    )
    return f'"{plain}"'


def _struct(kind: str, /, **members) -> str:
    """The initializer of a structure of the header. What stands for nothing is left out."""
    given = []
    for name, value in members.items():
        if value in (None, "", 0, "{0}"):
            continue
        if isinstance(value, int):
            bits = _BITS.get(f"{kind}.{name}", 64)
            if value >= 1 << bits:
                raise NotGenerated(
                    f"the runtime has {bits} bits for `{name}` of a {kind}, and {value} stands here"
                )
            value = _number(int(value))
        given.append(f".{name} = {value}")
    return "{" + ", ".join(given) + "}" if given else "{0}"


def _braces(items: Iterable[str]) -> str:
    return "{" + ", ".join(items) + "}"


#: What stands on a line until it is full: a literal, or anything up to a blank that is not one of ` = `.
_WORDS = re.compile(r'(?:"[^"]*"| = |[^" ])+')


def _folded(text: str, lead: str = "    ", most: int = 118) -> str:
    """A long definition in several lines."""
    lines, line = [], ""
    for word in _WORDS.findall(text):
        if line and len(line) + 1 + len(word) > most:
            lines.append(line)
            line = lead + word
        else:
            line = f"{line} {word}" if line else word
    return "\n".join([*lines, line])


#: The names that the header has for what the plan calls so.
_BY = {
    SET: "BCIR_ECN_BY_FIELD_SET",
    FLAG_SET: "BCIR_ECN_BY_FIELD_SET",
    USED: "BCIR_ECN_BY_FIELD_USED",
    FLAG_USED: "BCIR_ECN_BY_FIELD_USED",
    CONTAINER: "BCIR_ECN_BY_CONTAINER",
    HANDLE: "BCIR_ECN_BY_HANDLE",
    "pointer": "BCIR_ECN_BY_POINTER",
}
_REVERSALS = {
    "": 0,
    "reverse-bits-in-units": "BCIR_ECN_BITS_IN_UNITS",
    "reverse-half-units": "BCIR_ECN_HALF_UNITS",
    "reverse-bits-in-half-units": "BCIR_ECN_BITS_IN_HALF_UNITS",
}
_ENDS = {
    "count": "BCIR_ECN_ENDS_BY_COUNT",
    "space": "BCIR_ECN_ENDS_BY_SPACE",
    "flag": "BCIR_ECN_ENDS_BY_FLAG",
    "pattern": "BCIR_ECN_ENDS_BY_PATTERN",
    "handle": "BCIR_ECN_ENDS_BY_HANDLE",
    "values": "BCIR_ECN_ENDS_BY_VALUE",
}
_SUMS = {
    ChecksumAlgorithm.INTERNET: "BCIR_ECN_SUM_INTERNET",
    ChecksumAlgorithm.CRC32: "BCIR_ECN_SUM_CRC32",
    ChecksumAlgorithm.ZERO_SUM: "BCIR_ECN_SUM_ZERO",
}
_STEPS = {
    "add": "ADD",
    "bit-to-bits": "LISTED",
    "bits-in-list": "LISTED",
    "bits-to-char": "BITS_TO_CHAR",
    "bits-to-int": "BITS_TO_INT",
    "char-in-list": "LISTED",
    "char-to-bits": "CHAR_TO_BITS",
    "divide": "DIVIDE",
    "int-to-bits": "INT_TO_BITS",
    "int-to-chars": "INT_TO_TEXT",
    "int-to-truth": "INT_TO_TRUTH",
    "join-bits": "JOIN",
    "map": "MAP",
    "modulo": "MODULO",
    "multiply": "MULTIPLY",
    "negate": "NEGATE",
    "not": "NOT",
    "split-bits": "SPLIT",
    "truth-to-int": "TRUTH_TO_INT",
}
#: What the runtime does not need to do, as it has the characters and the octets of a string one by one.
_NO_STEPS = ("join-chars", "join-octets", "split-chars", "split-octets")


def _runs(numbers: Iterable[int]) -> list[tuple[int, int]]:
    """Numbers that rise, as ranges."""
    out: list[tuple[int, int]] = []
    for number in numbers:
        if out and out[-1][1] == number - 1:
            out[-1] = out[-1][0], number
        else:
            out.append((number, number))
    return out


class _Tables:
    """The tables of one codec. Each is a definition of its own, in front of all that refer to it. `taken` are the names
    of the whole text, whichever codec has them."""

    def __init__(self, name: str, codec: Codec, taken: set[str]):
        self.name, self.codec, self._taken = name, codec, taken
        self.plan, self.shapes = _Plan(codec.whole), Shapes()
        self._ops = ""  # the name of the operations, which the text gives them behind all that the header has
        self.out: list[str] = []
        self._names: dict[tuple, str] = {}
        self._many: Counter = Counter()
        self._null: dict[tuple[int, int], str] = {}

    # Definitions.

    def _free(self, name: str) -> str:
        """This name, or one like it that nothing else has."""
        while name in self._taken:
            name += "_"
        self._taken.add(name)
        return name

    def _define(self, key: tuple, kind: str, declared: str, text: Callable[[str], str]) -> str:
        """The name of a table: that of the one which has the same `key`, or of a new one."""
        name = self._names.get(key)
        if name is None:
            self._many[kind] += 1
            name = self._names[key] = self._free(f"{self.name}_{kind}_{self._many[kind]}")
            self.out.append(_folded(f"static const {declared.format(name)} = {text(name)};"))
        return name

    def _one(self, kind: str, text: str, of: object = None) -> str:
        """The address of a table with this text. With `of` it is for that thing alone: the runtime tells determinants
        apart by their addresses, so two of them that say the same are two tables."""
        key = (kind, text) if of is None else (kind, id(of))
        return "&" + self._define(key, kind, f"bcir_ecn_{kind} {{}}", lambda _: text)

    def _array(self, kind: str, items: list[str], of: str = "") -> str:
        """The name of an array of these, of the type `of` or of the structures `kind`. Without items there is none."""
        if not items:
            return ""
        text, declared = _braces(items), f"{of or f'bcir_ecn_{kind}'} {{}}[{len(items)}]"
        return self._define((kind, text), kind, declared, lambda _: text)

    # What stands in many of them.

    def _octets(self, octets: bytes) -> str:
        return self._array("octets", [f"0x{octet:02x}" for octet in octets], "uint8_t")

    def _bits(self, bits: str) -> str:
        size = -(-len(bits) // 8)
        octets = int(bits.ljust(8 * size, "0") or "0", 2).to_bytes(size, "big")
        return _struct("bits", octets=self._octets(octets), size=len(bits))

    def _values(self, trees: tuple[Tree, ...]) -> str:
        """The name of an array of values, each of which leads to the next one."""
        items = [self._content(tree) for tree in trees]

        def text(name: str) -> str:
            return _braces(
                _struct(
                    "value",
                    form=f"BCIR_ECN_{tree.form}",
                    mark="BCIR_ECN_BY_DEFAULT" if tree.by_default else 0,
                    count=tree.count,
                    of=item,
                    next=f"&{name}[{i}]" if i < len(trees) else "",
                )
                for i, (tree, item) in enumerate(zip(trees, items), 1)
            )

        declared = f"bcir_ecn_value {{}}[{len(trees)}]"
        return self._define(("value", trees), "value", declared, text)

    def _content(self, tree: Tree) -> str:
        if tree.form in ("INTEGER", "BOOLEAN"):
            return _struct("value", number=tree.content)
        if tree.form in ("BITS", "OCTETS"):
            return _struct("value", octets=self._octets(tree.content))
        if tree.form == "TEXT":
            return _struct("value", text=self._text(tree.content))
        named = isinstance(tree.content, str) or not tree.content
        return _struct("value", first=tree.content if named else self._values(tree.content))

    def _nulls(self, nulls: dict, shape: Shape) -> str:
        """The values that the components of a structure have although nobody gives them one: that of a null, and of a
        structure of these. One of them may stand in others any number of times, and is one array."""
        key = id(nulls), id(shape)
        if key not in self._null:
            trees = []
            for name, part in zip(shape.names, shape.parts):
                value = nulls.get(name, MISSING)
                if isinstance(value, dict):
                    trees.append(Tree("PARTS", len(part.names), self._nulls(value, part)))
                else:
                    trees.append(_scalar(value))
            self._null[key] = self._values(tuple(trees)) if trees else ""
        return self._null[key]

    def _text(self, numbers: Iterable[int]) -> str:
        return self._array("text", [f"{number}u" for number in numbers], "uint32_t")

    def _indices(self, numbers: Iterable[int]) -> str:
        return self._array("at", [f"{number}u" for number in numbers], "uint32_t")

    def _numbers(self, numbers: Iterable[int]) -> str:
        items = [_number(_in_64(number, "an enumeration")) for number in numbers]
        return self._array("items", items, "int64_t")

    def _characters(self, of: Characters, name: str, most: int | None = None) -> str:
        """The characters of a class whose number is no more than `most`."""
        ranges = [(0, 0x10FFFF)]
        if of.universal is not None:
            if _OF_TYPES.get(of.universal) != "TEXT":
                raise NotGenerated(
                    f"{name}: the runtime has no characters of the type {_called(of.universal)}"
                )
            ranges = list(type_characters(of.universal))
        if of.letters is not None:
            letters = [ord(letter) for letter in of.letters]
            ranges = _runs(
                sorted(n for n in letters if any(low <= n <= high for low, high in ranges))
            )
        elif of.universal is None and most is None:
            return ""
        if most is not None:
            ranges = [(low, min(high, most)) for low, high in ranges if low <= most]
        items = [_struct("range", low=low, high=high) for low, high in ranges]
        return self._one(
            "letters", _struct("letters", range=self._array("range", items), ranges=len(items))
        )

    def _limits(self, form: str, low, high, numbers=None, letters: str = "") -> str:
        """What a value has to be. A bound that no number of 64 bits is beyond says nothing."""
        low = None if low is None or low < _LOW else _in_64(low, "a bound")
        high = None if high is None or high > _HIGH else _in_64(high, "a bound")
        among = sorted(numbers or ())
        return _struct(
            "limits",
            form=f"BCIR_ECN_{form}",
            least=low is not None,
            most=high is not None,
            low=low,
            high=high,
            number=self._numbers(among),
            numbers=len(among),
            letters=letters,
        )

    def _limited(self, limits: Limits, name: str) -> str:
        form = _form(limits.category, name)
        letters = self._characters(limits.characters, name) if form == "TEXT" else ""
        return self._limits(form, limits.low, limits.high, limits.numbers, letters)

    # Transforms (24).

    def _chain(self, chain: Chain | None, name: str, before=(), behind=()) -> str:
        """A list of transforms, with steps of the runtime's own `before` and `behind` it."""
        if chain is None:
            return ""
        steps = list(before)
        for i, step in enumerate(chain.steps):
            if step.op not in _NO_STEPS:
                steps.append(self._step(step, _to_characters(chain, i), name))
        steps += behind
        return self._one(
            "chain",
            _struct(
                "chain",
                step=self._array("step", steps),
                count=len(steps),
                reversible=chain.reversible,
            ),
        )

    def _step(self, step: Step, characters: bool, name: str) -> str:
        """One transform. `characters` says that a list goes to these, and not to bits."""
        if step.size > 64:
            raise NotGenerated(
                f"{name}: the runtime has 64 bits or characters for a transform, and {step.size} are needed"
            )
        if step.op == "int-to-chars" and step.each:
            raise NotGenerated(f"{name}: the runtime has no composites of character strings")
        op, pairs, flag = _STEPS[step.op], [], 0
        if step.op == "map":
            pairs = [(low, high, to) for ranges, to in step.table for low, high in ranges]
        elif step.op == "int-to-truth":
            flag = int(step.true is not None) | 2 * int(step.false is not None)
            pairs = [(low, high, 1) for low, high in step.true or ()]
            pairs += [(low, high, 0) for low, high in step.false or ()]
        elif step.op == "int-to-chars":
            flag = step.plus
        elif step.op in ("int-to-bits", "bits-to-int"):
            flag = step.signed
        items = [
            _struct(
                "pair",
                low=_in_64(low, "a transform"),
                high=_in_64(high, "a transform"),
                to=_in_64(to, "a transform") % (1 << 64),
            )
            for low, high, to in pairs
        ]
        if op == "LISTED":
            flag = step.op == "char-in-list"
            items = [self._pair(one, other, flag, characters, name) for one, other in step.table]
        return _struct(
            "step",
            op=f"BCIR_ECN_T_{op}",
            flag=int(flag),
            text=int(op == "LISTED" and characters),
            pad=ord(step.pad) if step.op == "int-to-chars" else 0,
            size=step.size,
            count=len(items),
            number=_in_64(step.number, "a transform"),
            pair=self._array("pair", items),
        )

    @staticmethod
    def _pair(one: str, other: str, from_characters: bool, to_characters: bool, name: str) -> str:
        """What a list has for a character or for some bits."""
        source, size = (ord(one), 0) if from_characters else (int(one or "0", 2), len(one))
        to, to_size = (ord(other), 0) if to_characters else (int(other or "0", 2), len(other))
        if size > 63 or to_size > 64:
            raise NotGenerated(
                f"{name}: the runtime has 63 bits for what a list is of, and 64 for what it is to"
            )
        return _struct("pair", low=source, to=to, size=size, to_size=to_size)

    # Determinants (21.3 to 21.7).

    def _told(self, told: Told, looks: bool = False) -> str:
        """A determinant, or, as a decoder `looks` for what a handle tells, one of an element that may be none."""
        key = slot = 0
        if told.frame is not None:
            key = self.plan.key_of(told.frame)
            if told.frame in self.plan.size:
                slot, _ = self.plan.slots[id(told.want)]
        return _struct(
            "told",
            by=_BY[told.by],
            form="BCIR_ECN_" + _form(told.category, "a determinant"),
            sets=not looks and self.plan.sets(told),
            key=key,
            slot=slot,
            chain=self._chain(told.chain, "a determinant"),
        )

    def _told_at(self, told: Told | None) -> str:
        return "" if told is None else self._one("told", self._told(told), told)

    def _pointer(self, start: Pointer | None, looks: bool = False) -> str:
        if start is None:
            return ""
        text = _struct("pointer", told=self._told(start.told, looks), unit=start.unit)
        return self._one("pointer", text, None if looks else start)

    def _want(self, want: Want) -> str:
        """What is wanted of a place and of what is beneath it."""
        waiting, made = [(want, False)], {}
        while waiting:
            one, done = waiting.pop()
            if not done:
                waiting.append((one, True))
                waiting += [(each, False) for each in one.next.values()]
                continue
            ways = [
                _struct("way", part=i, want=made[id(each)]) for i, each in sorted(one.next.items())
            ]
            first, slots = self.plan.slots[id(one)]
            text = _struct(
                "want",
                first=first,
                slots=slots,
                used=one.used,
                ways=len(ways),
                way=self._array("way", ways),
            )
            made[id(one)] = self._one("want", text)
        return made[id(want)]

    # Places and spaces (22.2 to 22.4, 22.8, 22.9).

    def _align(self, align: Align | None) -> str:
        if align is None:
            return ""
        text = _struct("align", unit=align.unit, any=align.any, fill=self._bits(align.fill))
        return self._one("align", text)

    def _handle(self, shown: Handle | Shown | None) -> str:
        """The handle that an element exhibits, or what something is told by, with the place where a decoder looks."""
        if shown is None:
            return ""
        spans = [_struct("span", low=low, high=high) for low, high in shown.ranges or ()]
        align = getattr(shown, "align", None)
        text = _struct(
            "handle",
            position=self._indices(shown.positions),
            span=self._array("span", spans),
            positions=len(shown.positions),
            spans=len(spans),
            unit=1 if align is None or align.any else align.unit,
            start=self._pointer(getattr(shown, "start", None), looks=True),
            own=self._handle(getattr(shown, "own", None)),
        )
        return self._one("handle", text)

    def _place(self, op: Placed) -> str:
        text = _struct(
            "place",
            align=self._align(op.align),
            start=self._pointer(op.start),
            handle=self._handle(op.handle),
        )
        return "" if text == "{0}" else self._one("place", text)

    def _box(self, op: Box) -> str:
        pads, sure = "", op.sure if isinstance(op, Around) else None
        if op.pads is not None:
            text = _struct(
                "pads",
                left=op.pads.left,
                aside=op.pads.aside,
                before=self._bits(op.pads.before),
                behind=self._bits(op.pads.behind),
                unused=self._told_at(op.pads.unused),
            )
            pads = self._one("pads", text)
        text = _struct(
            "box",
            fixed=op.fixed is not None,
            option=op.option,
            reversal=_REVERSALS[op.reversal],
            sure=sure is not None,
            unit=op.unit,
            size=op.fixed,
            bits=sure,
            told=self._told_at(op.told),
            pads=pads,
        )
        return self._one("box", text)

    # The operations.

    def _number_of(self, op: Number) -> str:
        tag = isinstance(op, Tag)
        return _struct(
            "number",
            is_signed=op.signed,
            backwards=op.backwards,
            tag=tag,
            number=_in_64(op.number, "a tag") if tag else 0,
            limits="" if tag else self._limits("INTEGER", op.low, op.high, op.numbers),
            chain=self._chain(op.chain, op.name),
        )

    def _blank(self, op: Blank) -> str:
        return _struct("blank", filled=op.filled, pattern=self._bits(op.pattern))

    def _pattern(self, one: Pattern) -> str:
        bits = "0" * one.length if one.bits is None else one.bits
        return _struct("pattern", any=one.bits is None, other=one.other, bits=self._bits(bits))

    def _truth(self, op: Truth) -> str:
        return _struct("truth", yes=self._pattern(op.true), no=self._pattern(op.false))

    def _checksum(self, op: Checksum) -> str:
        return _struct(
            "checksum",
            how=_SUMS[op.spec.algorithm],
            whole=op.spec.covers is Coverage.WHOLE,
            octets=op.spec.width // 8,
        )

    def _list(self, op: Repetition) -> str:
        """What ends a repetition (21.7) or a string."""
        if isinstance(op, PerList):
            if per._size_bounds(op.kind)[2]:
                raise _of_a_version(op, "a size", "20.4")
            low, high = per._size_root(op.kind)
            alone = ""
            if _in_order(op):  # each element by itself, in no more bits than it has (X.691 22.1)
                alone = self._one("whole", _struct("whole", op=self._op(op.op), unit=1))
            return _struct(
                "list",
                ends="BCIR_ECN_ENDS_BY_PER",
                most=high is not None,
                aligned=_aligned(op),
                sorted=_in_order(op),
                low=low,
                high=high,
                alone=alone,
            )
        return _struct(
            "list",
            ends=_ENDS[op.ends],
            known=op.count is not None,
            most=op.high is not None,
            low=op.low,
            high=op.high,
            count=op.count,
            each=self._align(op.each),
            flag=self._told_at(op.flag),
            pattern=self._bits(op.pattern),
            shown=self._handle(op.shown),
        )

    def _string(self, op: String) -> str:
        """23.2, 23.4, 23.9."""
        chain, letters, most = op.op.chain, "", None
        codes: list[tuple[str, int, int]] = []
        if chain is not None and [step.op for step in chain.steps] == ["char-to-bits"]:
            most = chain.steps[0].number
        elif chain is not None:
            codes = self._codes(op)
        if op.category == "characterstring":
            letters = self._characters(op.characters, op.name, most)
        back = codes
        if op.ends == "values":
            back = [
                (bits, int(bits_text(value) or "0", 2), value.bit_length)
                for bits, value in op.codes.items()
            ]
        for bits, _, count in (*codes, *back):
            if max(len(bits), count) > 64:
                raise NotGenerated(
                    f"{op.name}: the runtime has 64 bits for an element of a string, or for one that tells its own end"
                )
        return _struct(
            "string",
            list=self._list(op),
            form=f"BCIR_ECN_{_form(op.category, op.name)}",
            turned=op.turned,
            width=op.op.width,
            letters=letters,
            code=self._code(op, sorted(codes, key=lambda one: one[1])),
            back=self._code(op, sorted(back, key=lambda one: one[0])),
            codes=len(codes),
            backs=len(back),
        )

    def _code(self, op: String, codes: list[tuple[str, int, int]]) -> str:
        if len(codes) > MAX_CODES:
            raise NotGenerated(f"{op.name}: BCIR writes no tables of more than {MAX_CODES} codes")
        items = [
            _struct("code", bits=int(bits or "0", 2), value=value, size=len(bits), count=count)
            for bits, value, count in codes
        ]
        return self._array("code", items)

    @staticmethod
    def _codes(op: String) -> list[tuple[str, int, int]]:
        """The bits of each element that has some, and its number."""
        if op.category == "bitstring":
            every = {0: "0", 1: "1"}
        elif op.category == "octetstring":
            every = {i: f"{i:08b}" for i in range(256)}
        else:
            first, letters = op.op.chain.steps[0], op.characters.letters
            if first.op == "char-in-list":
                letters = {letter for letter, _ in first.table}
            elif letters is None:
                letters = map(chr, range(min(first.number, MAX_CODES) + 1))
            every = {ord(letter): letter for letter in letters}
        out = []
        for number, one in every.items():
            try:
                out.append((op.op.code(one), number, 1))
            except EcnError:  # no list has it
                continue
        return out

    # What a set of PER encodes itself.

    def _per(self, op: PerLeaf) -> str:
        """X.691 12 to 18 and 30."""
        form, kind = _type_form(op), resolve(op.kind)
        members = {}
        if form == "INTEGER":
            members = self._per_number(op, kind)
        elif form == "TEXT":
            members = self._per_text(op, kind)
        elif form in ("BITS", "OCTETS"):
            if kind.named_bits:
                raise NotGenerated(f"{op.name}: BCIR writes no tables for named bits (X.691 16.2)")
            members = self._per_size(op, kind, 17 if form == "BITS" else 3)
        return _struct("per", form=f"BCIR_ECN_{form}", aligned=_aligned(op), **members)

    def _per_number(self, op: PerLeaf, kind) -> dict:
        if kind.universal == Universal.ENUMERATED:
            if kind.enum_extensible:
                raise _of_a_version(op, "an enumeration", "14.3")
            numbers = [
                number for number, _ in sorted(kind.enum_indices().items(), key=lambda i: i[1])
            ]
            return {"number": self._numbers(numbers), "numbers": len(numbers)}
        (low, high), extensible = per._value_bounds(kind)
        if extensible:
            raise _of_a_version(op, "an integer's constraint", "13.1")
        if low is None:  # whatever the greatest number is, PER does not see it (X.691 13.2.4)
            above = op.bounded is not None and high is not None
            limits = self._one("limits", self._limits("INTEGER", None, high)) if above else ""
            return {"limits": limits}
        _in_64(low, "a bound")
        high = None if high is None else _in_64(high, "a bound")
        return {"least": 1, "most": high is not None, "low": low, "high": high}

    @staticmethod
    def _per_size(op: PerLeaf, kind, apart: int) -> dict:
        """The bounds of a size. The ALIGNED variant has the elements begin an octet unless their number is fixed, below
        64K, and all of them take fewer than `apart` bits (X.691 16.9 to 16.11, 17.6 to 17.8)."""
        low, high, extensible = per._size_bounds(kind)
        if extensible:
            raise _of_a_version(op, "a size", "16.6, 17.3, 30.4")
        small, great = per._size_root(kind)
        on_octet = _aligned(op) and (high is None or low != high or high >= apart)
        return {"most": great is not None, "small": small, "great": great, "on_octet": on_octet}

    def _per_text(self, op: PerLeaf, kind) -> dict:
        if (
            kind.universal == Universal.UTF8_STRING
        ):  # its size and its alphabet are none that PER sees
            of, limits = Characters(kind.universal, None), ""
            low, high = per._size_root(kind)
            if op.bounded is not None and (low or high is not None):
                limits = self._one("limits", self._limits("TEXT", low, high))
            return {"octets": 1, "letters": self._characters(of, op.name), "limits": limits}
        alphabet = per._alphabet_of(kind)
        bits, forward, _ = per.char_bits_for(kind.universal, alphabet, op.variant)
        letters = None if alphabet is None else frozenset(alphabet)
        codes = [ord(letter) for letter in sorted(forward, key=forward.get)] if letters else []
        low, high, _ = per._size_bounds(kind)  # X.691 30.5.6, 30.5.7
        return {
            "bits": bits,
            **self._per_size(op, kind, 0),
            "on_octet": _aligned(op) and per.characters_aligned(low, high, bits),
            "letters": self._characters(Characters(kind.universal, letters), op.name),
            "letter": self._text(codes),
            "codes": len(codes),
        }

    # Constructors.

    def _presence(self, how: Presence | None) -> str:
        """23.11."""
        if how is None:
            return ""
        text = _struct(
            "presence",
            name=_quoted(how.name),
            by=self._told(how.by),
            align=self._align(how.align),
            start=self._pointer(how.start),
            shown=self._handle(how.shown),
        )
        return self._one("presence", text, how)

    def _gone(self, op: Op, side: str = "") -> list[str]:
        """22.3.3.1: the pointers of what encodes a component, which lead nowhere where that is absent."""
        out = []
        if isinstance(op, Placed) and op.start is not None:
            text = _struct("gone", start=self._pointer(op.start), name=_quoted(op.name), side=side)
            out.append(text)
        if isinstance(op, Both):
            out += self._gone(op.op, "BCIR_ECN_ENCODERS")
            out += self._gone(op.other, "BCIR_ECN_DECODERS")
        elif isinstance(op, Tagged):
            out += self._gone(op.tag, side) + self._gone(op.op, side)
        elif isinstance(op, (Replaced, Mapping, Containing)):
            out += self._gone(op.op, side)
        return out

    def _member(self, member: Member, number: int = 0, basic: bool = True) -> str:
        """A component, or an alternative with its `number`. BASIC-PER leaves a DEFAULT of a type with parts to the
        sender, who writes it here (X.691 19.5)."""
        component, otherwise = member.component, ""
        if member.has_default:
            _comparable(component.type, member.op.name)
            otherwise = self._values((self.shapes.of(member.op).tree(component.default, True),))
        eager = member.mapped and (
            component is None or (basic and per._is_composite(component.type))
        )
        gone = [] if member.optional is None and not member.mapped else self._gone(member.op)
        return _struct(
            "member",
            op=self._op(member.op),
            optional=self._presence(member.optional),
            otherwise=otherwise,
            shown=self._handle(member.shown),
            given=component is not None,
            whole=member.whole,
            mapped=member.mapped,
            eager=eager,
            number=number,
            gones=len(gone),
            gone=self._array("gone", gone),
        )

    def _parts(self, op: Concatenation) -> str:
        """23.5, and X.691 19 and 21."""
        canonical = 0
        if isinstance(op, PerParts):
            if op.kind.extensible:
                raise _of_a_version(op, "a structure", "19.1")
            if op.rules is PerRules.CANONICAL:
                canonical = "BCIR_ECN_AT_THE_END" if op.as_one else "BCIR_ECN_AT_ONCE"
        elif op.order == "random":
            raise NotGenerated(
                f"{op.name}: BCIR writes no tables for an order that is random (X.692 22.10.4)"
            )
        order = [i for i, _ in op._sequence()]
        mapped = any(member.mapped for member in op.members)
        if mapped and len(op.members) > MAX_BITMAP:
            raise NotGenerated(
                f"{op.name}: BCIR writes no tables for a bitmap in more than {MAX_BITMAP} components (X.691 19.3)"
            )
        heads = [
            _struct(
                "head",
                key=self.plan.key_of(key),
                want=self._want(want),
                member=self._member(member),
            )
            for key, want, member in op.heads
        ]
        members = [self._member(one, basic=not canonical) for one in op.members]
        return _struct(
            "parts",
            member=self._array("member", members),
            order="" if order == sorted(order) else self._indices(order),
            members=len(op.members),
            heads=len(heads),
            head=self._array("head", heads),
            each=self._align(op.each),
            bitmap=mapped,
            canonical=canonical,
            as_one=isinstance(op, PerParts) and op.as_one,
        )

    def _chosen(self, op: Alternatives) -> str:
        """23.1, and X.691 23."""
        by, aligned = "", False
        if isinstance(op, PerChoice):
            if op.kind.extensible:
                raise _of_a_version(op, "a choice", "23.5")
            order, aligned = list(op.root), _aligned(op)
        else:
            order, by = op._index(), self._told(op.by)
        members = [self._member(one, order.index(i)) for i, one in enumerate(op.members)]
        parts = _struct(
            "parts",
            member=self._array("member", members),
            order=self._indices(order),
            members=len(members),
            as_one=isinstance(op, PerChoice) and op.as_one,
        )
        led = any(one.shown is not None and one.shown.led for one in op.members)
        return _struct("chosen", parts=parts, by=by, aligned=aligned, led=led)

    # What stands around another operation.

    def _others(self, others, shape: Shape) -> dict:
        """What the components of a structure have to which nobody gives a value."""
        nulls = self._nulls(others.nulls, shape) if others.nulls else ""
        may = [shape.names.index(name) for name in others.may]
        return {"others": nulls, "stray": self._indices(may), "strays": len(may)}

    def _replaced(self, op: Replaced) -> str:
        """22.1."""
        shape, layers = self.shapes.of(op.op), []
        for name, others in zip(op.names, op.others):
            at = shape.names.index(name)
            layers.append(
                _struct("layer", at=at, parts=len(shape.names), **self._others(others, shape))
            )
            shape = shape.parts[at]
        key, want = (None, None) if op.flag is None else op.flag
        return _struct(
            "replaced",
            layer=self._array("layer", layers),
            layers=len(layers),
            absent=0xFFFF if op.absent is None else op.absent,
            whole=op.whole,
            key=0 if want is None else self.plan.key_of(key),
            want="" if want is None else self._want(want),
        )

    def _mapping(self, op: Mapping) -> str:
        """17.4 and 19."""
        values, source = op.values, self.shapes.of(op)
        how, make = next(row[1:] for row in _MAPPED if isinstance(values, row[0]))
        empty = "" if op.empty is MISSING else self._values((source.tree(op.empty),))
        limits = getattr(values, "limits", None)
        return _struct(
            "mapping",
            how=f"BCIR_ECN_M_{how}",
            empty=empty,
            limits="" if limits is None else self._limited(limits, op.name),
            **make(self, op, values, source, self.shapes.of(op.op)),
        )

    def _fields(self, op, values: _Fields, source: Shape, target: Shape) -> dict:
        """19.3."""
        each = values.only is not None
        shape = target.parts[0] if each else target
        names = (values.only,) if each else source.names
        held = "" if values.held is None else self._held(values.held, source, 0, op.name)
        return {
            "each": each,
            "parts": len(shape.names),
            "given": len(names),
            **self._others(values.others, shape),
            "at": self._indices(map(shape.names.index, names)),
            "held": "" if not held else self._one("held", held),
        }

    def _held(self, held: _Held, shape: Shape, at: int, name: str) -> str:
        """19.3.13: what the source has for the values of a place, and of those within it."""
        parts = []
        for one, inner in held.parts.items():
            i = 0 if shape.form == "LIST" else shape.names.index(one)
            parts.append((i, self._held(inner, shape.parts[i], i, name)))
        limits = (
            "" if held.limits is None else self._one("limits", self._limited(held.limits, name))
        )
        items = [text for _, text in sorted(parts)]
        return _struct(
            "held", at=at, parts=len(items), limits=limits, part=self._array("held", items)
        )

    def _listed(self, op, values: _Listed, source: Shape, target: Shape) -> dict:
        """19.2."""
        pairs = [*zip(values.backward.values(), values.forward.values())]
        return {
            "count": len(pairs),
            "from": self._values(tuple(_scalar(one) for one, _ in pairs)),
            "into": self._values(tuple(_scalar(other) for _, other in pairs)),
        }

    def _transformed(self, op, values: _Transformed, source: Shape, target: Shape) -> dict:
        """19.4. The runtime has the octets of a string one by one, and most transforms want all its bits as one."""
        chain, before, behind = values.chain, [], []
        if source.form == "OCTETS" and chain.source.name == "bitstring":
            before = [_struct("step", op="BCIR_ECN_T_JOIN", size=8)]
        if target.form == "OCTETS" and chain.result.name == "bitstring":
            behind = [_struct("step", op="BCIR_ECN_T_SPLIT", size=8)]
        return {
            "to": f"BCIR_ECN_{target.form}",
            "chain": self._chain(chain, op.name, before, behind),
        }

    def _in_order(self, op, values: _Ordered, source: Shape, target: Shape) -> dict:
        return {"source": self._order(values.source), "target": self._order(values.target)}

    def _order(self, order) -> str:
        """19.5: values in their order."""
        starts, more = (), {}
        if isinstance(order, _Numbers):
            how, starts, parts = "NUMBERS", order.starts, len(order.ranges)
            ranges = [
                _struct(
                    "range",
                    low=_in_64(low, "an order"),
                    high=_in_64(_HIGH if high is None else high, "an order"),
                )
                for low, high in order.ranges
            ]
            more = {"range": self._array("range", ranges)}
        elif isinstance(order, _Row):
            how, parts = "ROW", len(order.values)
            more = {"value": self._values(tuple(map(_scalar, order.values)))}
        else:
            chosen = isinstance(order, _Chosen)
            how, orders = ("CHOSEN", order.orders) if chosen else ("SINGLE", (order.order,))
            starts, parts = order.starts if chosen else (), len(orders)
            items = list(map(self._order, orders))
            more = {"order": self._array("orders", items, "bcir_ecn_order *const")}
        if order.count is not None and order.count > _HIGH:
            raise NotGenerated("the runtime has no order of 2**63 values or more (X.692 19.5)")
        text = _struct(
            "order",
            how=f"BCIR_ECN_O_{how}",
            endless=order.count is None,
            parts=parts,
            count=order.count,
            start=self._array("start", list(map(_number, starts)), "uint64_t"),
            **more,
        )
        return self._one("order", text)

    def _same(self, op, values: _Same, source: Shape, target: Shape) -> dict:
        """19.5.13."""
        links = [_struct("link", chosen=chosen) for _, chosen in values.names]
        return {"count": len(links), "link": self._array("link", links)}

    def _distributed(self, op, values: _Distributed, source: Shape, target: Shape) -> dict:
        """19.6."""
        shares = [
            _struct(
                "share",
                low=_in_64(low, "a range"),
                high=_in_64(high, "a range"),
                part=target.names.index(name),
            )
            for low, high, name in values.ranges
        ]
        parts = len(target.names)
        return {
            "chosen": values.chosen,
            "count": len(shares),
            "parts": parts,
            "rest": parts if values.rest is None else target.names.index(values.rest),
            "share": self._array("share", shares),
        }

    def _to_bits(self, op, values: _ToBits, source: Shape, target: Shape) -> dict:
        """19.7."""
        if any(size > 64 for *_, size in values.forward):
            raise NotGenerated(f"{op.name}: the runtime maps integers to 64 bits at most")
        rows = [
            _struct(
                "row",
                low=_in_64(low, "a range"),
                high=_in_64(high, "a range"),
                start=start,
                size=size,
            )
            for low, high, start, size in values.forward
        ]
        return {"count": len(rows), "row": self._array("row", rows)}

    def _whole(self, whole: Whole) -> str:
        """25."""
        outer = whole.outer
        text = _struct(
            "whole",
            op=self._op(whole.op),
            unit=outer.unit,
            fill=self._bits(outer.fill),
            reversal=_REVERSALS[outer.reversal],
            ignore=outer.added in ("silently-ignore", "signal-application"),
            strict=whole.strict,
        )
        return self._one("whole", text)

    def _contents(self, op: Containing) -> str:
        """22.11."""
        if op.whole is None:
            raise NotGenerated(
                f"{op.name}: BCIR writes no tables for contents by the rules after ENCODED BY (X.692 22.11.2.2)"
            )
        octets = op.kind.universal == Universal.OCTET_STRING
        as_one = getattr(op, "as_one", False)
        return _struct("contents", whole=self._whole(op.whole), octets=octets, as_one=as_one)

    def _op(self, op: Op) -> str:
        return f"&{self._ops}[{self.plan.number[id(op)]}]"

    def _operation(self, op: Op) -> str:
        """The table of an operation, which leads to all that it has."""
        _, kind, make = _row(op)
        frames = [
            _struct(
                "frame",
                key=self.plan.key_of(key),
                slots=self.plan.size[key],
                want="" if want is None else self._want(want),
            )
            for key, want in getattr(op, "frames", ())
            if key in self.plan.size
        ]
        of = ""
        if make is not None:
            member = kind.lower()
            of = f"{{.{member} = {self._one(member, make(self, op), op if member == 'chosen' else None)}}}"
        own = isinstance(op, Box) and not isinstance(op, (PerParts, PerList))
        behind = op.tag if isinstance(op, Tagged) else op.other if isinstance(op, Both) else None
        one = isinstance(op, (Repetition, Tagged, Held, Replaced, Both, Mapping, Containing))
        return _struct(
            "op",
            kind=f"BCIR_ECN_OP_{_NAMES.get(kind, kind)}",
            carries=op.carries,
            noted=id(op) in self.plan.noted,
            frames=len(frames),
            within=self.plan.within[id(op)],
            name=_quoted(op.name),
            frame=self._array("frame", frames),
            place=self._place(op) if isinstance(op, Placed) else "",
            box=self._box(op) if own else "",
            op=self._op(op.op) if one and not isinstance(op, String) else "",
            **{"with": "" if behind is None else self._op(behind), "of": of},
        )

    def text(self) -> str:
        """All of the tables, and the codec itself."""
        self._ops = self._free(f"{self.name}_op")
        ops = [self._operation(op) for op in self.plan.ops]
        whole, of = self._whole(self.codec.whole), f"{self._ops}[{len(ops)}]"
        rows = "\n".join(_folded(f"    {op},", "        ") for op in ops)
        try:
            needs = self._one("needs", _Needs(self.plan, self.codec.whole).text())
        except _NotTold:
            needs = ""
        codec = _struct(
            "codec",
            whole=whole,
            keys=len(self.plan.keys),
            withins=max(self.plan.within.values()),
            needs=needs,
        )
        return "\n".join(
            (
                f"static const bcir_ecn_op {of};",
                *self.out,
                f"static const bcir_ecn_op {of} = {{\n{rows}\n}};",
                _folded(f"const bcir_ecn_codec {self.name} = {codec};") + "\n",
            )
        )

    def enumerators(self) -> str:
        """For each structure of the values the numbers of its components, and for each choice those of its alternatives,
        by the names that lead there first."""
        waiting = [(self.shapes.of(self.codec.whole.op), (self.name,))]
        seen, out = set(), []
        for shape, path in waiting:
            if id(shape) in seen:
                continue
            seen.add(id(shape))
            rows = []
            for i, part in enumerate(shape.parts):
                name = shape.names[i] if shape.names else None
                at = path if name is None else (*path, _c_ident(name))
                waiting.append((part, at))
                if name is None:
                    continue
                rows.append(f"{self._free('_'.join(at))} = {i}")
            if rows:
                out.append(_folded(f"enum {{ {', '.join(rows)} }};"))
        return "".join(f"{one}\n" for one in out)


def _to_characters(chain: Chain, i: int) -> bool:
    """Whether the step `i` of a list gives characters, and not bits: what the one behind it takes says it."""
    if i + 1 < len(chain.steps):
        return chain.steps[i + 1].op in ("join-chars", "char-in-list", "char-to-bits")
    return chain.result.name in ("character", "characterstring")


def _aligned(op) -> bool:
    """Whether an operation of PER is one of the ALIGNED variant."""
    return op.variant is PerVariant.ALIGNED


def _comparable(kind, name: str) -> None:
    """That two values of a type are one only where all their parts are."""
    waiting, seen = [kind], set()
    for one in waiting:
        one = resolve(one)
        if id(one) in seen:
            continue
        seen.add(id(one))
        if isinstance(one, SetOf) or (isinstance(one, Primitive) and one.named_bits):
            raise NotGenerated(
                f"{name}: BCIR writes no tables for a DEFAULT of a type in which there is a SET OF, or named bits"
            )
        if isinstance(one, SequenceOf):
            waiting.append(one.element)
        elif isinstance(one, (Sequence, Set)):
            waiting += [component.type for component in one.components]
        elif isinstance(one, Choice):
            waiting += [component.type for component in one.alternatives]


#: For each way of mapping values its name in the header, and what writes it.
_MAPPED = (
    (_Fields, "FIELDS", _Tables._fields),
    (_Listed, "VALUES", _Tables._listed),
    (_Transformed, "TRANSFORMS", _Tables._transformed),
    (_Ordered, "ORDERED", _Tables._in_order),
    (_Same, "SAME", _Tables._same),
    (_Distributed, "DISTRIBUTION", _Tables._distributed),
    (_ToBits, "BITS", _Tables._to_bits),
)
#: For each operation the member of the union that the header has for it, and what writes that. The first row that fits
#: counts.
_KINDS = (
    (Number, "NUMBER", _Tables._number_of),
    (Blank, "BLANK", _Tables._blank),
    (Truth, "TRUTH", _Tables._truth),
    (Checksum, "CHECKSUM", _Tables._checksum),
    (String, "STRING", _Tables._string),
    (PerLeaf, "PER", _Tables._per),
    (Concatenation, "PARTS", _Tables._parts),
    (Alternatives, "CHOSEN", _Tables._chosen),
    (Repetition, "LIST", _Tables._list),
    (Tagged, "TAGGED", None),
    (Held, "HELD", None),
    (Replaced, "REPLACED", _Tables._replaced),
    (Both, "BOTH", None),
    (Mapping, "MAPPING", _Tables._mapping),
    (Containing, "CONTENTS", _Tables._contents),
)
#: And the operations that have no table.
_NONE = (
    (BerLeaf, "BCIR writes no tables for BER, DER and CER (X.692 18.2)"),
    ((Open, PerOpen), _NOT_OPEN),
    (Options, "BCIR writes no tables for the options of an encoder (X.692 17.7)"),
)
#: Where the operation has another name than the member.
_NAMES = {"MAPPING": "MAPPED", "CONTENTS": "CONTAINING"}


def generate(codecs: dict[str, Codec], *, prefix: str) -> CSource:
    """C for some codecs that `plan` made. For each of them, by the name that it has here, there is a constant
    `<prefix><name>` for the two functions of `bcir_ecn_codec.h`, and for each structure in its values there are
    enumerators with the numbers of the components, and for each choice with those of the alternatives."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix):
        raise ValueError(f"cgen_ecn_codec: the prefix {prefix!r} is not a C identifier")
    names = {name: prefix + _c_ident(name) for name in codecs}
    if len(set(names.values())) < len(names):
        raise ValueError(f"cgen_ecn_codec: two of the codecs {', '.join(names)} have one name in C")
    taken = set(names.values())
    tables = [_Tables(names[name], codec, taken) for name, codec in codecs.items()]
    numbers = [
        one.enumerators() for one in tables
    ]  # what the header has comes before the names of the tables
    texts = [one.text() for one in tables]
    first = "/* Generated by bcir.asn1.cgen_ecn_codec -- do not edit. */\n"
    guard, header_name = f"{prefix.upper()}CODEC_H", f"{prefix}codec.h"
    declared = "\n".join(
        f"\n{more}extern const bcir_ecn_codec {one.name};" for one, more in zip(tables, numbers)
    )
    return CSource(
        header=f'{first}#ifndef {guard}\n#define {guard}\n#include "bcir_ecn_codec.h"\n{declared}\n\n#endif\n',
        source=f'{first}#include "{header_name}"\n\n' + "\n".join(texts),
        entry_points=tuple(names.values()),
        header_name=header_name,
        links=("bcir_ecn_codec.c",),
    )


__all__ = ["MAX_CODES", "NOTHING", "NotGenerated", "Shape", "Shapes", "Tree", "generate", "plan"]
