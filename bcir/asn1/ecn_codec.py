"""Encodings written and read bit by bit, as encoding objects say: Rec. ITU-T X.692 (02/2021) clauses 21 to 23 and 25.

`ecn_plan` makes of a structure and the set that encodes it a graph of the operations below, one for each place and the
object there. All that the specification alone decides is in it already: which conditional encoding holds, how many
bits a space has, which field a determinant means. An operation writes a value at a position and reads one from there;
a position counts the bits from the alignment point (22.2).

A value is what the other rails have: an int, a bool, a str, bytes, a `BitString`, a dict of components, a list of
repeated elements, the pair of a name and a value for alternatives. Bits are a str of 0 and 1.

Fields that a determinant sets. A length stands before what it is the length of (22.4.3.7), so `Whole.write` goes over
a value several times. A field that nothing has said yet takes no bits; what stands behind it says its value, and the
next time that is there. The encoding stands once a time says what the time before did. What is wrong only as long as
the lengths are (`Writer.complain`) counts in that last time alone; so does a number that a field cannot say, in the
place of which it has another one until then. Lengths that never settle are refused.

Of the options that an object gives (17.7), an encoder takes the first that has an encoding for the value: each stands
until it is refused, or until a complaint made within it is there in the last time as well.

What a hostile encoding can cost. No size, count or pointer that an encoding says is believed beyond its last bit; what
takes no bits is counted for the whole message (`schema.empty_element`), a component as well as an element of a list,
and a caller may keep a message to fewer of these than every message may have (`Bounds`); a
structure within itself is held to the nesting that every rail has (`schema.through`); and an element is read only to
see whether it is there as often as elements stand within one another, since behind one that is not nothing stands
(`Reader.tried`). A value costs what it has, but for the units that a field in it asks of an encoder's option (22.4.3.4):
no more than `MAX_BITS` bits. A bound that is reached is an answer to nothing (`schema.BoundReached`).

Readings, where the text leaves something open or says two things:

* An integer or a tag whose space the whole encoding ends (OUTER) takes the bits that #OUTER would add behind it, where
  that makes a whole number of its units: it is "right justified in the remaining octets" (D.1.5.4). So does all that an
  encoder may give more units than it needs.
* Fewer bits before the end of the whole encoding than #OUTER's unit has are the padding of that unit (25.3.4) where
  they are no encoding of what could stand there and are what its object adds: others are a damaged element. An encoder
  whose padding, or whose handles, could be taken for something else reads what it wrote, and refuses a value that does
  not come back.
* The end of a container is that of its value, without the padding of its space (22.4.4.3).
* A number has one bit at least, zero as a positive-int too. By the table of 23.7.3.4 it would have none; but a space has
  a positive number of units (23.7.3.8, 23.7.3.9), the encoding of the number is that of X.690 8.3 (23.7.3.5), and what
  INT-TO-BITS makes of zero is a single bit (24.8.11). 23.15.3.2 says so of the numbers of tags alone.
* What stands behind the contents of a string is passed over for `signal-application` as it is for `silently-ignore`
  (25.3.5), and the value has no place for the signal. For `next-value` it is refused, since nobody can go on there. Of
  a whole encoding `Codec.read` says how many bits it has.
* Where the specification alone fixes how many bits a value has, a decoder knows where it ends: nothing has to tell how
  many bits of its space are unused (21.4.6, 22.8.4.1), where a space ends whose bits are turned over (22.12.4.1) or a
  container that something in it refers to (21.3.6), and what #OUTER adds behind it is no part of its space. No size is
  derived from the bounds of an integer, nor for a value in which something is aligned.
* A value has no bits "through optionality" (22.10.2.7) where a component is absent in it, in whatever depth, and all
  others never have a bit. An empty list or string leaves no component out.
* A component that is absent has no alignment by its concatenation (22.10.3.5), and that of its own optionality object
  before it is known to be absent (23.11.3.1), but for ALIGNED TO ANY, which only a pointer tells.
* Nor does a pointer lead to it (22.3.3.1), whatever tells that it is absent: those of the objects for its optionality,
  its tag and the component itself are zero, and those of each option, where the field of one is there. This is not said
  of what would stand within the component, nor of an alternative that is not taken.
* ALIGNED TO ANY leads to the first place that is so many units behind the pointer as its transforms and its field can
  say (22.2.3.2, 22.3.3.2). The units count from where the component of the field begins, with its tag (17.5.18).
* A handle stands where the element would begin: behind its alignment, or where its pointer leads (22.2.4.2, 22.9.1.5).
  A pointer that says what no encoder makes it say leads to nothing. If more than one alternative or option is told so,
  the encoding is refused; that is why an encoder that has such pointers reads what it wrote. Of the components in a
  random order, that which begins first comes first.
* What an object does only on one side (17.6) is written and read on that side: pointers, and where a handle is looked
  for.
* A space that varies has the fewest units that hold its value (23.3.3.2 and the like), and a decoder takes no other,
  where the encoder has no option.
* The pattern that ends a repetition is no beginning of what stands from any element on, the elements behind it and the
  pattern itself taken together: that is what a decoder compares (22.7.4.9), and 22.7.3.12 has one element alone."""

from __future__ import annotations

import contextlib
from copy import copy
from dataclasses import dataclass, field, replace
from math import gcd
from typing import NamedTuple

from .ecn_bcir import Beginnings, ChecksumAlgorithm, ChecksumSpec, Coverage, checksum
from .ecn_defined import (
    CONTAINER,
    FLAG_USED,
    HANDLE,
    MAX_BITS,
    POINTER,
    USED,
    Align,
    Handle,
    Outer,
    Pattern,
)
from .ecn_notation import EcnError
from .ecn_transforms import Chain, bits_of, from_bits, octets_of, sized_bits, to_bits, within
from .schema import (
    MAX_EMPTY_ELEMENTS,
    _RECURSION_LEVEL,
    MAX_RECURSION,
    TEXT,
    Contained,
    Enclosing,
    Unread,
    contents_rule,
    _made,
    _or_itself,
    _told,
    _whole_octets,
    as_contained,
    BoundReached,
    choice_parts,
    contained_value,
    empty_element,
    fewer_empty,
    from_contents,
    from_open,
    has_open_default,
    holds_default,
    one_message,
    open_octets,
    opened,
    placed,
    require_components,
    require_items,
    string_octets,
    through,
    typed_value,
    unknown_components,
    ways_told,
)
from .schema import _plain as _without_resolved
from .tags import Universal
from .tlv import Asn1Error
from .values import BitString, value_shown

#: 25.3.5: the ADDED BITS DECODING with which a decoder goes on behind the contents of a string.
_PASSED_OVER = ("silently-ignore", "signal-application")

#: How often a value is gone over before its lengths count as ones that never settle. Each level of lengths whose own
#: size depends on their value takes one time more.
MAX_TURNS = 100
#: How often a value is gone over from the start because options are given up for the next ones (17.7).
MAX_CHOICES = 1000
#: And how many numbers on each side it tries for a field that cannot say the one it is told, or places for an element
#: whose pointer cannot say the first.
MAX_LOOKED = 4096


class Exceeded(EcnError, BoundReached):
    """A bound on what one value may cost to write or to read."""


class _Missing:
    """No value: of a component that has none given, or that is absent."""

    def __repr__(self) -> str:
        return "no value"


MISSING = _Missing()


# --- bits ----------------------------------------------------------------------------------------------------------


def repeated(pattern: str, size: int) -> str:
    """`size` bits of the pattern, from its first one on, over and over (22.2.3.3)."""
    return (pattern * (size // len(pattern) + 1))[:size] if size else ""


def turned_over(bits: str, unit: int, how: str) -> str:
    """22.12.3: the units of the bits with their order changed. The same again gives the bits back."""
    half = unit // 2
    out = []
    for i in range(0, len(bits), unit):
        one = bits[i : i + unit]
        if how == "reverse-bits-in-units":
            out.append(one[::-1])
        elif how == "reverse-half-units":
            out.append(one[half:] + one[:half])
        else:
            out.append(one[:half][::-1] + one[half:][::-1])
    return "".join(out)


def bits_text(value: BitString) -> str:
    """The bits of a bitstring's value."""
    size = value.bit_length
    return f"{int.from_bytes(value.octets, 'big') >> value.unused:0{size}b}" if size else ""


def bitstring(bits: str) -> BitString:
    """And the value that has these."""
    return BitString(octets_of(bits + "0" * (-len(bits) % 8)), -len(bits) % 8)


def _plain(value):
    """The value of a field as a transform has it."""
    return bits_text(value) if isinstance(value, BitString) else value


# --- what determinants refer to --------------------------------------------------------------------------------------


class Want:
    """The components of a structure that references name, as the numbers of the parts lead to them."""

    __slots__ = ("next", "used")

    def __init__(self):
        self.next: dict[int, Want] = {}
        self.used = False

    def to(self, path: tuple[int, ...]) -> Want:
        at = self
        for step in path:
            at = at.next.setdefault(step, Want())
        return at

    def every(self):
        """This one and all beneath it."""
        yield self
        for one in self.next.values():
            yield from one.every()


class Spot:
    """An element in one encoding, which something may refer to: `number` tells it from every other, the same each time
    that a value is gone over. It starts at `start`, behind its alignment, with its tag if it has one. Of a container,
    `end` is where its value ends, `closed` what its end has ended, and `bounded` whether a reader knows that end while it
    is inside. An element that is `done` contains nothing that is still to come. `op` is what encodes it."""

    __slots__ = ("number", "start", "end", "value", "closed", "bounded", "done", "op")

    def __init__(self, number: int, start: int, end: int | None = None, bounded: bool = False):
        self.number, self.start, self.end, self.bounded = number, start, end, bounded
        self.value, self.closed, self.done, self.op = MISSING, None, False, None


@dataclass(eq=False)
class Told:
    """A determinant (21.3 to 21.7) where it is used. `frame` and `want` are the field or the container, the whole
    encoding where `frame` is None; `chain` the transforms, of what is told into the field's value where the field is
    set, and of that into what is told where it is used."""

    by: str
    frame: object = None
    want: Want | None = None
    chain: Chain | None = None
    #: The category of the field, whose values are bitstrings where that says so.
    category: str = "integer"

    @property
    def used(self) -> bool:
        return self.by in (USED, FLAG_USED)

    @property
    def outer(self) -> bool:
        """Whether this is the end of the whole encoding."""
        return self.by == CONTAINER and self.frame is None

    def spot(self, run: _Run, name: str) -> Spot:
        if self.frame is None:
            return run.outer
        spot = run.env.get(self.frame, {}).get(self.want)
        if spot is None:
            raise EcnError(f"{name}: what tells it does not stand before it (X.692 22.4.2.6)")
        return spot

    def before(self, run: _Run) -> bool:
        """Whether the field that tells it is there, and stands before what is at work."""
        return self.want in run.env.get(self.frame, ())

    def says(self, what):
        """The value of a field that is set to tell this."""
        value = what if self.chain is None else self.chain.apply(what)
        return bitstring(value) if self.category == "bitstring" else value


@dataclass(eq=False)
class Pointer:
    """22.3: the field that says how many units of `unit` bits behind it the element starts."""

    told: Told
    unit: int


Wanted = tuple  # of (the elements of one structure that are there, `Want`)


def further(way: Wanted, i: int) -> Wanted:
    """What is wanted of the `i`th part."""
    return tuple((there, want.next[i]) for there, want in way if i in want.next)


def forget(way: Wanted) -> None:
    """The elements beneath these places are those of an earlier repetition, or of none."""
    for there, want in way:
        for one in want.every():
            there.pop(one, None)


# --- one message ------------------------------------------------------------------------------------------------------


def in_octets(name: str, fn, *args):
    """What `fn` gives, which has octets of BER for what a value contains: that is how the values of this rail have it.
    What stands in a string and nothing tells the type of may have none; what a later version added is as it came."""
    try:
        return fn(*args)
    except (EcnError, BoundReached):
        raise
    except Asn1Error as error:
        raise EcnError(f"{name}: what it contains has no octets by BER: {error}") from None


class _Run:
    """What is known in the middle of a message: the elements that references may mean, for each structure around, and
    the operations that are at work. `around` is the run that this one is a complete encoding in."""

    #: Whether what an encoder does counts, where a decoder takes something else for it (17.6).
    mirror = True

    def __init__(self, outer: Spot, unit: int, around: _Run | None = None):
        self.env: dict[object, dict[Want, Spot]] = {}
        #: How many elements there were, the whole encoding, and the unit that #OUTER fills it up to.
        self.count, self.outer, self.unit = 0, outer, unit
        #: What is at work in the message, with the level of nesting that it was entered at last, the runs around this one
        #: counted.
        self._open: dict[Op | int, int] = {} if around is None else around._open
        #: The SEQUENCE or SET value at work, whose components may tell the types of others (X.682 10.7).
        self.enclosing: Enclosing | None = None if around is None else around.enclosing
        #: The checksums of this encoding and where they stand, one behind another (`ecn_bcir`).
        self.sums: list[tuple[int, Checksum]] = []

    def note(self, number: int, pos: int, way: Wanted) -> tuple[Spot, bool]:
        """The element that begins at `pos`, and whether something refers to it."""
        spot, wanted = Spot(number, pos), False
        self.count += 1
        for there, want in way:
            if want.used:
                there[want] = spot
                wanted = True
        return spot, wanted

    def deeper(self, op: Op, fn, *args):
        """`fn(*args)`, a part of the constructor `op`. Within itself it is one level of nesting deeper, unless one that
        stands between the two has counted that level already, as each `Reference` of the other rails counts one."""
        body = op if op.body is None else id(op.body)
        level, last = _RECURSION_LEVEL.get(), self._open.get(body)
        again = last == level
        if again and level >= MAX_RECURSION:
            raise Exceeded(
                f"{op.name} is within itself deeper than {MAX_RECURSION} levels, the bound every rail keeps on a "
                f"recursive type"
            )
        self._open[body] = level + 1 if again else level
        try:
            return through("ECN", op, fn, *args) if again else fn(*args)
        finally:
            if last is None:
                del self._open[body]
            else:
                self._open[body] = last

    def container(self, told: Told, name: str) -> Spot:
        """The container whose end is to tell something."""
        raise NotImplementedError

    def nowhere(self, start: Pointer, name: str) -> None:
        """22.3.3.1: the element that a pointer would lead to is absent, so it is zero."""
        raise NotImplementedError

    def close(self, told: Told, name: str, pos: int) -> None:
        """The end of the container ends an element at `pos`, or says that one is absent: nothing may follow (22.4.2.7,
        22.5.2.10, 22.7.2.8), no bit and no element."""
        container, here = self.container(told, name), (self.count, pos)
        if container.closed not in (None, here):
            raise EcnError(
                f"{name} stands behind what the end of its container ends (X.692 22.4.2.7)"
            )
        container.closed = here

    def ended(self, spot: Spot, name: str, pos: int) -> None:
        """The value of the container `spot` ends at `pos`."""
        if spot.closed not in (None, (self.count, pos)):
            raise EcnError(f"{name}: something stands behind what its end ends (X.692 22.4.2.7)")


@dataclass(eq=False)
class _Lasting:
    """What lasts for all times over a value: the numbers of the elements, the encodings within it that are complete by
    themselves, and which of its options an element has, each by the number of the element."""

    names: dict[tuple, int] = field(default_factory=dict)
    made: dict[int, str] = field(default_factory=dict)
    taken: dict[int, int] = field(default_factory=dict)
    #: What a field has as long as it cannot say the number that is told to it, by what tells that.
    instead: dict[Told, object] = field(default_factory=dict)

    def number(self, *place) -> int:
        """The number of an element, by that of the one around it and its place there."""
        return self.names.setdefault(place, len(self.names))


@dataclass(frozen=True)
class _Choice:
    """An element that has `many` options (17.7), by its number, and the one around it that has some."""

    number: int
    many: int
    name: str
    around: _Choice | None


def _none_left(name: str, many: int, error: Asn1Error) -> EcnError:
    return EcnError(
        f"{name}: no option of {many} encodes the value (X.692 17.7.6); by the last one, {error}"
    )


class Writer(_Run):
    """One time over a value. `known` has what the time before said of the fields that determinants set, by the number of
    the element, and `shifts` how many bits it had before the values that lean to the right."""

    def __init__(
        self,
        known: dict,
        shifts: dict,
        unit: int,
        lasting: _Lasting,
        around: Writer | None = None,
    ):
        super().__init__(Spot(-1, 0, bounded=True), unit, around)
        self.known, self.said = known, {}
        self.shifts, self.moved = shifts, {}
        self.lasting = lasting
        self.given: dict[int, tuple[str, object]] = {}
        self.unknown: list[str] = []
        #: What is wrong as things are, and the element with options that was at work then.
        self.complaints: list[tuple[Asn1Error, _Choice | None]] = []
        self._choice: _Choice | None = None
        #: The elements whose option was given up in this time.
        self.left: set[int] = set()
        #: The element at work and the next one in it.
        self._in, self._next = -1, 0
        #: Whether a reader could take something for something else, which only reading it tells.
        self.doubt = False
        #: The pointers that can say no place where an element could begin.
        self._lost: set[Told] = set()

    def complain(self, error: str | Asn1Error) -> None:
        if isinstance(error, str):
            error = EcnError(error)
        self.complaints.append((error, self._choice))

    def _named(self) -> int:
        """The number of the next element, the same each time that the value is gone over."""
        return self.lasting.number(self._in, self._next)

    def option(self, op: Options, value, pos: int, way: Wanted, spot: Spot) -> str:
        """The bits of an element by the option that it has as yet. Where that has none for the value, the next time takes
        the next one. The parts of the element have other numbers in each."""
        here = self._in  # an option that has options itself is no element of its own
        i = self.lasting.taken.setdefault(here, 0)
        held = self._in, self._next, self._choice
        self._in, self._next = self.lasting.number(here, 0, i), 0
        self._choice = _Choice(here, len(op.members), op.name, self._choice)
        try:
            return op.members[i].op.encode(self, value, pos, way, spot)
        except BoundReached:
            raise
        except Asn1Error as error:
            if not self._leave(self._choice):
                raise _none_left(op.name, len(op.members), error) from None
            return ""
        finally:
            self._in, self._next, self._choice = held

    def _leave(self, choice: _Choice | None) -> bool:
        """Whether an element has another option for the next time: this one, or the nearest around it."""
        taken = self.lasting.taken
        while choice is not None:
            if choice.number in self.left:
                return True
            if taken[choice.number] + 1 < choice.many:
                taken[choice.number] += 1
                self.left.add(choice.number)
                return True
            choice = choice.around
        return False

    def gives_way(self) -> bool:
        """Whether other options are to be tried, as what was wrong with some is wrong in the last time, too."""
        for _error, choice in self.complaints:
            self._leave(choice)
        return bool(self.left)

    def complete(self, whole: Whole, value) -> str:
        """An encoding within this one that is complete by itself. The fields of this one are not in reach of it."""
        number = self._named()
        self._next += 1
        made = self.lasting.made
        if number not in made:
            made[number] = whole.write(value, self)
        return made[number]

    def element(self, op: Op, value, pos: int, way: Wanted = ()) -> str:
        """The bits of `value` by `op`, which starts at `pos` or, aligned, behind it."""
        around = self._in, self._next
        spot, wanted = self.note(self._named(), pos, way)
        self._in, self._next, spot.op = spot.number, 0, op
        try:
            return self._bits_of(op, value, pos, way, spot, wanted)
        except Asn1Error as error:
            raise _placed(op, error) from None
        finally:
            self._in, self._next = around[0], around[1] + 1
            spot.done = True

    def _bits_of(self, op: Op, value, pos: int, way: Wanted, spot: Spot, wanted: bool) -> str:
        if value is not MISSING or not op.carries:
            if wanted and op.carries:
                self.given[spot.number] = op.name, value
            spot.value = value
            return op.encode(self, value, pos, way, spot)
        if not wanted:
            raise EcnError(f"{op.name}: no value is given for it, and nothing sets it (X.692 21.3)")
        value = self.known.get(spot.number, MISSING)
        if value is MISSING:
            self.unknown.append(op.name)
            return ""
        spot.value = value
        try:
            return op.encode(self, value, pos, way, spot)
        except Asn1Error as error:
            self.complain(error)
            return ""

    def say(self, told: Told, what, name: str) -> None:
        """What `told` is to tell: the field gets it, or, where the encoder uses the field, has to say it (21.3.4)."""
        spot = told.spot(self, name)
        if told.used:
            got = self.asked(told, name)
            if got is not None and got != what:
                self.complain(
                    f"{name}: what tells it says {value_shown(got)}, and it is {value_shown(what)} (X.692 21.3.5)"
                )
            return
        try:
            value = told.says(what)
        except EcnError as error:
            self.complain(f"{name}: {error}")
            value = self._instead(told, what, spot)
        else:
            wrong = _untaken(spot.op, value)
            if wrong is not None:
                self.complain(wrong)
                value = self._instead(told, what, spot)
        if value is MISSING:
            return
        held = self.said.setdefault(spot.number, value)
        if held != value:
            self.complain(
                f"{name}: one field is set to {value_shown(held)} and to {value_shown(value)} (X.692 21.3.4)"
            )

    def _instead(self, told: Told, what, spot: Spot):
        """What stands in a field that cannot say this. A number may be another one once all fields have their bits, so this
        one has to have its own: with what it said the time before, or with any value that it can have."""
        if spot.number in self.known or isinstance(what, bool):
            return self.known.get(spot.number, MISSING)
        held = self.lasting.instead
        if told not in held:
            held[told] = _any_value(told, what, spot)
        return held[told]

    def leap(self, start: Pointer, spot: Spot, at: int, step: int) -> int:
        """22.2.3.2, for ALIGNED TO ANY: the first place from `at` on, in steps of so many bits, that the pointer can say.
        Without one, the first that is a whole number of its units behind it."""
        away, both = at - spot.start, gcd(step, start.unit)
        if away % both:
            return at
        units = start.unit // both
        away += -away // both * pow(step // both, -1, units) % units * step
        step *= units
        if start.told not in self._lost:
            for one in range(away, away + MAX_LOOKED * step, step):
                if _said(start.told, one // start.unit, spot) is not MISSING:
                    return spot.start + one
            self._lost.add(start.told)
        return spot.start + away

    def nowhere(self, start: Pointer, name: str) -> None:
        self.say(start.told, 0, name)

    def asked(self, told: Told, name: str):
        """What the field says that an encoder uses, None as long as it has no value."""
        value = told.spot(self, name).value
        if value is MISSING:
            return None
        try:
            return _plain(value) if told.chain is None else told.chain.apply(_plain(value))
        except EcnError as error:
            self.complain(f"{name}: {error}")
            return None

    def container(self, told: Told, name: str) -> Spot:
        """One whose end a reader knows while it is inside (21.3.6)."""
        spot = told.spot(self, name)
        if spot.done or not spot.bounded:
            raise EcnError(
                f"{name}: the container that ends it is not around it, or nothing tells its own end "
                f"(X.692 21.3.6, 22.4.2.7)"
            )
        return spot

    def check(self) -> None:
        """What counts in the last time: fields with a value, and the one that they were to have."""
        for error, choice in self.complaints[:1]:
            raise error if choice is None else _none_left(choice.name, choice.many, error)
        if self.unknown:
            raise EcnError(
                f"{self.unknown[0]}: no value is given for it, and nothing sets it (X.692 21.3)"
            )
        for number, (name, value) in self.given.items():
            if number in self.said and _plain(self.said[number]) != _plain(value):
                raise EcnError(
                    f"{name}: the value given is {value_shown(value)}, and what it tells is "
                    f"{value_shown(self.said[number])} "
                    f"(X.692 21.3.4)"
                )


class Reader(_Run):
    """The bits of a message from the position `start` on. `mirror` has the encoder read what it wrote itself (17.6)."""

    def __init__(
        self,
        bits: str,
        says: Outer,
        mirror: bool = False,
        around: Reader | None = None,
    ):
        super().__init__(Spot(-1, 0, len(bits)), says.unit, around)
        self.says, self.mirror = says, mirror
        #: The bits that are at hand, and the position of the first of them.
        self._bits, self._base = bits, 0
        #: The bits as octets, by the bit of an octet that the first of them is.
        self._octets: dict[int, bytes] = {}
        #: The elements that are read only to see whether they are there, and what was closed since the first of them.
        self._trying: set[tuple[Op, int, int]] = set()
        self._closed: list[tuple[Spot, object]] = []

    def bits(self, start: int, stop: int) -> str:
        return self._bits[start - self._base : stop - self._base]

    def octets(self, pos: int) -> tuple[bytes, int]:
        """The bits as octets, one of which begins at `pos`, and which one that is."""
        first, shift = divmod(pos - self._base, 8)
        held = self._octets.get(shift)
        if held is None:
            last = len(self._bits) - (len(self._bits) - shift) % 8
            held = self._octets[shift] = octets_of(self._bits[shift:last])
        return held, first

    def element(self, op: Op, pos: int, end: int, way: Wanted = ()) -> tuple[object, int]:
        """The value by `op` at `pos`, and where it ends, `end` being behind the last bit that it may have."""
        spot, _ = self.note(self.count, pos, way)
        try:
            value, after = op.decode(self, pos, end, way, spot)
        except Asn1Error as error:
            raise _placed(op, error) from None
        spot.value, spot.done = value, True
        if after == pos:
            empty_element("ECN", op)
        return value, after

    def heard(self, told: Told, name: str):
        """What a determinant tells."""
        value = told.spot(self, name).value
        if value is MISSING:
            raise EcnError(f"{name}: what tells it does not stand before it (X.692 22.4.2.6)")
        value = _plain(value)
        if told.chain is None:
            return value
        return told.chain.apply(value) if told.used else told.chain.back(value)

    def nowhere(self, start: Pointer, name: str) -> None:
        if self.number_of(start.told, name):
            raise EcnError(
                f"{name}: it is absent, and its pointer leads somewhere (X.692 22.3.3.1)"
            )

    def number_of(self, told: Told, name: str) -> int:
        """What a determinant tells that is no negative number."""
        out = self.heard(told, name)
        if out < 0:
            raise EcnError(f"{name}: what tells its size says {value_shown(out)}")
        return out

    def container(self, told: Told, name: str) -> Spot:
        spot = told.spot(self, name)
        if spot.end is None or spot.done:
            raise EcnError(f"{name}: the end of its container is not known (X.692 21.3.6)")
        return spot

    def end_of(self, told: Told, name: str, end: int) -> int:
        """The end of the container that ends an element (22.4.4.3). That is `end`, where what the element stands in ends,
        if nothing is behind it but what #OUTER added."""
        stop = self.container(told, name).end
        return end if self.is_padding(told, end, stop) else stop

    def is_padding(self, told: Told | None, pos: int, end: int) -> bool:
        """Whether the bits from `pos` on may be what #OUTER added to fill its last unit (25.3.4)."""
        return told is not None and told.outer and end - pos < self.unit

    def close(self, told: Told, name: str, pos: int) -> None:
        if self._trying:
            container = self.container(told, name)
            self._closed.append((container, container.closed))
        super().close(told, name, pos)

    def tried(self, op: Op, pos: int, end: int, fn, *args) -> tuple[object, int] | None:
        """`fn(*args)`, an element by `op` for which there may be too few bits, or None where there is none: those from
        `pos` on are the ones that #OUTER adds. Any others are an element that is damaged. Behind an element that the end
        of the encoding said is not there stands none (22.5.2.10, 22.7.2.8), so none is tried."""
        here = op, pos, end
        if self.outer.closed is not None:
            return None
        if here in self._trying:
            raise EcnError(f"{op.name}: it is within itself, and no bit stands between")
        closed, sums = len(self._closed), len(self.sums)
        self._trying.add(here)
        try:
            return fn(*args)
        except BoundReached:
            raise
        except Asn1Error:
            if self.bits(pos, end) != repeated(self.says.fill, end - pos):
                raise
        finally:
            self._trying.remove(here)
        del self.sums[sums:]
        while len(self._closed) > closed:
            container, before = self._closed.pop()
            container.closed = before
        return None

    def turned(self, start: int, bits: str, fn, *args):
        """`fn(*args)` with these bits from `start` on."""
        held, sums = (self._bits, self._base, self._octets), len(self.sums)
        self._bits, self._base, self._octets = bits, start, {}
        try:
            out = fn(*args)
        finally:
            self._bits, self._base, self._octets = held
        _none_turned(self, sums)
        return out

    def complete(self, whole: Whole, bits: str) -> tuple[object, int]:
        """The value of an encoding within this one that is complete by itself, and how many of the bits it takes."""
        return whole.read(bits, self)

    def again(self) -> Reader:
        """This reader as it is here, for a place that is read once what stands behind it is."""
        out = Reader(self._bits, self.says, self.mirror, self)
        out.outer, out.count = copy(self.outer), self.count
        out._base, out._octets = self._base, self._octets
        out.env = {
            key: {want: copy(spot) for want, spot in there.items()}
            for key, there in self.env.items()
        }
        return out

    def shows(self, shown: Shown, pos: int, end: int) -> int | None:
        """Where an element begins that exhibits the handle, the reader being at `pos`: behind its alignment, or where its
        pointer leads. The positions of the handle's bits count from there (22.9.1.5). None where there is no such one."""
        if self.mirror and shown.own is not None:
            shown = shown.own
        first = _behind(shown.align, pos)
        if shown.start is not None:
            try:
                to = _led(self, shown.start, shown.of)
            except EcnError:  # its field is not there, or says what no encoder of the element does
                return None
            if to is None or to < first:
                return None
            first = to
        if first + shown.positions[-1] >= end:
            return None
        handle = "".join(self.bits(first + at, first + at + 1) for at in shown.positions)
        return first if within(int(handle, 2), shown.ranges) else None

    def told_by(self, members: tuple[Member, ...], pos: int, end: int) -> list[int]:
        """The parts whose handles are there, by their numbers, that which begins first before the others. There is more
        than one only where pointers lead to more than one place."""
        places = [(self.shows(member.shown, pos, end), i) for i, member in enumerate(members)]
        return [i for _, i in sorted(one for one in places if one[0] is not None)]

    def the_one(self, op: Alternatives | Options, pos: int, end: int, what: str) -> int:
        """The part that a handle tells, of those of `op`, of which one stands there."""
        here = self.told_by(op.members, pos, end)
        if len(here) != 1:
            raise EcnError(f"{op.name}: {'more than one' if here else 'no'} handle tells {what}")
        return here[0]


# --- operations -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Shown:
    """The handle that every encoding of the element `of` exhibits: its bits, the numbers that they can be, and what leads
    to the element. `own` is that of an encoder where a decoder is to look for it elsewhere (17.6)."""

    name: str
    positions: tuple[int, ...]
    ranges: tuple[tuple[int, int], ...]
    align: Align | None = None
    start: Pointer | None = None
    of: str = ""
    own: Shown | None = None

    @property
    def led(self) -> bool:
        """Whether a reader has to follow a pointer to see it."""
        return self.start is not None or (self.own is not None and self.own.led)


class Sized(NamedTuple):
    """What the plan alone says of the bits that the values of a place have: how many, None where that differs or is not
    known, and whether there can be none because optional components are absent."""

    bits: int | None = None
    bare: bool = False


def _either(sizes: list[Sized]) -> Sized:
    """What is so whichever of these stands there."""
    bits = {one.bits for one in sizes}
    return Sized(bits.pop() if len(bits) == 1 else None, any(one.bare for one in sizes))


@dataclass(eq=False)
class Op:
    """An encoding of the values of one place. `name` says which place that is."""

    name: str = ""

    #: Whether the place has a value of its own, which has to be given or to be set.
    carries = True
    #: Whether X.691 11.1 says how it stands alone, being encoded by an object of PER's own whose set has none for #OUTER:
    #: how many bits it is filled up to a multiple of where a bit string contains it (11.1.3.2, 11.1.4), else 0.
    complete = 0
    #: The components of a constructor's structure, the same ones wherever the class stands that has it (17.1.7), by which a
    #: structure within itself is known.
    body = None

    @property
    def target_name(self) -> str:
        return self.name

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        raise NotImplementedError

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        raise NotImplementedError

    def same(self, given, read) -> bool:
        """Whether a value that was read is the one that was given."""
        return type(given) is type(read) and given == read

    def alike(self, other: Op) -> bool:
        """Whether another operation, for the same type by another name, gives the same encodings."""
        return self is other

    def shows(self) -> Shown | None:
        """The handle that the object exhibits."""
        return None

    def made_of(self) -> tuple[Op, ...]:
        """The operations whose bits are among its own."""
        return ()

    def sized(self, parts: list[Sized]) -> Sized:
        """What the plan says of its bits, by what it says of those of `made_of`."""
        return Sized()

    def beneath(self, i: int) -> tuple[Op, ...]:
        """What encodes the `i`th part, for a reference that leads there."""
        raise EcnError(f"{self.name}: a reference leads into it, and it has no parts to refer to")

    def gone(self, run: _Run) -> None:
        """The element is absent, which is optional, and its pointers say so (22.3.3.1)."""

    def takes(self, value) -> None:
        """Refuses a value that is told to a field and that it has no encoding for, as far as the value alone says so."""


def _as_given(op: Op, given, read) -> bool:
    """Whether an element that was read is the one that was given. One that has a value and was given none was set by the
    encoder, which refuses it where nothing sets it (21.3)."""
    return (given is MISSING and op.carries) or op.same(given, read)


def _untaken(op: Op, value) -> Asn1Error | None:
    """What is wrong with a value for a field."""
    try:
        op.takes(value)
    except Asn1Error as error:
        return _placed(op, error)
    return None


def _placed(op: Op, error: Asn1Error) -> Asn1Error:
    """A refusal with the element that it is for. A built-in rule, a transform and a mapping do not know it."""
    if type(error) in (Asn1Error, EcnError) and not str(error).startswith("#"):
        error = EcnError(f"{op.name}: {error}")
    return error


def _said(told: Told, what: int, spot: Spot):
    """The value with which a field says this, if it can have that."""
    try:
        value = told.says(what)
    except EcnError:
        return MISSING
    return value if _untaken(spot.op, value) is None else MISSING


def _any_value(told: Told, near: int, spot: Spot):
    """A value that a field can have: a number around this one, a small one, or the value that says such a number."""
    more = range(near + 1, near + MAX_LOOKED)
    less = range(near - 1, max(-1, near - MAX_LOOKED), -1)
    for one in (*more, *less, *range(MAX_LOOKED)):
        if told.category == "integer" and _untaken(spot.op, one) is None:
            return one
        value = _said(told, one, spot)
        if value is not MISSING:
            return value
    return MISSING


def _behind(align: Align | None, pos: int) -> int:
    """The first place from `pos` on that an alignment allows. That for ALIGNED TO ANY only a pointer tells a reader."""
    return pos if align is None or align.any else pos + -pos % align.unit


def _start(run: Writer, align: Align | None, start: Pointer | None, pos: int, name: str) -> int:
    """22.2.3, 22.3.3: where an element starts that would start at `pos`; its pointer says so. ALIGNED TO ANY takes the
    fewest bits that the pointer can say."""
    at = pos if align is None else pos + -pos % align.unit
    if start is None:
        return at
    spot = start.told.spot(run, name)
    if align is not None and align.any:
        at = run.leap(start, spot, at, align.unit)
    units, rest = divmod(at - spot.start, start.unit)
    if rest or not units:
        run.complain(
            f"{name}: no number of units leads from its pointer to it (X.692 22.3.3.1, 22.3.4.2)"
        )
    run.say(start.told, units or 1, name)  # the field may take no bits when it says 0
    return at


def _found(
    run: Reader, align: Align | None, start: Pointer | None, pos: int, end: int, name: str
) -> int:
    """22.2.4, 22.3.4: where an element starts for a decoder that is at `pos`, whatever the bits before it are."""
    at = _behind(align, pos)
    if start is not None:
        to = _led(run, start, name)
        if to is None:
            raise EcnError(f"{name}: its pointer says that it is absent (X.692 22.3.4.2)")
        if to < at:
            raise EcnError(f"{name}: its pointer leads backwards (X.692 22.3.4.3)")
        at = to
    if at > end:
        raise EcnError(f"{name}: the encoding ends before it")
    return at


def _led(run: Reader, start: Pointer, name: str) -> int | None:
    """Where a pointer leads, None where it says that nothing is there."""
    units = run.number_of(start.told, name)
    return start.told.spot(run, name).start + units * start.unit if units else None


@dataclass(eq=False)
class Placed(Op):
    """An element that is aligned, that a pointer may lead to, and that may exhibit a handle."""

    align: Align | None = None
    start: Pointer | None = None
    handle: Handle | None = None

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        at = spot.start = _start(run, self.align, self.start, pos, self.name)
        bits = self._put(run, value, at, way, spot)
        if self.handle is not None:
            self._exhibits(run, bits)
        return bits if self.align is None else repeated(self.align.fill, at - pos) + bits

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        spot.start = _found(run, self.align, self.start, pos, end, self.name)
        return self._take(run, spot.start, end, way, spot)

    @property
    def _moved(self) -> bool:
        """Whether bits stand before the element whose number depends on where it stands."""
        return self.start is not None or (self.align is not None and self.align.unit > 1)

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        """The bits of the element, which starts at `at`."""
        raise NotImplementedError

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        raise NotImplementedError

    def _exhibits(self, run: Writer, bits: str) -> None:
        """22.9.3.1: the handle's number is one of those that the object says."""
        positions = self.handle.positions
        if positions[-1] >= len(bits):
            run.complain(
                f"{self.name}: its encoding has no bit at position {positions[-1]} of its handle (X.692 22.9.3.1)"
            )
            return
        number = int("".join(bits[at] for at in positions), 2)
        if self.handle.ranges is not None and not within(number, self.handle.ranges):
            run.complain(
                f"{self.name}: its handle is {value_shown(number)}, none of its values (X.692 22.9.3.1)"
            )

    def shows(self) -> Shown | None:
        one = self.handle
        if one is None:
            return None
        return Shown(one.name, one.positions, self._numbers(), self.align, self.start, self.name)

    def _numbers(self) -> tuple[tuple[int, int], ...]:
        return self.handle.ranges

    def gone(self, run: _Run) -> None:
        if self.start is not None and self.start.told.before(run):
            run.nowhere(self.start, self.name)


@dataclass(eq=False)
class Padding:
    """22.8: the bits set aside at the side that the value leans on, those before and behind it, repeated, and what tells
    how many of the space are unused, None where that need not be told."""

    left: bool
    aside: int
    before: str
    behind: str
    unused: Told | None = None


@dataclass(eq=False)
class Box(Placed):
    """An element in a space of its own (22.4), of units of `unit` bits: `fixed` bits, or what `told` or the value itself
    says. `option` lets an encoder take more units than the fewest."""

    fixed: int | None = None
    unit: int = 1
    told: Told | None = None
    option: bool = False
    pads: Padding | None = None
    reversal: str = ""

    @property
    def aside(self) -> int:
        return 0 if self.pads is None else self.pads.aside

    #: The bits that a space which varies has to hold beside those of the value.
    more = 0

    @property
    def longer(self) -> bool:
        """Whether an encoder may give a value more units than it needs."""
        return self.option

    @property
    def known(self) -> bool:
        """Whether something tells the end of the space, and its value need not."""
        return self.fixed is not None or self.told is not None

    @property
    def bounded(self) -> bool:
        """Whether a reader knows where the value in it ends before it has read that."""
        return self.known and (self.pads is None or self.pads.unused is not None)

    def _least(self, bits: int) -> int:
        """The bits of the smallest space that varies and holds a value of so many."""
        return self._units(bits) * self.unit if self.unit else bits

    def _spaced(self, bits: int | None) -> int | None:
        """The bits of an element whose value always has so many, None where they differ, or where it is not known."""
        if self._moved or self.option:
            return None
        return self.fixed if self.fixed is not None or bits is None else self._least(bits)

    # Writing.

    def _filled(self, run: Writer, bits: str, at: int, spot: Spot) -> str:
        """The space that has `bits` for its value (22.4.3, 22.8.3, 22.12.3)."""
        unused = self._total(run, len(bits), at, spot) - len(bits)
        pads = self.pads
        if pads is None:
            if unused:
                run.complain(
                    f"{self.name}: {unused} bits of its space are unused, and no VALUE-PADDING says how (X.692 22.8)"
                )
            return self._reversed(bits + "0" * unused)
        if unused < pads.aside:
            run.complain(
                f"{self.name}: JUSTIFIED sets {pads.aside} bits aside, where {unused} are unused (X.692 22.8.2.1)"
            )
        aside = min(pads.aside, unused)
        before = aside if pads.left else unused - aside
        run.moved[spot.number] = before
        if pads.unused is not None:
            run.say(pads.unused, unused, self.name)
        out = repeated(pads.before, before) + bits + repeated(pads.behind, unused - before)
        return self._reversed(out)

    def _reversed(self, bits: str) -> str:
        if not self.reversal or not bits:
            return bits
        return turned_over(bits, self.unit or len(bits), self.reversal)

    def _total(self, run: Writer, needed: int, at: int, spot: Spot) -> int:
        """The bits of the space for a value that has so many (22.4.3)."""
        needed += self.more
        if self.fixed is not None:
            try:
                self._fitting(needed)
            except EcnError as error:
                run.complain(error)
            return max(self.fixed, needed)
        units = -(-needed // self.unit)
        if self.told is None:
            return units * self.unit
        if self.told.by == CONTAINER:
            total = self._to_the_end(run, units, at) * self.unit
            run.close(self.told, self.name, at + total)
            return total
        # 22.4.3.4: the field that says more is the encoder's option
        if self.option and self.told.used:
            more = run.asked(self.told, self.name) or 0
            if more > units:
                if more * self.unit > MAX_BITS:
                    raise Exceeded(
                        f"{self.name}: {value_shown(more)} units of its space are asked for, and more than {MAX_BITS} "
                        "bits are not taken: a bound of BCIR's own"
                    )
                units = more
        run.say(self.told, units, self.name)
        return units * self.unit

    def _fitting(self, needed: int) -> None:
        if self.fixed is not None and needed > self.fixed:
            raise EcnError(
                f"{self.name}: {needed} bits do not fit into its space of {self.fixed} (X.692 22.4.3.2)"
            )

    def _to_the_end(self, run: Writer, units: int, at: int) -> int:
        """The units of a space that the end of the container ends: those that #OUTER would fill as well, where an encoder
        may have more than the fewest. A reader takes as many (`_extent`)."""
        if self.told.outer and self.longer:
            units += -(at + units * self.unit) % run.unit // self.unit
        return units

    # Reading.

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        found = super().decode(run, pos, end, way, spot)
        if self.told is not None and self.told.by == CONTAINER:
            run.close(self.told, self.name, found[1])
        return found

    def _extent(self, run: Reader, at: int, end: int, size: int | None = None) -> int | None:
        """Where the space ends that starts at `at` (22.4.4). Where nothing tells it, that is None, or the end of the
        smallest one for a value that is known to have `size` bits; and so it is where #OUTER has added what is behind."""
        least = None if size is None else at + self._least(size)
        if self.fixed is not None:
            stop = at + self.fixed
        elif self.told is None or (self.unit == 0 and self.told.by != CONTAINER):
            stop = least
        elif self.told.by != CONTAINER:
            stop = at + run.number_of(self.told, self.name) * self.unit
        else:
            stop = run.end_of(self.told, self.name, end)
            rest = (stop - at) % (self.unit or 1)
            known = least is not None and least <= stop and not self.option
            if known and run.is_padding(self.told, least, stop):
                rest = stop - least
            if rest and not run.is_padding(self.told, stop - rest, stop):
                raise EcnError(f"{self.name}: its container ends within a unit of its space")
            stop -= rest
        if stop is not None and not at <= stop <= end:
            raise EcnError(
                f"{self.name}: its space of {value_shown(stop - at)} bits is longer than the encoding"
            )
        return stop

    def _inside(self, run: Reader, at: int, stop: int, fn):
        """`fn(first, last)` for the bits of the value in the space from `at` to `stop`, the last one None where only the
        value tells it."""
        if self.reversal:
            return run.turned(
                at, self._reversed(run.bits(at, stop)), self._unpadded, run, at, stop, fn
            )
        return self._unpadded(run, at, stop, fn)

    def _unpadded(self, run: Reader, at: int, stop: int, fn):
        pads = self.pads
        if pads is None:
            return fn(at, stop)
        unused, sure = self._unused(run), self._sure(run)
        if unused is None and sure is not None:
            unused = stop - at - sure
            self._leaves(unused)
        if unused is None:
            return fn(at + pads.aside, None)
        if unused > stop - at:
            raise EcnError(f"{self.name}: more bits are unused than its space has")
        before = pads.aside if pads.left else unused - pads.aside
        return fn(at + before, stop - (unused - before))

    def _sure(self, run: Reader) -> int | None:
        """How many bits the value has, None where nothing but the value has to tell it."""
        return None

    def _unused(self, run: Reader) -> int | None:
        """How many bits of the space are padding, None where only the value tells."""
        told = self.pads.unused
        if told is None:
            return None
        unused = run.number_of(told, self.name)
        self._leaves(unused)
        return unused

    def _leaves(self, unused: int) -> None:
        """That JUSTIFIED has its bits among so many unused ones."""
        if unused < self.aside:
            raise EcnError(
                f"{self.name}: {unused} bits are unused, where JUSTIFIED sets {self.aside} aside (X.692 22.8.2.1)"
            )

    def _spare(self, run: Reader, unused: int) -> None:
        """So many bits of the space are unused, as its value has told."""
        if self.pads is None:
            if unused:
                raise EcnError(f"{self.name}: {unused} bits of its space belong to nothing in it")
            return
        self._leaves(unused)
        if self._unused(run) not in (None, unused):
            raise EcnError(
                f"{self.name}: {unused} bits of its space are unused, and not as many as is told"
            )

    def _made(self, run: Reader, bits: int, at: int, stop: int) -> int | None:
        """Where the space ends that an encoder makes for a value which has so many bits of it: one that varies has the
        fewest units that hold it (23.3.3.2, 23.5.3.2, 23.7.3.9, 23.14.3.4), and behind them, up to `stop`, is only what
        #OUTER adds. None where it makes another one."""
        if self.told is None or self.option:
            return stop
        last = at + self._least(bits)
        return last if last == stop or run.is_padding(self.told, last, stop) else None

    def _units(self, bits: int) -> int:
        return -(-(bits + self.more) // self.unit)

    def _fits(self, run: Reader, bits: int, at: int, stop: int) -> int:
        """`_made`, for a value that has no other space."""
        last = self._made(run, bits, at, stop)
        if last is None:
            raise EcnError(
                f"{self.name}: its space has {(stop - at) // self.unit} units, where {self._units(bits)} hold its value"
            )
        return last


@dataclass(eq=False)
class Number(Box):
    """An integer by an object of #CONDITIONAL-INT (23.7), within the bounds of its class. `numbers` are the values of
    a type that has no others between them."""

    low: int | None = None
    high: int | None = None
    numbers: frozenset[int] | None = None
    signed: bool = True
    #: Whether the bits stand in the opposite order.
    backwards: bool = False
    chain: Chain | None = None

    longer = True

    def sized(self, parts: list[Sized]) -> Sized:
        return Sized(self._spaced(None))

    def _hold(self, value: int) -> None:
        if (self.low is not None and value < self.low) or (
            self.high is not None and value > self.high
        ):
            raise EcnError(f"{self.name}: {value_shown(value)} is outside the bounds of its class")
        if self.numbers is not None and value not in self.numbers:
            raise EcnError(f"{self.name}: {value_shown(value)} is no value of its type")

    def _sent(self, value: int) -> int:
        """The number whose bits stand there for a value."""
        self._hold(value)
        return value if self.chain is None else self.chain.apply(value)

    def takes(self, value) -> None:
        self._fitting(len(to_bits(self._sent(value), self.signed)) + self.more)

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        if not isinstance(value, int) or isinstance(value, bool):
            raise EcnError(
                f"{self.name}: an integer is needed, and {type(value).__name__} is given"
            )
        return self._written(run, self._sent(value), at, spot)

    @property
    def more(self) -> int:
        return self.aside

    def _written(self, run: Writer, number: int, at: int, spot: Spot) -> str:
        """23.7.3.7: every bit of the space is the number's but for those that JUSTIFIED sets aside."""
        least = len(to_bits(number, self.signed))
        size = self._total(run, least, at, spot) - self.aside
        bits = sized_bits(number, self.signed, size)
        bits = bits[::-1] if self.backwards else bits
        pads = self.pads
        if pads is not None:
            if pads.unused is not None:
                run.say(pads.unused, pads.aside, self.name)
            before = pads.aside if pads.left else 0
            bits = repeated(pads.before, before) + bits + repeated(pads.behind, pads.aside - before)
        return self._reversed(bits)

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        number, stop = self._read(run, at, end)
        value = number if self.chain is None else self.chain.back(number)
        self._hold(value)
        return value, stop

    def _read(self, run: Reader, at: int, end: int) -> tuple[int, int]:
        stop = self._extent(run, at, end)
        bits = self._inside(run, at, stop, lambda first, last: run.bits(first, last))
        if not bits:
            raise EcnError(f"{self.name}: a number stands in no bits")
        number = from_bits(bits[::-1] if self.backwards else bits, self.signed)
        self._fits(run, len(to_bits(number, self.signed)), at, stop)
        return number, stop

    def _unused(self, run: Reader) -> int:
        told = super()._unused(run)
        if told is not None and told != self.pads.aside:
            raise EcnError(
                f"{self.name}: {value_shown(told)} bits are unused, where JUSTIFIED leaves {self.pads.aside} "
                f"(X.692 23.7.3.7)"
            )
        return self.pads.aside


@dataclass(eq=False)
class Tag(Number):
    """The number of a tag (23.15)."""

    number: int = 0
    signed: bool = False

    carries = False

    def sized(self, parts: list[Sized]) -> Sized:
        """Its number is in the specification, and so is its size, but where it takes all that is left."""
        rest = self.told is not None and self.told.by == CONTAINER
        return Sized(self._spaced(None if rest else len(to_bits(self.number, self.signed))))

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        return self._written(run, self.number, at, spot)

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        number, stop = self._read(run, at, end)
        if number != self.number:
            raise EcnError(
                f"{self.name}: the tag {value_shown(number)} stands where {self.number} is"
            )
        return MISSING, stop

    def _numbers(self) -> tuple[tuple[int, int], ...]:
        if self.handle.ranges is not None:
            return self.handle.ranges
        if self.fixed is None:
            raise EcnError(
                f"{self.name}: a handle of tag:any is known only where the tag has a fixed size (X.692 22.9.1.9)"
            )
        bits = self._written(Writer({}, {}, 1, _Lasting()), self.number, 0, Spot(0, 0))
        if self.handle.positions[-1] >= len(bits):
            raise EcnError(f"{self.name}: its handle has a bit behind its end (X.692 22.9.3.1)")
        number = int("".join(bits[at] for at in self.handle.positions), 2)
        return ((number, number),)


@dataclass(eq=False)
class Blank(Box):
    """A null (23.8) or a pad (23.12): the bits of a pattern, which a decoder takes whatever they are. `filled` has the
    pattern of a pad fill its space."""

    pattern: str = ""
    filled: bool = False
    #: The value that a decoder gives.
    value: object = MISSING

    carries = False

    def sized(self, parts: list[Sized]) -> Sized:
        return Sized(self._spaced(len(self.pattern)))

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        if value is not MISSING and value != self.value:
            raise EcnError(
                f"{self.name}: {value_shown(value)} is given, and it has no value but {self.value}"
            )
        if not self.filled:
            return self._filled(run, self.pattern, at, spot)
        if self.fixed is not None:
            size = self.fixed  # 23.12.3.2: the first bits of a pattern that is longer
        else:
            size = self._total(run, len(self.pattern), at, spot)
        return self._reversed(repeated(self.pattern, size))

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        size = len(self.pattern)
        stop = self._extent(run, at, end, size)
        if stop - at < size and self.fixed is None:
            raise EcnError(f"{self.name}: its space of {stop - at} bits does not hold its pattern")
        self._fits(run, size, at, stop)
        if not self.filled:
            self._spare(run, stop - at - size)
        return self.value, stop

    def same(self, given, read) -> bool:
        return True


@dataclass(eq=False)
class Checksum(Op):
    """A field for the checksum of the octets around it, which BCIR adds to X.692 (`ecn_bcir`). Nobody gives it a value:
    an encoder sets it once the complete encoding (25.1.3) that it stands in is there, and a decoder checks it then."""

    spec: ChecksumSpec | None = None

    carries = False

    def sized(self, parts: list[Sized]) -> Sized:
        return Sized(self.spec.width)

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        if value is not MISSING:
            raise EcnError(f"{self.name}: a value is given, and only the encoding gives a checksum")
        run.sums.append((pos, self))
        return "0" * self.spec.width

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        if pos + self.spec.width > end:
            raise EcnError(f"{self.name}: the encoding ends within it")
        run.sums.append((pos, self))
        return MISSING, pos + self.spec.width


def _none_turned(run: Reader, before: int) -> None:
    """That no checksum stands in bits whose order is reversed: `before` of them were there earlier. An encoder reads
    back what it wrote with a checksum in it, and is told so then."""
    for _, op in run.sums[before:]:
        raise EcnError(f"{op.name}: BCIR has no checksum within bits whose order is reversed")


def _with_sums(run: _Run, bits: str, name: str) -> str:
    """The bits of a complete encoding with its checksums. One that covers what precedes it covers those there, so they
    are set one behind another, and one that covers the whole is the last."""
    if any(op.spec.covers is Coverage.WHOLE for _, op in run.sums[:-1]):
        raise EcnError(
            f"{name}: a checksum covers the whole encoding, and another one behind it covers that checksum"
        )
    data = bytearray(octets_of(bits + "0" * (-len(bits) % 8)))
    beginnings: dict[ChecksumAlgorithm, Beginnings] = {}
    for at, op in run.sums:
        first, how, size = at // 8, op.spec.algorithm, op.spec.width // 8
        if at % 8:
            raise EcnError(f"{op.name}: a checksum stands at bit {at}, where no octet begins")
        if op.spec.covers is Coverage.PRECEDING:
            value = beginnings.setdefault(how, Beginnings(how)).of(data, first)
        elif len(bits) % 8:
            raise EcnError(
                f"{op.name}: a checksum covers whole octets, and {len(bits)} bits are none"
            )
        else:
            data[first : first + size] = bytes(size)
            value = checksum(how, data)
        data[first : first + size] = value.to_bytes(size, "big")
    return bits_of(data)[: len(bits)]


@dataclass(eq=False)
class Truth(Box):
    """A boolean, by the patterns of TRUE and FALSE (23.3)."""

    true: Pattern = Pattern("1")
    false: Pattern = Pattern("0")

    def sized(self, parts: list[Sized]) -> Sized:
        return _either([Sized(self._spaced(one.size)) for one in (self.true, self.false)])

    def _bits_of(self, value: bool) -> str:
        """The bits that an encoder writes. Those of `any-of-length` are zeros."""
        mine = self.true if value else self.false
        return "0" * mine.length if mine.bits is None else mine.bits

    def _is(self, value: bool, bits: str) -> bool:
        """Whether bits of the right number are the pattern of the value."""
        mine, other = (self.true, self.false) if value else (self.false, self.true)
        if mine.other:
            return bits != other.bits
        return mine.bits is None or bits == mine.bits

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        if not isinstance(value, bool):
            raise EcnError(f"{self.name}: a boolean is needed, and {type(value).__name__} is given")
        return self._filled(run, self._bits_of(value), at, spot)

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        """23.3.4.2: the value whose pattern stands in a space that an encoder makes for it."""
        told, fits = self.fixed is not None or self.told is not None, []
        for value in (True, False):
            size = len(self._bits_of(value))
            if not told and at + self._least(size) > end:
                continue
            last = self._extent(run, at, end, size)
            if (
                self._has(run, at, last, size, value)
                and self._made(run, size, at, last) is not None
            ):
                fits.append((value, last))
        if len(fits) != 1:
            said = "can be TRUE and FALSE" if fits else "are neither TRUE nor FALSE"
            raise EcnError(f"{self.name}: its bits {said}")
        return fits[0]

    def _has(self, run: Reader, at: int, last: int, size: int, value: bool) -> bool:
        bits, unused, before = self._reversed(run.bits(at, last)), last - at - size, 0
        if self.pads is None:
            if unused:
                return False
        else:
            if unused < self.aside or self._unused(run) not in (None, unused):
                return False
            before = self.aside if self.pads.left else unused - self.aside
        return self._is(value, bits[before : before + size])


# --- constructors -----------------------------------------------------------------------------------------------------


def _within(op, run: _Run, way: Wanted, spot: Spot, fn, *args):
    """`fn(way, *args)`, a part of the constructor `op`, with room for the elements of the structures that `op.frames`
    has."""
    held = [(key, run.env.get(key)) for key, _ in op.frames]
    for key, want in op.frames:
        run.env[key] = there = {}
        if want is not None:
            if want.used:
                there[want] = spot
            way += ((there, want),)
    try:
        return run.deeper(op, fn, way, *args)
    finally:
        for key, before in held:
            if before is None:
                run.env.pop(key, None)
            else:
                run.env[key] = before


@dataclass(eq=False)
class Around(Box):
    """A constructor, whose value is made of elements. `frames` are the structures that are there while it is at work,
    whose components references may name: the key of each, and what of it is wanted, None where it does not begin with
    this constructor."""

    frames: tuple[tuple[object, Want | None], ...] = ()
    #: The bits that its value always has, or each element of a repetition, None where they differ. They tell where a
    #: space ends whose bits are turned over, how much of one is unused, and what behind it #OUTER added (21.4.6, 22.12.4.1).
    sure: int | None = None

    @property
    def bounded(self) -> bool:
        return self.sure is not None or super().bounded

    def measure(self, parts: list[Sized]) -> int | None:
        """What `sure` is, by what the plan says of the elements."""
        return None

    def _sure(self, run: Reader) -> int | None:
        return self.sure

    # A value whose elements are aligned depends on where it starts, and where it leans to the right that depends on
    # its size: the time before says how many bits it has before it.

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        first = at + run.shifts.get(spot.number, 0)
        spot.bounded = self.bounded
        bits = _within(self, run, way, spot, self._parts, run, value, first, spot)
        run.ended(spot, self.name, first + len(bits))
        return self._filled(run, bits, at, spot)

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        stop, size = self._extent(run, at, end, self._sure(run)), 0

        def value(first: int, last: int | None):
            nonlocal size
            spot.end = last
            most = last if last is not None else end if stop is None else stop
            out, after = _within(self, run, way, spot, self._parts_of, run, first, most, last)
            run.ended(spot, self.name, after)
            if last not in (None, after) and not run.is_padding(self.told, after, last):
                raise EcnError(
                    f"{self.name}: {last - after} bits of its space belong to nothing in it"
                )
            size = after - first
            return out

        if stop is not None:
            out = self._inside(run, at, stop, value)
            return out, self._fits(run, size, at, stop)
        out, unit = value(at + self._lead(run), None), self.unit or 1
        stop = at + -(-size // unit) * unit
        if stop > end:
            raise EcnError(f"{self.name}: the encoding ends within its space")
        self._spare(run, stop - at - size)
        return out, stop

    def _lead(self, run: Reader) -> int:
        """The bits before the value in a space whose end only the value tells. Where nothing tells how many bits are
        unused, a value that leans to the right has none before it: the plan sees to that."""
        if self.pads is None:
            return 0
        if self.pads.left:
            return self.aside
        return (self._unused(run) or self.aside) - self.aside

    def _parts(self, way: Wanted, run: Writer, value, at: int, spot: Spot) -> str:
        """The bits of the elements, the first of which stands at `at`."""
        raise NotImplementedError

    def _parts_of(
        self, way: Wanted, run: Reader, at: int, end: int, last: int | None
    ) -> tuple[object, int]:
        """The value of the elements from `at` on and where they end: at `last`, where that is known."""
        raise NotImplementedError


@dataclass(eq=False)
class Presence:
    """An object for the optionality of a component (23.11): what tells whether it is there (22.5). `shown` is the
    handle that tells it."""

    name: str
    by: Told
    align: Align | None = None
    start: Pointer | None = None
    shown: Shown | None = None


@dataclass(eq=False)
class Member:
    """A component of a concatenation, or an alternative. `component` is the ASN.1 component that it is, `tag` the number
    of its first tag where the order is that of the tags, `shown` its handle where that tells it from the others, and
    `whole` says that its operation has a value for the component's absence, too (22.1.3.3), and `mapped` that a set of
    PER tells its presence."""

    name: str | None
    op: Op
    optional: Presence | None = None
    component: object = None
    tag: int | None = None
    shown: Shown | None = None
    whole: bool = False
    mapped: bool = False

    @property
    def has_default(self) -> bool:
        return self.component is not None and self.component.has_default

    def is_default(self, value) -> bool:
        return self.has_default and holds_default(self.component, value, TEXT)


@dataclass(eq=False)
class Concatenation(Around):
    """23.5: `members` in the order of the text; `order` as 22.10 has it; `each` the alignment before each component.
    `heads` stand before them all, each in a structure of its own (22.1.3.6), which `frames` has as well: the key of
    that, what is wanted of the head, and the head. `kind` is the SEQUENCE or SET that the value is of, where a component
    in it `relates` to others, which tell its type (X.682 10.7); those of a version `bracket` are of the one around it."""

    members: tuple[Member, ...] = ()
    order: str = "textual"
    each: Align | None = None
    heads: tuple[tuple[object, Want, Member], ...] = ()
    kind: object = None
    relates: bool = False
    bracket: bool = False

    carries = False

    def beneath(self, i: int) -> tuple[Op, ...]:
        return (self.members[i].op,)

    def _sequence(self) -> list[tuple[int, Member]]:
        out = list(enumerate(self.members))
        return sorted(out, key=lambda one: one[1].tag) if self.order == "tag" else out

    def _every(self) -> list[Member]:
        return [*(head for _, _, head in self.heads), *self.members]

    def made_of(self) -> tuple[Op, ...]:
        return tuple(member.op for member in self._every())

    def measure(self, parts: list[Sized]) -> int | None:
        loose = self.each is not None and self.each.unit > 1
        if loose or any(one.optional for one in self.members) or None in {p.bits for p in parts}:
            return None
        return sum(one.bits for one in parts)

    def sized(self, parts: list[Sized]) -> Sized:
        """22.10.2.7: it can have no bits through optionality where a component can be absent, or have none so itself,
        and no other one ever has a bit."""
        gone = [m.optional is not None or one.bare for m, one in zip(self._every(), parts)]
        bare = any(gone) and all(it or one.bits == 0 for it, one in zip(gone, parts))
        return Sized(self._spaced(self.measure(parts)), bare)

    # Writing.

    def takes(self, value) -> None:
        """That of its parts which have a value, as those of a structure in the place of a field do."""
        for member in self.members:
            if member.name in value:
                member.op.takes(value[member.name])

    def _given(self, value) -> dict:
        """The components that are given, each with the type that others tell for it."""
        value = {} if value is MISSING else require_components(self, value)
        extra = unknown_components(self.members, value)
        if extra:
            raise EcnError(f"{self.name} has no component {extra[0]!a}")
        return placed(self.kind, value, TEXT) if self.relates else value

    @contextlib.contextmanager
    def _level(self, run: _Run):
        """The value at work, for what stands in it. What tells a type has to stand before that to tell it at once."""
        outside = run.enclosing
        if self.relates:
            run.enclosing = Enclosing(self.kind, {}, outside, TEXT)
        try:
            yield
        finally:
            run.enclosing = outside

    def _now(self, run: _Run, member: Member, value) -> None:
        """What a component has, once it is written, read or known to be absent."""
        if (self.relates or self.bracket) and run.enclosing is not None:
            if value is MISSING and member.has_default:
                value = member.component.default
            if value is not MISSING:
                run.enclosing.values[member.name] = value

    def _parts(self, way: Wanted, run: Writer, value, at: int, spot: Spot) -> str:
        value = self._given(value)
        with self._level(run):
            return self._all(way, run, value, at)

    def _all(self, way: Wanted, run: Writer, value: dict, at: int) -> str:
        out = []
        for key, want, member in self.heads:
            bits = self._member(run, member, MISSING, at, ((run.env[key], want),))
            out.append(bits)
            at += len(bits)
        for i, member in self._sequence():
            given = value.get(member.name, MISSING)
            bits = self._member(run, member, given, at, further(way, i))
            out.append(bits)
            at += len(bits)
            if self.order != "random":
                self._now(run, member, given)
        run.doubt |= self.order == "random"
        return "".join(out)

    def _member(self, run: Writer, member: Member, value, pos: int, way: Wanted) -> str:
        if value is not MISSING and (member.optional or member.whole) and member.is_default(value):
            value = MISSING
        if member.optional is None:
            if value is MISSING and member.component is not None and not member.whole:
                raise EcnError(f"{self.name}: the component {member.name} is missing")
            at = self._after(pos)
            bits = run.element(member.op, value, at, way)
        else:
            at, bits = self._optional(run, member, value, pos, way)
        return bits if self.each is None else repeated(self.each.fill, at - pos) + bits

    def _after(self, pos: int) -> int:
        """Where a component may begin (22.10.3.5)."""
        return pos if self.each is None else pos + -pos % self.each.unit

    def _optional(
        self, run: Writer, member: Member, value, pos: int, way: Wanted
    ) -> tuple[int, str]:
        """23.11.3: the position after the alignment by the concatenation, and the bits from there on."""
        how = member.optional
        if value is MISSING and member.has_default and how.by.used and run.asked(how.by, how.name):
            if self.relates and has_open_default(self.kind, member.component):
                raise EcnError(
                    f"{how.name}: a field says that it is there, and its DEFAULT, which has an open type, is not given"
                )
            value = member.component.default  # the field that tells it says that it stands there
        there = value is not MISSING
        if there:
            at = self._after(pos)
            start = _start(run, how.align, how.start, at, how.name)
        else:
            at, start = pos, _behind(how.align, pos)
            self._gone(run, member)
        lead = "" if how.align is None else repeated(how.align.fill, start - at)
        if how.by.by not in (CONTAINER, HANDLE, POINTER):
            run.say(how.by, there, how.name)
        if not there:
            if how.by.by == CONTAINER:
                run.close(how.by, how.name, start)
            run.doubt |= how.by.by == HANDLE
            return at, lead
        bits = run.element(member.op, value, start, way)
        if how.by.by == CONTAINER:
            run.container(how.by, how.name)
            if not bits:
                run.complain(
                    f"{member.op.name}: no bits do not tell that it is there (X.692 22.5.2.11)"
                )
        return at, lead + bits

    @staticmethod
    def _gone(run: _Run, member: Member) -> None:
        """A component is absent, and what points to it, or would point to what encodes it, says so."""
        how = member.optional
        if how is not None and how.start is not None:
            run.nowhere(how.start, how.name)
        member.op.gone(run)

    # Reading.

    def _parts_of(
        self, way: Wanted, run: Reader, at: int, end: int, last: int | None
    ) -> tuple[object, int]:
        with self._level(run):
            found, at, later = self._members_of(way, run, at, end)
        return self._finished(self._with_defaults(found), later), at

    def _members_of(self, way: Wanted, run: Reader, at: int, end: int) -> tuple[dict, int, bool]:
        """The components that are there, by their numbers, and whether one of a later version is there as well."""
        for key, want, member in self.heads:
            _, at = self._read(run, member, at, end, ((run.env[key], want),))
        found: dict[int, object] = {}
        if self.order == "random":
            at = self._in_any_order(run, at, end, way, found)
        else:
            for i, member in self._sequence():
                found[i], at = self._read(run, member, at, end, further(way, i))
                self._now(run, member, found[i])
        return found, at, False

    def _finished(self, out: dict, later: bool) -> dict:
        """The value, with those that are read only now that the types of all its components can be told."""
        if not self.relates:
            return out
        return in_octets(self.name, opened, self.kind, out, *self._sent(out))

    def _sent(self, out: dict) -> tuple:
        """The rule that the values are of, and what of a DEFAULT has to be held against what was sent (`opened`)."""
        return (TEXT,)

    def _with_defaults(self, found: dict) -> dict:
        """The value of the components that were there, by their numbers, with the DEFAULTs of the others."""
        out = {}
        for i, member in enumerate(self.members):
            value = found.get(i, MISSING)
            if value is MISSING and member.has_default:
                value = member.component.default
            if value is not MISSING:
                out[member.name] = value
        return out

    def _read(
        self, run: Reader, member: Member, pos: int, end: int, way: Wanted
    ) -> tuple[object, int]:
        how = member.optional
        if how is None:
            start = self._after(pos)
            if start > end:
                raise EcnError(f"{member.op.name}: the encoding ends before it")
            return run.element(member.op, start, end, way)
        there, absent = self._is_there(run, how, pos, end)
        if there and not run.is_padding(how.by, absent, end):
            return self._present(run, member, pos, end, way)
        if there:
            found = run.tried(member.op, absent, end, self._present, run, member, pos, end, way)
            if found is not None:
                return found
            forget(way)
        if how.by.by == CONTAINER:
            run.close(how.by, how.name, absent)
        self._gone(run, member)
        return MISSING, absent

    def _present(
        self, run: Reader, member: Member, pos: int, end: int, way: Wanted
    ) -> tuple[object, int]:
        how = member.optional
        start = _found(run, how.align, how.start, self._after(pos), end, how.name)
        value, after = run.element(member.op, start, end, way)
        if after == start and how.by.by == CONTAINER:
            raise EcnError(
                f"{member.op.name}: no bits do not tell that it is there (X.692 22.5.2.11)"
            )
        return value, after

    def _is_there(self, run: Reader, how: Presence, pos: int, end: int) -> tuple[bool, int]:
        """23.11.4: whether an optional component is there, and where decoding goes on if it is not."""
        by, absent = how.by.by, _behind(how.align, pos)
        units = None if how.start is None else run.number_of(how.start.told, how.name)
        if by == POINTER:
            there = units != 0
        elif by == CONTAINER:
            stop = run.end_of(how.by, how.name, end)
            there, absent = absent < stop, min(absent, stop)
        elif by == HANDLE:
            there = units != 0 and self._leads_to(run, how, self._after(pos), end)
        else:
            there = run.heard(how.by, how.name)
        if absent > end:
            raise EcnError(f"{how.name}: the encoding ends before it")
        return there, absent

    @staticmethod
    def _leads_to(run: Reader, how: Presence, pos: int, end: int) -> bool:
        """Whether an element that shows the handle of the component stands where that would."""
        at = _behind(how.align, pos)
        if how.start is not None:
            at = _found(run, how.align, how.start, pos, end, how.name)
        return run.shows(how.shown, at, end) is not None

    def _in_any_order(self, run: Reader, at: int, end: int, way: Wanted, found: dict) -> int:
        """22.10.4.3: the handle tells which component comes, until each has a value: where pointers lead to more of them,
        the one that begins first. Of an optional one, it tells the presence as well: the plan sees to that."""
        while len(found) < len(self.members):
            here = run.told_by(self.members, self._after(at), end)
            if not here:
                break
            i = here[0]
            if i in found:
                raise EcnError(f"{self.members[i].op.name} stands twice (X.692 22.10.4.4)")
            found[i], at = self._read(run, self.members[i], at, end, further(way, i))
            self._now(run, self.members[i], found[i])
        for i, member in enumerate(self.members):
            if i not in found:
                if member.optional is None:
                    raise EcnError(f"{member.op.name}: no handle tells it (X.692 22.10.4.4)")
                self._gone(run, member)
        return at

    def same(self, given, read) -> bool:
        given = {} if given is MISSING else given
        if self.relates:
            given = placed(self.kind, given, TEXT)
        for member in self.members:
            one, other = given.get(member.name, MISSING), read.get(member.name, MISSING)
            if one is not MISSING:
                fine = other is not MISSING and member.op.same(one, other)
            elif member.component is not None or member.optional or member.whole or member.mapped:
                fine = other is MISSING or member.is_default(other)  # what may be absent is
            else:
                fine = other is MISSING or _as_given(member.op, one, other)
            if not fine:
                return False
        return True


@dataclass(eq=False)
class Alternatives(Placed):
    """23.1: what tells the alternative (22.6): its place in the order of the text or of the tags, or a handle."""

    members: tuple[Member, ...] = ()
    by: Told | None = None
    frames: tuple[tuple[object, Want], ...] = ()

    def beneath(self, i: int) -> tuple[Op, ...]:
        return (self.members[i].op,)

    def made_of(self) -> tuple[Op, ...]:
        return tuple(member.op for member in self.members)

    def sized(self, parts: list[Sized]) -> Sized:
        bits, bare = _either(parts)
        return Sized(None if self._moved else bits, bare)

    def _index(self) -> list[int]:
        """The alternatives in the order in which they are numbered (22.6.3.4)."""
        out = list(range(len(self.members)))
        if any(member.tag is not None for member in self.members):
            out.sort(key=lambda i: self.members[i].tag)
        return out

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        i, inner = self._chosen_of(value)
        if self.by.by != HANDLE:
            run.say(self.by, self._index().index(i), self.name)
        else:
            self._could_be_others(run)
        op = self.members[i].op
        return _within(self, run, way, spot, self._chosen, run, op, inner, at, i)

    def _could_be_others(self, run: Writer) -> None:
        """Handles of one place have other numbers in each part (`_shown_by_all` of the plan), but where pointers lead there
        is more than one place to look for them."""
        run.doubt |= any(member.shown.led for member in self.members)

    def _chosen_of(self, value) -> tuple[int, object]:
        """The number of the alternative that a value has, and its value."""
        name, inner = choice_parts(self, value)
        for i, member in enumerate(self.members):
            if member.name == name:
                return i, inner
        raise EcnError(f"{self.name} has no alternative {name!a}")

    def _chosen(self, way: Wanted, run: Writer, op: Op, value, at: int, i: int) -> str:
        return run.element(op, value, at, further(way, i))

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        if self.by.by == HANDLE:
            i = run.the_one(self, at, end, "its alternative (X.692 21.6.7, 22.6.4.4)")
        else:
            index = run.number_of(self.by, self.name)
            if index >= len(self.members):
                raise EcnError(f"{self.name}: there is no alternative {value_shown(index)}")
            i = self._index()[index]
        member = self.members[i]
        value, after = _within(self, run, way, spot, self._read, run, member.op, at, end, i)
        return (member.name, value), after

    def _read(
        self, way: Wanted, run: Reader, op: Op, at: int, end: int, i: int
    ) -> tuple[object, int]:
        return run.element(op, at, end, further(way, i))

    def same(self, given, read) -> bool:
        name, inner = choice_parts(self, given)
        if name != read[0]:
            return False
        return _as_given(next(m.op for m in self.members if m.name == name), inner, read[1])


@dataclass(eq=False)
class Options(Placed):
    """17.7: what an encoder may choose from, each with a handle that tells it. An encoder takes the first that has an
    encoding for the value, and a decoder all."""

    members: tuple[Member, ...] = ()

    @property
    def carries(self) -> bool:
        return any(member.op.carries for member in self.members)

    def beneath(self, i: int) -> tuple[Op, ...]:
        return tuple(one for member in self.members for one in member.op.beneath(i))

    made_of, sized = Alternatives.made_of, Alternatives.sized
    _could_be_others = Alternatives._could_be_others

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        self._could_be_others(run)
        return run.deeper(self, run.option, self, value, at, way, spot)

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        i = run.the_one(self, at, end, "which option stands here (X.692 17.7.3)")
        return run.deeper(self, self.members[i].op.decode, run, at, end, way, spot)

    def gone(self, run: _Run) -> None:
        super().gone(run)
        for member in self.members:
            member.op.gone(run)

    def takes(self, value) -> None:
        wrong = [_untaken(member.op, value) for member in self.members]
        if None not in wrong:
            raise _none_left(self.name, len(wrong), wrong[-1])

    def same(self, given, read) -> bool:
        return any(member.op.same(given, read) for member in self.members)


@dataclass(eq=False)
class Repetition(Around):
    """23.14: `op` for each element, of which there are between `low` and `high`. The unit 0 counts elements. `ends`
    says what tells the last one: their `count`, the end of the `space`, a `flag`, a `pattern` or a `handle`."""

    op: Op | None = None
    low: int = 0
    high: int | None = None
    ends: str = "count"
    #: How many there always are, where that is known.
    count: int | None = None
    each: Align | None = None
    #: The flag in each element, the pattern behind the last one, and the handle that an element exhibits.
    flag: Told | None = None
    pattern: str = ""
    shown: Shown | None = None

    def beneath(self, i: int) -> tuple[Op, ...]:
        return (self.op,)

    def made_of(self) -> tuple[Op, ...]:
        return (self.op,)

    def measure(self, parts: list[Sized]) -> int | None:
        """The bits of each element, where their number is told by something, and they stand one behind another."""
        loose = self.each is not None and self.each.unit > 1
        return None if loose or self.ends != "count" else parts[0].bits

    def sized(self, parts: list[Sized]) -> Sized:
        each = self.measure(parts)
        bits = None if each is None or self.count is None else self.count * each
        return Sized(self._spaced(bits), parts[0].bare and self.high != 0 and not self.pattern)

    def _sure(self, run: Reader) -> int | None:
        return None if self.sure is None else self._number(run) * self.sure

    def _hold(self, count: int) -> None:
        if count < self.low or (self.high is not None and count > self.high):
            raise EcnError(
                f"{self.name}: {value_shown(count)} elements are outside the bounds of its class"
            )
        if self.count not in (None, count):
            raise EcnError(
                f"{self.name}: {value_shown(count)} elements stand where {self.count} do (X.692 22.7.3.2)"
            )

    def _total(self, run: Writer, needed: int, at: int, spot: Spot) -> int:
        """Of a repetition that is measured by its elements, these are the space."""
        if self.unit:
            return super()._total(run, needed, at, spot)
        if self.told is not None and self.told.by == CONTAINER:
            run.close(self.told, self.name, at + needed)
        return needed

    def _parts(self, way: Wanted, run: Writer, value, at: int, spot: Spot) -> str:
        items = self._items(value)
        self._hold(len(items))
        if self.unit == 0 and self.told is not None and self.told.by != CONTAINER:
            run.say(self.told, len(items), self.name)
        if self.flag is not None and not items:
            raise EcnError(
                f"{self.name}: there is no element with a flag that ends it (X.692 21.7.7)"
            )
        run.doubt |= self.ends == "handle"
        return self._joined(further(way, 0), run, items, at)

    def _number(self, run: Reader) -> int:
        """How many elements there are, where a field says so or their number is fixed."""
        count = self.count
        if self.unit == 0 and self.told is not None and self.told.by != CONTAINER:
            count = run.number_of(self.told, self.name)
        self._hold(count)
        return count

    def _items(self, value) -> list | tuple:
        return require_items(self, value)

    def _joined(self, inside: Wanted, run: Writer, items, at: int) -> str:
        out, starts, size = [], [], 0
        for i, item in enumerate(items, 1):
            forget(inside)
            starts.append(size)
            lead = "" if self.each is None else repeated(self.each.fill, -at % self.each.unit)
            bits = lead + run.element(self.op, item, at + len(lead), inside)
            if self.flag is not None:
                run.say(self.flag, i < len(items), self.name)
            if self.ends == "space" and not bits:
                run.complain(f"{self.name}: the end of its space does not tell elements of no bits")
            out.append(bits)
            at, size = at + len(bits), size + len(bits)
        text = "".join(out) + self.pattern
        if self.pattern and any(text.startswith(self.pattern, start) for start in starts):
            run.complain(
                f"{self.name}: the pattern that ends it stands where an element begins (X.692 22.7.3.12)"
            )
        return text

    # Reading.

    def _parts_of(
        self, way: Wanted, run: Reader, at: int, end: int, last: int | None
    ) -> tuple[object, int]:
        out: list = []
        inside = further(way, 0)
        count = self._number(run) if self.ends == "count" else None
        while count is None or len(out) < count:
            start = at if self.each is None else at + -at % self.each.unit
            if self.ends == "space" and at >= last:
                break
            if self.pattern and run.bits(at, min(at + len(self.pattern), end)) == self.pattern:
                at += len(self.pattern)
                break
            if self.ends == "handle" and run.shows(self.shown, start, end) is None:
                break
            forget(inside)
            more = run, len(out), start, end, inside
            if run.is_padding(self.told, at, end):
                found = run.tried(self, at, end, self._one_more, *more)
                if found is None:
                    break
                value, after = found
            else:
                value, after = self._one_more(*more)
            if self.ends == "space" and after == at:
                raise EcnError(
                    f"{self.name}: the end of its space does not tell elements of no bits"
                )
            out.append(value)
            at = after
            if self.flag is not None and not run.heard(self.flag, self.name):
                break
        self._hold(len(out))
        return self._value(out), at

    def _one_more(
        self, run: Reader, many: int, start: int, end: int, inside: Wanted
    ) -> tuple[object, int]:
        """The element behind so many others."""
        if many == self.high:
            raise EcnError(
                f"{self.name}: more than {many} elements are outside the bounds of its class"
            )
        if start > end:
            raise EcnError(f"{self.name}: the encoding ends within it")
        return run.element(self.op, start, end, inside)

    def _value(self, items: list):
        return items

    def same(self, given, read) -> bool:
        return len(given) == len(read) and all(
            _as_given(self.op, one, other) for one, other in zip(given, read)
        )


@dataclass(eq=False)
class Symbol(Op):
    """One bit, octet or character of a string, as a str of so many bits or characters (`size`): by its `chain`, or as it
    is. `width` is the number of bits that each has, 0 where they differ."""

    chain: Chain | None = None
    width: int = 0
    size: int = 1

    def sized(self, parts: list[Sized]) -> Sized:
        return Sized(self.width or None)

    def code(self, one: str) -> str:
        return one if self.chain is None else self.chain.apply(one)

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        return self.code(value)

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        """23.2.5.3: each has an end that its bits tell."""
        if self.width:
            if pos + self.width > end:
                raise EcnError(f"{self.name}: the encoding ends within it")
            return self.of(run.bits(pos, pos + self.width)), pos + self.width
        for code in self.chain.result.codes:
            if run.bits(pos, min(pos + len(code), end)) == code:
                return self.of(code), pos + len(code)
        raise EcnError(f"{self.name}: no bit, octet or character has the code that stands here")

    def of(self, code: str) -> str:
        """What a code stands for. A list may have a source that is no octet, which no string has an element for."""
        if self.chain is None:
            return code
        one = self.chain.back(code)
        if len(one) != self.size:
            raise EcnError(
                f"{self.name}: {value_shown(code)} stands for {value_shown(one)}, which is no element of a string"
            )
        return one


@dataclass(eq=False)
class String(Repetition):
    """23.2, 23.4, 23.9: a string as the repetition of its bits, octets or characters (`category`). `turned` has them in
    the opposite order, and `characters` are those of its class (`ecn_mappings.Characters`). Where `ends` is `values`,
    `codes` has the bits of each value that the string can have, none of which begin those of another one (23.2.3.9)."""

    category: str = "bitstring"
    turned: bool = False
    characters: object = None
    codes: dict[str, object] | None = None
    sizes: tuple[int, ...] = ()

    def code(self, value) -> str:
        """The bits of a value, one element behind another."""
        return "".join(map(self.op.code, self._items(value)))

    def takes(self, value) -> None:
        self._hold(len(self._items(value)))

    def _items(self, value) -> list[str]:
        if self.category == "bitstring":
            if not isinstance(value, BitString):
                raise EcnError(
                    f"{self.name}: a BitString is needed, and {type(value).__name__} is given"
                )
            out = list(bits_text(value))
        elif self.category == "octetstring":
            if not isinstance(value, (bytes, bytearray)):
                raise EcnError(
                    f"{self.name}: bytes are needed, and {type(value).__name__} is given"
                )
            out = [f"{octet:08b}" for octet in value]
        else:
            if not isinstance(value, str):
                raise EcnError(f"{self.name}: a str is needed, and {type(value).__name__} is given")
            self._checked(value)
            out = list(value)
        return out[::-1] if self.turned else out

    def _value(self, items: list):
        items = items[::-1] if self.turned else items
        if self.category == "bitstring":
            return bitstring("".join(items))
        if self.category == "octetstring":
            return octets_of("".join(items))
        return self._checked("".join(items))

    def _checked(self, text: str) -> str:
        problem = self.characters.problem(text)
        if problem:
            raise EcnError(f"{self.name}: {problem}")
        return text

    @property
    def _plainly(self) -> bool:
        """Whether its elements stand one behind another, each of the same number of bits."""
        return self.op.width > 0 and self.each is None and not self.pattern

    def _joined(self, inside: Wanted, run: Writer, items, at: int) -> str:
        if not self._plainly:
            return super()._joined(inside, run, items, at)
        codes: dict[str, str] = {}
        for one in items:
            if one not in codes:
                codes[one] = self.op.code(one)
        return "".join(map(codes.__getitem__, items))

    def _parts_of(
        self, way: Wanted, run: Reader, at: int, end: int, last: int | None
    ) -> tuple[object, int]:
        if self.codes is not None:
            return self._known(run, at, end)
        if self._plainly and run.outer.closed is None:
            try:
                return self._plain_parts(run, at, end, last)
            except EcnError:  # the last of them may be what #OUTER adds, which is no element
                if self.told is None or not self.told.outer:
                    raise
        return super()._parts_of(way, run, at, end, last)

    def _plain_parts(self, run: Reader, at: int, end: int, last: int | None) -> tuple[object, int]:
        width = self.op.width
        if last is None:  # as many as a field says, or as there always are
            last = at + self._number(run) * width
            if last > end:
                raise EcnError(f"{self.name}: the encoding ends within it")
        bits = run.bits(at, last)
        count = len(bits) // width
        self._hold(count)
        items, of = [], {}
        for i in range(0, count * width, width):
            code = bits[i : i + width]
            if code not in of:
                of[code] = self.op.of(code)
            items.append(of[code])
        return self._value(items), at + count * width

    def _known(self, run: Reader, at: int, end: int) -> tuple[object, int]:
        for size in self.sizes:
            code = run.bits(at, min(at + size, end))
            if code in self.codes:
                return self.codes[code], at + len(code)
        raise EcnError(f"{self.name}: none of its values begins here (X.692 23.2.3.9)")

    def same(self, given, read) -> bool:
        return Op.same(self, given, read)


# --- values within values ---------------------------------------------------------------------------------------------


class Wrapped:
    """An operation with the bits of another one, `op`."""

    def made_of(self) -> tuple[Op, ...]:
        return (self.op,)

    def sized(self, parts: list[Sized]) -> Sized:
        return parts[0]

    def gone(self, run: _Run) -> None:
        self.op.gone(run)

    def takes(self, value) -> None:
        self.op.takes(value)


@dataclass(eq=False)
class Containing(Wrapped, Op):
    """13.2.10.6: a string of the type `kind`, which `op` encodes, and what it contains, of which `whole` is a complete
    encoding of its own (25.1.3 b). Without that it is an encoding by the rules after ENCODED BY, whose octets the value
    of the string is."""

    op: Op | None = None
    kind: object = None
    whole: Whole | None = None

    @property
    def complete(self) -> int:
        return self.op.complete

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        if self.whole is None:
            string = string_octets(self.kind, value, TEXT)
        else:
            if _whole_octets(value) is None:
                in_octets(self.name, _or_itself, string_octets, self.kind, value, TEXT)
            string = self._string(run.complete(self.whole, self._within(value)))
        return self.op.encode(run, string, pos, way, spot)

    def _within(self, value):
        """What the string contains. The octets of a value are BER's, or those of the rules after ENCODED BY where the
        object has others in their place; what PER has in a bit string need not be whole octets (X.691 11.1.3.2)."""
        own, holds = contents_rule(self.kind, TEXT), self.kind.contains
        if isinstance(value, BitString) and own.decode_bits is not None:
            return as_contained(holds, own.decode_bits(holds, value), own)
        octets = _whole_octets(value)
        if own is TEXT or octets is None:
            return contained_value(self.kind, value)
        return as_contained(holds, own.decode(holds, octets), own)

    def _string(self, bits: str):
        if self.kind.universal != Universal.OCTET_STRING:
            return bitstring(bits)
        if len(bits) % 8:
            raise EcnError(
                f"{self.name}: the {len(bits)} bits of what it contains are no whole octets (X.692 25.2.4)"
            )
        return octets_of(bits)

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        string, after = self.op.decode(run, pos, end, way, spot)
        if self.whole is None:
            return string, after
        bits = bits_text(string) if isinstance(string, BitString) else bits_of(string)
        later = run.again()

        def read(_kind, _references):
            try:
                value, used = later.complete(self.whole, bits)
            except BoundReached:
                raise
            except Asn1Error as error:
                raise EcnError(f"{self.name}: what it contains is damaged: {error}") from None
            if used < len(bits) and self.whole.outer.added not in _PASSED_OVER:
                raise EcnError(
                    f"{self.name}: {len(bits) - used} bits stand behind what it contains (X.692 25.3.5)"
                )
            if self.kind.encoded_by is None:
                return value
            return as_contained(self.kind.contains, value, TEXT)

        return from_contents(self.kind, read), after

    def same(self, given, read) -> bool:
        if self.whole is None:
            return string_octets(self.kind, given, TEXT) == read
        inner = self._within(given)
        if isinstance(read, Unread):
            read = Contained(read.read(self.kind.contains, ()))
        if isinstance(read, Contained):
            return self.whole.op.same(inner, read.value)
        return string_octets(self.kind, Contained(inner), TEXT) == read

    def shows(self) -> Shown | None:
        return self.op.shows()


class OfTold:
    """What the operations of an open type have in common. `kind` is the type, whose table has the components around it
    tell the type of a value (X.682 10.7), and `types` has the encoding for each type that they can tell, by the identity
    of the type and how its object writes it."""

    kind: object
    types: dict[tuple[int, tuple], object]

    def _given(self, value) -> tuple:
        """What encodes a value, and the value; None and its octets where nothing tells its type."""
        known = typed_value(self.kind, value)
        if known is None:
            return None, open_octets(self.kind, value, TEXT)
        return self._by(ways_told(self.kind, value)), known[1]

    def _by(self, ways: tuple):
        """The encoding for the type that the selected objects tell, or a type constraint, in these `ways`
        (`schema.Told`)."""
        first, *others = (self.types[id(way.type), way.notation] for way in ways)
        if not all(first.alike(other) for other in others):
            names = sorted({way.notation[-1] for way in ways})
            said = " and ".join(f"as {name}" if name else "in full" for name in names)
            raise EcnError(
                f"{self.name}: what tells its type gives it {said}, and each has an encoding of its own (X.692 13.2.10.2)"
            )
        return first

    def _unread(self, read, octets):
        """The value of an encoding whose type is not told yet: `read` gives it, for what encodes the type, and `octets`
        what stands there where nothing tells it. What is no encoding of the type that is told is refused."""

        def once_told(told, ways):
            by = self._by(ways)
            try:  # as `Contained` within it: its octets would be read again on each level
                return as_contained(told, read(by), TEXT)
            except BoundReached:
                raise
            except Asn1Error as error:
                raise EcnError(
                    f"{self.name}: what it contains is no encoding of {told.name}: {error}"
                ) from None

        def untold(error):
            if error is not None:
                raise error
            return octets()

        return from_open(self.kind, once_told, untold)

    def same(self, given, read) -> bool:
        known = typed_value(self.kind, given)
        if known is None:
            one = open_octets(self.kind, given, TEXT)
            return one == (read.untold(None) if isinstance(read, Unread) else read)
        if isinstance(read, Unread):
            read = _made(known[0], read.read(known[0], ways_told(self.kind, given)), TEXT)
        return _made(*known, TEXT) == read


@dataclass(eq=False)
class Open(OfTold, Around):
    """23.10: the value of an open type in a space of its own. `unknown` is the structure that tells the end of a value
    whose type nothing has told yet, where the space does not."""

    kind: object = None
    types: dict[tuple[int, tuple], object] = field(default_factory=dict)
    unknown: Op | None = None

    def _parts(self, way: Wanted, run: Writer, value, at: int, spot: Spot) -> str:
        op, inner = self._given(value)
        run.doubt = True  # it may be read once all that stands behind it is
        return bits_of(inner) if op is None else run.element(op, inner, at)

    def _parts_of(
        self, way: Wanted, run: Reader, at: int, end: int, last: int | None
    ) -> tuple[object, int]:
        ways = self._told_by_now(run.enclosing)
        if ways:
            value, after = run.element(self._by(ways), at, end)
            return _made(ways[0].type, value, TEXT), after
        if last is None:
            if self.unknown is None:
                raise EcnError(
                    f"{self.name}: nothing before it tells its type, and nothing where it ends (X.692 23.10.2.1)"
                )
            _, last = run.element(self.unknown, at, end)
        bits, later = run.bits(at, last), run.again()

        def read(op: Op):
            value, after = later.element(op, at, last)
            for _, sum_ in later.sums:  # it is read when those of the encoding have been checked
                raise EcnError(
                    f"{sum_.name}: BCIR has no checksum in an open type whose type is told behind it"
                )
            if after != last and not later.is_padding(self.told, after, last):
                raise EcnError(
                    f"{self.name}: {last - after} bits of its space belong to nothing in it"
                )
            return value

        def octets() -> bytes:
            if len(bits) % 8:
                raise EcnError(
                    f"{self.name}: nothing tells its type, and its {len(bits)} bits are no whole octets, which is how "
                    f"BCIR has the value of an open type"
                )
            return octets_of(bits)

        return self._unread(read, octets), last

    def _told_by_now(self, around: Enclosing | None) -> tuple:
        """The ways in which its type is told, where all that tells it stands before the value."""
        levels = self.kind.governing_levels or (0,) * len(self.kind.governing)
        for path, level in zip(self.kind.governing, levels):
            place = around
            while level and place is not None:
                place, level = place.outer, level - 1
            if place is None or path[0] not in place.values:
                return ()
        return _told(self.kind, around)


# --- one operation around another --------------------------------------------------------------------------------------


#: What is wanted of a tag, for the element behind it.
_TAG = Want()
_TAG.used = True


@dataclass(eq=False)
class Tagged(Op):
    """A tag and what stands behind it. The two are the encoding of a component (17.5.12), so where a pointer is one, its
    units count from its tag on (17.5.16, 17.5.18, 22.3.3.1)."""

    tag: Op | None = None
    op: Op | None = None

    @property
    def carries(self) -> bool:
        return self.op.carries

    def made_of(self) -> tuple[Op, ...]:
        return self.tag, self.op

    def sized(self, parts: list[Sized]) -> Sized:
        tag, behind = (one.bits for one in parts)
        return Sized(None if None in (tag, behind) else tag + behind)

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        there: dict[Want, Spot] = {}
        tag = run.element(self.tag, MISSING, pos, ((there, _TAG),))
        out = tag + self.op.encode(run, value, pos + len(tag), way, spot)
        spot.start = there[_TAG].start
        return out

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        there: dict[Want, Spot] = {}
        _, pos = run.element(self.tag, pos, end, ((there, _TAG),))
        out = self.op.decode(run, pos, end, way, spot)
        spot.start = there[_TAG].start
        return out

    def same(self, given, read) -> bool:
        return self.op.same(given, read)

    def shows(self) -> Shown | None:
        return self.tag.shows()

    def gone(self, run: _Run) -> None:
        self.tag.gone(run)
        self.op.gone(run)

    def takes(self, value) -> None:
        self.op.takes(value)

    def beneath(self, i: int) -> tuple[Op, ...]:
        return self.op.beneath(i)


@dataclass(eq=False)
class Held(Wrapped, Placed):
    """An element that is aligned, or that a pointer leads to, before what `op` does by itself."""

    op: Op | None = None

    @property
    def carries(self) -> bool:
        return self.op.carries

    def sized(self, parts: list[Sized]) -> Sized:
        return Sized() if self._moved else super().sized(parts)

    gone = Placed.gone

    def _put(self, run: Writer, value, at: int, way: Wanted, spot: Spot) -> str:
        return self.op.encode(run, value, at, way, spot)

    def _take(self, run: Reader, at: int, end: int, way: Wanted, spot: Spot) -> tuple[object, int]:
        return self.op.decode(run, at, end, way, spot)

    def same(self, given, read) -> bool:
        return self.op.same(given, read)

    def beneath(self, i: int) -> tuple[Op, ...]:
        return self.op.beneath(i)


@dataclass(frozen=True)
class Others:
    """The fields that nobody gives a value in a structure that has one for others (19.3.13, 22.1.2.6): `nulls` has the
    only one that a null can have, and what `may` be absent is."""

    nulls: dict
    may: tuple[str, ...]

    def without(self, value: dict) -> None:
        """That a value which was read has none that no encoder writes."""
        for name in self.may:
            if name in value:
                raise EcnError(
                    f"the field {name} is there, and nothing gives it a value (X.692 19.3.13, 22.1.2.6)"
                )


@dataclass(eq=False)
class Replaced(Wrapped, Op):
    """22.1: the structure of `place`, which `op` encodes, in the place of an element, which stands in it where `names`
    lead, each to a component beside `others`. `needs` says that this element has a value of its own, and `whole` that the
    structure is there without it, too: the first `absent` names lead to what may lack it. `flag` is the key of the
    structure for a flag in it, and what of it is wanted (22.7.2.7)."""

    op: Op | None = None
    names: tuple[str, ...] = ()
    others: tuple[Others, ...] = ()
    place: object = None
    needs: bool = True
    whole: bool = False
    absent: int | None = None
    flag: tuple[object, Want] | None = None

    @property
    def carries(self) -> bool:
        return self.needs and not self.whole

    def _way(self, run: _Run) -> Wanted:
        if self.flag is None:
            return ()
        return ((run.env[self.flag[0]], self.flag[1]),)

    def _around(self, value):
        """The value of the structure that has this one for the element."""
        names = self.names
        if value is MISSING:
            if self.whole and self.absent is None:
                raise EcnError(
                    f"{self.name} is absent, and the structure in its place always has it (X.692 22.1.3.3, 22.1.3.4)"
                )
            names = names[: self.absent if self.whole else -1]
            value = self.others[len(names)].nulls if self.names else MISSING
        for name, others in reversed(list(zip(names, self.others))):
            value = {**others.nulls, name: value}
        return value

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        return self.op.encode(run, self._around(value), pos, self._way(run), spot)

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        value, after = self.op.decode(run, pos, end, self._way(run), spot)
        for name, others in zip(self.names, self.others):
            if value is MISSING:
                break
            try:
                others.without(value)
            except EcnError as error:
                raise EcnError(f"{self.name}: {error}") from None
            value = value.get(name, MISSING)
        if value is MISSING and self.carries:
            raise EcnError(
                f"{self.name}: the structure in its place has no value for it (X.692 22.1.4)"
            )
        return value, after

    def same(self, given, read) -> bool:
        return self.op.same(self._around(given), self._around(read))

    def takes(self, value) -> None:
        self.op.takes(self._around(value))

    def shows(self) -> Shown | None:
        return self.op.shows()

    def beneath(self, i: int) -> tuple[Op, ...]:
        raise EcnError(
            f"{self.name}: a reference leads into it, where another structure stands (X.692 22.1.3)"
        )


@dataclass(eq=False)
class Both(Op):
    """17.6: `op` for encoders, and `other` for what decoders take them to have done."""

    op: Op | None = None
    other: Op | None = None

    @property
    def carries(self) -> bool:
        return self.op.carries

    def made_of(self) -> tuple[Op, ...]:
        return self.op, self.other

    def sized(self, parts: list[Sized]) -> Sized:
        return _either(parts)

    def encode(self, run: Writer, value, pos: int, way: Wanted, spot: Spot) -> str:
        return self.op.encode(run, value, pos, way, spot)

    def decode(
        self, run: Reader, pos: int, end: int, way: Wanted, spot: Spot
    ) -> tuple[object, int]:
        return (self.op if run.mirror else self.other).decode(run, pos, end, way, spot)

    def same(self, given, read) -> bool:
        return self.op.same(given, read)

    def beneath(self, i: int) -> tuple[Op, ...]:
        return self.op.beneath(i) + self.other.beneath(i)

    def shows(self) -> Shown | None:
        """17.6.5: the handle that both have, which a decoder looks for where its own object says."""
        one, other = self.op.shows(), self.other.shows()
        if one is None or other is None:
            return None
        if (one.name, one.positions, one.ranges) != (other.name, other.positions, other.ranges):
            return None
        return replace(other, own=one)

    def gone(self, run: _Run) -> None:
        (self.op if run.mirror else self.other).gone(run)

    def takes(self, value) -> None:
        self.op.takes(value)


@dataclass(eq=False)
class Whole:
    """A complete encoding (25): `op` for the value, and what #OUTER adds. An encoding by PER itself is `strict`: without
    a bit it is an octet of zeros, and its padding has no other bits (X.691 11.1, which 18.2.3 has the sets of PER give)."""

    op: Op
    outer: Outer = field(default_factory=Outer)
    strict: bool = False

    def write(self, value, around: Writer | None = None) -> str:
        run, bits = self._settled(value, around)
        run.check()
        if run.sums:
            bits = _with_sums(run, bits, self.op.name)
        unit = self.outer.unit
        if self.strict and not bits:
            return repeated("0", unit)
        padding = repeated(self.outer.fill, -len(bits) % unit)
        out = bits + padding
        if self.outer.reversal:
            if len(out) % unit:
                raise EcnError(
                    f"{self.op.name}: {len(out)} bits are no whole number of units (X.692 22.12.3.1)"
                )
            out = turned_over(out, unit, self.outer.reversal)
        if run.doubt or run.sums or (padding and run.outer.closed is not None):
            self._comes_back(value, out, around)
        return out

    def _settled(self, value, around: Writer | None) -> tuple[Writer, str]:
        """The time over the value that says what the one before did, and its bits."""
        known, shifts, lasting = {}, {}, _Lasting()
        turns, choices = 0, 0
        while True:
            run, bits = Writer(known, shifts, self.outer.unit, lasting, around), None
            try:
                bits = run.element(self.op, value, 0)
                run.ended(run.outer, self.op.name, len(bits))
            except Asn1Error as error:
                if not run.left:
                    raise  # else it may be so because of the option that is given up
            last = bits is not None and run.said == known and run.moved == shifts
            if last and not run.gives_way():
                return run, bits
            known, shifts, turns = run.said, run.moved, turns + 1
            if run.left:
                turns, choices = 0, choices + 1
            if turns == MAX_TURNS:
                raise EcnError(
                    f"{self.op.name}: the lengths in it do not settle, as one changes another"
                )
            if choices > MAX_CHOICES:
                raise Exceeded(
                    f"{self.op.name}: options are given up for others more than {MAX_CHOICES} times: a bound of BCIR's own"
                )

    def _comes_back(self, value, bits: str, around: Writer | None) -> None:
        try:
            same = self.op.same(value, self._read(bits, True, around)[0])
        except BoundReached:
            raise
        except Asn1Error as error:
            raise EcnError(
                f"{self.op.name}: the encoding does not tell the value: {error}"
            ) from None
        if not same:
            raise EcnError(f"{self.op.name}: the encoding does not tell the value from another one")

    def alike(self, other: Whole) -> bool:
        """`Op.alike`, of the complete encodings that PER puts in an open type: nothing else can differ."""
        return self.op.alike(other.op)

    def read(self, bits: str, around: Reader | None = None) -> tuple[object, int]:
        """The value that the bits begin with, and how many of them it takes."""
        return self._read(bits, around is not None and around.mirror, around)

    def _read(self, bits: str, mirror: bool, around: _Run | None) -> tuple[object, int]:
        unit = self.outer.unit
        if self.outer.reversal:
            if len(bits) % unit:
                raise EcnError(
                    f"{self.op.name}: {len(bits)} bits are no whole number of units (X.692 22.12.3.1)"
                )
            bits = turned_over(bits, unit, self.outer.reversal)
        run = Reader(bits, self.outer, mirror, around)
        value, used = run.element(self.op, 0, len(bits))
        run.ended(run.outer, self.op.name, used)
        if run.sums:
            self._hold(run, bits[:used])
        filled = unit if self.strict and not used else used + -used % unit
        if filled > len(bits):
            raise EcnError(f"{self.op.name}: the encoding ends within its padding (X.692 25.2.3)")
        if self.strict and "1" in run.bits(used, filled):
            raise EcnError(f"{self.op.name}: its padding has a bit that is no zero (X.691 11.1)")
        return value, filled

    def _hold(self, run: Reader, bits: str) -> None:
        """That the checksums are those of what they cover."""
        if self.outer.reversal:
            _none_turned(run, 0)
        right = _with_sums(run, bits, self.op.name)
        for at, op in run.sums:
            if bits[at : at + op.spec.width] != right[at : at + op.spec.width]:
                raise EcnError(f"{op.name}: it is not the checksum of the octets that it covers")


@dataclass(frozen=True)
class Bounds:
    """What a caller keeps a message to, below the bounds that every message has (`bcir_ecn_bounds` in C). A caller
    that knows its messages to have few elements without bits says how many: a message with more is refused as one
    beyond the decoder's own bound is, and the C runtime can tell ahead how little scratch memory the others take. A
    bound is made tighter and never wider."""

    #: The most list elements that take no bits, and characters that take none, that one message may have.
    empty: int = MAX_EMPTY_ELEMENTS


class Codec:
    """The encodings of the values of one structure by one set of objects. `name` says which structure."""

    def __init__(self, whole: Whole, name: str):
        self.whole, self.name = whole, name

    @one_message
    def bits(self, value) -> str:
        return self.whole.write(value)

    def encode(self, value) -> bytes:
        out = self.bits(value)
        if len(out) % 8:
            raise EcnError(
                f"{self.name}: the encoding has {len(out)} bits, which are no whole octets"
            )
        return octets_of(out)

    @one_message
    def read(self, bits: str, bounds: Bounds | None = None) -> tuple[object, int]:
        """The value that the bits begin with, and how many of them are its encoding (25.3.5 d). A message beyond a
        caller's `bounds` is refused."""
        if bounds is not None:
            fewer_empty(bounds.empty)
        value, used = self.whole.read(bits)
        return _without_resolved(value), used

    def decode(self, data: bytes, bounds: Bounds | None = None):
        """The value of an encoding. What follows it is an error unless the object for #OUTER has it ignored in silence
        (25.3.5): an application that is to hear of it, or that finds the next value there, asks `read`."""
        bits = bits_of(data)
        value, used = self.read(bits, bounds)
        if used < len(bits) and self.whole.outer.added != "silently-ignore":
            raise EcnError(
                f"{self.name}: {len(bits) - used} bits stand behind the encoding (X.692 25.3.5)"
            )
        return value


__all__ = ["MISSING", "Bounds", "Codec", "Whole"]
