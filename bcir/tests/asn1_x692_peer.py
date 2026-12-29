"""Specifications of Rec. ITU-T X.692 (02/2021) drawn at random, each with values of its structure and the bits that
these have. The bits are worked out here, from the clauses and for every form anew; nothing of the rail is used but the
classes of its values, and its ways are not taken: a place lays its bits down once, from the front, and what a
determinant sets, whose size never changes, is filled in when all that is told to it is known.

`drawn(r)` gives the body of an encoding definition module with the structure `#Load` and the set `Dock`, and a function
that draws a value: what an encoder is given, its bits, and what a decoder gives, which has the fields that nobody gives
as well. The bits are None for a value whose encoding would not tell it."""

from __future__ import annotations

from random import Random

from bcir.asn1.codec import NULL
from bcir.asn1.values import BitString

_UNITS = {1: "bit", 2: "2", 3: "3", 4: "nibble", 8: "octet", 16: "word16", 32: "dword32"}
#: What a keyword for padding says, and the bits that it stands for again and again (21.9).
_FILLS = (
    ("", "0"),
    (" {} zero", "0"),
    (" {} one", "1"),
    (" {} pattern PATTERN bits:'011'B", "011"),
)


def _filled(pattern: str, size: int) -> str:
    """22.2.3.3, 22.8.3.4: the first bits of a pattern that goes on and on."""
    return "".join(pattern[i % len(pattern)] for i in range(size))


def _units(bits: str, size: int) -> list[str]:
    return [bits[i : i + size] for i in range(0, len(bits), size)]


def _self_delimiting(*codes: str) -> bool:
    """3.2.42."""
    return not any(a.startswith(b) for a in codes for b in codes if a is not b)


class Turn:
    """22.12: the order in which the bits of a space are sent."""

    def __init__(self, r: Random, unit: int, chance: float = 0.3):
        ways = ["reverse-bits-in-units"]
        if unit % 2 == 0:
            ways += ["reverse-half-units", "reverse-bits-in-half-units"]
        self.unit, self.way = unit, r.choice(ways) if unit > 1 and r.random() < chance else ""
        said = self.way or unit > 1 and r.random() < 0.1
        self.syntax = f" BIT-REVERSAL {self.way or 'no-reversal'}" if said else ""

    def sent(self, bits: str) -> str:
        if not self.way:
            return bits
        out, half = "", self.unit // 2
        for one in _units(bits, self.unit):
            if self.way == "reverse-bits-in-units":
                out += "".join(reversed(one))
            elif self.way == "reverse-half-units":
                out += one[half:] + one[:half]
            else:
                out += "".join(reversed(one[:half])) + "".join(reversed(one[half:]))
        return out


class Draw:
    """The text of a specification as it grows."""

    def __init__(self, r: Random):
        self.r, self.text, self.count = r, ["#There ::= #OPTIONAL"], 0
        #: Whether the end of the whole encoding says something for which what #OUTER adds would be too much, and the
        #: space of a number that it ends.
        self.ends, self.number = False, None
        #: Whether somebody can give the fields of the element that is drawn: those of a structure that stands in the
        #: place of another one are nobody's (22.1.2.6).
        self.used = True
        #: Whether elements without bits stand where the end of a space is to tell how many they are (22.7.4).
        self.untold = False

    def name(self, letter: str) -> str:
        self.count += 1
        return f"{letter}{self.count}"

    def defined(self, cls: str, obj: str, dummies: int = 0) -> tuple[str, str]:
        """A class and an object of it, by their names. The object refers to so many fields as r0, r1 and so on."""
        one, other = self.name("#C"), self.name("o")
        takes = ", ".join(f"REFERENCE:r{i}" for i in range(dummies))
        self.text += [
            f"{one} ::= {cls}",
            f"{other}{f' {{< {takes} >}}' if takes else ''} {one} ::= {{ {obj} }}",
        ]
        return one, other


class Field:
    """A field that a determinant sets, or one that somebody gives and that a determinant uses (21.3). What it is told is
    a number, a truth, or `At` a position. It has `times` as much of it and `more`, as a number, as a truth, as five
    digits or as sixteen bits."""

    def __init__(self, draw: Draw, truth: bool = False, used: bool = True):
        r = self.r = draw.r
        self.name, self.used = draw.name("n"), used and draw.used and r.random() < 0.3
        self.form, self.size, self.times, self.more = "number", 1, 1, 0
        if truth and r.random() < 0.6:
            self.form, self.steps = "truth", []
            self.cls, self.object = draw.defined("#BOOL", "ENCODING-SPACE")
            return
        if r.random() < 0.4:
            self.times, self.more = r.choice((2, 3)), r.randrange(1, 4)
        there = [("BOOL-TO-INT AS true-one", "INT-TO-BOOL")] if truth else []
        if self.more:
            there += [
                (f"INT-TO-INT multiply:{self.times}", f"INT-TO-INT divide:{self.times}"),
                (f"INT-TO-INT increment:{self.more}", f"INT-TO-INT decrement:{self.more}"),
            ]
        one_by_one = "REPETITION-ENCODING { REPETITION-SPACE SIZE self-delimiting-values MULTIPLE OF repetitions }"
        if r.random() < 0.15:
            self.form, self.size = "bits", 16
            there.append(("INT-TO-BITS AS positive-int SIZE 16", "BITS-TO-INT AS positive-int"))
            self.cls, self.object = draw.defined("#BITS (SIZE (16))", one_by_one)
        elif r.random() < 0.15 and not self.used:
            self.form, self.size = "digits", 40
            there.append(("INT-TO-CHARS SIZE 5", ""))
            by = f"TRANSFORMS {{ {{ CHAR-TO-BITS AS iso10646 SIZE 8 }} }} {one_by_one}"
            self.cls, self.object = draw.defined("#CHARS (SIZE (5))", by)
        else:
            self.size = r.choice((16, 17, 19))
            self.cls, self.object = draw.defined(
                f"#INT (0..{2**self.size - 1})",
                f"ENCODING {{ ENCODING-SPACE SIZE {self.size} ENCODING positive-int }}",
            )
        self.steps = [back for _, back in reversed(there)] if self.used else [to for to, _ in there]

    def using(self, name: str, what: str = "field") -> str:
        """The determinant that the field is of an element which calls it so (21.3, 21.7)."""
        how = f"DETERMINED BY {what}-to-be-{'used' if self.used else 'set'} "
        if what == "field" and not self.used and self.r.random() < 0.5:
            how = ""  # the default of each property that has these two
        return f"{how}USING {name}{self.transforms()}"

    def transforms(self) -> str:
        steps, side = ", ".join(f"{{ {one} }}" for one in self.steps), "DE" if self.used else "EN"
        return f" {side}CODER-TRANSFORMS {{ {steps} }}" if steps else ""

    def value(self, told, start: int):
        """What the field has, which starts at the position `start`."""
        if isinstance(told, At):
            told = (told.position - start) // told.unit
        if self.form == "truth":
            return told
        number = int(told) * self.times + self.more
        if self.form == "bits":
            return BitString(number.to_bytes(2, "big"), 0)
        return f"{number:05}" if self.form == "digits" else number

    def bits(self, told, start: int) -> str:
        value = self.value(told, start)
        if self.form == "digits":
            return "".join(format(ord(one), "08b") for one in value)
        if self.form == "bits":
            value = int.from_bytes(value.octets, "big")
        return format(int(value), f"0{self.size}b")


class At:
    """22.3: where an element starts that a field points to, in units."""

    def __init__(self, position: int, unit: int = 1):
        self.position, self.unit = position, unit


class Place:
    """What stands at one place. `fields` are those that have to stand somewhere before it. `last` says that the end of
    the whole encoding is its own end, too, and `fixed` how many bits each of its values has, None where they differ."""

    fixed: int | None = None
    #: Whether a value can have no bits since components of it are absent (22.10.2.7).
    bare = False

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        self.draw, self.r, self.depth, self.last = draw, draw.r, depth, last
        self.fields: list[Field] = []
        self.unit, self.fill, self.pointer, self.leap = 1, "0", None, 1
        self.cls = self.object = ""

    @property
    def sure(self) -> int | None:
        """The bits that it always has, wherever it stands: what is before an element depends on that (22.2, 22.3)."""
        return self.fixed if self.unit == 1 and self.pointer is None else None

    def field(self, truth: bool = False, used: bool = True) -> tuple[Field, str]:
        """A field for the element, and the name of the dummy for it."""
        self.fields.append(Field(self.draw, truth, used))
        return self.fields[-1], f"r{len(self.fields) - 1}"

    def aligned(self, chance: float = 0.3, pointed: bool = True) -> str:
        """22.2, 22.3: what stands before the element, and what points to it."""
        r, out, how = self.r, "", "NEXT"
        points = pointed and r.random() < chance / 3
        if r.random() < chance:
            self.unit = r.choice((2, 3, 4, 8, 16))
            fill, self.fill = r.choice(_FILLS)
            how = "ANY" if points and r.random() < 0.5 else "NEXT"
            out = f"ALIGNED TO {how} {_UNITS[self.unit]}{fill.format('PADDING')} "
        if points:
            self.pointer, name = self.field(used=False)
            if how == "ANY" and r.random() < 0.6:
                # A unit that some number of the others always leads to.
                self.leap = 4 if self.unit == 3 else 3
            unit = f" MULTIPLE OF {_UNITS[self.leap]}" if self.leap > 1 or r.random() < 0.2 else ""
            out += f"START-POINTER {name}{unit}{self.pointer.transforms()} "
        return out

    def before(self, at: int, say: dict) -> str:
        """The bits before the element. `say` has where each of its fields starts."""
        lead = -at % self.unit
        if self.pointer is not None:
            while (at + lead - say[self.pointer, "start"]) % self.leap:
                lead += self.unit
            say[self.pointer] = At(at + lead, self.leap)
        return _filled(self.fill, lead)

    def named(self) -> str:
        """The object, with the fields that it refers to."""
        if not self.fields:
            return self.object
        return f"{self.object} {{< {', '.join(one.name for one in self.fields)} >}}"

    def define(self, cls: str, syntax: str) -> None:
        self.built, self.text = cls.split()[0], (cls, f"{{ {syntax} }}")
        self.cls, self.object = self.draw.defined(cls, syntax, len(self.fields))

    def value(self):
        raise NotImplementedError

    def bits(self, value, at: int, say: dict) -> tuple[str, object]:
        """The bits of a value from the position `at` on, and what a decoder gives for it. `say` gets what each field is
        told."""
        raise NotImplementedError


class Sides:
    """22.8: the unused bits of a space, `aside` of them on the side to which the value leans."""

    def __init__(self, r: Random, aside: int = 0, left: bool | None = None):
        self.aside, self.left = aside, r.random() < 0.5 if left is None else left
        (front, self.front), (back, self.back) = r.choice(_FILLS), r.choice(_FILLS)
        side = f" JUSTIFIED {'left' if self.left else 'right'}:{aside}"
        if not (self.left or aside) and r.random() < 0.5:
            side = ""
        self.syntax = f" VALUE-PADDING{side}{front.format('PRE-PADDING')}{back.format('POST-PADDING')} UNUSED BITS "

    def around(self, bits: str, unused: int) -> str:
        before = self.aside if self.left else unused - self.aside
        return _filled(self.front, before) + bits + _filled(self.back, unused - before)


class Room:
    """22.4, 22.8, 22.12: the space of a value, whose bits are as many as one of `sizes` says. A number of at most so many
    bits fills it, but for those that are set aside (23.7.3.7, 23.15.3.5). `free(room)` says whether the value tells how
    many bits are unused. Of a list or a string whose size is `known` it does, and then nothing has to tell the units."""

    def __init__(
        self,
        place: Place,
        sizes: tuple[int, ...],
        number: bool = False,
        free=None,
        known: bool = False,
    ):
        r, self.number, self.count, self.unused = place.r, number, None, None
        self.unit, self.outer = r.choice((1, 2, 3, 4, 8, 16)), 1
        ended, counted = place.last and r.random() < 0.3, r.random() < 0.35
        alone = known and not ended and not counted and r.random() < 0.7
        aside, self.units = r.choice((0, 0, 0, 1, 3)), None
        if not number and (ended or counted or alone):
            # 22.8.2.1: the units are those that hold the value alone.
            aside = min(aside, *(-size % self.unit for size in sizes))
        self.sides, unit = Sides(r, aside), _UNITS[self.unit]
        if ended:
            # What #OUTER adds is no part of a space that is as large whatever the value is.
            if number:
                place.draw.number = self
            else:
                place.draw.ends |= len({-(-size // self.unit) for size in sizes}) > 1
            self.size = f" SIZE variable-with-determinant MULTIPLE OF {unit} DETERMINED BY container USING OUTER"
        elif alone:
            self.size = r.choice(
                (
                    f" SIZE variable-with-determinant MULTIPLE OF {unit} DETERMINED BY not-needed",
                    f" SIZE self-delimiting-values MULTIPLE OF {unit}",
                )
            )
        elif counted:
            self.count, name = place.field()
            self.size = (
                f" SIZE variable-with-determinant MULTIPLE OF {unit} {self.count.using(name)}"
            )
        else:
            self.units = max(1, -(-(max(sizes) + aside) // self.unit) + r.randrange(2))
            self.size = f" SIZE {self.units} MULTIPLE OF {unit}"
        self.turn, self.rest = Turn(r, self.unit), ""
        spare = aside or not number and any(self._space(size) != size for size in sizes)
        if spare or r.random() < 0.2:
            how = "DETERMINED BY not-needed"
            if r.random() < 0.4 or free is not None and not free(self):
                self.unused, name = place.field()
                how = self.unused.using(name)
            self.rest = self.sides.syntax + how
        self.rest += self.turn.syntax

    def _space(self, needed: int, at: int = 0) -> int:
        """The bits of the space at `at` for a value of so many. A number that the end of the whole ends has the units too
        that stand in what #OUTER would add behind it: it cannot be told from them (22.4.3.6, 23.7.3.7)."""
        needed += self.sides.aside * self.number
        units = self.units or -(-needed // self.unit)
        return (units + -(at + units * self.unit) % self.outer // self.unit) * self.unit

    def wide(self, needed: int, at: int = 0) -> int:
        """How many bits a number has that needs so many."""
        return self._space(needed, at) - self.sides.aside

    def laid(self, bits: str, say: dict, at: int = 0) -> str:
        space = self._space(len(bits), at)
        unused = space - len(bits)
        if self.count is not None:
            say[self.count] = space // self.unit
        if self.unused is not None:
            say[self.unused] = unused
        return self.turn.sent(self.sides.around(bits, unused))


class Int(Place):
    """23.6, 23.7."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        super().__init__(draw, depth, last)
        r = self.r
        self.low = r.choice((0, 0, 1, 7, -8, -100))
        self.high = self.low + r.choice((1, 3, 10, 200, 5000))
        by = r.randrange(1, 9)
        step, self.change = r.choice(
            (
                ("", lambda v: v),
                ("subtract:lower-bound", lambda v: v - self.low),
                (f"increment:{by}", lambda v: v + by),
                (f"decrement:{by}", lambda v: v - by),
                (f"multiply:{by + 1}", lambda v: v * (by + 1)),
                ("negate:value", lambda v: -v),
            )
        )
        ends = self.change(self.low), self.change(self.high)
        self.signed, self.backwards = min(ends) < 0 or r.random() < 0.3, r.random() < 0.25
        lead, form = self.aligned(), "twos-complement" if self.signed else "positive-int"
        self.room, test = Room(self, tuple(map(self._needed, ends)), number=True), ""
        if step == "subtract:lower-bound":  # 23.7.2.7
            test = f"IF bounded-with{'out' * (self.low >= 0)}-negatives "
        step = step and f"TRANSFORMS {{ {{ INT-TO-INT {step} }} }} "
        self.define(
            f"#INT ({self.low}..{self.high})",
            f"ENCODING {{ {test}{lead}ENCODING-SPACE{self.room.size} {step}"
            f"ENCODING {'reverse-' * self.backwards}{form}{self.room.rest} }}",
        )
        self.fixed = self.room.units and self.room.units * self.room.unit

    def _needed(self, number: int) -> int:
        """23.7.3.7: the fewest bits with room for the number."""
        size = 1
        while not (
            -(2 ** (size - 1)) <= number < 2 ** (size - 1) if self.signed else number < 2**size
        ):
            size += 1
        return size

    def value(self) -> int:
        return self.r.choice((self.low, self.high, self.r.randint(self.low, self.high)))

    def bits(self, value: int, at: int, say: dict) -> tuple[str, object]:
        number, lead = self.change(value), self.before(at, say)
        at += len(lead)
        size = self.room.wide(self._needed(number), at)
        out = format(number % 2**size, f"0{size}b")
        return lead + self.room.laid(out[::-1] if self.backwards else out, say, at), value


class Bool(Place):
    """23.3."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        super().__init__(draw, depth, last)
        r, lead = self.r, self.aligned()
        ways = r.choice((("1", "0"), ("10", "01"), ("0", "111"), ("110", "10"), ("01", "011")))
        self.true, self.false, self.room = *ways, None

        def free(room: Room) -> bool:  # 23.3.2.6
            whole = room.units is None and all(len(one) % room.unit == 0 for one in ways)
            return whole or _self_delimiting(
                *(one if room.sides.left else one[::-1] for one in ways)
            )

        if not _self_delimiting(*ways) or r.random() < 0.6:
            self.room = Room(self, tuple(map(len, ways)), free=free)
        size, rest = (self.room.size, self.room.rest) if self.room else ("", "")
        self.define(
            "#BOOL",
            f"{lead}ENCODING-SPACE{size} TRUE-PATTERN bits:'{self.true}'B FALSE-PATTERN bits:'{self.false}'B{rest}",
        )
        if len(self.true) == len(self.false):
            self.fixed = self.room._space(len(self.true)) if self.room else len(self.true)

    def value(self) -> bool:
        return self.r.random() < 0.5

    def bits(self, value: bool, at: int, say: dict) -> tuple[str, object]:
        lead, out = self.before(at, say), self.true if value else self.false
        return lead + (self.room.laid(out, say) if self.room else out), value


class Null(Place):
    """23.8."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        super().__init__(draw, depth, last)
        self.pattern, lead = format(self.r.randrange(1, 32), "b"), self.aligned()
        self.room = Room(self, (len(self.pattern),)) if self.r.random() < 0.6 else None
        size, rest = (self.room.size, self.room.rest) if self.room else ("", "")
        self.define("#NUL", f"{lead}ENCODING-SPACE{size} NULL-PATTERN bits:'{self.pattern}'B{rest}")
        self.fixed = len(self.pattern)
        if self.room:
            self.fixed = self.room._space(self.fixed)

    def value(self):
        return NULL

    def bits(self, value, at: int, say: dict) -> tuple[str, object]:
        lead = self.before(at, say)
        return lead + (self.room.laid(self.pattern, say) if self.room else self.pattern), NULL


class Whole:
    """23.14.3: the space of a list or a string of a fixed number of elements. `bits` are those that they have together
    whatever they are, None where they differ: then nothing but the elements tells their end."""

    def __init__(self, place: Place, bits: int | None):
        self.place, self.needed, self.fixed, self.room, self.turned = place, bits, None, None, False

    def drawn(self) -> str:
        """What stands behind REPETITION-SPACE SIZE."""
        r, plain = self.place.r, "self-delimiting-values MULTIPLE OF repetitions"
        if self.needed is None:
            return plain
        if r.random() < 0.7:
            self.room = Room(self.place, (self.needed,), known=True)
            self.fixed = self.room._space(self.needed)
            return f"{self.room.size.removeprefix(' SIZE ')}{self.room.rest}"
        self.fixed, self.turned = self.needed, r.random() < 0.4  # 22.12.3.1: the space is one unit
        return f"{plain}{' BIT-REVERSAL reverse-bits-in-units' * self.turned}"

    def laid(self, bits: str, say: dict) -> str:
        if self.room is not None:
            return self.room.laid(bits, say)
        return bits[::-1] if self.turned else bits


class String(Place):
    """23.2, 23.4, 23.9: `one` bit, octet or character behind another."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        super().__init__(draw, depth, last)
        r, change = self.r, ""
        self.kind, self.back = r.choice(("#OCTETS", "#CHARS", "#BITS")), r.random() < 0.3
        self.size, self.each = {"#OCTETS": 8, "#CHARS": 8, "#BITS": 1}[self.kind], None
        if self.kind == "#CHARS" and r.random() < 0.5:
            self.each, self.size = {"a": "0", "b": "10", "c": "11"}, 0
            change = "CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"b\", \"c\" } BITS-LIST { '0'B, '10'B, '11'B }"
        elif self.kind == "#CHARS":
            self.size = r.choice((7, 8, 16))
            change = f"CHAR-TO-BITS AS iso10646 SIZE {self.size}"
        elif self.kind == "#BITS" and r.random() < 0.5:
            self.each, self.size = {"0": "001", "1": "110"}, 3
            change = "BIT-TO-BITS ZERO-PATTERN bits:'001'B ONE-PATTERN bits:'110'B"
        ways = (
            ["fixed", "count"]
            + ["space"] * bool(self.size)
            + ["end"] * (last and self.kind == "#OCTETS")
        )
        ways += ["pattern"] * (self.kind == "#CHARS" and self.size == 8)
        self.way, self.number, self.stop, self.unit_of = r.choice(ways), r.randrange(5), "", 1
        lead, varies, limits = self.aligned(), "variable-with-determinant", ""
        self.whole = Whole(self, self.number * self.size) if self.size else Whole(self, None)
        if self.way in ("count", "space"):
            self.count, name = self.field()
            if self.way == "space":
                self.unit_of = r.choice([one for one in (1, 3, 8) if self.size % one == 0])
            unit = "repetitions" if self.way == "count" else _UNITS[self.unit_of]
            how = f"{varies} MULTIPLE OF {unit} {self.count.using(name)}"
        elif self.way == "fixed":
            limits, how = f" (SIZE ({self.number}))", self.whole.drawn()
        elif self.way == "pattern":
            how, self.stop = f"{varies} DETERMINED BY pattern PATTERN bits:'00000000'B", "0" * 8
        else:
            how, draw.ends = (
                f"{varies} MULTIPLE OF repetitions DETERMINED BY container USING OUTER",
                True,
            )
        self.define(
            self.kind + limits,
            f"{lead}{'VALUE-REVERSAL TRUE ' * self.back}{f'TRANSFORMS {{ {{ {change} }} }} ' if change else ''}"
            f"REPETITION-ENCODING {{ REPETITION-SPACE SIZE {how} }}",
        )
        self.fixed = self.whole.fixed

    def value(self):
        size = self.number if self.way == "fixed" else self.r.randrange(6)
        if self.kind == "#CHARS":
            return "".join(self.r.choice("abc") for _ in range(size))
        if self.kind == "#OCTETS":
            return bytes(self.r.randrange(256) for _ in range(size))
        octets = bytearray((size + 7) // 8)
        for i in range(size):
            octets[i // 8] |= self.r.randrange(2) << (7 - i % 8)
        return BitString(bytes(octets), -size % 8)

    def bits(self, value, at: int, say: dict) -> tuple[str, object]:
        lead, items = self.before(at, say), value
        if self.kind == "#BITS":
            items = [
                str(value.octets[i // 8] >> (7 - i % 8) & 1)
                for i in range(len(value.octets) * 8 - value.unused)
            ]
        out = ""
        for one in reversed(items) if self.back else items:
            if self.each is not None:
                out += self.each[one]
            elif self.kind == "#BITS":
                out += one
            else:
                out += format(ord(one) if self.kind == "#CHARS" else one, f"0{self.size}b")
        if self.way in ("count", "space"):
            say[self.count] = len(items) if self.way == "count" else len(out) // self.unit_of
        return lead + self.whole.laid(out, say) + self.stop, value


class Several(Place):
    """23.13, 23.14: elements of one kind."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        super().__init__(draw, depth, last)
        r = self.r
        self.way, self.number = (
            r.choice(("fixed", "count", "space", "flag", *(["end"] * 2 if last else []))),
            r.randrange(4),
        )
        if self.way == "flag":
            self.flag = Field(draw, truth=True)
            self.element = Line(draw, depth - 1, only=_alone(draw, depth - 1), flag=self.flag)
        else:
            self.element = _alone(draw, depth - 1)
        self.space, limits, tail = r.choice((1, 4, 8)), "", ""
        lead, varies = self.aligned(), "variable-with-determinant"
        self.apart = self.unit > 1 and r.random() < 0.5
        self.turn = Turn(r, self.space if self.way == "space" else 1)
        known, after = None if self.apart else self.element.sure, ""
        self.whole = Whole(self, None if known is None else self.number * known)
        if self.way == "fixed":
            limits, (how, _, after) = (
                f" (SIZE ({self.number}))",
                self.whole.drawn().partition(" VALUE-PADDING"),
            )
            if after:
                after = f" VALUE-PADDING{after}"
            elif "BIT-REVERSAL" in how:
                how, _, after = how.partition(" BIT-REVERSAL")
                after = f" BIT-REVERSAL{after}"
        elif self.way == "count":
            self.count, name = self.field()
            how = f"{varies} MULTIPLE OF repetitions {self.count.using(name)}"
        elif self.way == "flag":
            how = f"{varies} {self.flag.using(self.flag.name, 'flag')}"
        elif self.way == "end":
            how, draw.ends = f"{varies} DETERMINED BY container USING OUTER", True
        else:
            self.count, name = self.field()
            self.unused, other = self.field()
            # Where the first element stands, those behind it do not say.
            self.sides = Sides(r, left=True)
            how = f"{varies} MULTIPLE OF {_UNITS[self.space]} {self.count.using(name)}"
            tail = f"{self.sides.syntax}{self.unused.using(other)}"
        # 17.5.16: a reference finds the names that stand in the text of the structure itself.
        cls, obj = (
            self.element.text if self.way == "flag" else (self.element.cls, self.element.named())
        )
        self.define(
            f"#REPETITION {{ {cls} }}{limits}",
            f"ENCODE STRUCTURE {{ {obj} STRUCTURED WITH {{ REPETITION-ENCODING {{ {lead}REPETITION-SPACE SIZE "
            f"{how}{' ALIGNMENT aligned' if self.apart else r.choice(('', ' ALIGNMENT none'))}{after}{tail}{self.turn.syntax} }} }} }}",
        )
        self.fixed = self.whole.fixed
        self.bare = self.element.bare and not (self.way == "fixed" and self.number == 0)

    def value(self) -> list:
        size = self.number if self.way == "fixed" else self.r.randrange(self.way == "flag", 4)
        return [self.element.value() for _ in range(size)]

    def bits(self, value: list, at: int, say: dict) -> tuple[str, object]:
        lead = self.before(at, say)
        first, out, shown = at + len(lead), "", []
        for i, one in enumerate(value, 1):
            if self.apart:  # 22.7.3.13: each element as the first one is
                out += _filled(self.fill, -(first + len(out)) % self.unit)
            told = {self.flag: i < len(value)} if self.way == "flag" else {}
            more, seen = self.element.bits(one, first + len(out), told)
            if not more and self.way in ("space", "end"):
                self.draw.untold = True
            out, shown = out + more, [*shown, seen]
        if self.way == "count":
            say[self.count] = len(value)
        elif self.way == "space":
            say[self.unused] = unused = -len(out) % self.space
            out = self.sides.around(out, unused)
            say[self.count] = len(out) // self.space
        return lead + self.whole.laid(self.turn.sent(out), say), shown


class Either(Place):
    """23.1: one of some, by its place in the text."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        super().__init__(draw, depth, last)
        self.ways = {draw.name("a"): _alone(draw, depth - 1) for _ in range(self.r.randrange(1, 4))}
        lead = self.aligned()
        self.which, name = self.field()
        ways = ", ".join(f"{one} {way.named()}" for one, way in self.ways.items())
        determined, _, transforms = self.which.using(name).partition(f"USING {name}")
        order = self.r.choice(("", " ORDER textual"))
        self.define(
            f"#ALTERNATIVES {{ {', '.join(f'{one} {way.cls}' for one, way in self.ways.items())} }}",
            f"ENCODE STRUCTURE {{ {ways} STRUCTURED WITH {{ {lead}ALTERNATIVE {determined}USING {name}{order}"
            f"{transforms} }} }}",
        )
        sizes = {way.sure for way in self.ways.values()}
        self.fixed = sizes.pop() if len(sizes) == 1 else None
        self.bare = any(way.bare for way in self.ways.values())

    def value(self) -> tuple:
        name = self.r.choice(list(self.ways))
        return name, self.ways[name].value()

    def bits(self, value: tuple, at: int, say: dict) -> tuple[str, object]:
        (name, inner), lead = value, self.before(at, say)
        say[self.which] = list(self.ways).index(name)
        out, shown = self.ways[name].bits(inner, at + len(lead), {})
        return lead + out, (name, shown)


class Pad(Place):
    """23.12: bits without a value, those of a pattern again and again."""

    def __init__(self, draw: Draw):
        super().__init__(draw, 0)
        r, lead = self.r, self.aligned()
        self.name, self.pattern, self.count = draw.name("p"), r.choice(("1", "10", "0110100")), None
        space = r.choice((1, 2, 3, 4, 8))
        self.units = r.randrange(1, 6)
        size = f" SIZE {self.units}"
        if r.random() < 0.35:
            self.units = -(-len(self.pattern) // space)
            size = " SIZE fixed-to-max"
            if r.random() < 0.7:
                self.count, name = self.field()
                size = " SIZE variable-with-determinant"
        size += f" MULTIPLE OF {_UNITS[space]}"
        self.turn, self.size = Turn(r, space), self.units * space
        if self.count is not None:
            size += f" {self.count.using(name)}"
        self.define(
            "#PAD",
            f"{lead}ENCODING-SPACE{size} PAD-PATTERN bits:'{self.pattern}'B{self.turn.syntax}",
        )
        self.fixed = self.size

    def bits(self, value, at: int, say: dict) -> tuple[str, object]:
        lead = self.before(at, say)
        if self.count is not None:
            say[self.count] = self.units
        return lead + self.turn.sent(_filled(self.pattern, self.size)), None


class Label(Place):
    """23.15, 16.2.2: the tag before an element."""

    def __init__(self, draw: Draw):
        super().__init__(draw, 0)
        lead, self.number = self.aligned(0.2), self.r.choice((0, 1, 5, 31, self.r.randrange(300)))
        self.needed = max(1, self.number.bit_length())
        self.room = Room(self, (self.needed,), number=True)
        self.object = draw.name("t")
        dummies = ", ".join(f"REFERENCE:r{i}" for i in range(len(self.fields)))
        takes = f" {{< {dummies} >}}" if dummies else ""
        space = f"ENCODING-SPACE{self.room.size}{self.room.rest}"
        draw.text.append(f"{self.object}{takes} #TAG ::= {{ {lead}{space} }}")
        self.fixed = self.room._space(self.needed)

    def bits(self, value, at: int, say: dict) -> tuple[str, object]:
        lead, number = self.before(at, say), format(self.number, f"0{self.room.wide(self.needed)}b")
        return lead + self.room.laid(number, say), None


class Presence:
    """23.11: what tells that a component is there: a field, its start, or the end of the whole encoding."""

    def __init__(self, draw: Draw, last: bool):
        r, self.unit, self.fill, lead = draw.r, 1, "0", ""
        self.way = r.choice(("field", "pointer", *(["end"] * 2 if last else [])))
        self.field = None
        if self.way != "end":
            self.field = Field(draw, truth=self.way == "field", used=self.way == "field")
        if self.way != "end" and r.random() < 0.4:
            fill, self.fill = r.choice(_FILLS)
            self.unit, lead = 4, f"ALIGNED TO NEXT nibble{fill.format('PADDING')} "
        if self.way == "pointer":
            how = f"START-POINTER r{self.field.transforms()} PRESENCE DETERMINED BY pointer"
        elif self.way == "field":
            how = f"PRESENCE {self.field.using('r')}"
        else:
            how, draw.ends = "PRESENCE DETERMINED BY container USING r", True
        name = draw.name("o")
        draw.text.append(f"{name} {{< REFERENCE:r >}} #There ::= {{ {lead}{how} }}")
        self.object = f"{name} {{< {'OUTER' if self.field is None else self.field.name} >}}"

    def bits(self, there: bool, at: int, say: dict) -> str:
        """The bits before the component, which 23.11.3.1 has also where it is absent."""
        lead = _filled(self.fill, -at % self.unit)
        if self.way == "pointer":
            say[self.field] = At(at + len(lead)) if there else 0  # 22.3.3.1, 22.3.3.2
        elif self.way == "field":
            say[self.field] = there
        return lead


class Line(Place):
    """23.5: one component behind another. What one refers to stands somewhere before it. `whole` is that of the
    message. `only` is the one component that it has beside a `flag` for a repetition around it (22.7.2.7)."""

    #: What the class of the only component is called in the text of the class and of the object.
    called = ""

    def __init__(
        self,
        draw: Draw,
        depth: int,
        last: bool = False,
        whole: bool = False,
        only: Place | None = None,
        flag: Field | None = None,
    ):
        super().__init__(draw, depth, last)
        r = self.r
        #: (name, a Place, a Field or a Pad, the Presence of an optional one)
        self.parts: list[tuple[str, object, Presence | None]] = []
        self.told, used = not whole and only is None and r.random() < 0.4, draw.used
        self.space = r.choice((1, 3, 4, 8)) if self.told else 1
        self.turn, lead, mark = Turn(r, self.space), "", len(draw.text)
        if flag is not None:
            self.parts.append((flag.name, flag, None))
        self.flag, self.tags = flag, {}
        many = 1 if only is not None else r.randrange(1, 5)
        for i in range(many):
            end = last and not self.told and i == many - 1
            one = only or _place(draw, depth - 1, end)
            optional = only is None and not one.fields and r.random() < 0.35
            draw.used = not self.called
            there = Presence(draw, end and isinstance(one, (Int, Bool, Null))) if optional else None
            label, pad = (kind(draw) if r.random() < 0.2 else None for kind in (Label, Pad))
            draw.used, name = used, draw.name("a")
            if pad is not None:
                self._among(pad, len(self.parts))
            if there is not None and there.field is not None:
                self._among(there.field, len(self.parts))
            if label is not None and not (
                there and label.fields
            ):  # nothing sets those of an absent element
                self.tags[name] = label
                one_by_one = [*label.fields, *one.fields]
            else:
                one_by_one = one.fields
            for field in one_by_one:
                self._among(field, len(self.parts))
            self.parts.append((name, one, there))
        gone = [
            there is not None or isinstance(one, Place) and one.bare for _, one, there in self.parts
        ]
        none = [isinstance(one, Place) and one.sure == 0 for _, one, _ in self.parts]
        self.bare = any(gone) and all(a or b for a, b in zip(gone, none))
        if not self.bare:
            lead = self.aligned(0.2, pointed=not whole and only is None)
        #: 22.10.3.5: whether each component is aligned as the first one is.
        self.each, size, tail = r.random() < 0.6, "", ""
        known = self._together()
        self.fixed = known if known is None else -(-known // self.space) * self.space
        if self.told:
            # Where a value that leans to the right begins, its size says, and what is aligned in it changes that.
            free = self.unit == 1 and not any(
                "ALIGNED" in one or "POINTER" in one for one in draw.text[mark:]
            )
            aside = 0 if known is None else min(r.choice((0, 0, 1, 3)), -known % self.space)
            self.sides = Sides(r, aside, left=not free or r.random() < 0.3)
            self.count = self.unused = None
            size = f" SIZE self-delimiting-values MULTIPLE OF {_UNITS[self.space]}"
            if known is not None and r.random() < 0.6 or self.sides.left and r.random() < 0.3:
                tail = "DETERMINED BY not-needed"  # 21.4.6, or as the value tells its own end
            else:
                self.unused, name = self.field()
                tail = self.unused.using(name)
            if known is None and self.turn.way or r.random() < 0.6:
                self.count, name = self.field()
                size = f" SIZE variable-with-determinant MULTIPLE OF {_UNITS[self.space]} {self.count.using(name)}"
            tail = f"{self.sides.syntax}{tail}"
        cls, objects = [], []
        for name, one, there in self.parts:
            it, by = one.cls, one.named() if isinstance(one, Place) else one.object
            if one is only and self.called:
                it = self.called
            if name in self.tags:
                it, by = (
                    f"[#TAG({self.tags[name].number})] {it}",
                    f"[{self.tags[name].named()}] {by}",
                )
            if there is not None:
                it, by = f"{it} OPTIONAL-ENCODING #There", f"{by} OPTIONAL-ENCODING {there.object}"
            cls.append(f"{name} {it}")
            objects.append(f"{name} {by}")
        ways = (
            "",
            " CONCATENATION ORDER textual",
            " CONCATENATION ORDER textual ALIGNMENT aligned",
        )
        how = r.choice(ways) if self.each else " CONCATENATION ALIGNMENT none"
        self.define(
            f"#CONCATENATION {{ {', '.join(cls)} }}",
            f"ENCODE STRUCTURE {{ {', '.join(objects)} STRUCTURED WITH {{ {lead}ENCODING-SPACE{size}{how}{tail}"
            f"{self.turn.syntax} }} }}",
        )

    def _together(self) -> int | None:
        """The bits of all components, where these are always as many (22.4.4.4)."""
        total = 0
        for name, one, there in self.parts:
            sizes = [one.size if isinstance(one, Field) else one.sure]
            if name in self.tags:
                sizes.append(self.tags[name].sure)
            if there is not None or None in sizes or self.each and self.unit > 1:
                return None
            total += sum(sizes)
        return total

    def _among(self, one: Field | Pad, end: int) -> None:
        """Puts it somewhere among the first `end` parts, with what it needs before it."""
        at = self.r.randint(0, end)
        self.parts.insert(at, (one.name, one, None))
        for field in one.fields if isinstance(one, Pad) else ():
            self._among(field, at)

    def value(self) -> dict:
        return {
            name: one.value()
            for name, one, there in self.parts
            if not isinstance(one, (Field, Pad)) and (there is None or self.r.random() < 0.6)
        }

    def bits(self, value: dict, at: int, say: dict) -> tuple[str, object]:
        lead = self.before(at, say)
        first, out, shown, told, places = at + len(lead), "", {}, {}, []
        if self.flag is not None:
            told[self.flag] = say[self.flag]
        for name, one, there in self.parts:
            if self.each and (there is None or name in value):
                out += _filled(self.fill, -(first + len(out)) % self.unit)
            if isinstance(one, Pad):
                out += one.bits(None, first + len(out), told)[0]
            elif isinstance(one, Field):
                shown[name] = None  # the place of the field among the others
                places.append((name, one, len(out)))
                told[one, "start"] = first + len(out)
                out += "?" * one.size
            else:
                if there is not None:
                    out += there.bits(name in value, first + len(out), told)
                if name in value:
                    if name in self.tags:
                        out += self.tags[name].bits(None, first + len(out), told)[0]
                    behind, shown[name] = one.bits(value[name], first + len(out), told)
                    out += behind
        for name, one, where in places:
            shown[name] = one.value(told[one], first + where)
            if one.used:
                value[name] = shown[name]
            out = out[:where] + one.bits(told[one], first + where) + out[where + one.size :]
        if self.told:
            unused = -len(out) % self.space
            out = self.sides.around(out, unused)
            if self.unused is not None:
                say[self.unused] = unused
            if self.count is not None:
                say[self.count] = len(out) // self.space
        return lead + self.turn.sent(out), shown


class Swapped(Line):
    """22.1: a structure of its own in the place of `inner`, which has the fields that this needs. A decoder keeps them
    for itself."""

    called = "#V"

    def __init__(self, draw: Draw, depth: int, inner: Place):
        self.inner = inner
        super().__init__(draw, depth, only=inner)

    def define(self, cls: str, syntax: str) -> None:
        draw, inner = self.draw, self.inner
        one, how, built = draw.name("#C"), draw.name("o"), inner.built
        self.cls, self.object = inner.cls, draw.name("o")
        swap = f"REPLACE STRUCTURE WITH {one} ENCODED BY {how}"
        if built == "#INT":
            swap = f"ENCODING {{ {swap} }}"
        elif built in ("#OCTETS", "#BITS", "#CHARS", "#REPETITION"):
            swap = f"REPETITION-ENCODING {{ {swap} }}"
        draw.text += [
            f"{one} {{< #V >}} ::= {cls}",
            f"{how} {{< #V >}} {one} {{< #V >}} ::= {{ {syntax} }}",
            f"{self.object} {built} ::= {{ {swap} }}",
        ]

    @property
    def built(self) -> str:
        return self.inner.built

    def value(self):
        return self.inner.value()

    def bits(self, value, at: int, say: dict) -> tuple[str, object]:
        name = self.parts[-1][0]
        out, shown = super().bits({name: value}, at, say)
        return out, shown[name]


def _place(draw: Draw, depth: int, last: bool = False, used: bool = True) -> Place:
    """A place drawn at random. `used` says that somebody can give the fields that it refers to."""
    swapped, was = not last and draw.r.random() < 0.15, draw.used
    kinds = [Int, Bool, Null, String] + ([Line, Line, Several, Either] if depth > 0 else [])
    draw.used = used and not swapped
    one = draw.r.choice(kinds)(draw, depth, last)
    draw.used = was
    return Swapped(draw, depth, one) if swapped else one


def _alone(draw: Draw, depth: int) -> Place:
    """A place with nothing before it that could have its fields: they stand with it."""
    swapped = draw.r.random() < 0.5
    one = _place(draw, depth, used=not swapped)
    if not one.fields:
        return one
    return Swapped(draw, depth, one) if swapped else Line(draw, depth, only=one)


def drawn(r: Random, depth: int = 2) -> tuple[str, object]:
    draw = Draw(r)
    load = Line(draw, depth, last=True, whole=True)
    unit = 1 if draw.ends else r.choice((1, 8, 8, 16, 32))
    if draw.number is not None:
        draw.number.outer = unit
    fill, bit = r.choice((("", "0"), (" POST-PADDING one", "1")))
    turn = Turn(r, unit)
    text = [
        *draw.text,
        f"#Load ::= {load.cls} load #Load ::= {load.object}",
        f"outer #OUTER ::= {{ PADDING MULTIPLE OF {_UNITS[unit]}{fill}{turn.syntax} }}",
        "Dock #ENCODINGS ::= { load | outer }",
    ]

    def value() -> tuple[dict, str | None, dict]:
        given, draw.untold = load.value(), False
        bits, shown = load.bits(given, 0, {})  # which gives the fields that somebody has to
        if draw.untold:
            return given, None, shown
        return given, turn.sent(bits + bit * (-len(bits) % unit)), shown

    return " ".join(text), value
