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
_FREE = "UNUSED BITS DETERMINED BY"


def _filled(pattern: str, size: int) -> str:
    """22.2.3.3, 22.8.3.4: the first bits of a pattern that goes on and on."""
    return "".join(pattern[i % len(pattern)] for i in range(size))


def _units(bits: str, size: int) -> list[str]:
    return [bits[i : i + size] for i in range(0, len(bits), size)]


class Untold(Exception):
    """The end of a repetition's space says nothing of elements that take no bits (22.7.4)."""


class Turn:
    """22.12: the order in which the bits of a space are sent."""

    def __init__(self, r: Random, unit: int, chance: float = 0.3):
        ways = ["reverse-bits-in-units"]
        if unit % 2 == 0:
            ways += ["reverse-half-units", "reverse-bits-in-half-units"]
        self.unit, self.way = unit, r.choice(ways) if unit > 1 and r.random() < chance else ""
        self.syntax = f" BIT-REVERSAL {self.way}" if self.way else ""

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
        #: Whether the end of the whole encoding says something.
        self.ends = False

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
    """An auxiliary field. What it is told is a number, a truth, or `At` a position, and the transforms of its
    determinant make `times` as much of it and `more`."""

    def __init__(self, draw: Draw, truth: bool = False):
        r = draw.r
        self.name, self.truth = draw.name("n"), truth and r.random() < 0.6
        self.size, self.times, self.more = 1, 1, 0
        self.steps = []
        if self.truth:
            self.cls, self.object = draw.defined("#BOOL", "ENCODING-SPACE")
            return
        self.size = r.choice((16, 17, 19))
        self.cls, self.object = draw.defined(
            f"#INT (0..{2**self.size - 1})",
            f"ENCODING {{ ENCODING-SPACE SIZE {self.size} ENCODING positive-int }}",
        )
        if truth:
            self.steps.append("{ BOOL-TO-INT AS true-one }")
        if r.random() < 0.4:
            self.times, self.more = r.choice((2, 3)), r.randrange(1, 4)
            self.steps += [
                f"{{ INT-TO-INT multiply:{self.times} }}",
                f"{{ INT-TO-INT increment:{self.more} }}",
            ]

    def using(self, name: str) -> str:
        return f"USING {name}" + self.transforms()

    def transforms(self) -> str:
        return f" ENCODER-TRANSFORMS {{ {', '.join(self.steps)} }}" if self.steps else ""

    def value(self, told, start: int):
        """What the field has, which starts at the position `start`."""
        if isinstance(told, At):
            told = told.position - start
        return told if self.truth else int(told) * self.times + self.more

    def bits(self, told, start: int) -> str:
        return format(int(self.value(told, start)), f"0{self.size}b")


class At:
    """22.3: where an element starts that a field points to."""

    def __init__(self, position: int):
        self.position = position


class Place:
    """What stands at one place. `fields` are those that have to stand somewhere before it. `last` says that the end of
    the whole encoding is its own end, too."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        self.draw, self.r, self.depth, self.last = draw, draw.r, depth, last
        self.fields: list[Field] = []
        self.unit, self.fill, self.pointer = 1, "0", None
        self.cls = self.object = ""

    def field(self, truth: bool = False) -> tuple[Field, str]:
        """A field for the element, and the name of the dummy for it."""
        self.fields.append(Field(self.draw, truth))
        return self.fields[-1], f"r{len(self.fields) - 1}"

    def aligned(self, chance: float = 0.3, pointed: bool = True) -> str:
        """22.2, 22.3: what stands before the element, and what points to it."""
        r, out, how = self.r, "", "NEXT"
        points = pointed and r.random() < chance / 3
        if r.random() < chance:
            self.unit = r.choice((2, 3, 4, 8, 16))
            fill, self.fill = r.choice(
                (("", "0"), (" PADDING one", "1"), (" PADDING pattern PATTERN bits:'011'B", "011"))
            )
            how = "ANY" if points and r.random() < 0.5 else "NEXT"
            out = f"ALIGNED TO {how} {_UNITS[self.unit]}{fill} "
        if points:
            self.pointer, name = self.field()
            out += f"START-POINTER {name}{self.pointer.transforms()} "
        return out

    def before(self, at: int, say: dict) -> str:
        lead = _filled(self.fill, -at % self.unit)
        if self.pointer is not None:
            say[self.pointer] = At(at + len(lead))
        return lead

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
        self.aside, self.left = r.choice((0, 0, 0, 1, 3)), r.random() < 0.5
        self.space, lead = r.choice((1, 2, 3, 4, 8, 16)), self.aligned()
        self.units, self.count = max(map(self._needed, ends)) + r.randrange(2), None
        if r.random() < 0.35:
            self.count, name = self.field()
            size = f"variable-with-determinant MULTIPLE OF {_UNITS[self.space]} {self.count.using(name)}"
        else:
            size = f"{self.units} MULTIPLE OF {_UNITS[self.space]}"
        form, pads, test = "twos-complement" if self.signed else "positive-int", "", ""
        if self.aside:
            side = "left" if self.left else "right"
            pads = (
                f" VALUE-PADDING JUSTIFIED {side}:{self.aside} PRE-PADDING one {_FREE} not-needed"
            )
        if step == "subtract:lower-bound":  # 23.7.2.7
            test = f"IF bounded-with{'out' * (self.low >= 0)}-negatives "
        step = step and f"TRANSFORMS {{ {{ INT-TO-INT {step} }} }} "
        self.turn = Turn(r, self.space)
        self.define(
            f"#INT ({self.low}..{self.high})",
            f"ENCODING {{ {test}{lead}ENCODING-SPACE SIZE {size} {step}"
            f"ENCODING {'reverse-' * self.backwards}{form}{pads}{self.turn.syntax} }}",
        )

    def _needed(self, number: int) -> int:
        """23.7.3.7: the fewest units with room for the number and for the bits set aside."""
        size = 1
        while not (
            -(2 ** (size - 1)) <= number < 2 ** (size - 1) if self.signed else number < 2**size
        ):
            size += 1
        return (size + self.aside + self.space - 1) // self.space

    def value(self) -> int:
        return self.r.choice((self.low, self.high, self.r.randint(self.low, self.high)))

    def bits(self, value: int, at: int, say: dict) -> tuple[str, object]:
        number, units, lead = self.change(value), self.units, self.before(at, say)
        if self.count is not None:
            say[self.count] = units = self._needed(number)
        size = units * self.space - self.aside
        out = format(number % 2**size, f"0{size}b")
        out = out[::-1] if self.backwards else out
        out = "1" * self.aside + out if self.left else out + "0" * self.aside
        return lead + self.turn.sent(out), value


class Bool(Place):
    """23.3."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        super().__init__(draw, depth, last)
        r, lead = self.r, self.aligned()
        self.true, self.false = r.choice((("1", "0"), ("10", "01"), ("0", "111"), ("110", "10")))
        self.more, size, pads = 0, "", ""
        if len(self.true) == len(self.false) and r.random() < 0.5:
            self.more, side = r.randrange(5), r.choice((("right", "PRE"), ("left", "POST")))
            size, self.front = f" SIZE {len(self.true) + self.more}", side[0] == "right"
            pads = (
                f" VALUE-PADDING JUSTIFIED {side[0]}:0 {side[1]}-PADDING one {_FREE} not-needed"
                if self.more
                else ""
            )
        self.define(
            "#BOOL",
            f"{lead}ENCODING-SPACE{size} TRUE-PATTERN bits:'{self.true}'B FALSE-PATTERN bits:'{self.false}'B{pads}",
        )

    def value(self) -> bool:
        return self.r.random() < 0.5

    def bits(self, value: bool, at: int, say: dict) -> tuple[str, object]:
        lead, out, more = self.before(at, say), self.true if value else self.false, "1" * self.more
        if more:
            out = more + out if self.front else out + more
        return lead + out, value


class Null(Place):
    """23.8."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        super().__init__(draw, depth, last)
        self.pattern = format(self.r.randrange(1, 32), "b")
        self.define("#NUL", f"{self.aligned()}ENCODING-SPACE NULL-PATTERN bits:'{self.pattern}'B")

    def value(self):
        return NULL

    def bits(self, value, at: int, say: dict) -> tuple[str, object]:
        return self.before(at, say) + self.pattern, NULL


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
        if self.way in ("count", "space"):
            self.count, name = self.field()
            if self.way == "space":
                self.unit_of = r.choice([one for one in (1, 3, 8) if self.size % one == 0])
            unit = "repetitions" if self.way == "count" else _UNITS[self.unit_of]
            how = f"{varies} MULTIPLE OF {unit} {self.count.using(name)}"
        elif self.way == "fixed":
            limits, how = (
                f" (SIZE ({self.number}))",
                "self-delimiting-values MULTIPLE OF repetitions",
            )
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
        return lead + out + self.stop, value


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
        if self.way == "fixed":
            limits, how = (
                f" (SIZE ({self.number}))",
                "self-delimiting-values MULTIPLE OF repetitions",
            )
        elif self.way == "count":
            self.count, name = self.field()
            how = f"{varies} MULTIPLE OF repetitions {self.count.using(name)}"
        elif self.way == "flag":
            how = f"{varies} DETERMINED BY flag-to-be-set {self.flag.using(self.flag.name)}"
        elif self.way == "end":
            how, draw.ends = f"{varies} DETERMINED BY container USING OUTER", True
        else:
            self.count, name = self.field()
            self.unused, other = self.field()
            how = f"{varies} MULTIPLE OF {_UNITS[self.space]} {self.count.using(name)}"
            tail = f" VALUE-PADDING JUSTIFIED left:0 {_FREE} field-to-be-set {self.unused.using(other)}"
        # 17.5.16: a reference finds the names that stand in the text of the structure itself.
        cls, obj = (
            self.element.text if self.way == "flag" else (self.element.cls, self.element.named())
        )
        self.define(
            f"#REPETITION {{ {cls} }}{limits}",
            f"ENCODE STRUCTURE {{ {obj} STRUCTURED WITH {{ REPETITION-ENCODING {{ {lead}REPETITION-SPACE SIZE "
            f"{how}{' ALIGNMENT aligned' * self.apart}{tail}{self.turn.syntax} }} }} }}",
        )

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
                raise Untold
            out, shown = out + more, [*shown, seen]
        if self.way == "count":
            say[self.count] = len(value)
        elif self.way == "space":
            say[self.unused] = -len(out) % self.space
            out += "0" * (-len(out) % self.space)
            say[self.count] = len(out) // self.space
        return lead + self.turn.sent(out), shown


class Either(Place):
    """23.1: one of some, by its place in the text."""

    def __init__(self, draw: Draw, depth: int, last: bool = False):
        super().__init__(draw, depth, last)
        self.ways = {draw.name("a"): _alone(draw, depth - 1) for _ in range(self.r.randrange(1, 4))}
        lead = self.aligned()
        self.which, name = self.field()
        ways = ", ".join(f"{one} {way.named()}" for one, way in self.ways.items())
        self.define(
            f"#ALTERNATIVES {{ {', '.join(f'{one} {way.cls}' for one, way in self.ways.items())} }}",
            f"ENCODE STRUCTURE {{ {ways} STRUCTURED WITH {{ {lead}ALTERNATIVE DETERMINED BY field-to-be-set "
            f"{self.which.using(name)} }} }}",
        )

    def value(self) -> tuple:
        name = self.r.choice(list(self.ways))
        return name, self.ways[name].value()

    def bits(self, value: tuple, at: int, say: dict) -> tuple[str, object]:
        (name, inner), lead = value, self.before(at, say)
        say[self.which] = list(self.ways).index(name)
        out, shown = self.ways[name].bits(inner, at + len(lead), {})
        return lead + out, (name, shown)


class Pad:
    """23.12: bits without a value."""

    def __init__(self, draw: Draw):
        self.size, self.pattern = draw.r.randrange(1, 6), draw.r.choice(("1", "10", "0110100"))
        self.name = draw.name("p")
        self.cls, self.object = draw.defined(
            "#PAD", f"ENCODING-SPACE SIZE {self.size} PAD-PATTERN bits:'{self.pattern}'B"
        )


class Presence:
    """23.11: what tells that a component is there: a field, its start, or the end of the whole encoding."""

    def __init__(self, draw: Draw, last: bool):
        r, self.unit, self.fill, lead = draw.r, 1, "0", ""
        self.way = r.choice(("field", "pointer", *(["end"] * 2 if last else [])))
        self.field = None if self.way == "end" else Field(draw, truth=self.way == "field")
        if self.way != "end" and r.random() < 0.4:
            self.unit, self.fill, lead = 4, "1", "ALIGNED TO NEXT nibble PADDING one "
        if self.way == "pointer":
            self.field.times, self.field.more, self.field.steps = 1, 0, []  # 22.3.3.1: absent is 0
            how = "START-POINTER r PRESENCE DETERMINED BY pointer"
        elif self.way == "field":
            how = f"PRESENCE DETERMINED BY field-to-be-set {self.field.using('r')}"
        else:
            how, draw.ends = "PRESENCE DETERMINED BY container USING r", True
        name = draw.name("o")
        draw.text.append(f"{name} {{< REFERENCE:r >}} #There ::= {{ {lead}{how} }}")
        self.object = f"{name} {{< {'OUTER' if self.field is None else self.field.name} >}}"

    def bits(self, there: bool, at: int, say: dict) -> str:
        """The bits before the component, which 23.11.3.1 has also where it is absent."""
        lead = _filled(self.fill, -at % self.unit)
        if self.way == "pointer":
            say[self.field] = At(at + len(lead)) if there else 0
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
        self.told = not whole and only is None and r.random() < 0.4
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
            there = Presence(draw, end and isinstance(one, (Int, Bool, Null))) if optional else None
            before = [
                *one.fields,
                *([there.field] if there and there.field else []),
                *([Pad(draw)] if r.random() < 0.15 else []),
            ]
            for each in before:
                self.parts.insert(r.randint(0, len(self.parts)), (each.name, each, None))
            self.parts.append((draw.name("a"), one, there))
            if r.random() < 0.15:  # 23.15, 16.2.2
                size, number = r.choice((5, 6, 8)), r.randrange(1, 32)
                obj = draw.name("t")
                draw.text.append(f"{obj} #TAG ::= {{ ENCODING-SPACE SIZE {size} }}")
                self.tags[self.parts[-1][0]] = number, obj, format(number, f"0{size}b")
        if any(there is None for _, _, there in self.parts):  # 22.10.2.7
            lead = self.aligned(0.2, pointed=not whole and only is None)
        #: 22.10.3.5: whether each component is aligned as the first one is.
        self.each, size, tail = r.random() < 0.6, "", ""
        if self.told:
            # Where a value that leans to the right begins, its size says, and what is aligned in it changes that.
            free = self.unit == 1 and not any(
                "ALIGNED" in one or "POINTER" in one for one in draw.text[mark:]
            )
            self.right = free and r.random() < 0.7
            self.count, name = self.field()
            self.unused, other = self.field()
            size = f" SIZE variable-with-determinant MULTIPLE OF {_UNITS[self.space]} {self.count.using(name)}"
            tail = (
                f" VALUE-PADDING JUSTIFIED {'right' if self.right else 'left'}:0 {_FREE} field-to-be-set "
                f"{self.unused.using(other)}"
            )
        cls, objects = [], []
        for name, one, there in self.parts:
            it, by = one.cls, one.named() if isinstance(one, Place) else one.object
            if one is only and self.called:
                it = self.called
            if name in self.tags:
                it, by = f"[#TAG({self.tags[name][0]})] {it}", f"[{self.tags[name][1]}] {by}"
            if there is not None:
                it, by = f"{it} OPTIONAL-ENCODING #There", f"{by} OPTIONAL-ENCODING {there.object}"
            cls.append(f"{name} {it}")
            objects.append(f"{name} {by}")
        self.define(
            f"#CONCATENATION {{ {', '.join(cls)} }}",
            f"ENCODE STRUCTURE {{ {', '.join(objects)} STRUCTURED WITH {{ {lead}ENCODING-SPACE{size}"
            f"{'' if self.each else ' CONCATENATION ALIGNMENT none'}{tail}{self.turn.syntax} }} }}",
        )

    def value(self) -> dict:
        return {
            name: one.value()
            for name, one, there in self.parts
            if isinstance(one, Place) and (there is None or self.r.random() < 0.6)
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
                out += _filled(one.pattern, one.size)
            elif isinstance(one, Field):
                shown[name] = None  # the place of the field among the others
                places.append((name, one, len(out)))
                out += "?" * one.size
            else:
                if there is not None:
                    out += there.bits(name in value, first + len(out), told)
                if name in value:
                    out += self.tags.get(name, ("", "", ""))[2]
                    behind, shown[name] = one.bits(value[name], first + len(out), told)
                    out += behind
        for name, one, where in places:
            shown[name] = one.value(told[one], first + where)
            out = out[:where] + one.bits(told[one], first + where) + out[where + one.size :]
        if self.told:
            say[self.unused] = unused = -len(out) % self.space
            out = "0" * unused + out if self.right else out + "0" * unused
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


def _place(draw: Draw, depth: int, last: bool = False) -> Place:
    kinds = [Int, Bool, Null, String] + ([Line, Line, Several, Either] if depth > 0 else [])
    one = draw.r.choice(kinds)(draw, depth, last)
    return Swapped(draw, depth, one) if draw.r.random() < 0.15 and not last else one


def _alone(draw: Draw, depth: int) -> Place:
    """A place with nothing before it that could have its fields: they stand with it."""
    one = _place(draw, depth)
    if not one.fields:
        return one
    return Swapped(draw, depth, one) if draw.r.random() < 0.5 else Line(draw, depth, only=one)


def drawn(r: Random, depth: int = 2) -> tuple[str, object]:
    draw = Draw(r)
    load = Line(draw, depth, last=True, whole=True)
    unit = 1 if draw.ends else r.choice((1, 8, 8, 16, 32))
    fill, bit = r.choice((("", "0"), (" POST-PADDING one", "1")))
    turn = Turn(r, unit)
    text = [
        *draw.text,
        f"#Load ::= {load.cls} load #Load ::= {load.object}",
        f"outer #OUTER ::= {{ PADDING MULTIPLE OF {_UNITS[unit]}{fill}{turn.syntax} }}",
        "Dock #ENCODINGS ::= { load | outer }",
    ]

    def value() -> tuple[dict, str | None, dict | None]:
        given = load.value()
        try:
            bits, shown = load.bits(given, 0, {})
        except Untold:
            return given, None, None
        return given, turn.sent(bits + bit * (-len(bits) % unit)), shown

    return " ".join(text), value
