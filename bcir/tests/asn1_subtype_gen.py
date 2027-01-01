"""Random modules of types that lead to one another, each under constraints of X.680 (02/2021) 51, and which values each
type has; modules of one string type, and which strings it has; and of a type whose components a table relates as well.
What a type has is found here from what was drawn, by the clauses, and not from what a front end made of the text.

A front end reads a constraint by the type it is on, which may be of an assignment further down, or lead back to the one
being read; a checker holds a value to what was read. Both are asked about these modules, in any order of their
assignments."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

from bcir.asn1.codec import NULL
from bcir.asn1.values import BitString


class Item(int):
    """An item of the one enumeration there is, by its number."""

    NAMES = ("red", "green", "blue")


@dataclass(frozen=True)
class Holding:
    """The octets of a value of the type `name`: what an open type or a string holds."""

    name: str
    value: object


class Unsure(Exception):
    """How long an encoding is, or whether one of another type is one of this type too, is not said here."""


@dataclass(eq=False)
class Kind:
    """A type but for what constrains it: one with `parts`, a list `of` another type, one that has a `name`, or a simple
    one, which `what` says."""

    what: str
    parts: list[Part] = field(default_factory=list)
    of: Use | None = None
    name: str = ""


@dataclass(eq=False)
class Use:
    """A type as it is written at one place: `applied` are the constraints after it, in a series."""

    kind: Kind
    applied: list[tuple] = field(default_factory=list)


@dataclass(eq=False)
class Part:
    """A component or an alternative: `word` is OPTIONAL, DEFAULT or nothing."""

    name: str
    use: Use
    word: str = ""
    default: object = None


RECORDS = ("SEQUENCE", "SET")
LISTS = ("SEQUENCE OF", "SET OF")
OPEN = "KLS.&Type"
SIMPLE = ("INTEGER", "INTEGER", "BOOLEAN", "IA5String", "BIT STRING", "OCTET STRING", "NULL")
ENUMERATED = f"ENUMERATED {{ {', '.join(Item.NAMES)} }}"
#: The elements of a constraint on each kind of type (X.680 Tables 11 and 12): a value, a range, a SIZE, a FROM, a type by
#: its name, and what an inner type constraint says of an element or of the components.
OF_KIND = {
    "INTEGER": ("value", "range", "range", "type"),
    "BOOLEAN": ("value", "type"),
    "NULL": ("value",),
    ENUMERATED: ("value", "value", "type"),
    "IA5String": ("value", "size", "from", "type"),
    "BIT STRING": ("value", "size", "size", "type"),
    "OCTET STRING": ("value", "size", "size", "type"),
    "SEQUENCE": ("parts", "parts", "parts", "value", "type"),
    "SET": ("parts", "parts", "parts", "value", "type"),
    "CHOICE": ("parts", "parts", "parts", "value", "type"),
    "SEQUENCE OF": ("size", "each", "each", "value", "type"),
    "SET OF": ("size", "each", "each", "value", "type"),
    OPEN: ("type",),
}


class SubtypeGen:
    """One module (`text`, of `lines` in the order they were drawn), and the values of its `types` (`has`)."""

    HEAD = "KLS ::= CLASS { &Type }\nNum ::= INTEGER"

    def __init__(self, rng: random.Random):
        self.rng = rng
        #: How many of the elements are of another kind than the type they are on, and whether one is.
        self.stray, self.strayed = 0.02, False
        #: How many constraints the one being drawn is in, it included, and of which of the names it is.
        self.nested, self.at = 0, 0
        #: What `has` has been asked, with the answers, while it is being asked.
        self.asked: dict | None = None
        names = [f"T{k}" for k in range(rng.randint(2, 6))]
        self.names = [*names, "Num"]
        self.types: dict[str, Use] = {"Num": Use(Kind("INTEGER"))}
        for at, name in enumerate(names):
            later = self.names[at + 1 :]
            alias = later and rng.random() < 0.35  # one name of another type
            self.types[name] = Use(Kind("", name=rng.choice(later)) if alias else self._kind(at, 0))
        for self.at, name in enumerate(names):
            use = self.types[name]
            self._constrain(use, 0.8 if use.kind.name else 0.35)
        self.lines = [f"{name} ::= {self._written(self.types[name])}" for name in names]
        self.text = self.in_order(range(len(self.lines)))

    def in_order(self, order) -> str:
        """The module with its assignments in that order."""
        body = "\n".join(self.lines[at] for at in order)
        return f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{self.HEAD}\n{body}\nEND\n"

    # --- types ------------------------------------------------------------------------------------------------------
    def _kind(self, at: int, depth: int) -> Kind:
        """A type inside the one `at` that place of the names. One that leads back to it, or to one before it, is a part
        that may be left out, an element or an alternative that is not the only one: each type has a value."""
        rng, draw = self.rng, self.rng.random()
        if depth and draw < 0.45 or depth == 3:
            return Kind(rng.choice((*SIMPLE, ENUMERATED, OPEN)))
        if draw < 0.6:
            return Kind(rng.choice(LISTS), of=Use(self._inside(0, depth)))
        kind = Kind(rng.choice((*RECORDS, "SEQUENCE", "CHOICE", "CHOICE")))
        for name in "abcd"[: rng.randint(1, 4)]:
            if kind.what == "CHOICE":
                kind.parts.append(Part(name, Use(self._inside(0 if kind.parts else at + 1, depth))))
                continue
            word = rng.choice(("", "", "OPTIONAL", "OPTIONAL", "DEFAULT"))
            of = self._inside(0 if word == "OPTIONAL" else at + 1, depth)
            part = Part(name, Use(of), word)
            if word == "DEFAULT":
                part.use.kind = Kind(rng.choice(("INTEGER", "BOOLEAN", "IA5String")))
                part.default = self.value(part.use)
            kind.parts.append(part)
        return kind

    def _inside(self, first: int, depth: int) -> Kind:
        """The type of a part or an element: one of the names from `first` on, or one written there."""
        names = self.names[first:]
        if names and self.rng.random() < 0.5:
            return Kind("", name=self.rng.choice(names))
        return self._kind(first - 1 if first else len(self.names), depth + 1)

    def meant(self, kind: Kind) -> Kind:
        """The type that a name stands for, but for its constraints."""
        while kind.name:
            kind = self.types[kind.name].kind
        return kind

    def _written(self, use: Use) -> str:
        kind = use.kind
        applied = "".join(f" ({self._said(con)})" for con in use.applied)
        if kind.of is not None:  # what is written after the element's type is on that
            return f"{kind.what[:-3]}{applied} OF {self._written(kind.of)}"
        if not kind.parts:
            return (kind.name or kind.what) + applied
        parts = []
        for part in kind.parts:
            word = f" DEFAULT {_notation(part.default)}" if part.word == "DEFAULT" else ""
            word = word or (part.word and f" {part.word}")
            parts.append(f"{part.name} {self._written(part.use)}{word}")
        return f"{kind.what} {{ {', '.join(parts)} }}{applied}"

    # --- constraints ------------------------------------------------------------------------------------------------
    def _constrain(self, use: Use, chance: float) -> None:
        kind, rng = use.kind, self.rng
        most = (
            1 if kind.of is not None else 3
        )  # a list written in place takes one, between its two words
        while len(use.applied) < most and rng.random() < chance:
            use.applied.append(self._constraint(self.meant(kind)))
            chance /= 3
        if kind.of is not None:
            self._constrain(kind.of, 0.3)
        for part in kind.parts:
            if part.word != "DEFAULT":
                self._constrain(part.use, 0.3)
                continue
            self.stray, kept = 0, self.stray
            self._constrain(part.use, 0.3)
            self.stray = kept
            if "'type'" in repr(part.use.applied) or not self.has(part.use, part.default):
                part.use.applied.clear()  # a DEFAULT is a value of its type, which another one's is not known to be yet

    def _constraint(self, kind: Kind) -> tuple:
        """One with its extension marker, if it has one: ("more", the root, what is added)."""
        if kind.what == "OCTET STRING" and self.rng.random() < 0.25:
            return "holding", self.rng.choice(
                self.names
            )  # no element of a set of values (X.682 8.1)
        self.nested += 1
        drawn = self._set(kind, 0)
        if self.rng.random() < 0.12:
            drawn = "more", drawn, self._set(kind, 1) if self.rng.random() < 0.5 else None
        self.nested -= 1
        return drawn

    def _set(self, kind: Kind, depth: int) -> tuple:
        draw = self.rng.random()
        if draw < 0.7 + 0.2 * depth:
            return self._element(kind)
        if draw > 0.97 and not depth:
            return "except", None, self._element(kind)  # ALL EXCEPT, which stands alone (50.1)
        how = self.rng.choice(("or", "or", "and", "except"))
        return how, self._set(kind, depth + 1), self._set(kind, depth + 1)

    def _element(self, kind: Kind) -> tuple:
        rng = self.rng
        if rng.random() < self.stray:
            other = Kind(rng.choice([what for what, of in OF_KIND.items() if "parts" not in of]))
            other.of = Use(Kind("INTEGER")) if other.what in LISTS else None
            if {kind.what, other.what} != {"BIT STRING", "OCTET STRING"}:
                kind, self.strayed = (
                    other,
                    True,
                )  # each of those two takes the other's values, as its own
        what = rng.choice(OF_KIND[kind.what])
        if what == "type":
            names = self.names[self.at + 1 if rng.random() < 0.8 else 0 :]
            alike = [name for name in names if self._alike(self.meant(Kind("", name=name)), kind)]
            if alike:
                return "type", rng.choice(alike)
            what = OF_KIND[kind.what][0]
        if what == "type":
            return "type", "NULL"
        if what == "range":
            ends = sorted(rng.sample(range(7), 2))
            return "range", *(None if rng.random() < 0.2 else end for end in ends)
        if what == "size":
            return "size", rng.choice(
                (("value", 1), ("range", 0, 2), ("range", 1, None), ("value", 0))
            )
        if what == "from":
            return "from", "".join(sorted(rng.sample("abc", rng.randint(1, 3))))
        if what == "each" and self.nested < 4:
            return "each", self._constraint(self.meant(kind.of.kind))
        value = self.value(Use(kind)) if what == "value" else None
        if _is_plain(value):
            return "value", value
        return self._components(kind) if kind.parts else ("size", ("value", 0))

    def _alike(self, one: Kind, other: Kind) -> bool:
        """Whether one is a subtype of what the other is one of (X.680 51.3.2)."""
        if other.what == OPEN:
            return one.what != OPEN
        return one is other or one.what == other.what and one.what in SIMPLE

    def _components(self, kind: Kind) -> tuple:
        rng = self.rng
        listed = [part for part in kind.parts if rng.random() < 0.6] or [rng.choice(kind.parts)]
        if kind.what != "SEQUENCE":
            rng.shuffle(listed)
        said, present = [], False
        for part in listed:
            con, word = None, ""
            if self.nested < 4 and rng.random() < 0.6:
                con = self._constraint(self.meant(part.use.kind))
            if rng.random() < 0.5 and (part.word == "OPTIONAL" or kind.what == "CHOICE"):
                word = rng.choice(
                    ("PRESENT", "ABSENT", "OPTIONAL")[: 2 if kind.what == "CHOICE" else 3]
                )
            if kind.what == "CHOICE" and word == "PRESENT":
                word, present = "" if present else word, True
            said.append((part.name, con, word))
        return "parts", rng.random() < 0.65, tuple(said)

    def circular(self) -> bool:
        """Whether a type is, by its constraints or by those of the one it names, a contained subtype of itself."""
        leads = {}
        for name, use in self.types.items():
            of = [use.kind.name] if use.kind.name else []
            leads[name] = {
                *of,
                *(to for con in use.applied for to in self.contained(con, self.meant(use.kind))),
            }
        for middle in leads:
            for name, to in leads.items():
                if middle in to:
                    leads[name] = to | leads[middle]
        return any(name in to for name, to in leads.items())

    def contained(self, con: tuple | None, kind: Kind):
        """The types whose constraints are in `con`, one on a `kind`. What an open type or a string is said to hold is
        none of them."""
        what, *of = con or ("",)
        if what == "type" and kind.what != OPEN:
            yield of[0]
        elif what in ("or", "and", "except", "more"):
            for one in of:
                yield from self.contained(one, kind)
        elif what == "each" and kind.of is not None:
            yield from self.contained(of[0], self.meant(kind.of.kind))
        elif what == "parts":
            inside = {part.name: self.meant(part.use.kind) for part in kind.parts}
            for name, inner, _word in of[1]:
                yield from self.contained(inner, inside[name])

    def beyond(self) -> bool:
        """Whether a constraint on a simple type names a value that the ones before it leave out, or that is not in the
        extension root they leave (X.680 50.10, 50.11)."""
        return any(self._beyond(use) for use in self.types.values())

    def _beyond(self, use: Use) -> bool:
        kind = use.kind
        inside = [*(part.use for part in kind.parts), *([kind.of] if kind.of is not None else [])]
        return any(map(self._beyond, inside)) or any(
            self._names_beyond(con, Use(kind, use.applied[:at]))
            for at, con in enumerate(use.applied)
        )

    def _names_beyond(self, con: tuple | None, use: Use) -> bool:
        """The same of `con` alone, on `use`: of the values it writes, and of what it says of the parts of `use`."""
        what, *of = con or ("",)
        kind = self.meant(use.kind)
        if what in ("or", "and", "except", "more"):
            return any(self._names_beyond(one, use) for one in of)
        if what in ("value", "range") and kind.what in (*SIMPLE, ENUMERATED):
            return any(not self.has(use, value, root=True) for value in of if value is not None)
        if what == "each" and kind.of is not None:
            return self._names_beyond(of[0], kind.of)
        if what != "parts":
            return False
        inside = {part.name: part.use for part in kind.parts}
        return any(self._names_beyond(inner, inside[name]) for name, inner, _word in of[1])

    def _said(self, con: tuple) -> str:
        what, *of = con
        if what == "more":
            return f"{self._said(of[0])}, ...{', ' + self._said(of[1]) if of[1] else ''}"
        if what in ("or", "and", "except"):
            word = {"or": "|", "and": "^", "except": "EXCEPT"}[what]
            inner = [
                f"({self._said(one)})" if one[0] in ("or", "and", "except") else self._said(one)
                for one in of
                if one is not None
            ]
            return f"{inner[0]} {word} {inner[1]}" if len(inner) == 2 else f"ALL EXCEPT {inner[0]}"
        if what == "value":
            return _notation(of[0])
        if what == "range":
            low, high = of
            return f"{'MIN' if low is None else low}..{'MAX' if high is None else high}"
        if what == "size":
            return f"SIZE ({self._said(of[0])})"
        if what == "from":
            return f'FROM ("{of[0]}")'
        if what == "each":
            return f"WITH COMPONENT ({self._said(of[0])})"
        if what == "holding":
            return f"CONTAINING {of[0]}"
        if what == "type":
            return of[0]
        partial, listed = of
        shown = ["..."] if partial else []
        for name, inner, word in listed:
            text = (
                name + (f" ({self._said(inner)})" if inner else "") + (f" {word}" if word else "")
            )
            shown.append(text)
        return f"WITH COMPONENTS {{{', '.join(shown)}}}"

    # --- values -----------------------------------------------------------------------------------------------------
    def value(self, use: Use, depth: int = 0):
        """A value of the type, whatever the constraints on it say; None where the only ones left lie deeper."""
        rng, kind = self.rng, self.meant(use.kind)
        what = kind.what
        if what == "INTEGER":
            return rng.randint(0, 6)
        if what == "BOOLEAN":
            return rng.random() < 0.5
        if what == "NULL":
            return NULL
        if what == ENUMERATED:
            return Item(rng.randrange(3))
        if what == "IA5String":
            return "".join(rng.choices("abc", k=rng.randint(0, 3)))
        if what == "BIT STRING":
            count = rng.randint(0, 3)
            return BitString(bytes([rng.randrange(1 << count) << 8 - count][:count]), -count % 8)
        if what == "OCTET STRING" and rng.random() < 0.6:
            return rng.choice((b"", b"\x00", b"\xff"))  # none of them an encoding
        if what in (OPEN, "OCTET STRING"):
            name = "Num" if depth > 3 else rng.choice(self.names)
            held = self.value(Use(Kind("", name=name)), depth + 1)
            return None if held is None else Holding(name, held)
        if what in LISTS:
            count = 0 if depth > 3 else rng.randint(0, 3)
            return [
                one
                for one in (self.value(kind.of, depth + 1) for _ in range(count))
                if one is not None
            ]
        if what == "CHOICE":
            for part in rng.sample(kind.parts, len(kind.parts)) if depth < 8 else kind.parts:
                held = self.value(part.use, depth + 1)
                if held is not None:
                    return part.name, held
            return None
        out = {}
        for part in kind.parts:
            if part.word and (depth > 3 or rng.random() < 0.4):
                continue
            held = self.value(part.use, depth + 1) if depth < 12 else None
            if held is not None:
                out[part.name] = held
            elif not part.word:
                return None
        return out

    def has(self, use: Use, value, root: bool = False) -> bool:
        """Whether `value`, one of the type but for what constrains it, is one of `use`, or of its extension `root`."""
        if (
            self.asked is None
        ):  # by a caller: what is asked on the way is, until this is answered, asked once
            self.asked = {}
            try:
                return self.has(use, value, root)
            finally:
                self.asked = None
        key = id(use), id(value), root
        if key not in self.asked:  # with both, so that no other comes to stand in their places
            self.asked[key] = use, value, self._has(use, value, root)
        return self.asked[key][2]

    def _has(self, use: Use, value, root: bool) -> bool:
        """Of a series each constraint is on the root that the ones before it leave (X.680 50.11)."""
        kind = use.kind
        if kind.name:
            held = self.has(self.types[kind.name], value, root or bool(use.applied))
        elif kind.what in LISTS:
            held = all(self.has(kind.of, one) for one in value)
        elif kind.what == "CHOICE":
            held = self.has(
                next(part for part in kind.parts if part.name == value[0]).use, value[1]
            )
        else:
            held = all(
                self.has(part.use, value.get(part.name, part.default))
                for part in kind.parts
                if part.name in value or part.word == "DEFAULT"
            )
        last, meant = len(use.applied) - 1, self.meant(kind)
        return held and all(
            self.meets(con, meant, value, root or at < last) for at, con in enumerate(use.applied)
        )

    def meets(self, con: tuple, kind: Kind, value, root: bool) -> bool:
        """Whether `value` is one that `con` has: of its `root`, or with what is added to that."""
        what, *of = con
        if what == "more":
            added = of[1] is not None and not root and self.meets(of[1], kind, value, root)
            return self.meets(of[0], kind, value, root) or added
        if what == "or":
            return any(self.meets(one, kind, value, root) for one in of)
        if what == "and":
            return all(self.meets(one, kind, value, root) for one in of)
        if what == "except":
            base = of[0] is None or self.meets(of[0], kind, value, root)
            return base and not self.meets(of[1], kind, value, root)
        if what == "value":
            return self._abstract(kind, of[0]) == self._abstract(kind, value)
        if what == "range":
            return (of[0] is None or of[0] <= value) and (of[1] is None or value <= of[1])
        if what == "size":
            if isinstance(value, Holding):
                raise Unsure
            count = value.bit_length if isinstance(value, BitString) else len(value)
            return self.meets(of[0], Kind("INTEGER"), count, root)
        if what == "from":
            return set(value) <= set(of[0])
        if what == "each":
            return all(self._part(kind.of, of[0], one) for one in value)
        if what == "holding" or kind.what == OPEN:
            if not isinstance(value, Holding):
                return False
            if value.name != of[0]:
                raise Unsure
            return self.has(self.types[of[0]], value.value)
        if what == "type":  # its values without what its extension marker lets come (52.4)
            return self.has(self.types[of[0]], value, root=True)
        partial, listed = of
        said = {name: (inner, word) for name, inner, word in listed}
        chosen = value[0] if kind.what == "CHOICE" else None
        for part in kind.parts:
            inner, word = said.get(part.name, (None, ""))
            there = part.name == chosen if chosen else part.name in value
            may_go = part.word == "OPTIONAL" or chosen is not None
            if (
                not partial and may_go and not word
            ):  # what a full specification implies (51.8.7, 51.8.10.3)
                word = "ABSENT" if part.name not in said else "" if chosen else "PRESENT"
            if word == "PRESENT" and not there or word == "ABSENT" and there:
                return False
            if inner is None or not there and part.word != "DEFAULT":
                continue
            held = value[1] if chosen else value.get(part.name, part.default)
            if not self._part(part.use, inner, held):
                return False
        return True

    def _part(self, use: Use, con: tuple, value) -> bool:
        """An inner constraint is one more in the series of the component's or the element's own (51.8.2)."""
        return self.has(use, value, root=True) and self.meets(
            con, self.meant(use.kind), value, False
        )

    def _abstract(self, kind: Kind, value):
        """`value` as one that is equal to every other that stands for the same abstract value: a component left out has
        its DEFAULT (25.12), and a SET OF no order (28.3)."""
        kind = self.meant(kind)
        if kind.what in LISTS:
            held = [self._abstract(kind.of.kind, one) for one in value]
            return sorted(held, key=repr) if kind.what == "SET OF" else held
        if kind.what == "CHOICE":
            part = next(part for part in kind.parts if part.name == value[0])
            return value[0], self._abstract(part.use.kind, value[1])
        if not kind.parts:
            return value
        return {
            part.name: self._abstract(part.use.kind, value.get(part.name, part.default))
            for part in kind.parts
            if part.name in value or part.word == "DEFAULT"
        }


def _is_plain(value) -> bool:
    """Whether `value` has a notation that every front end reads: none of octets that a type is encoded in."""
    if isinstance(value, dict):
        return all(map(_is_plain, value.values()))
    if isinstance(value, (list, tuple)):
        return all(map(_is_plain, value))
    return not isinstance(value, Holding) and value is not None


def _notation(value) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, Item):
        return Item.NAMES[value]
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, bytes):
        return f"'{value.hex().upper()}'H"
    if isinstance(value, BitString):
        return f"'{''.join(str(value[at]) for at in range(value.bit_length))}'B"
    if isinstance(value, dict):
        return f"{{{', '.join(f'{name} {_notation(held)}' for name, held in value.items())}}}"
    if isinstance(value, list):
        return f"{{{', '.join(map(_notation, value))}}}"
    if isinstance(value, tuple):
        return f"{value[0]} : {_notation(value[1])}"
    return "NULL" if value is NULL else str(value)


def subtype_modules(count: int, seed: int) -> list[SubtypeGen]:
    """`count` modules, each the same whichever else are asked for."""
    return [SubtypeGen(random.Random(f"{seed}.{k}")) for k in range(count)]


#: Every string of at most four of three letters. No SIZE below asks for more, so that a set of strings which has a letter
#: has it in one of these.
STRINGS = tuple(
    "".join(some) for size in range(5) for some in itertools.product("abc", repeat=size)
)


def _over(some: frozenset[str]) -> frozenset[str]:
    """The strings of the characters that are in `some` (51.7)."""
    letters = set("".join(some))
    return frozenset(s for s in STRINGS if letters.issuperset(s))


@dataclass(frozen=True)
class Strings:
    """A constraint on a character string: how it is written, which of `STRINGS` its extension root has and which it has
    with its additions, the ones it names, and those that each type contained in it brings. What `|`, `^` and EXCEPT
    leave of two of them is X.680 50.4's and 50.5's."""

    text: str
    root: frozenset[str]
    every: frozenset[str]
    named: tuple[str, ...] = ()
    types: tuple[frozenset[str], ...] = ()

    @classmethod
    def of(cls, text: str, strings, named=()) -> Strings:
        """One without an extension marker."""
        strings = frozenset(strings)
        return cls(text, strings, strings, tuple(named))

    @classmethod
    def sized(cls, low: int, high: int, more: int | None = None) -> Strings:
        root = frozenset(s for s in STRINGS if low <= len(s) <= high)
        if more is None:
            return cls.of(f"SIZE ({low}..{high})", root)
        added = frozenset(s for s in STRINGS if len(s) == more)
        return cls(f"SIZE ({low}..{high}, ..., {more})", root, root | added)

    def letters(self) -> Strings:
        """A FROM of it: every string of the characters that its strings have, whichever of them it names."""
        return Strings(
            f"FROM ({self.text})",
            _over(self.root),
            _over(self.every),
            types=tuple(map(_over, self.types)),
        )

    def without(self, other: Strings) -> Strings:
        text = f"({self.text})" if self.text else "ALL"
        return self._and(
            f"{text} EXCEPT ({other.text})", other, self.root - other.root, self.every - other.every
        )

    def __or__(self, other: Strings) -> Strings:
        text = f"({self.text}) | ({other.text})"
        return self._and(text, other, self.root | other.root, self.every | other.every)

    def __and__(self, other: Strings) -> Strings:
        text = f"({self.text}) ^ ({other.text})"
        return self._and(text, other, self.root & other.root, self.every & other.every)

    def _and(self, text: str, other: Strings, root, every) -> Strings:
        return Strings(text, root, root | every, self.named + other.named, self.types + other.types)


class StringGen:
    """One module with a string type `T` under two constraints, one after the other, and which of `STRINGS` it has."""

    TYPES = {
        "A": Strings.of('FROM ("ab")', _over(frozenset("ab"))),
        "B": Strings.of('FROM ("b".."c") ^ SIZE (1)', "bc"),
        "C": Strings.of('"ab" | "c"', ("ab", "c")),
        "D": Strings.sized(1, 2, 3),
    }

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.first, self.second = self._set(2), self._set(1)
        more = ", ..." if rng.random() < 0.15 else ""
        types = "\n".join(f"{name} ::= IA5String ({of.text})" for name, of in self.TYPES.items())
        body = f"T ::= IA5String ({self.first.text}{more}) ({self.second.text})"
        self.text = f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{types}\n{body}\nEND\n"
        #: The second constraint is on the extension root that the first leaves, and any marker is its own (50.11).
        self.has = self.first.root & self.second.every

    def beyond(self) -> bool:
        """Whether the second constraint names a string that the first leaves out (50.10, 50.11)."""
        return not self.first.root.issuperset(self.second.named)

    def bare(self) -> bool:
        """Whether what is left has no string with a character, or a contained type brings none that is left (C.6.2)."""
        left = self.first.root & self.second.root
        return left <= {""} or any(self.first.root.isdisjoint(of) for of in self.second.types)

    def _set(self, depth: int, inside: bool = False) -> Strings:
        """A set of strings, or one that a FROM has `inside`, where a range is of characters."""
        rng = self.rng
        if not depth or rng.random() < 0.4:
            return self._element(inside)
        one, two = self._set(depth - 1, inside), self._set(depth - 1, inside)
        how = rng.choice("|^-")
        if how != "-":
            return one | two if how == "|" else one & two
        return (Strings.of("", STRINGS) if rng.random() < 0.2 else one).without(two)

    def _element(self, inside: bool) -> Strings:
        rng, draw = self.rng, self.rng.random()
        if draw < 0.35:
            value = rng.choice(("a", "b", "c", "ab", "bc", "abc", "aa", "", "cab"))
            return Strings.of(f'"{value}"', (value,), (value,))
        if draw < 0.5:
            name = rng.choice(tuple(self.TYPES))
            root = self.TYPES[name].root  # without its additions (52.4)
            return Strings(name, root, root, types=(root,))
        if inside and draw < 0.8:
            low, high = sorted(rng.choices("abc", k=2))
            letters = [s for s in "abc" if low <= s <= high]
            return Strings.of(f'"{low}".."{high}"', letters, (low, high))
        if inside or draw < 0.75:
            low, high = sorted(rng.choices(range(4), k=2))
            return Strings.sized(low, high, 4 if rng.random() < 0.2 else None)
        return self._set(1, True).letters()


def string_modules(count: int, seed: int) -> list[StringGen]:
    return [StringGen(random.Random(f"{seed}.{k}")) for k in range(count)]


#: The rows of the table that relates the components of a `RelatedGen`: &id, &k and &T of each (X.681 13).
ROWS = ((1, 10, "INTEGER"), (2, 20, "BOOLEAN"), (3, 30, "NULL"))
#: What stands in an open type: the DER of a value, and of what type it is one.
HELD = {
    bytes.fromhex(octets): (name, value)
    for octets, name, value in (
        ("020105", "INTEGER", 5),
        ("020109", "INTEGER", 9),
        ("0101ff", "BOOLEAN", True),
        ("010100", "BOOLEAN", False),
        ("0500", "NULL", None),
    )
}


@dataclass(eq=False)
class Field:
    """A component that a table relates to others: `what` is the column it is of ("id", "k" or "T"), a "list" of ks, or a
    "record" with components `below`, which `meets` holds to a constraint of its own. `names` are its at-notations."""

    name: str
    what: str
    names: tuple[str, ...] = ()
    optional: bool = False
    below: tuple[Field, ...] = ()
    own: str = ""
    meets: object = None

    def written(self) -> str:
        at = f"{{{','.join(self.names)}}}" if self.names else ""
        if self.what == "record":
            inside = ", ".join(one.written() for one in self.below)
            text = f"SEQUENCE {{ {inside} }}{self.own}"
        elif self.what == "list":
            text = f"SEQUENCE (SIZE (0..2)) OF KL.&k ({{S}}{at})"
        else:
            text = f"KL.&{self.what} ({{S}}{at})"
        return f"{self.name} {text}{' OPTIONAL' * self.optional}"


class RelatedGen:
    """A SEQUENCE whose components a table relates to one another (X.682 10.7) and inner type constraints limit (X.680
    51.8), one of them a record at times, and which values it has by those clauses."""

    HEAD = (
        "KL ::= CLASS { &id INTEGER UNIQUE, &k INTEGER, &T }\n"
        f"S KL ::= {{{' | '.join(f'{{&id {n}, &k {k}, &T {of}}}' for n, k, of in ROWS)}}}\n"
    )

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.fields = self._fields()
        limits, self.meets = self._limits(self.fields)
        inside = ", ".join(one.written() for one in self.fields)
        self.text = (
            f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{self.HEAD}"
            f"A ::= SEQUENCE {{ {inside} }} ({limits})\nEND\n"
        )

    def _some(self, often: float = 0.4) -> bool:
        return self.rng.random() < often

    def _fields(self) -> tuple[Field, ...]:
        pick, some = self.rng.choice, self._some
        out = [Field("i", "id", (), some())]
        if some():
            below = [Field("k", "k", pick(((), ("@i",))), some())]
            if some(0.5):
                at = pick((("@i",), ("@.k",), ("@i", "@.k"), ("@h.k",)))
                below.append(Field("w", "T", at, some()))
            own, meets = self._limits(below, 0.3) if some(0.5) else ("", None)
            own = own and f" ({own})"
            out.append(Field("h", "record", (), some(0.3), tuple(below), own, meets))
            at = pick((("@i",), ("@h.k",), ("@i", "@h.k")))
        else:
            out.append(Field("k", "k", pick(((), ("@i",))), some()))
            at = pick((("@i",), ("@k",), ("@i", "@k")))
        if some(0.3):
            out.append(Field("l", "list", ("@i",), some()))
        if some(0.85):
            out.append(Field("v", "T", at, some()))
        self.rng.shuffle(out)
        return tuple(out)

    def _limits(self, fields, often: float = 0.1) -> tuple[str, object]:
        """A constraint on a record of `fields`, and whether a value meets it."""
        if self._some(often):  # some values (51.2), which the table need not have
            few = [
                self.rng.choice(list(self.values(fields))) for _ in range(self.rng.choice((1, 2)))
            ]
            return " | ".join(map(self._notation, few)), few.__contains__
        draw, (one, meets) = self.rng.random(), self._listed(fields)
        if draw < 0.65:
            return one, meets
        if draw > 0.93:
            return f"ALL EXCEPT {one}", lambda value: not meets(value)
        two, other = self._listed(fields)
        if draw < 0.85:
            return f"{one} | {two}", lambda value: meets(value) or other(value)
        return f"{one} ^ {two}", lambda value: meets(value) and other(value)

    def _listed(self, fields) -> tuple[str, object]:
        """51.8.5: some of the components, each with a constraint on it, a word on whether it is there, or neither."""
        listed = [one for one in fields if self._some(0.6)]
        partial = self._some(0.8) or not listed
        said = {}
        for one in listed or [self.rng.choice(fields)]:
            text, meets = self._inner(one) if self._some(0.7) else ("", None)
            words = ("", "", "PRESENT", "ABSENT", "OPTIONAL") if one.optional else ("",)
            said[one.name] = text, meets, self.rng.choice(words)
        written = ", ".join(
            " ".join(filter(None, (name, text, word))) for name, (text, _, word) in said.items()
        )

        def within(value: dict) -> bool:
            for one in fields:
                there = one.name in value
                if one.name not in said:
                    if there and one.optional and not partial:  # 51.8.7: ABSENT is implied
                        return False
                    continue
                _, meets, word = said[one.name]
                if not word and one.optional and not partial:  # 51.8.10.3: so is PRESENT
                    word = "PRESENT"
                if word == ("ABSENT" if there else "PRESENT"):
                    return False
                if there and meets is not None and not meets(value[one.name]):
                    return False
            return True

        return f"WITH COMPONENTS {{{'..., ' * partial}{written}}}", within

    def _inner(self, one: Field) -> tuple[str, object]:
        """A constraint on the component `one`, in parentheses, and whether a value of it meets it."""
        if one.what == "record":
            text, meets = self._limits(one.below)
            return f"({text})", meets
        if one.what == "list":
            if self._some():
                size = self.rng.randrange(3)
                return f"(SIZE ({size}))", lambda value: len(value) == size
            text, meets = self._number(1)
            return f"(WITH COMPONENT {text})", lambda value: all(map(meets, value))
        if one.what != "T":
            return self._number(("id", "k").index(one.what))
        few = [self._type() for _ in range(self.rng.choice((1, 1, 2)))]
        return (
            f"({' | '.join(text for text, _ in few)})",
            lambda value: any(meets(value) for _, meets in few),
        )

    def _number(self, column: int) -> tuple[str, object]:
        one, two = sorted(self.rng.choice(ROWS)[column] for _ in range(2))
        return self.rng.choice(
            (
                (f"({one})", lambda value: value == one),
                (f"({one}..{two})", lambda value: one <= value <= two),
                (f"({one} | {two})", lambda value: value in (one, two)),
                (f"(ALL EXCEPT {one})", lambda value: value != one),
            )
        )

    def _type(self) -> tuple[str, object]:
        """A type as a constraint on an open type (51.6), and whether octets are of a value of it."""
        name, limit, meets = self.rng.choice(
            (
                ("INTEGER", "", lambda value: True),
                ("INTEGER", " (0..5)", lambda value: 0 <= value <= 5),
                ("INTEGER", " (9)", lambda value: value == 9),
                ("BOOLEAN", "", lambda value: True),
                ("BOOLEAN", " (TRUE)", lambda value: value is True),
                ("NULL", "", lambda value: True),
            )
        )

        def within(octets: bytes) -> bool:
            of, value = self.held(octets)
            return of == name and meets(value)

        return name + limit, within

    def _notation(self, value) -> str:
        if isinstance(value, dict):
            return (
                f"{{{', '.join(f'{name} {self._notation(one)}' for name, one in value.items())}}}"
            )
        if isinstance(value, list):
            return f"{{{', '.join(map(str, value))}}}"
        if isinstance(value, bytes):
            of, held = self.held(value)
            return f"{of} : {'NULL' if held is None else str(held).upper()}"
        return str(value)

    @staticmethod
    def held(octets: bytes) -> tuple[str, object]:
        """The type and the value of what an open type holds: one of `HELD`, or another INTEGER."""
        if octets not in HELD and octets[0] == 2:
            return "INTEGER", int.from_bytes(octets[2:], "big", signed=True)
        return HELD[octets]

    def has(self, value: dict) -> bool:
        """Whether `value`, with octets of DER in its open types, is one of the type."""
        return self._meets(self.fields, value, value) and self.meets(value)

    def _meets(self, fields, value: dict, top: dict) -> bool:
        """Whether the record `value` of `fields`, a part of `top`, has what it must, and each component a value that is in
        a row with those that its relation names (X.682 10.18 to 10.20)."""
        for one in fields:
            if one.name not in value:
                if not one.optional:
                    return False
                continue
            there = value[one.name]
            if one.what == "record":
                if not self._meets(one.below, there, top):
                    return False
                if one.meets is not None and not one.meets(there):
                    return False
                continue
            column = 2 if one.what == "T" else 0 if one.what == "id" else 1
            for each in there if one.what == "list" else (there,):
                each = self.held(each)[0] if one.what == "T" else each
                if not any(row[column] == each for row in self._rows(one.names, value, top)):
                    return False
        return True

    @staticmethod
    def _rows(names, near: dict, top: dict) -> list[tuple]:
        """The rows that the components `names` lead to select: none where one of those is absent."""
        rows = list(ROWS)
        for name in names:
            at = near if name.startswith("@.") else top
            *way, last = name.lstrip("@.").split(".")
            for step in way:
                at = at.get(step, {})
            rows = [row for row in rows if last in at and row["ik".index(last)] == at[last]]
        return rows

    def values(self, fields=None):
        """Every value there is with an `id` and a `k` of the table and a value of `HELD`, whether the type has it or not."""
        fields = self.fields if fields is None else fields
        some = {
            "id": [row[0] for row in ROWS],
            "k": [row[1] for row in ROWS],
            "T": list(HELD),
            "list": [[], [10], [20], [30], [10, 10], [20, 10], [20, 20], [30, 30]],
        }
        columns = [
            [None] * one.optional
            + (list(self.values(one.below)) if one.what == "record" else some[one.what])
            for one in fields
        ]
        for each in itertools.product(*columns):
            yield {one.name: value for one, value in zip(fields, each) if value is not None}


def related_modules(count: int, seed: int) -> list[RelatedGen]:
    return [RelatedGen(random.Random(f"{seed}.{k}")) for k in range(count)]


#: Definitions among which a constraint waits for a type that needs it (`N`'s names a value of `E`), so that others,
#: which only it kept from being read, are there before their values are asked for; and what those values are.
READ_MEANWHILE = (
    (
        """N ::= INTEGER (4) (CONSTRAINED BY {E : {}})
E ::= SEQUENCE { b B DEFAULT {x} }
B ::= BIT STRING {x(0)} (SIZE (N))""",
        {"E.b": BitString(b"\x80", 4)},
    ),
    (
        """N ::= INTEGER (2) (CONSTRAINED BY {E : {}})
E ::= SEQUENCE { b B DEFAULT 1.5 }
B ::= REAL (WITH COMPONENTS {mantissa, base (N), exponent})
P {B : p} ::= SEQUENCE { q B DEFAULT p }
Q ::= P {0.5}""",
        {"E.b": 1.5, "Q.q": 0.5},
    ),
    (
        """N ::= INTEGER (4) (CONSTRAINED BY {E : {}})
E ::= SEQUENCE { r R DEFAULT {b {x}} }
R ::= SEQUENCE { b B, n INTEGER OPTIONAL } (WITH COMPONENTS {..., n ABSENT})
B ::= BIT STRING {x(0)} (SIZE (N))
F ::= SEQUENCE { c CHOICE { r R, b B } DEFAULT b : {x} }""",
        {"E.r": {"b": BitString(b"\x80", 4)}, "F.c": ("b", BitString(b"\x80", 4))},
    ),
    (
        """N ::= INTEGER (4) (CONSTRAINED BY {E : {}})
E ::= SEQUENCE { b B DEFAULT {x} }
B ::= BIT STRING {x(0)} (SIZE (N))
KL ::= CLASS { &b B, &V B }
o KL ::= {&b {x}, &V {B}}
C ::= SEQUENCE { b KL.&b ({o}) DEFAULT {x}, v KL.&V ({o}) }""",
        {"E.b": BitString(b"\x80", 4), "C.b": BitString(b"\x80", 4)},
    ),
)
#: Types that lead back to themselves otherwise than through their components.
RINGS = (
    # through the object of a set, whose type has a component of that set
    """KLS ::= CLASS { &id INTEGER UNIQUE, &T }
S KLS ::= {o}
o KLS ::= {&id 1, &T M}
M ::= SEQUENCE { i KLS.&id ({S}), v KLS.&T ({S}{@i}) }""",
    # and through what a constraint says that a string contains, or that an open type is
    """KLS ::= CLASS { &id INTEGER UNIQUE, &T }
S KLS ::= {o}
o KLS ::= {&id 1, &T Held}
Box ::= SEQUENCE { o OCTET STRING }
Held ::= Box (WITH COMPONENTS {o (CONTAINING M)})
M ::= SEQUENCE { i KLS.&id ({S}), v KLS.&T ({S}{@i}) }""",
    """KLS ::= CLASS { &id INTEGER UNIQUE, &T }
S KLS ::= {o}
o KLS ::= {&id 1, &T SEQUENCE { x KLS.&T (M) }}
M ::= SEQUENCE { i KLS.&id ({S}), v KLS.&T ({S}{@i}) }""",
)
