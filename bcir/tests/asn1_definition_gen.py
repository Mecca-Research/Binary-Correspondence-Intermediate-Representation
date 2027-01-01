"""Pairs of definitions, and whether X.680 C.3 takes the two for identical, told without the front end.

A definition here is a tree of this module's own (`Kind`, `Part`). A pair is one that is drawn, and a copy of it that was
written in another way, changed, or both: `definition_pairs` gives the text of a module with the two, A and B, with the
types that they lead to and a value `one` of A, what the standard's own normal form says of them, and what BCIR's front end
is to say.

* `Pair.letter`: the two have one normal form (C.3.2), which is worked out here as the annex says it, one transformation
  after another, down to the list of what is written.
* `Pair.alike`: they are one definition to the front end. That is a coarser relation, by what LangRef 17.3 declares: of a
  part's tags the outermost counts by its number; none counts in the root of a CHOICE that is tagged 0 to n-1; and what
  leads back to a type is that type, however often it was written out before. It is told by refining a partition of all
  types until nothing in it changes, where the front end goes through the pair.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Iterator
from dataclasses import dataclass, field

_PLAIN = ("INTEGER", "BOOLEAN", "NULL", "REAL", "ENUMERATED", "BIT STRING", "IA5String")
_RECORDS = ("SEQUENCE", "SET", "CHOICE")
_LISTS = ("SEQUENCE OF", "SET OF")
_DEFAULTS = ("AUTOMATIC TAGS", "AUTOMATIC TAGS", "IMPLICIT TAGS", "EXPLICIT TAGS")
_NAMES = "abcdefgh"


@dataclass(eq=False)
class Kind:
    """A type as it is written: what kind it is, or "" and the name that it is a reference to."""

    what: str
    to: str = ""
    #: The items of an enumeration's root and its additions (None without a marker), and the names of an INTEGER's
    #: numbers or a BIT STRING's bits: (name, number), None for a number that is not written.
    items: list = field(default_factory=list)
    more: list | None = None
    #: The root of a record, what comes after its marker (None without one: a part, or a bracket as a list of them), and
    #: the root after the second marker.
    root: list = field(default_factory=list)
    additions: list | None = None
    tail: list = field(default_factory=list)
    element: Kind | None = None
    called: str = ""  # an element's identifier
    tags: list = field(default_factory=list)  # (number, keyword), outermost first
    #: The constraints, each applied to what is before it: ("..", a, b), ("|", a, b) or ("SIZE", a, b); a number is
    #: (n, whether it is written by the name of a value).
    under: list = field(default_factory=list)


@dataclass(eq=False)
class Part:
    """A component or an alternative, or `COMPONENTS OF` the type of the name `included`."""

    name: str
    kind: Kind | None
    word: str = ""  # OPTIONAL, DEFAULT
    default: tuple | None = None
    included: str = ""


@dataclass(frozen=True)
class Pair:
    text: str
    letter: bool
    alike: bool
    #: The rules by which a value has the same octets in both where they are one by the letter: none where the tags of a
    #: CHOICE may follow its order, and not DER where additions stand between two parts of a root.
    rules: tuple[str, ...]

    def module(self, *beside: str) -> str:
        """The module of the two, with the assignments `beside` them."""
        return self.text % "".join(f"{line}\n" for line in beside)


def _parts(kind: Kind) -> Iterator[tuple[Part, bool, int | None]]:
    """Each part of a record as it is written, whether it is an addition, and in which bracket."""
    yield from ((part, False, None) for part in (*kind.root, *kind.tail))
    brackets = 0
    for each in kind.additions or ():
        brackets += isinstance(each, list)
        for part in each if isinstance(each, list) else (each,):
            yield part, True, brackets if isinstance(each, list) else None


def _kinds(kind: Kind) -> Iterator[Kind]:
    """`kind` and every type written in it."""
    yield kind
    if kind.element is not None:
        yield from _kinds(kind.element)
    for part, _addition, _bracket in _parts(kind):
        if part.kind is not None:
            yield from _kinds(part.kind)


class _Writer:
    """The notation of a definition."""

    def number(self, number: tuple) -> str:
        return f"v{number[0]}" if number[1] else str(number[0])

    def constraint(self, con: tuple) -> str:
        what, a, b = con
        a, b = self.number(a), self.number(b)
        return {"..": f"({a}..{b})", "|": f"({a} | {b})", "SIZE": f"(SIZE ({a}..{b}))"}[what]

    def part(self, part: Part) -> str:
        if part.included:
            return f"COMPONENTS OF {part.included}"
        word = f" {part.word}" if part.word else ""
        if part.default is not None:
            value = part.default
            word += f" {value}" if isinstance(value, str) else f" {self.number(value)}"
        return f"{part.name} {self.kind(part.kind)}{word}"

    def kind(self, kind: Kind) -> str:
        tags = "".join(f"[{number}] {word}{' ' if word else ''}" for number, word in kind.tags)
        under = "".join(f" {self.constraint(con)}" for con in kind.under)
        if kind.to:
            return f"{tags}{kind.to}{under}"
        if kind.what in _LISTS:
            called = f"{kind.called} " if kind.called else ""
            return f"{tags}{kind.what[:-3]}{under} OF {called}{self.kind(kind.element)}"
        if kind.what in _RECORDS:
            written = [", ".join(map(self.part, kind.root))] if kind.root else []
            if kind.additions is not None:
                written.append("...")
                for each in kind.additions:
                    inner = ", ".join(map(self.part, each if isinstance(each, list) else (each,)))
                    written.append(f"[[ {inner} ]]" if isinstance(each, list) else inner)
                if kind.tail:
                    written += ["...", ", ".join(map(self.part, kind.tail))]
            return f"{tags}{kind.what} {{ {', '.join(written)} }}"
        items = [name if number is None else f"{name}({number})" for name, number in kind.items]
        if kind.more is not None:
            items.append("...")
            items += [name if number is None else f"{name}({number})" for name, number in kind.more]
        listed = f" {{ {', '.join(items)} }}" if items else ""
        return f"{tags}{kind.what}{listed}{under}"


class Definitions:
    """The definitions of one module, by name, under one tag default."""

    def __init__(self, tags: str, types: dict[str, Kind]):
        self.tags, self.types = tags, types

    def text(self) -> str:
        """The definitions, one a line, and the values that their numbers are written by."""
        write = _Writer().kind
        lines = [f"{name} ::= {write(kind)}" for name, kind in self.types.items()]
        return "\n".join(lines + [f"v{n} INTEGER ::= {n}" for n in range(10)])

    def ends(self) -> bool:
        """Whether no type has its own parts in it by COMPONENTS OF, and so by no name: it would have no end."""
        leads = {}
        for name, kind in self.types.items():
            leads[name] = {kind.to} - {""}
            for each in _kinds(kind):
                leads[name] |= {part.included for part, _addition, _bracket in _parts(each)} - {""}
        while done := {name for name, others in leads.items() if not others & leads.keys()}:
            leads = {name: others for name, others in leads.items() if name not in done}
        return not leads

    def value(self, kind: Kind) -> str:
        """The notation of a value of `kind`, which has no `COMPONENTS OF` in it: the least, where they have an order."""
        kind, _tags, under = self.target(kind)
        least = 0
        while not all(
            least in (a[0], b[0]) if what == "|" else a[0] <= least <= b[0] for what, a, b in under
        ):
            least = (least + 1) % 10
        if kind.what in _LISTS:
            each = f"{kind.called} {self.value(kind.element)}".lstrip()
            return f"{{{', '.join([each] * least)}}}"
        if kind.what == "CHOICE":
            return f"{kind.root[0].name}:{self.value(kind.root[0].kind)}"
        if kind.what in _RECORDS:
            later = [each if isinstance(each, list) else [each] for each in kind.additions or ()]
            parts = [
                part for each in (kind.root, *later, kind.tail) for part in each if not part.word
            ]
            return f"{{{', '.join(f'{part.name} {self.value(part.kind)}' for part in parts)}}}"
        if kind.what == "ENUMERATED":
            return kind.items[0][0]
        return {
            "INTEGER": str(least), "BOOLEAN": "TRUE", "NULL": "NULL", "REAL": "0", "BIT STRING": "''B",
            "IA5String": f'"{"a" * least}"',
        }[kind.what]  # fmt: skip

    # What both relations need: the enumeration with its numbers, the parts of a record with those that COMPONENTS OF
    # brings and their automatic tags, and what a reference leads to.

    def numbered(self, kind: Kind) -> tuple[list, list | None]:
        """20.3 and 20.6: the numbers of the items that are written without one."""
        taken = {number for _name, number in kind.items if number is not None}
        free = (n for n in range(1000) if n not in taken)
        root = [(name, next(free) if number is None else number) for name, number in kind.items]
        if kind.more is None:
            return root, None
        more: list = []
        for name, number in kind.more:
            if number is None:
                used = {n for _name, n in root + more}
                least = max((n for _name, n in more), default=-1) + 1
                number = next(n for n in range(least, 1000) if n not in used)
            more.append((name, number))
        return root, more

    def included(self, name: str) -> list[Part]:
        """25.5: the parts of the root of the type of that name."""
        kind = self.target(self.types[name])[0]
        out = []
        for part in (*kind.root, *kind.tail):
            out += self.included(part.included) if part.included else [part]
        return out

    def parts(self, kind: Kind) -> list[tuple[Part, bool, int | None, list]]:
        """The parts of a record, those of its root first, and the tags of each: with the automatic one, if none of those
        that are written has a tag (25.3, 25.10, 29.5)."""
        out = []
        for part, addition, bracket in _parts(kind):
            for each in self.included(part.included) if part.included else (part,):
                out.append((each, addition, bracket, list(each.kind.tags)))
        written = [part.kind.tags for part, _addition, _bracket in _parts(kind) if part.kind]
        if self.tags == "AUTOMATIC TAGS" and not any(written):
            out = [(p, a, b, [(k, ""), *tags]) for k, (p, a, b, tags) in enumerate(out)]
        return out

    def target(self, kind: Kind) -> tuple[Kind, list, list]:
        """What a type is with every reference replaced, the tags on the way to it but for its first's own, and the
        constraints on it, in the order in which they are applied."""
        tags, under = [], list(kind.under)
        while kind.to:
            kind = self.types[kind.to]
            tags += kind.tags
            under = kind.under + under
        return kind, tags, under

    # The normal form.

    def letter(self, name: str) -> tuple:
        return self._letter(self.types[name], list(self.types[name].tags), (), {name: ()})

    def _letter(self, kind: Kind, tags: list, at: tuple, way: dict[str, tuple]) -> tuple:
        """The normal form of `kind` under `tags`, `at` being where in the whole it is, and `way` where each of the types
        began that are being transformed."""
        words = []
        for k, (number, word) in enumerate(tags):  # g) and h)
            choice = k == len(tags) - 1 and self._is_a_choice(kind)
            implied = self.tags == "IMPLICIT TAGS" and not word and not choice
            words.append(f"[{number}]{word or ('IMPLICIT' if implied else '')}")
        under = [(what, a[0], b[0]) for what, a, b in kind.under]  # C.3.2.3 g)
        if kind.to in way:  # C.3.2.3 f): an item that matches no other than itself
            return *words, "back", way[kind.to], *under
        if kind.to:
            definition = self.types[kind.to]
            inner = self._letter(definition, definition.tags, at, {**way, kind.to: at})
            if under and "OF" in inner:  # the constraints are moved in front of the keyword OF
                of = inner.index("OF")
                return *words, *inner[:of], *under, *inner[of:]
            return *words, *inner, *under
        if kind.what in _LISTS:
            element = self._letter(kind.element, kind.element.tags, (*at, 0), way)
            return *words, kind.what[:-3], *under, "OF", kind.called, element
        if kind.what in _RECORDS:
            return *words, *self._record(kind, at, way)
        if kind.what == "ENUMERATED":  # c)
            root, more = self.numbered(kind)
            return *words, kind.what, *sorted(root), *(("...", *more) if more is not None else ())
        return *words, kind.what, *sorted(kind.items), *under  # b) and d)

    def _is_a_choice(self, kind: Kind) -> bool:
        while kind.to:
            kind = self.types[kind.to]
            if kind.tags:
                return False
        return kind.what == "CHOICE"

    def _record(self, kind: Kind, at: tuple, way: dict[str, tuple]) -> tuple:
        if kind.what == "CHOICE":  # h) before the automatic tags of C.3.2.3 d)
            kind = copy.copy(kind)
            kind.root = sorted((*kind.root, *kind.tail), key=lambda part: part.name)
            kind.tail = []
        root, additions, brackets = [], [], []
        for k, (part, addition, bracket, tags) in enumerate(self.parts(kind)):
            default = (
                part.default if isinstance(part.default, str) else (part.default or (None,))[0]
            )
            place = (*at, part.name if kind.what == "SET" else k)
            written = part.name, self._letter(part.kind, tags, place, way), part.word, default
            if not addition:
                root.append(written)
            elif bracket is None or bracket not in brackets:
                additions.append(written if bracket is None else [written])
                brackets += [] if bracket is None else [bracket]
            else:
                additions[-1].append(written)
        if kind.what == "SET":  # C.3.2.4
            root.sort(key=lambda each: each[0])
        more = tuple(tuple(each) for each in additions)
        return kind.what, *root, *(("...", *more) if kind.additions is not None else ())

    # What the front end is to take for one definition.

    def classes(self) -> dict[str, int]:
        """Which types are alike: a number for each name, the same for two that are."""
        nodes = {name: self.target(kind)[0] for name, kind in self.types.items()}
        every: dict[int, Kind] = {}
        for kind in self.types.values():
            every |= {id(each): each for each in _kinds(kind) if not each.to}
        known, count = dict.fromkeys(every, 0), 1
        while True:
            seen: dict = {}
            known = {
                k: seen.setdefault(self._seen(each, known), len(seen)) for k, each in every.items()
            }
            if len(seen) == count:
                return {name: known[id(kind)] for name, kind in nodes.items()}
            count = len(seen)

    def _seen(self, kind: Kind, known: dict[int, int]) -> tuple:
        """What tells a type from others, as far as `known` tells those in it."""

        def beside(each: Kind, tags: list) -> tuple:
            target, more, under = self.target(each)
            names = frozenset(target.items) if target.what in ("INTEGER", "BIT STRING") else None
            under = tuple((what, a[0], b[0]) for what, a, b in under)
            return (tags + more)[:1], names, under, known[id(target)]

        def tagged(said: tuple) -> tuple:
            tags, *others = said
            return tuple(number for number, _word in tags), *others

        if kind.what in _LISTS:
            return kind.what, kind.called, tagged(beside(kind.element, list(kind.element.tags)))
        if kind.what == "ENUMERATED":
            root, more = self.numbered(kind)
            return kind.what, frozenset(root), None if more is None else tuple(more)
        if kind.what not in _RECORDS:
            return (kind.what,)
        root, additions = [], []
        for part, addition, bracket, tags in self.parts(kind):
            default = (
                part.default if isinstance(part.default, str) else (part.default or (None,))[0]
            )
            bracket = None if kind.what == "CHOICE" else bracket
            said = part.name, bracket, part.word, default, *tagged(beside(part.kind, tags))
            (additions if addition else root).append(said)
        if kind.what != "SEQUENCE":
            root.sort(key=lambda said: said[0])
        if kind.what == "CHOICE" and {said[4] for said in root} == {(k,) for k in range(len(root))}:
            root = [(*said[:4], "its place", *said[5:]) for said in root]
        return kind.what, kind.additions is not None, tuple(root), tuple(additions)


class PairGen:
    """One pair: `types` has A and B and what they lead to."""

    def __init__(self, rng: random.Random):
        self.rng, self.tags = rng, rng.choice(_DEFAULTS)
        self.types: dict[str, Kind] = {}
        for k in range(rng.randint(0, 2)):
            self.types[f"N{k}"] = self.kind(2, "")
        self.types["A"] = self.kind(0, "A")
        self.types["B"] = copy.deepcopy(self.types["A"])
        if rng.random() < 0.85:  # what leads back to A leads back to B, or else to A all the same
            for each in _kinds(self.types["B"]):
                each.to = "B" if each.to == "A" else each.to
        for _ in range(rng.choice((0, 1, 1, 2, 3))):
            rng.choice(_REWRITES)(self, self.somewhere())
        for _ in range(rng.choice((0, 0, 1, 1, 1, 2))):
            rng.choice(_CHANGES)(self, self.somewhere())

    def somewhere(self) -> Kind:
        """A type in B, or in what its other notation was made of."""
        names = [name for name in self.types if name == "B" or name.startswith("H")]
        return self.rng.choice([each for name in names for each in _kinds(self.types[name])])

    # Drawing.

    def number(self, least: int, most: int) -> tuple:
        return self.rng.randint(least, most), self.rng.random() < 0.2

    def bounds(self, least: int = 0, most: int = 9) -> tuple:
        a = self.number(least, most)
        return a, self.number(a[0], most)

    def names(self, most: int) -> list[str]:
        return self.rng.sample(_NAMES, self.rng.randint(1, most))

    def kind(self, depth: int, itself: str) -> Kind:
        rng = self.rng
        roll = rng.random() + 0.2 * depth
        if depth == 0:
            what = rng.choice((*_RECORDS, *_RECORDS, *_LISTS, "ENUMERATED"))
        elif self.types and roll > 0.85 and rng.random() < 0.5:
            return Kind(
                "", to=rng.choice([name for name in self.types if name[0] == "N"] or ["N0"])
            )
        else:
            what = rng.choice(_PLAIN if roll > 0.6 else (*_RECORDS, *_LISTS))
        if what in _RECORDS:
            return self.record(what, depth, itself)
        if what in _LISTS:
            called = rng.choice(_NAMES) if rng.random() < 0.15 else ""
            under = [("SIZE", *self.bounds(0, 3))] if rng.random() < 0.3 and depth else []
            return Kind(what, element=self.kind(depth + 1, itself), called=called, under=under)
        kind = Kind(what)
        if what == "ENUMERATED":
            names = self.names(4)
            cut = rng.randint(1, len(names)) if rng.random() < 0.4 else None
            kind.items = [(name, None) for name in names[:cut]]
            kind.more = None if cut is None else [(name, None) for name in names[cut:]]
        elif what in ("INTEGER", "BIT STRING") and rng.random() < 0.3:
            kind.items = list(zip(self.names(3), rng.sample(range(5), 3), strict=False))
        if what == "INTEGER" and rng.random() < 0.4:
            kind.under = [(rng.choice(("..", "|")), *self.bounds())]
        elif what == "IA5String" and rng.random() < 0.4:
            kind.under = [("SIZE", *self.bounds())]
        return kind

    def record(self, what: str, depth: int, itself: str) -> Kind:
        rng = self.rng
        names = self.names(4)
        by_hand = self.tags != "AUTOMATIC TAGS" and rng.random() < 0.8
        numbers = rng.sample(range(6), 6) if rng.random() < 0.5 else list(range(6))
        parts = []
        for k, name in enumerate(names):
            again = itself and rng.random() < 0.15 and (what != "CHOICE" or k)
            part = Part(name, Kind("", to=itself) if again else self.kind(depth + 1, itself))
            roll = rng.random()
            if what != "CHOICE" and (again or roll < 0.25):
                part.word = "OPTIONAL"
            elif what != "CHOICE" and roll < 0.5 and part.kind.what in ("INTEGER", "BOOLEAN"):
                boolean = part.kind.what == "BOOLEAN"
                part.word = "DEFAULT"
                part.default = rng.choice(("TRUE", "FALSE")) if boolean else self.number(0, 9)
            if by_hand:
                part.kind.tags = [(numbers[k], rng.choice(("", "", "EXPLICIT")))]
            parts.append(part)
        kind = Kind(what, root=parts)
        if rng.random() < 0.35:
            cut = rng.randint(1, len(parts))
            kind.root, kind.additions = parts[:cut], list(parts[cut:])
            if kind.additions and rng.random() < 0.3:
                kind.additions = [kind.additions]
            if what != "CHOICE" and cut > 1 and rng.random() < 0.3:
                kind.root, kind.tail = parts[: cut - 1], parts[cut - 1 : cut]
        return kind

    # Writing B in another way. Which of these leaves it what it is is for `Definitions` to say.

    def named(self, kind: Kind) -> None:
        """What was written in place, assigned to a name: with its tags and constraints, or without."""
        name = f"H{len(self.types)}"
        if kind.to and self.rng.random() < 0.5:
            return
        inner = copy.copy(kind)
        kind.__dict__.update(Kind("", to=name).__dict__)
        if self.rng.random() < 0.5:
            kind.tags, inner.tags = inner.tags, []
        if self.rng.random() < 0.5:
            kind.under, inner.under = inner.under, []
        self.types[name] = inner

    def written_out(self, kind: Kind) -> None:
        if not kind.to:
            return
        inner = copy.deepcopy(self.types[kind.to])
        inner.tags, inner.under = kind.tags + inner.tags, inner.under + kind.under
        kind.__dict__.update(inner.__dict__)

    def shuffled(self, kind: Kind) -> None:
        """Names in another order: an enumeration's with their numbers."""
        if kind.what == "ENUMERATED" and self.rng.random() < 0.8:
            kind.items, kind.more = Definitions(self.tags, self.types).numbered(kind)
        self.rng.shuffle(kind.items)

    def reordered(self, kind: Kind) -> None:
        if kind.what in ("SET", "CHOICE"):
            self.rng.shuffle(kind.root)

    def cut(self, kind: Kind) -> None:
        """The root before and after the additions."""
        if kind.what in ("SEQUENCE", "SET") and kind.additions is not None:
            parts = kind.root + kind.tail
            cut = self.rng.randint(0, len(parts))
            kind.root, kind.tail = parts[:cut], parts[cut:]

    def tagged(self, kind: Kind) -> None:
        """The automatic tags written."""
        written = [part for part, _addition, _bracket in _parts(kind)]
        if self.tags != "AUTOMATIC TAGS" or any(
            part.kind is None or part.kind.tags for part in written
        ):
            return
        for k, part in enumerate(written):
            part.kind.tags = [(k, "")]

    def included(self, kind: Kind) -> None:
        """Some of the root by COMPONENTS OF."""
        if kind.what not in ("SEQUENCE", "SET") or not kind.root:
            return
        first = self.rng.randrange(len(kind.root))
        last = self.rng.randint(first + 1, len(kind.root))
        name = f"H{len(self.types)}"
        self.types[name] = Kind(kind.what, root=kind.root[first:last])
        kind.root[first:last] = [Part("", None, included=name)]

    def by_name(self, kind: Kind) -> None:
        """Numbers by the names of values, and the other way."""
        kind.under = [(what, (a[0], not a[1]), (b[0], not b[1])) for what, a, b in kind.under]
        for part, _addition, _bracket in _parts(kind):
            if isinstance(part.default, tuple):
                part.default = part.default[0], not part.default[1]

    def spelled(self, kind: Kind) -> None:
        """The keyword that the module implies, written."""
        word = "IMPLICIT" if self.tags != "EXPLICIT TAGS" else "EXPLICIT"
        kind.tags = [(number, was or word) for number, was in kind.tags]

    # Changing it.

    def part(self, kind: Kind) -> Part | None:
        parts = [part for part, _addition, _bracket in _parts(kind) if not part.included]
        return self.rng.choice(parts) if parts else None

    def other_name(self, kind: Kind) -> None:
        if part := self.part(kind):
            part.name = self.rng.choice(_NAMES)
        elif kind.items:
            at = self.rng.randrange(len(kind.items))
            kind.items[at] = self.rng.choice(_NAMES), kind.items[at][1]
        elif kind.what in _LISTS:
            kind.called = self.rng.choice(("", *_NAMES))

    def other_word(self, kind: Kind) -> None:
        if (part := self.part(kind)) and kind.what != "CHOICE":
            if part.default is not None and self.rng.random() < 0.6:
                boolean = isinstance(part.default, str)
                part.default = self.rng.choice(("TRUE", "FALSE")) if boolean else self.number(0, 9)
            else:
                part.word, part.default = "" if part.word else "OPTIONAL", None

    def other_tag(self, kind: Kind) -> None:
        if (part := self.part(kind)) and self.rng.random() < 0.7:
            kind = part.kind
        word = self.rng.choice(("", "IMPLICIT", "EXPLICIT"))
        if kind.tags and self.rng.random() < 0.7:
            kind.tags[0] = self.rng.randint(0, 6), word
        else:
            kind.tags = [(self.rng.randint(0, 6), "EXPLICIT"), *kind.tags]

    def other_order(self, kind: Kind) -> None:
        parts = self.rng.choice((kind.root, kind.additions or kind.root, kind.more or kind.items))
        self.rng.shuffle(parts)

    def other_marker(self, kind: Kind) -> None:
        if kind.what == "ENUMERATED":
            kind.more = [] if kind.more is None else kind.more[1:] or None
        elif kind.what in _RECORDS and kind.additions is None:
            kind.additions = (
                [kind.root.pop()] if len(kind.root) > 1 and self.rng.random() < 0.5 else []
            )
        elif kind.what in _RECORDS and kind.additions:
            first = kind.additions.pop(0)
            if self.rng.random() < 0.5:  # into the root, or into a bracket or out of one
                kind.root += first if isinstance(first, list) else [first]
            else:
                kind.additions[:0] = first if isinstance(first, list) else [[first]]
        elif kind.what in _RECORDS and not kind.tail:
            kind.additions = None

    def other_kind(self, kind: Kind) -> None:
        if kind.what in _LISTS:
            kind.what = "SET OF" if kind.what == "SEQUENCE OF" else "SEQUENCE OF"
        elif kind.what in _RECORDS[:2]:
            kind.what = "SET" if kind.what == "SEQUENCE" else "SEQUENCE"
        elif kind.what in _PLAIN:
            tags = kind.tags
            kind.__dict__.update(Kind(self.rng.choice(("NULL", "REAL", "INTEGER"))).__dict__)
            kind.tags = tags

    def other_constraint(self, kind: Kind) -> None:
        sized = kind.what in ("IA5String", *_LISTS)
        if kind.under and self.rng.random() < 0.3:
            kind.under = kind.under[1:]
        elif kind.under:
            kind.under[-1] = kind.under[-1][0], *self.bounds()
        elif kind.what == "INTEGER" or sized:
            kind.under = [("SIZE" if sized else "..", *self.bounds())]


_REWRITES = (
    PairGen.named, PairGen.named, PairGen.written_out, PairGen.shuffled, PairGen.reordered, PairGen.reordered,
    PairGen.cut, PairGen.tagged, PairGen.included, PairGen.by_name, PairGen.spelled,
)  # fmt: skip
_CHANGES = (
    PairGen.other_name, PairGen.other_word, PairGen.other_tag, PairGen.other_order, PairGen.other_marker,
    PairGen.other_kind, PairGen.other_constraint,
)  # fmt: skip


def definition_pairs(count: int, seed: int) -> Iterator[Pair]:
    """`count` pairs. The definitions of some are no legal ones, which is not for this module to say."""
    rng = random.Random(seed)
    while count:
        gen = PairGen(rng)
        defs = Definitions(gen.tags, gen.types)
        if not defs.ends():
            continue
        count -= 1
        classes = defs.classes()
        value = defs.value(defs.types["A"])
        text = f"M DEFINITIONS {gen.tags} ::= BEGIN\n{defs.text()}\none A ::= {value}\n%sEND"
        rules: tuple[str, ...] = ("coer", "uper", "aper")
        if gen.tags == "AUTOMATIC TAGS" and "CHOICE" in text:
            rules = ()
        elif not any(kind.tail for each in gen.types.values() for kind in _kinds(each)):
            rules += ("der",)
        yield Pair(text, defs.letter("A") == defs.letter("B"), classes["A"] == classes["B"], rules)
