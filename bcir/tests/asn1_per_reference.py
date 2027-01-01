"""What PER sees of a constraint, and the octets it then writes, worked out for the tests from the clauses alone.

`bcir.asn1.constraints`, `bcir.asn1.per` and the generated C are held to this reading, and it uses nothing of theirs:
a set of numbers or of characters is a set of cells of a `Line`, where they are ranges; a constraint is a tree that a
test makes and prints; and an encoding is a text of 0 and 1 (`Fields`), where they count bits.

A tree is a tuple. Over numbers (an INTEGER's values, or sizes) and over characters (by their codes):

- `("is", n, ...)`: a single value, or the characters of one;
- `("to", low, below, high, above)`: a range, None for MIN and for MAX; `below` and `above` say that it is open at
  that end (X.680 51.4.3);
- `("or", tree, ...)`, `("and", tree, ...)`, `("but", tree, tree)` for EXCEPT and `("all but", tree)` (X.680 50.1);
- `("in", name)`: a contained subtype (51.3).

Over strings and lists a leaf is `("size", spec)`, `("from", spec)`, `("value", codes)` or `("in", name)`. A `Spec` is
what stands in one pair of parentheses: the root, whether a marker is behind it, and the additions behind that. A
type is a built-in one and the Specs applied to it, one after another.

Two places of the clauses take a decision:

- a permitted alphabet with a marker is not visible (X.691 10.3.11), and hides no SIZE beside it in a union either
  (B.2.2.13);
- of `B ::= IA5String (A)`, where A's alphabet has a marker, X.680 51.3.3 and 52.4 take that away, and 10.3.11 asks
  only then: B's alphabet is seen. The NOTE 2 of 10.3.20 says otherwise, and is no part of the rule.
"""

from __future__ import annotations

import dataclasses

_K16 = 1 << 14
_K64 = 1 << 16


@dataclasses.dataclass(frozen=True)
class Spec:
    """One constraint, in its parentheses."""

    root: tuple
    marker: bool = False
    added: tuple | None = None


class Line:
    """The numbers of `runs`, each (first, last) with None for no end, cut at every one of `named`: a cell for each of
    these and one for each stretch between two. What a constraint holds that names no other number is a set of cells."""

    def __init__(self, runs, named) -> None:
        self.cells: list = []
        for first, last in runs:
            at, ended = first, False
            for n in sorted(set(named)):
                if (first is None or first <= n) and (last is None or n <= last):
                    if at is None or at < n:
                        self.cells.append((at, n - 1))
                    self.cells.append((n, n))
                    at, ended = n + 1, n == last
            if not ended and (at is None or last is None or at <= last):
                self.cells.append((at, last))
        self.all = frozenset(range(len(self.cells)))

    def between(self, low, high) -> frozenset:
        return frozenset(
            at
            for at, (first, last) in enumerate(self.cells)
            if (low is None or first is not None and low <= first)
            and (high is None or last is not None and last <= high)
        )

    def ends(self, held) -> tuple | None:
        """The least and the greatest number of `held`, None for no end; None where `held` is empty."""
        return (self.cells[min(held)][0], self.cells[max(held)][1]) if held else None

    def count(self, held) -> int:
        return sum(self.cells[at][1] - self.cells[at][0] + 1 for at in held)

    def numbers(self, held):
        for at in sorted(held):
            yield from range(self.cells[at][0], self.cells[at][1] + 1)

    def holds(self, held, n: int) -> bool:
        return any(
            (first is None or first <= n) and (last is None or n <= last)
            for first, last in (self.cells[at] for at in held)
        )


def named(tree) -> set:
    """The numbers that a tree over numbers or characters names itself."""
    what, *of = tree
    if what == "is":
        return set(of)
    if what == "to":
        return {n for n in (of[0], of[2]) if n is not None}
    return set() if what == "in" else set().union(*map(named, of))


def _held(tree, line: Line, types=None) -> frozenset:
    """The cells of `line` that `tree` holds as PER sees it: nothing that stands behind an EXCEPT counts (X.691
    10.3.21), so that ALL EXCEPT is all."""
    what, *of = tree
    if what == "is":
        return frozenset().union(*(line.between(n, n) for n in of))
    if what == "to":
        low, below, high, above = of
        low = low if low is None or not below else low + 1
        high = high if high is None or not above else high - 1
        return line.between(low, high)
    if what == "in":  # X.680 51.3.3: the root of the type alone
        return numbers(types[of[0]], line, types)[0]
    if what == "all but":
        return line.all
    if what == "but":
        return _held(of[0], line, types)
    each = [_held(one, line, types) for one in of]
    return frozenset().union(*each) if what == "or" else frozenset.intersection(*each)


def numbers(specs, line: Line, types=None) -> tuple:
    """What PER sees of an INTEGER with `specs` applied one after another: its root, as cells of `line`, and whether
    it is extensible, which the last of them alone makes it (X.680 50.11)."""
    root = line.all
    for spec in specs:
        root &= _held(spec.root, line, types)
    return root, bool(specs) and specs[-1].marker


@dataclasses.dataclass(frozen=True)
class Sight:
    """What PER sees of a constraint on a string or a list (X.691 B.2.3.1): its sizes and its characters, whether a
    SIZE is part of it, and whether the sizes have a marker."""

    sizes: frozenset
    characters: frozenset
    sized: bool = False
    grows: bool = False


class Strings:
    """Constraints on one string or list type: its sizes on the line `sizes`, its characters on `characters`, and
    `types`, the Specs of the types by name."""

    def __init__(self, sizes: Line, characters: Line, types=None) -> None:
        self.sizes, self.characters, self.types = sizes, characters, types

    def seen(self, specs) -> Sight:
        """What is seen of the type with `specs` applied one after another: every value, where nothing of them is."""
        return self._applied(specs) or Sight(self.sizes.all, self.characters.all)

    def _applied(self, specs, bare: bool = False) -> Sight | None:
        """X.691 10.3.20: the markers of the last alone, and not those either where `bare`. None: nothing is seen."""
        seen = None
        for at, spec in enumerate(specs):
            one = self._spec(spec, bare or at < len(specs) - 1)
            if one is not None and seen is not None:
                sizes, characters = seen.sizes & one.sizes, seen.characters & one.characters
                one = Sight(sizes, characters, seen.sized or one.sized, one.grows)
            seen = one or seen and dataclasses.replace(seen, grows=False)
        return seen

    def _spec(self, spec: Spec, bare: bool) -> Sight | None:
        seen = self._element(spec.root, bare)
        if seen is None or bare or not spec.marker:
            return seen
        if spec.added is not None and self._element(spec.added, bare) is None:
            return None  # B.2.2.10: V, ..., I
        return Sight(seen.sizes, self.characters.all, seen.sized, seen.sized)  # B.2.3.8 and B.2.3.9

    def _element(self, tree, bare: bool) -> Sight | None:
        what, *of = tree
        if what == "size":
            grows = of[0].marker and not bare
            return Sight(_held(of[0].root, self.sizes), self.characters.all, True, grows)
        if what == "from":
            if of[0].marker and not bare:
                return Sight(self.sizes.all, self.characters.all)
            return Sight(self.sizes.all, _held(of[0].root, self.characters))
        if what in ("value", "all but"):  # 10.3.17, and 10.3.18 for what is no string of characters
            return None
        if what == "in":
            return self._applied(self.types[of[0]], bare=True)
        if what == "but":
            return self._element(of[0], bare)
        each = [self._element(one, bare) for one in of]
        there = [one for one in each if one is not None]
        if not there or what == "or" and len(there) < len(each):  # 10.3.21, B.2.2.10
            return None
        put = frozenset.union if what == "or" else frozenset.intersection  # B.2.3.8
        return Sight(
            put(*(one.sizes for one in there)),
            put(*(one.characters for one in there)),
            any(one.sized for one in there),
            any(one.grows for one in there),
        )


# --- X.691 11, 13, 16, 17, 20 and 30 ------------------------------------------------------------


class Refused(Exception):
    """PER has no encoding of the value: it is outside of what is seen of a constraint without a marker."""


def in_eights(octets: bytes) -> list[str]:
    return [f"{octet:08b}" for octet in octets]


class Fields:
    """A field-list (X.691 11.1), as a text of 0 and 1."""

    def __init__(self, aligned: bool) -> None:
        self.aligned, self.bits = aligned, ""

    def field(self, value: int, width: int) -> None:
        assert 0 <= value < 1 << width, (value, width)
        self.bits += f"{value:0{width}b}" if width else ""

    def align(self) -> None:
        self.bits += "0" * (-len(self.bits) % 8) if self.aligned else ""

    def octets(self) -> bytes:
        """The complete encoding (11.1.3.1, 11.1.4)."""
        bits = self.bits or "0"
        bits += "0" * (-len(bits) % 8)
        return int(bits, 2).to_bytes(len(bits) // 8, "big")

    def constrained(self, n: int, low: int, high: int) -> None:
        """A number of a range (11.5), and 13.2.6 a) for the octets of one of 64K numbers and more."""
        span = high - low
        if not self.aligned or span < 255:
            self.field(n - low, span.bit_length())
        elif span < _K64:
            self.align()
            self.field(n - low, 8 if span == 255 else 16)
        else:
            octets = max(1, ((n - low).bit_length() + 7) // 8)
            self.constrained(octets, 1, (span.bit_length() + 7) // 8)
            self.align()
            self.field(n - low, 8 * octets)

    def free(self, n: int, low: int | None) -> None:
        """A number without a greatest behind its octets' number: 11.7 from `low` on, or 11.8 in two's complement."""
        octets = 1
        if low is None:
            while not -(1 << 8 * octets - 1) <= n < 1 << 8 * octets - 1:
                octets += 1
        else:
            n -= low
            octets = max(1, (n.bit_length() + 7) // 8)
        self.counted(in_eights((n % (1 << 8 * octets)).to_bytes(octets, "big")), 0, None, True)

    def counted(self, items: list, low: int, high: int | None, aligned: bool) -> None:
        """11.9: `items`, texts of bits, behind their number, `low` at least and `high` at most, and from the start of
        an octet on where `aligned` says so and there is an octet to be at."""
        n = len(items)
        if high is not None and high < _K64:  # 11.9.3.3, 11.9.4.1; and 11.9.1, without a number
            if low != high:
                self.constrained(n, low, high)
            self._items(items, aligned)
            return
        while n >= _K16:  # 11.9.3.8
            part = min(4, n // _K16)
            self.align()
            self.field(3 << 6 | part, 8)
            self._items(items[: part * _K16], aligned)
            items = items[part * _K16 :]
            n = len(items)
        self.align()
        self.field(n if n < 128 else 1 << 15 | n, 8 if n < 128 else 16)
        self._items(items, aligned)

    def _items(self, items: list, aligned: bool) -> None:
        if aligned and any(items):  # 11.9.3.3's NOTE 2: one of no bits is at no octet's start
            self.align()
        self.bits += "".join(items)


def integer(fields: Fields, n: int, ends: tuple | None, grows: bool) -> None:
    """13, of a root whose least and greatest number are `ends`, None where it has no number."""
    low, high = ends or (n, n - 1)
    inside = (low is None or low <= n) and (high is None or n <= high)
    if grows:
        fields.field(not inside, 1)
    elif not inside:
        raise Refused
    low, high = ends if inside else (None, None)
    if low is None or high is None:
        fields.free(n, low)
    else:
        fields.constrained(n, low, high)


def _sized(fields: Fields, items: list, ends: tuple | None, grows: bool, in_place) -> None:
    """16.6 to 16.11, 17.3 to 17.8, 20.4 to 20.6 and 30.4 to 30.5.7: `items`, texts of bits, of a type whose least and
    greatest size are `ends`. `in_place` says of a greatest size, None for none, and of whether it is the least as
    well, that the items are at no octet's start."""
    n = len(items)
    inside = ends is not None and ends[0] <= n and (ends[1] is None or n <= ends[1])
    if grows:
        fields.field(not inside, 1)
    elif not inside:
        raise Refused
    low, high = ends if inside else (0, None)
    if high is not None and high >= _K64:  # a size of 64K and more is no bound
        high = None
    fields.counted(items, low, high, not in_place(high, low == high))


def bit_string(fields: Fields, bits: str, ends, grows: bool) -> None:
    _sized(fields, list(bits), ends, grows, lambda most, fixed: fixed and most <= 16)


def octet_string(fields: Fields, octets: bytes, ends, grows: bool) -> None:
    _sized(fields, in_eights(octets), ends, grows, lambda most, fixed: fixed and most <= 2)


def list_of(fields: Fields, items: list, ends, grows: bool) -> None:
    """20: `items` are the elements' own field-lists, of elements that have no octet to be at the start of."""
    _sized(fields, items, ends, grows, lambda most, fixed: True)


def characters(fields: Fields, codes: list, ends, grows: bool, line: Line, alphabet) -> None:
    """30.5: `alphabet`, cells of `line`, is the type's effective permitted alphabet."""
    width = (line.count(alphabet) - 1).bit_length()  # 30.5.2: B, and in ALIGNED PER B2
    if fields.aligned:
        width = next(power for power in (1, 2, 4, 8, 16, 32) if power >= width)
    if not all(line.holds(alphabet, code) for code in codes):
        raise Refused
    if line.ends(alphabet)[1] >= 1 << width:  # 30.5.4 b)
        place = {code: at for at, code in enumerate(line.numbers(alphabet))}
        codes = [place[code] for code in codes]
    items = [f"{code:0{width}b}" if width else "" for code in codes]

    def in_place(most, fixed) -> bool:  # 30.5.6 and 30.5.7
        return most is not None and (most * width <= 16 if fixed else most * width < 16)

    _sized(fields, items, ends, grows, in_place)
