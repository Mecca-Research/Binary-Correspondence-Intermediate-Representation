"""Constraints at random as X.680 allows them, in the trees of `asn1_per_reference`, and their notation."""

from __future__ import annotations

import random

from bcir.tests.asn1_per_reference import Spec

#: The characters of each known-multiplier type, as runs of codes (X.680 41; the last two, X.691 30.5.3).
CHARACTERS = {
    "IA5String": [(0, 127)],
    "VisibleString": [(32, 126)],
    "NumericString": [(32, 32), (48, 57)],
    "PrintableString": [(32, 32), (39, 41), (43, 58), (61, 61), (63, 63), (65, 90), (97, 122)],
    "BMPString": [(0, 0xFFFF)],
    "UniversalString": [(0, 0xFFFFFFFF)],
}
LISTS = ("SEQUENCE OF BOOLEAN", "SET OF INTEGER (0..5)", "SEQUENCE OF INTEGER (3)")
#: The characters that constraints on the two widest types name: the oracle holds an alphabet one by one.
_FEW = {"BMPString": range(0x3B1, 0x3CA), "UniversalString": range(0x1F600, 0x1F620)}
_NUMBERS = [
    -(2**63), -(2**31), -65537, -65536, -32769, -32768, -257, -256, -129, -128, -1, 0, 1, 2, 3, 5, 8, 9, 15, 16, 63, 64,
    127, 128, 129, 253, 254, 255, 256, 257, 1000, 32767, 32768, 65534, 65535, 65536, 65537, 99999, 2**24, 2**31,
    2**32 - 1, 2**32, 2**63 - 1,
]  # fmt: skip
_SIZES = [
    0, 0, 1, 1, 2, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129, 200, 255, 256, 257, 300,
]  # fmt: skip
_JOINED = {"or": ("|", "UNION"), "and": ("^", "INTERSECTION")}
_BINDS = {"all but": 0, "or": 1, "and": 2, "but": 3}


def permits(types, tree, value) -> bool:
    """Whether the root of `tree` holds `value`, a number or the codes of a string: X.680 50.2, 50.5 and 51."""
    what, *of = tree
    if what == "in":
        return all(permits(types, spec.root, value) for spec in types[of[0]])
    if what in _JOINED:
        return (any if what == "or" else all)(permits(types, one, value) for one in of)
    if what == "but":
        return permits(types, of[0], value) and not permits(types, of[1], value)
    if what == "all but":
        return not permits(types, of[0], value)
    if what == "size":
        return permits(types, of[0].root, len(value))
    if what == "from":
        return all(permits(types, of[0].root, code) for code in set(value))
    if what in ("is", "value"):
        return value in of
    low, below, high, above = of
    return (low is None or low + below <= value) and (high is None or value <= high - above)


def contained(tree) -> list:
    """The contained subtypes in `tree`, as trees."""
    if tree is None or tree[0] in ("is", "to", "value", "size", "from"):
        return []
    return [tree] if tree[0] == "in" else [found for one in tree[1:] for found in contained(one)]


class Maker:
    """Types made of the built-in `base` by constraints that X.680 allows: what one names, the root of its parent has
    (50.7 to 50.11), and it leaves some of that. A later one may contain one of `types`."""

    def __init__(self, base: str, seed: int) -> None:
        self.base, self.rng = base, random.Random(f"{base} {seed}")
        self.types: dict[str, list[Spec]] = {}

    def make(self) -> tuple[list[Spec], list]:
        """The constraints of one type, to be applied one after another, and values: those near what they name."""
        near, specs = self._near(), []
        for _ in range(self.rng.choice((1, 1, 1, 2, 2, 3))):
            parent = [value for value in near if value != () and self.has(specs, value)]
            self._known, self._whole = parent, []
            if self.base != "INTEGER":
                self._known = sorted({code for value in parent for code in value})
                self._whole = [value for value in parent if len(value) < 9]
            for _ in range(20):
                spec = self._spec(self._leaf, 2, 0.35)
                each = [spec.root, *contained(spec.root), *contained(spec.added)]
                if all(any(permits(self.types, tree, value) for value in parent) for tree in each):
                    specs.append(spec)
                    break
        return specs, near

    def has(self, specs, value) -> bool:
        return all(permits(self.types, spec.root, value) for spec in specs)

    def _near(self) -> list:
        """Numbers, or strings of the sizes, near all that a constraint may name."""
        rng = self.rng
        if self.base == "INTEGER":
            near = {n + d for n in _NUMBERS for d in (-1, 0, 1)}
            return sorted(n for n in near if -(2**63) <= n < 2**63)
        some = [0, 1] if self.base == "BIT STRING" else [0, 1, 2, 3, 4, 5]
        if self.base in CHARACTERS:
            runs = CHARACTERS[self.base]
            of = [range(max(32, first), min(126, last) + 1) for first, last in runs]
            some = _FEW.get(self.base) or [code for run in of for code in run]
            at = rng.randrange(len(some))
            some = some[max(0, at - 8) : at + 8]
        sizes = sorted({max(0, n + d) for n in _SIZES for d in (-1, 0, 1)})
        out = []
        for n in sizes:
            for of in (some, some[:1], some[-3:], rng.sample(some, 2)):
                out.append(tuple(rng.choices(of, k=n)))
        return out

    # What stands in a constraint.

    def _spec(self, leaf, depth: int, marks: float) -> Spec:
        root, marked = self._tree(leaf, depth), self.rng.random() < marks
        more = marked and self.rng.random() < 0.5
        return Spec(root, marked, self._tree(leaf, 1) if more else None)

    def _tree(self, leaf, depth: int) -> tuple:
        rng, what = self.rng, "leaf"
        if depth:
            what = rng.choices(("leaf", "or", "and", "but", "all but"), (45, 20, 17, 14, 4))[0]
        if what == "leaf" or what == "all but" and self.base in _FEW:
            return leaf()
        many = {"all but": 1, "but": 2}.get(what) or rng.choice((2, 2, 3))
        return (what, *(self._tree(leaf, depth - 1) for _ in range(many)))

    def _leaf(self) -> tuple:
        rng, at = self.rng, self.rng.random()
        if self.types and at < 0.1:
            return ("in", rng.choice(sorted(self.types)))
        if self.base == "INTEGER":
            return self._span(self._known)
        if self.base in CHARACTERS and at < 0.5:
            return ("from", self._spec(self._letters, 2, 0.15))
        whole = self._whole and self.base not in LISTS
        if whole and at < (0.6 if self.base in CHARACTERS else 0.2):
            return ("value", rng.choice(self._whole))
        return ("size", self._spec(lambda: self._span(_SIZES), 2, 0.25))

    def _letters(self) -> tuple:
        if self.rng.random() < 0.2:
            return ("is", *self.rng.choices(self._known, k=self.rng.choice((2, 3, 5))))
        return self._span(self._known)

    def _span(self, known) -> tuple:
        """One of `known`, or a range between two of them, its ends open or MIN and MAX now and then."""
        rng = self.rng
        low, high = sorted(rng.choices(known, k=2))
        if rng.random() < 0.3:
            return ("is", low)
        below = above = False
        if low + 1 < high:
            below, above = rng.random() < 0.12, rng.random() < 0.12
        if self.base not in _FEW and rng.random() < 0.24:
            if rng.random() < 0.5:
                low, below = None, False
            else:
                high, above = None, False
        return ("to", low, below, high, above)

    # The notation.

    def assignment(self, name: str, specs) -> str:
        each = [self._written(spec, str) for spec in specs]
        if self.base not in LISTS:
            return f"{name} ::= {self.base} {' '.join(each)}"
        kind, of = self.base.split(" OF ")
        return f"{name}-0 ::= {kind} {each[0]} OF {of}  {name} ::= {name}-0 {' '.join(each[1:])}"

    def _written(self, spec: Spec, leaf) -> str:
        text = self._put(spec.root, leaf)
        if spec.marker:
            text += ", ..."
        return f"({text})" if spec.added is None else f"({text}, {self._put(spec.added, leaf)})"

    def _put(self, tree, leaf, within: int = -1) -> str:
        what, *of = tree
        if what in _BINDS:
            binds = _BINDS[what]
            each = [self._put(one, leaf, binds or 3) for one in of]
            by = f" {self.rng.choice(_JOINED[what])} " if what in _JOINED else " EXCEPT "
            text = by.join(each if of[1:] else ["ALL", *each])
            return f"({text})" if binds <= within or self.rng.random() < 0.1 else text
        if what == "in":
            return self.rng.choice(("", "INCLUDES ")) + of[0]
        if what == "size":
            return f"SIZE {self._written(of[0], str)}"
        if what == "from":
            return f"FROM {self._written(of[0], quoted)}"
        if what == "value":
            return self._value(of[0])
        if what == "is":
            return leaf(*of)
        low, below, high, above = of
        first = "MIN" if low is None else leaf(low)
        last = "MAX" if high is None else leaf(high)
        return f"{first}{'<' * below}..{'<' * above}{last}"

    def _value(self, codes) -> str:
        if self.base in CHARACTERS:
            return quoted(*codes)
        if self.base == "OCTET STRING":
            return f"'{bytes(codes).hex().upper()}'H"
        return f"'{''.join(map(str, codes))}'B"


def quoted(*codes) -> str:
    return '"' + "".join(map(chr, codes)).replace('"', '""') + '"'
