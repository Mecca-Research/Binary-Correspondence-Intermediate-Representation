"""Random modules of ASN.1 with the types that `cgen_ecn_codec` has tables for under the sets of PER: all sizes and
bounds that their encodings turn on, no extension marker, and names for types that stand in others and in themselves.
With `defaults` some components have a DEFAULT, of a simple type or of one with parts (X.691 19.5)."""

from __future__ import annotations

from random import Random

_NAMES = "abcdefghjk"
_LETTERS = (
    ("IA5String", "abcxyz09 "),
    ("VisibleString", "abcxyz09 "),
    ("NumericString", "0123 9"),
    ("PrintableString", "abcxyz09 "),
    ("BMPString", "abc\u0416\u4e2d"),
    ("UniversalString", "abc\u0416\U0001f600"),
)
_NEAR = (0, 1, -1, 5, 127, 128, 255, 256, 65535, 65536, 1 << 31, 1 << 62, -(1 << 62))
_WIDE = (0, 1, 2, 3, 4, 7, 8, 9, 254, 255, 256, 257, 65535, 65536)
#: Types with a DEFAULT of theirs: what a value is at it, a sender of CANONICAL-PER never writes.
_DEFAULTS = (
    "BOOLEAN DEFAULT TRUE",
    "INTEGER (0..7) DEFAULT 3",
    "INTEGER DEFAULT -1",
    "INTEGER (0..70000) DEFAULT 300",
    "ENUMERATED { red(5), blue(9) } DEFAULT blue",
    'IA5String (SIZE (0..3)) DEFAULT "ab"',
    "OCTET STRING DEFAULT 'A5'H",
    "BIT STRING (SIZE (3)) DEFAULT '101'B",
    "SEQUENCE { x BOOLEAN, y INTEGER (0..3) DEFAULT 1 } DEFAULT { x TRUE }",
    "SEQUENCE OF INTEGER (0..3) DEFAULT { 1, 2 }",
    "CHOICE { u BOOLEAN, w INTEGER (0..300) } DEFAULT w : 256",
)


class _Draw:
    """The types, each of which has values: a type stands in one behind it, or within itself where it is optional. What
    a string contains comes back from the octets of DER, where a SET OF is in order: no module has both."""

    def __init__(self, r: Random, defaults: bool = False):
        self.r, self.names, self.later = r, ["Load", "Two", "Three", "Four"], []
        self.contains = (
            r.random() < 0.5 and not defaults
        )  # whose octets of DER have no DEFAULT in them
        self.defaults = defaults

    def body(self) -> str:
        parts = []
        for i, name in enumerate(self.names):
            self.later = self.names[i + 1 :]
            simple = i > 0 and self.r.random() < 0.5
            parts.append(f"{name} ::= {self.leaf() if simple else self.built(3, least=1)}")
        return " ".join(parts)

    def type(self, deep: int) -> str:
        pick = self.r.random()
        if deep and pick < 0.35:
            return self.built(deep - 1)
        if pick < 0.5 and self.later:
            return self.r.choice(self.later)
        return self.leaf()

    def size(self, top: int = 20) -> str:
        r = self.r
        low = r.choice((0, 0, 1, 2, 3, r.randrange(top)))
        high = low + r.choice((0, 1, 2, 5, r.randrange(top)))
        far = r.choice((65535, 65536, 70000))
        holes = f"{low} | {high + 2}..{high + 4}"
        ways = (f"{low}", f"{low}..{high}", f"{low}..MAX", holes, f"{low}..{far}")
        return "" if r.random() < 0.3 else f"SIZE ({r.choice(ways)})"

    def bounds(self) -> str:
        r = self.r
        low, high = sorted(r.choice((*_NEAR, r.randrange(-300, 300))) for _ in range(2))
        holes = f"{low} | {high + 2}..{high + 9}"
        ways = (f"{low}..{high}", f"{low}..{low + r.choice(_WIDE)}", f"{low}..MAX", f"MIN..{high}")
        return "" if r.random() < 0.2 else f" ({r.choice((*ways, holes))})"

    def leaf(self) -> str:
        r = self.r
        pick = r.randrange(9)
        if pick < 2:
            return ("BOOLEAN", "NULL")[pick]
        if pick == 2:
            return "INTEGER" + self.bounds()
        if pick == 3:
            items = r.sample(("red", "green", "blue", "grey", "pink"), r.randrange(1, 6))
            numbers = r.sample(range(50, 90), len(items))
            written = [f"{one}({n})" if r.random() < 0.7 else one for one, n in zip(items, numbers)]
            return f"ENUMERATED {{ {', '.join(written)} }}"
        if pick == 4 and self.later and self.contains:
            return f"{r.choice(('BIT', 'OCTET'))} STRING (CONTAINING {r.choice(self.later)})"
        size = self.size()
        size = size and f" ({size})"
        if pick <= 6:
            return r.choice(("BIT STRING", "OCTET STRING", "UTF8String")) + size
        name, letters = r.choice(_LETTERS)
        some = "".join(sorted(r.sample(letters, r.randrange(1, len(letters)))))
        return name + size + (f' (FROM ("{some}"))' if r.random() < 0.4 else "")

    def built(self, deep: int, least: int = 0) -> str:
        r = self.r
        pick = r.randrange(5)
        if pick <= 1:
            parts = []
            for name in _NAMES[: r.randrange(least, 5)]:
                if self.defaults and r.random() < 0.3:
                    parts.append(f"{name} {r.choice(_DEFAULTS)}")
                elif r.random() < 0.08:
                    parts.append(f"{name} {r.choice(self.names)} OPTIONAL")
                else:
                    parts.append(f"{name} {self.type(deep)}{r.choice(('', '', ' OPTIONAL'))}")
            return f"{('SEQUENCE', 'SET')[pick]} {{ {', '.join(parts)} }}"
        if pick == 2:
            parts = [f"{name} {self.type(deep)}" for name in _NAMES[: r.randrange(1, 6)]]
            return f"CHOICE {{ {', '.join(parts)} }}"
        size = self.size(6)
        name = "SET" if pick == 4 and not self.contains else "SEQUENCE"
        return f"{name} {size and f'({size}) '}OF {self.type(deep)}"


def drawn(r: Random, defaults: bool = False) -> str:
    """The assignments of a module with the types Load, Two, Three and Four."""
    return _Draw(r, defaults).body()
