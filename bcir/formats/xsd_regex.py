"""The regular expressions of XML Schema (part 2, second edition, Appendix F), as CDDL's `.regexp`
takes them (RFC 8610 §3.8.3).

An expression is held to a whole string: it has no anchors, and outside of a class `^` and `$` stand
for themselves. What is read: branches, `?`, `*`, `+`, `{n}`, `{n,}` and `{n,m}`, groups, `.`, the escapes
of one character, `\\s`, `\\i`, `\\c`, `\\d`, `\\w` and their complements, `\\p{Lu}` and `\\P{L}` for the general
categories, and classes with ranges, complements and subtraction (`[a-z-[aeiou]]`). What Appendix F
gives no meaning is refused, though many other notations have one for it: `\\x41`, `\\$`, `a{,3}`,
`(?:a)`, a `-` in the middle of a class, and a `{` or a `}` that stands alone, which the definition of a
metacharacter lists and production 10 forgets.

Declared:

* the general categories are those of the interpreter's version of Unicode (`unicodedata`): Appendix
  F lets a processor follow the versions after its own, and RFC 8610 §3.8.3.1 asks a specification that
  uses them to name the version it means;
* `\\i` and `\\c` are the first and the further characters of a name in XML 1.0's fifth edition, as
  `bcir.formats.xml10` reads names;
* a block of Unicode (`\\p{IsGreek}`) is refused by name;
* an expression with more than `MAX_PARTS` parts, its counts written out, or with more than
  `MAX_NESTING` groups or classes within one another, is refused.

All ways to read a string are followed at once, a character at a time (Thompson's method). So a
string costs at most its length times the number of parts, and no expression makes the reader go back.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from dataclasses import dataclass

from bcir.refusals import Refusal

from .xml10 import is_name

MAX_PARTS = 1 << 16
MAX_NESTING = 64


class RegexError(Refusal, ValueError):
    """An expression that Appendix F gives no meaning, or that is past a declared bound."""


class _NameStart:
    def __contains__(self, c: str) -> bool:
        return is_name(c)


class _NameCharacter:
    def __contains__(self, c: str) -> bool:
        return is_name("a" + c)


@dataclass(frozen=True)
class _Set:
    """Characters: those of the ranges, the general categories and the sets that are listed (or all
    others), less those of `but`."""

    ranges: tuple = ()
    categories: frozenset = frozenset()
    sets: tuple = ()
    others: bool = False
    but: object = ()

    def __contains__(self, c: str) -> bool:
        of = unicodedata.category(c) if self.categories else "  "
        listed = (
            any(first <= c <= last for first, last in self.ranges)
            or of in self.categories
            or of[0] in self.categories
            or any(c in s for s in self.sets)
        )
        return listed != self.others and c not in self.but


#: The escapes of one character, and those of many.
_ONE = {"n": "\n", "r": "\r", "t": "\t"} | {c: c for c in "\\|.?*+(){}-[]^"}
_MANY = {
    "s": _Set((("\t", "\n"), ("\r", "\r"), (" ", " "))),
    "i": _NameStart(),
    "c": _NameCharacter(),
    "d": _Set(categories=frozenset({"Nd"})),
    "W": _Set(categories=frozenset("PZC")),
}
_MANY |= {c.swapcase(): _Set(sets=(s,), others=True) for c, s in _MANY.items()}
_ANY = _Set((("\n", "\n"), ("\r", "\r")), others=True)

_CATEGORIES = frozenset(
    "L Lu Ll Lt Lm Lo M Mn Mc Me N Nd Nl No P Pc Pd Ps Pe Pi Pf Po Z Zs Zl Zp S Sm Sc Sk So C Cc Cf Co Cn".split()
)
_PROPERTY = re.compile(r"\{([A-Za-z0-9-]+)\}")
_COUNT = re.compile(r"\{([0-9]+)(,([0-9]*))?\}")


class _Reader:
    """An expression read into ("one", set), ("then", parts), ("either", parts) and ("times", part,
    least, most)."""

    def __init__(self, text: str):
        self.s, self.i = text, 0

    def fail(self, why: str):
        raise RegexError(f"the regular expression {self.s!a:.80}, character {self.i}: {why}")

    def at(self, text: str) -> bool:
        return self.s.startswith(text, self.i)

    def nested(self, depth: int) -> int:
        if depth >= MAX_NESTING:
            self.fail(f"more than {MAX_NESTING} groups or classes within one another")
        return depth + 1

    def whole(self):
        tree = self.expression(0)
        if self.i < len(self.s):
            self.fail(") closes nothing")
        return tree

    def expression(self, depth: int):
        branches = [self.branch(depth)]
        while self.at("|"):
            self.i += 1
            branches.append(self.branch(depth))
        return branches[0] if len(branches) == 1 else ("either", branches)

    def branch(self, depth: int):
        pieces = []
        while self.i < len(self.s) and self.s[self.i] not in "|)":
            pieces.append(self.counted(self.atom(depth)))
        return pieces[0] if len(pieces) == 1 else ("then", pieces)

    def atom(self, depth: int):
        c = self.s[self.i]
        if c == "\\":
            one = self.escape()
            return ("one", _Set(((one, one),)) if isinstance(one, str) else one)
        if c == "[":
            return ("one", self.set(self.nested(depth)))
        if c in "?*+{}]":
            self.fail(f"{c} stands for itself only as \\{c}")
        self.i += 1
        if c == "(":
            inside = self.expression(self.nested(depth))
            if not self.at(")"):
                self.fail("a ( is not closed")
            self.i += 1
            return inside
        return ("one", _ANY if c == "." else _Set(((c, c),)))

    def counted(self, atom):
        c = self.s[self.i : self.i + 1]
        if c in ("?", "*", "+"):
            self.i += 1
            return ("times", atom, int(c == "+"), 1 if c == "?" else None)
        if c != "{":
            return atom
        m = _COUNT.match(self.s, self.i)
        if m is None:
            self.fail("a count is {n}, {n,} or {n,m}")
        least = self.number(m[1])
        most = least if m[2] is None else self.number(m[3]) if m[3] else None
        if most is not None and most < least:
            self.fail("a count runs from the smaller number to the greater")
        self.i = m.end()
        return ("times", atom, least, most)

    def number(self, digits: str) -> int:
        digits = digits.lstrip("0") or "0"
        if len(digits) > len(str(MAX_PARTS)):
            self.fail(f"it has more than {MAX_PARTS} parts")
        return int(digits)

    def escape(self):
        """What stands behind a backslash: a character, or a set of them."""
        c = self.s[self.i + 1 : self.i + 2]
        if c in _ONE or c in _MANY:
            self.i += 2
            return _ONE[c] if c in _ONE else _MANY[c]
        m = _PROPERTY.match(self.s, self.i + 2) if c in ("p", "P") else None
        if m is None:
            self.fail(f"the escape \\{c} means nothing")
        if m[1].startswith("Is"):
            self.fail(f"the block {m[1]} is not supported here")
        if m[1] not in _CATEGORIES:
            self.fail(f"{m[1]} is no general category")
        self.i = m.end()
        return _Set(categories=frozenset({m[1]}), others=c == "P")

    def set(self, depth: int):
        """`[…]`: characters, ranges and escapes, or with ^ all others; behind `-` a set to leave out."""
        self.i += 1
        others = self.at("^")
        self.i += others
        first, ranges, sets, but = self.i, [], [], ()
        while not self.at("]"):
            if self.at("-[") and self.i > first:
                self.i += 1
                but = self.set(self.nested(depth))
                if not self.at("]"):
                    self.fail("a class ends behind what it leaves out")
                break
            hyphen = self.at("-")
            if hyphen and self.i > first and not self.ends():
                self.fail("a - stands for itself only at an end of a class")
            low = high = self.member()
            if not isinstance(low, str):
                sets.append(low)
                continue
            if self.at("-") and not (hyphen or self.at("-[") or self.ends()):
                self.i += 1
                if self.at("-"):
                    self.fail("a range does not end with -")
                high = self.member()
                if not isinstance(high, str) or high < low:
                    self.fail("a range runs from a character to one that is not before it")
            ranges.append((low, high))
        if self.i == first:
            self.fail("a class has at least one character")
        self.i += 1
        return _Set(tuple(ranges), frozenset(), tuple(sets), others, but)

    def ends(self) -> bool:
        """Whether the `-` here is the last of the characters that a class lists."""
        return self.at("-]") or self.at("--[")

    def member(self):
        if self.at("\\"):
            return self.escape()
        c = self.s[self.i : self.i + 1]
        if c in ("", "["):
            self.fail("a [ is not closed" if not c else "[ stands for itself only as \\[")
        self.i += 1
        return c


class Regular:
    """An expression as states: one takes a character of its set, or leads on without one. State 0 is
    the end."""

    def __init__(self, text: str):
        self.sets: list = [None]
        self.to: list = [()]
        self.parts = 0
        self.text = text
        self.start = self.state(_Reader(text).whole(), 0)

    def add(self, characters, to: tuple) -> int:
        self.sets.append(characters)
        self.to.append(to)
        return len(self.to) - 1

    def state(self, tree, then: int) -> int:
        """The state from which `tree` leads to `then`."""
        self.parts += 1
        if self.parts > MAX_PARTS:
            raise RegexError(
                f"the regular expression {self.text!a:.80} has more than {MAX_PARTS} parts"
            )
        kind, of = tree[0], tree[1]
        if kind == "one":
            return self.add(of, (then,))
        if kind == "then":
            for part in reversed(of):
                then = self.state(part, then)
            return then
        if kind == "either":
            return self.add(None, tuple(self.state(part, then) for part in of))
        least, most = tree[2], tree[3]
        if most is None:
            again = self.add(None, ())
            self.to[again] = (self.state(of, again), then)
            then = again
        else:
            out = then
            for _ in range(most - least):
                then = self.add(None, (self.state(of, then), out))
        for _ in range(least):
            then = self.state(of, then)
        return then

    def reached(self, states) -> list:
        """The end and the states that take a character, where these lead without one."""
        out, seen, todo = [], set(), list(states)
        while todo:
            s = todo.pop()
            if s not in seen:
                seen.add(s)
                if s == 0 or self.sets[s] is not None:
                    out.append(s)
                else:
                    todo.extend(self.to[s])
        return out

    def matches(self, text: str) -> bool:
        now = self.reached((self.start,))
        for c in text:
            now = self.reached(self.to[s][0] for s in now if s and c in self.sets[s])
            if not now:
                return False
        return 0 in now


@functools.lru_cache(maxsize=256)
def regular(text: str) -> Regular:
    return Regular(text)


__all__ = ["MAX_NESTING", "MAX_PARTS", "RegexError", "Regular", "regular"]
