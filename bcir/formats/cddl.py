"""IF-15: CDDL (RFC 8610) -- a parser held to RFC 8610's own grammar, and a validator of CBOR data
items (`bcir.formats.cbor`) against it.

**Parsing.** RFC 8610 Appendix B gives CDDL's syntax in ABNF, and that grammar is ambiguous (its
own comment "preempted by above" asks for a first-match reading the ABNF does not have). This
parser makes each choice the RFC makes, explicitly: a name followed by nothing a type can continue
with is a type reference until the rule table says it names a group; a rule's right side is a
type when it parses as one, else a group entry. It is held to the RFC's grammar: it accepts a text
exactly when ABNF-3, running Appendix B's ABNF, derives it (`bcir/tests/test_cddl.py`, over the
RFC's examples, sampled CDDL and their mutations).

**Validation** (RFC 8610 §2, §3, Appendix C): a type is a set of data items; a group is a sequence
of entries, each with an occurrence, matched against an array's items in order (with
backtracking, so `[* int, int]` holds `[1, 2]`) or against a map's pairs in any order (each entry
consuming the pairs whose key and value it matches, a `^` cut ending the search for its key). The
prelude (Appendix D) is built in; controls `.size`, `.bits`, `.regexp`, `.cbor`, `.cborseq`,
`.within`, `.and`, `.lt` `.le` `.gt` `.ge` `.eq` `.ne` and `.default` are supported; generics are
substituted; a socket (`$name`, `$$name`) is the choice its `/=` and `//=` rules make, and nothing
when none extends it. An unsupported construct (an unknown control) is refused at compile time,
by name. Every exit is a verdict or a `CddlError` (docs/security/laws.md L1).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import cbor as B

MAX_DEPTH = 64


class CddlError(ValueError):
    """CDDL text refused, or a construct this implementation does not support."""


# --- the model ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class TChoice:
    items: tuple


@dataclass(frozen=True)
class TValue:
    value: object


@dataclass(frozen=True)
class TRef:
    name: str
    args: tuple = ()


@dataclass(frozen=True)
class TRange:
    lo: object
    hi: object
    inclusive: bool


@dataclass(frozen=True)
class TControl:
    target: object
    op: str
    controller: object


@dataclass(frozen=True)
class TMap:
    group: object


@dataclass(frozen=True)
class TArray:
    group: object


@dataclass(frozen=True)
class TUnwrap:
    name: str
    args: tuple = ()


@dataclass(frozen=True)
class TEnum:
    group: object  # a group, or a GRef


@dataclass(frozen=True)
class TTag:
    number: int | None
    item: object


@dataclass(frozen=True)
class TMajor:
    major: int | None  # None: `#`, any data item
    ai: int | None


@dataclass(frozen=True)
class GChoice:
    seqs: tuple  # each a tuple of entries


@dataclass(frozen=True)
class GEntry:
    lo: int
    hi: int | None
    key: object  # None, ("type", t, cut), ("bare", name), ("value", v)
    type: object


@dataclass(frozen=True)
class GRef:
    lo: int
    hi: int | None
    name: str
    args: tuple = ()


@dataclass(frozen=True)
class GParen:
    lo: int
    hi: int | None
    group: object


@dataclass(frozen=True)
class Rule:
    name: str
    params: tuple
    op: str  # "=", "/=", "//="
    body: object  # a type, or ("group", GEntry/GRef/GParen)


# --- the parser ---------------------------------------------------------------------------------
#
# Each function below is one rule of RFC 8610 Appendix B, and returns every way the rule can match
# from a position: an ordered map from end position to the first parse that reaches it, in the
# order the ABNF lists its alternatives (RFC 8610's "preempted by above" is that order). Memoized
# on (rule, position), it explores every alternative in polynomial time -- the language is the
# ABNF's, which a first-match parser could not promise -- and the parse kept for each end is the
# one the RFC prefers. S is the one rule read maximally: every token after it begins with a
# character S cannot match, so a shorter S never matches more.


def _pchar(c: str) -> bool:
    o = ord(c)
    return 0x20 <= o <= 0x7E or 0x80 <= o <= 0x10FFFD


@dataclass(frozen=True)
class Invalid:
    """A literal RFC 8610's syntax admits and its meaning does not (`h'zz'`, `0x1.5`): kept by
    the parser, refused by `compile_cddl`, so parsing stays exactly the ABNF's language."""

    reason: str


_EALPHA = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@_$")
_DIGITS = frozenset("0123456789")
_HEX = frozenset("0123456789abcdefABCDEF")
_MAX_STEPS = 2_000_000


class _Parser:
    def __init__(self, text: str):
        self.s = text
        self.n = len(text)
        self.memo: dict = {}
        self.steps = 0
        self.far = 0  # the furthest position any rule reached, for the refusal's site

    def fail_at(self, i: int, message: str):
        line = self.s.count("\n", 0, i) + 1
        col = i - (self.s.rfind("\n", 0, i) + 1) + 1
        raise CddlError(f"{line}:{col}: {message}")

    def m(self, name, fn, i):
        key = (name, i)
        hit = self.memo.get(key)
        if hit is not None:
            return hit
        self.steps += 1
        if self.steps > _MAX_STEPS:
            raise CddlError(f"parsing took more than {_MAX_STEPS} steps")
        self.memo[key] = {}  # no rule here is left-recursive; a cycle would read as no match
        out = fn(i)
        self.memo[key] = out
        if out:
            self.far = max(self.far, max(out))
        return out

    # -- lexical -----------------------------------------------------------------------------

    def S(self, i: int) -> int | None:
        """The end of the maximal S from i; None when a comment is malformed (no match)."""
        s, n = self.s, self.n
        while i < n:
            c = s[i]
            if c == " " or c == "\n":
                i += 1
            elif c == "\r" and i + 1 < n and s[i + 1] == "\n":
                i += 2
            elif c == ";":
                j = i + 1
                while j < n and s[j] not in "\r\n":
                    if not _pchar(s[j]):
                        return i  # a malformed comment: S ends before it
                    j += 1
                if j < n and s[j] == "\n":
                    i = j + 1
                elif j + 1 < n and s[j] == "\r" and s[j + 1] == "\n":
                    i = j + 2
                else:
                    return i
            else:
                break
        return i

    def lit(self, i: int, t: str, nocase: bool = False) -> int | None:
        piece = self.s[i : i + len(t)]
        if (piece.lower() == t.lower()) if nocase else piece == t:
            return i + len(t)
        return None

    def id_ends(self, i: int) -> list:
        """id = EALPHA *(*("-" / ".") (EALPHA / DIGIT)): every end, longest first."""
        s, n = self.s, self.n
        if i >= n or s[i] not in _EALPHA:
            return []
        ends = [i + 1]
        j = i + 1
        while j < n:
            k = j
            while k < n and s[k] in "-.":
                k += 1
            if k < n and (s[k] in _EALPHA or s[k] in _DIGITS):
                ends.append(k + 1)
                j = k + 1
            else:
                break
        return ends[::-1]

    def digits_ends(self, i: int, allowed, first=None) -> list:
        s, n = self.s, self.n
        if i >= n or s[i] not in (first or allowed):
            return []
        j = i + 1
        while j < n and s[j] in allowed:
            j += 1
        return list(range(j, i, -1))

    def uint(self, i: int) -> dict:
        def go(i):
            out = {}
            for p, base, digits in (("0x", 16, _HEX), ("0b", 2, frozenset("01"))):
                k = self.lit(i, p, nocase=True)
                if k is not None:
                    for e in self.digits_ends(k, digits):
                        out.setdefault(e, int(self.s[k:e], base))
            for e in self.digits_ends(i, _DIGITS, frozenset("123456789")):
                out.setdefault(e, int(self.s[i:e]))
            if self.lit(i, "0") is not None:
                out.setdefault(i + 1, 0)
            return out

        return self.m("uint", go, i)

    def exponent(self, i: int) -> dict:
        out = {}
        j = i
        sign = 1
        if j < self.n and self.s[j] in "+-":
            sign = -1 if self.s[j] == "-" else 1
            j += 1
        for e in self.digits_ends(j, _DIGITS):
            out[e] = sign * int(self.s[j:e])
        return out

    def number(self, i: int) -> dict:
        def go(i):
            out = {}
            # hexfloat = ["-"] "0x" 1*HEXDIG ["." 1*HEXDIG] "p" exponent
            j = i + 1 if self.lit(i, "-") is not None else i
            k = self.lit(j, "0x", nocase=True)
            if k is not None:
                for e1 in self.digits_ends(k, _HEX):
                    mids = [(e1, "")]
                    d = self.lit(e1, ".")
                    if d is not None:
                        mids += [(e2, self.s[d:e2]) for e2 in self.digits_ends(d, _HEX)]
                    for e2, frac in mids:
                        p = self.lit(e2, "p", nocase=True)
                        if p is None:
                            continue
                        for e3, ex in self.exponent(p).items():
                            text = (
                                ("-" if j > i else "")
                                + "0x"
                                + self.s[k:e1]
                                + ("." + frac if frac else "")
                                + f"p{ex}"
                            )
                            try:
                                val = float.fromhex(text)
                            except OverflowError:
                                val = Invalid(f"{self.s[i:e3]}: past binary64's range")
                            out.setdefault(e3, val)
            # int ["." fraction] ["e" exponent]
            neg = self.lit(i, "-") is not None
            j = i + 1 if neg else i
            for e1, v in self.uint(j).items():
                hexish = self.s[j : j + 2].lower() in ("0x", "0b")
                ival = -v if neg else v
                tails = [(e1, None, None)]
                d = self.lit(e1, ".")
                if d is not None:
                    tails += [(e2, self.s[d:e2], None) for e2 in self.digits_ends(d, _DIGITS)]
                for e2, frac, _ in list(tails):
                    x = self.lit(e2, "e", nocase=True)
                    if x is not None:
                        for e3, ex in self.exponent(x).items():
                            tails.append((e3, frac, ex))
                for e, frac, ex in tails:
                    if frac is None and ex is None:
                        val = ival
                    elif hexish:
                        val = Invalid(
                            f"{self.s[i:e]}: a fraction or exponent after a hex or binary integer"
                        )
                    else:
                        val = float(
                            ("-" if neg else "")
                            + str(v)
                            + ("." + frac if frac else "")
                            + (f"e{ex}" if ex is not None else "")
                        )
                    out.setdefault(e, val)
            return out

        return self.m("number", go, i)

    def text(self, i: int) -> dict:
        s, n = self.s, self.n
        if i >= n or s[i] != '"':
            return {}
        j = i + 1
        out = []
        bad = None
        while j < n:
            c = s[j]
            if c == '"':
                return {j + 1: "".join(out) if bad is None else Invalid(bad)}
            if c == "\\":
                if j + 1 >= n or not _pchar(s[j + 1]):
                    return {}
                e = s[j + 1]
                if e == "u" and re.fullmatch(r"[0-9A-Fa-f]{4}", s[j + 2 : j + 6]):
                    out.append(chr(int(s[j + 2 : j + 6], 16)))
                    j += 6
                    continue
                known = {
                    "n": "\n",
                    "t": "\t",
                    "r": "\r",
                    '"': '"',
                    "\\": "\\",
                    "/": "/",
                    "b": "\b",
                    "f": "\f",
                }
                if e in known:
                    out.append(known[e])
                else:
                    bad = bad or f"the escape \\{e} means nothing (RFC 8259 §7's escapes)"
                j += 2
                continue
            o = ord(c)
            if not (
                0x20 <= o <= 0x21 or 0x23 <= o <= 0x5B or 0x5D <= o <= 0x7E or 0x80 <= o <= 0x10FFFD
            ):
                return {}
            out.append(c)
            j += 1
        return {}

    def bytes_(self, i: int) -> dict:
        s, n = self.s, self.n
        prefix = ""
        j = i
        if s[j : j + 3].lower() == "b64":
            prefix, j = "b64", j + 3
        elif s[j : j + 1] in ("h", "H"):
            prefix, j = "h", j + 1
        if j >= n or s[j] != "'":
            if prefix:  # "h" alone is an id, not a byte string
                return {}
            return {}
        j += 1
        chars = []
        while j < n:
            c = s[j]
            if c == "'":
                body = "".join(chars)
                return {j + 1: _bytes_value(prefix, body)}
            if c == "\\":
                if j + 1 >= n or not _pchar(s[j + 1]):
                    return {}
                chars.append(s[j + 1])
                j += 2
                continue
            if c == "\r" and j + 1 < n and s[j + 1] == "\n":
                chars.append("\n")
                j += 2
                continue
            o = ord(c)
            if not (c == "\n" or 0x20 <= o <= 0x26 or 0x28 <= o <= 0x5B or 0x5D <= o <= 0x10FFFD):
                return {}
            chars.append(c)
            j += 1
        return {}

    def value(self, i: int) -> dict:
        def go(i):
            out = dict(self.number(i))
            for e, v in self.text(i).items():
                out.setdefault(e, v)
            for e, v in self.bytes_(i).items():
                out.setdefault(e, v)
            return out

        return self.m("value", go, i)

    # -- the syntactic rules -----------------------------------------------------------------

    def cddl(self) -> list:
        i = self.S(0)
        # 1*(rule S): every reachable sequence of rules, kept as the first parse per end
        frontier = {i: []}
        done: dict = {}
        while frontier:
            nxt: dict = {}
            for p, rules in frontier.items():
                for e, r in self.rule(p).items():
                    e2 = self.S(e)
                    if e2 not in nxt and e2 not in done:
                        nxt[e2] = rules + [r]
            for e, rules in nxt.items():
                done.setdefault(e, rules)
            frontier = nxt
        if self.n in done:
            return done[self.n]
        if not self.s.strip():
            self.fail_at(0, "a CDDL text holds at least one rule (RFC 8610: cddl = S 1*(rule S))")
        self.fail_at(min(self.far, self.n), "the text is not CDDL from here (RFC 8610 Appendix B)")

    def genericparm(self, i: int) -> dict:
        def go(i):
            k = self.lit(i, "<")
            if k is None:
                return {}
            out = {}
            frontier = {}
            k = self.S(k)
            for e in self.id_ends(k):
                frontier.setdefault(self.S(e), (self.s[k:e],))
            while frontier:
                nxt = {}
                for p, names in frontier.items():
                    g = self.lit(p, ">")
                    if g is not None:
                        out.setdefault(g, names)
                    c = self.lit(p, ",")
                    if c is not None:
                        c = self.S(c)
                        for e in self.id_ends(c):
                            nxt.setdefault(self.S(e), names + (self.s[c:e],))
                frontier = {p: v for p, v in nxt.items() if p not in frontier}
            return out

        return self.m("genericparm", go, i)

    def genericarg(self, i: int) -> dict:
        def go(i):
            k = self.lit(i, "<")
            if k is None:
                return {}
            out = {}
            frontier = {}
            k = self.S(k)
            for e, t in self.type1(k).items():
                frontier.setdefault(self.S(e), (t,))
            seen = set(frontier)
            while frontier:
                nxt = {}
                for p, args in frontier.items():
                    g = self.lit(p, ">")
                    if g is not None:
                        out.setdefault(g, args)
                    c = self.lit(p, ",")
                    if c is not None:
                        c = self.S(c)
                        for e, t in self.type1(c).items():
                            e2 = self.S(e)
                            if e2 not in seen:
                                seen.add(e2)
                                nxt.setdefault(e2, args + (t,))
                frontier = nxt
            return out

        return self.m("genericarg", go, i)

    def name_with_args(self, i: int, cls) -> dict:
        out = {}
        for e in self.id_ends(i):
            name = self.s[i:e]
            for e2, args in self.genericarg(e).items():
                out.setdefault(e2, cls(name, args))
            out.setdefault(e, cls(name, ()))
        return out

    def rule(self, i: int) -> dict:
        def go(i):
            out = {}
            for e in self.id_ends(i):
                name = self.s[i:e]
                heads = [(e2, params) for e2, params in self.genericparm(e).items()] + [(e, ())]
                for e2, params in heads:
                    k = self.S(e2)
                    # typename [genericparm] S assignt S type
                    for op in ("/=", "="):
                        a = self.lit(k, op)
                        if a is None:
                            continue
                        for e3, t in self.type(self.S(a)).items():
                            out.setdefault(e3, Rule(name, params, op, t))
                    # groupname [genericparm] S assigng S grpent
                    for op in ("//=", "="):
                        a = self.lit(k, op)
                        if a is None:
                            continue
                        for e3, g in self.grpent(self.S(a)).items():
                            out.setdefault(e3, Rule(name, params, op, ("group", g)))
            return out

        return self.m("rule", go, i)

    def type(self, i: int) -> dict:
        def go(i):
            out = {}
            frontier = {e: [t] for e, t in self.type1(i).items()}
            seen = set(frontier)
            while frontier:
                nxt = {}
                for p, items in frontier.items():
                    out.setdefault(p, items[0] if len(items) == 1 else TChoice(tuple(items)))
                    sl = self.lit(self.S(p), "/")
                    if sl is None:
                        continue
                    for e, t in self.type1(self.S(sl)).items():
                        if e not in seen:
                            seen.add(e)
                            nxt[e] = items + [t]
                frontier = nxt
            return out

        return self.m("type", go, i)

    def type1(self, i: int) -> dict:
        def go(i):
            out = {}
            for e, t in self.type2(i).items():
                k = self.S(e)
                for op, inclusive in (("...", False), ("..", True)):
                    r = self.lit(k, op)
                    if r is not None:
                        for e2, t2 in self.type2(self.S(r)).items():
                            out.setdefault(e2, TRange(t, t2, inclusive))
                d = self.lit(k, ".")
                if d is not None:
                    for e2 in self.id_ends(d):
                        op = self.s[d:e2]
                        for e3, t2 in self.type2(self.S(e2)).items():
                            out.setdefault(e3, TControl(t, op, t2))
                out.setdefault(e, t)
            return out

        return self.m("type1", go, i)

    def enclosed(self, i: int, open_: str, close: str, inner) -> dict:
        k = self.lit(i, open_)
        if k is None:
            return {}
        out = {}
        for e, x in inner(self.S(k)).items():
            c = self.lit(self.S(e), close)
            if c is not None:
                out.setdefault(c, x)
        return out

    def type2(self, i: int) -> dict:
        def go(i):
            out = {}
            for e, v in self.value(i).items():
                out.setdefault(e, TValue(v))
            for e, t in self.name_with_args(i, TRef).items():
                out.setdefault(e, t)
            for e, t in self.enclosed(i, "(", ")", self.type).items():
                out.setdefault(e, t)
            for e, g in self.enclosed(i, "{", "}", self.group).items():
                out.setdefault(e, TMap(g))
            for e, g in self.enclosed(i, "[", "]", self.group).items():
                out.setdefault(e, TArray(g))
            k = self.lit(i, "~")
            if k is not None:
                for e, t in self.name_with_args(self.S(k), TUnwrap).items():
                    out.setdefault(e, t)
            k = self.lit(i, "&")
            if k is not None:
                k = self.S(k)
                for e, g in self.enclosed(k, "(", ")", self.group).items():
                    out.setdefault(e, TEnum(g))
                for e, r in self.name_with_args(k, lambda n, a: GRef(1, 1, n, a)).items():
                    out.setdefault(e, TEnum(r))
            k = self.lit(i, "#")
            if k is not None:
                six = self.lit(k, "6")
                if six is not None:
                    tags = [(six, None)]
                    d = self.lit(six, ".")
                    if d is not None:
                        tags += list(self.uint(d).items())
                    for e, tag in tags:
                        for e2, t in self.enclosed(e, "(", ")", self.type).items():
                            out.setdefault(e2, TTag(tag, t))
                if k < self.n and self.s[k] in _DIGITS:
                    major = int(self.s[k])
                    out.setdefault(k + 1, TMajor(major, None))
                    d = self.lit(k + 1, ".")
                    if d is not None:
                        for e, ai in self.uint(d).items():
                            out.setdefault(e, TMajor(major, ai))
                out.setdefault(k, TMajor(None, None))
            return out

        return self.m("type2", go, i)

    def group(self, i: int) -> dict:
        def go(i):
            out = {}
            frontier = {e: [c] for e, c in self.grpchoice(i).items()}
            seen = set(frontier)
            while frontier:
                nxt = {}
                for p, seqs in frontier.items():
                    out.setdefault(p, GChoice(tuple(seqs)))
                    d = self.lit(self.S(p), "//")
                    if d is None:
                        continue
                    for e, c in self.grpchoice(self.S(d)).items():
                        if e not in seen:
                            seen.add(e)
                            nxt[e] = seqs + [c]
                frontier = nxt
            return out

        return self.m("group", go, i)

    def grpchoice(self, i: int) -> dict:
        def go(i):
            out = {i: ()}
            frontier = {i: ()}
            while frontier:
                nxt = {}
                for p, entries in frontier.items():
                    for e, ent in self.grpent(p).items():
                        # optcom = S ["," S]
                        k = self.S(e)
                        ends = [k]
                        c = self.lit(k, ",")
                        if c is not None:
                            ends.append(self.S(c))
                        for e2 in ends:
                            if e2 not in out:
                                out[e2] = entries + (ent,)
                                nxt[e2] = entries + (ent,)
                frontier = nxt
            return out

        return self.m("grpchoice", go, i)

    def occur(self, i: int) -> dict:
        out = {}
        for e, lo in list(self.uint(i).items()) + [(i, None)]:
            st = self.lit(e, "*")
            if st is None:
                continue
            for e2, hi in list(self.uint(st).items()) + [(st, None)]:
                out.setdefault(e2, (lo or 0, hi))
        if self.lit(i, "+") is not None:
            out.setdefault(i + 1, (1, None))
        if self.lit(i, "?") is not None:
            out.setdefault(i + 1, (0, 1))
        return out

    def grpent(self, i: int) -> dict:
        def go(i):
            out = {}
            starts = [(self.S(e), occ) for e, occ in self.occur(i).items()] + [(i, (1, 1))]
            for k, (lo, hi) in starts:
                # [occur S] [memberkey S] type
                keyed = [(self.S(e), key) for e, key in self.memberkey(k).items()] + [(k, None)]
                for k2, key in keyed:
                    for e, t in self.type(k2).items():
                        out.setdefault(e, GEntry(lo, hi, key, t))
                # [occur S] groupname [genericarg]
                for e, r in self.name_with_args(
                    k, lambda n, a, lo=lo, hi=hi: GRef(lo, hi, n, a)
                ).items():
                    out.setdefault(e, r)
                # [occur S] "(" S group S ")"
                for e, g in self.enclosed(k, "(", ")", self.group).items():
                    out.setdefault(e, GParen(lo, hi, g))
            return out

        return self.m("grpent", go, i)

    def memberkey(self, i: int) -> dict:
        def go(i):
            out = {}
            for e, t in self.type1(i).items():
                k = self.S(e)
                ways = [(k, False)]
                caret = self.lit(k, "^")
                if caret is not None:
                    ways.append((self.S(caret), True))
                for k2, cut in ways:
                    a = self.lit(k2, "=>")
                    if a is not None:
                        out.setdefault(a, ("type", t, cut))
            for e in self.id_ends(i):
                c = self.lit(self.S(e), ":")
                if c is not None:
                    out.setdefault(c, ("bare", self.s[i:e]))
            for e, v in self.value(i).items():
                c = self.lit(self.S(e), ":")
                if c is not None:
                    out.setdefault(c, ("value", v))
            return out

        return self.m("memberkey", go, i)


def _bytes_value(prefix: str, body: str):
    if prefix == "h":
        digits = re.sub(r"[ \n]|;[^\n]*", "", body)
        if len(digits) % 2 or not re.fullmatch(r"[0-9A-Fa-f]*", digits):
            return Invalid("h'' holds pairs of hex digits (RFC 8610 §G.2)")
        return bytes.fromhex(digits)
    if prefix == "b64":
        import base64
        import binascii

        try:
            return base64.b64decode(body + "=" * (-len(body) % 4), altchars=b"-_", validate=True)
        except (ValueError, binascii.Error):
            return Invalid("b64'' does not hold base64url (RFC 8610 §G.2)")
    return body.encode("utf-8")


def parse(text: str) -> list:
    """The rules a CDDL text writes; `CddlError` otherwise."""
    if not isinstance(text, str):
        raise CddlError("CDDL is text")
    try:
        return _Parser(text).cddl()
    except RecursionError:
        raise CddlError("the CDDL nests too deeply") from None


# --- the prelude (RFC 8610 Appendix D) -----------------------------------------------------------

PRELUDE = """
any = #
uint = #0
nint = #1
int = uint / nint
bstr = #2
bytes = bstr
tstr = #3
text = tstr
tdate = #6.0(tstr)
time = #6.1(number)
number = int / float
biguint = #6.2(bstr)
bignint = #6.3(bstr)
bigint = biguint / bignint
integer = int / bigint
unsigned = uint / biguint
decfrac = #6.4([e10: int, m: integer])
bigfloat = #6.5([e2: int, m: integer])
eb64url = #6.21(any)
eb64legacy = #6.22(any)
eb16 = #6.23(any)
encoded-cbor = #6.24(bstr)
uri = #6.32(tstr)
b64url = #6.33(tstr)
b64legacy = #6.34(tstr)
regexp = #6.35(tstr)
mime-message = #6.36(tstr)
cbor-any = #6.55799(any)
float16 = #7.25
float32 = #7.26
float64 = #7.27
float16-32 = float16 / float32
float32-64 = float32 / float64
float = float16-32 / float64
false = #7.20
true = #7.21
bool = false / true
nil = #7.22
null = nil
undefined = #7.23
"""

_CONTROLS = frozenset(
    {
        "size",
        "bits",
        "regexp",
        "cbor",
        "cborseq",
        "within",
        "and",
        "lt",
        "le",
        "gt",
        "ge",
        "eq",
        "ne",
        "default",
    }
)


# --- the schema and the validator ---------------------------------------------------------------


@dataclass
class Schema:
    """A CDDL text compiled: rules by name (type or group), `/=` and `//=` folded in, the
    prelude beneath the text's own rules, every control and reference checked."""

    types: dict = field(default_factory=dict)  # name -> (params, type)
    groups: dict = field(default_factory=dict)  # name -> (params, group)
    root: str | None = None

    def validate(self, item, rule: str | None = None) -> bool:
        name = rule or self.root
        if name is None:
            raise CddlError("no root rule")
        if name in self.types and self.types[name][0]:
            raise CddlError(f"{name} is generic: validate against a rule that gives its arguments")
        if name not in self.types:
            raise CddlError(f"{name} names no type rule")
        return _Match(self).type(TRef(name), item, {}, 0)


def compile_cddl(text: str) -> Schema:
    own = parse(text)
    prelude = parse(PRELUDE)
    s = Schema(root=own[0].name)
    own_names = {r.name for r in own}
    for r in prelude:
        if r.name not in own_names:
            _add(s, r)
    for r in own:
        _add(s, r)
    _check(s)
    return s


def _add(s: Schema, r: Rule) -> None:
    body = r.body
    if r.op == "=":
        if r.name in s.types or r.name in s.groups:
            raise CddlError(
                f"rule {r.name} is defined twice (RFC 8610 §3.1: extend it with /= or //=)"
            )
        if isinstance(body, tuple) and body[0] == "group":
            s.groups[r.name] = (r.params, GChoice(((body[1],),)))
        else:
            s.types[r.name] = (r.params, body)
        return
    if r.op == "/=":
        params, old = s.types.get(r.name, (r.params, None))
        if r.name in s.groups:
            raise CddlError(f"{r.name} is a group: extend it with //=")
        s.types[r.name] = (params, body if old is None else TChoice((old, body)))
        return
    params, old = s.groups.get(r.name, (r.params, None))
    if r.name in s.types:
        raise CddlError(f"{r.name} is a type: extend it with /=")
    seq = (body[1],)
    s.groups[r.name] = (params, GChoice((old.seqs if old else ()) + (seq,)))


def _check(s: Schema) -> None:
    def walk(node, params: frozenset):
        if isinstance(node, TValue) and isinstance(node.value, Invalid):
            raise CddlError(node.value.reason)
        if isinstance(node, TMajor) and node.major is not None and node.major > 7:
            raise CddlError(f"#{node.major}: major types are 0 to 7 (RFC 8610 §3.6)")
        if (
            isinstance(node, GEntry)
            and node.key
            and node.key[0] == "value"
            and isinstance(node.key[1], Invalid)
        ):
            raise CddlError(node.key[1].reason)
        if isinstance(node, TChoice):
            for t in node.items:
                walk(t, params)
        elif isinstance(node, TRange):
            walk(node.lo, params)
            walk(node.hi, params)
        elif isinstance(node, TControl):
            if node.op not in _CONTROLS:
                raise CddlError(
                    f"the control .{node.op} is not supported here (RFC 8610 §3.8; RFC 9165's are not)"
                )
            walk(node.target, params)
            walk(node.controller, params)
        elif isinstance(node, (TMap, TArray)):
            walk(node.group, params)
        elif isinstance(node, TRef):
            if (
                node.name not in params
                and node.name not in s.types
                and node.name not in s.groups
                and not node.name.startswith("$")
            ):
                raise CddlError(f"{node.name} is referenced and defined nowhere")
            for a in node.args:
                walk(a, params)
        elif isinstance(node, TUnwrap):
            if node.name not in s.types and node.name not in params:
                raise CddlError(f"~{node.name} unwraps an undefined type")
        elif isinstance(node, TEnum):
            walk(node.group, params)
        elif isinstance(node, TTag):
            walk(node.item, params)
        elif isinstance(node, GChoice):
            for seq in node.seqs:
                for e in seq:
                    walk(e, params)
        elif isinstance(node, GEntry):
            if node.key and node.key[0] == "type":
                walk(node.key[1], params)
            walk(node.type, params)
        elif isinstance(node, GRef):
            if (
                node.name not in s.groups
                and node.name not in params
                and not node.name.startswith("$$")
            ):
                raise CddlError(f"{node.name} is referenced as a group and defined as none")
        elif isinstance(node, GParen):
            walk(node.group, params)

    for name, (params, t) in s.types.items():
        walk(t, frozenset(params))
    for name, (params, g) in s.groups.items():
        walk(g, frozenset(params))


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


class _Match:
    def __init__(self, s: Schema):
        self.s = s

    def resolve(self, t, env):
        """A TRef to a generic parameter, replaced; others as they are."""
        while isinstance(t, TRef) and t.name in env and not t.args:
            t = env[t.name]
        return t

    def type(self, t, item, env: dict, depth: int) -> bool:
        if depth > MAX_DEPTH:
            raise CddlError(f"matching nests past {MAX_DEPTH}")
        t = self.resolve(t, env)
        if isinstance(t, TChoice):
            return any(self.type(x, item, env, depth + 1) for x in t.items)
        if isinstance(t, TValue):
            return _same(t.value, item)
        if isinstance(t, TRef):
            if t.name in self.s.types:
                params, body = self.s.types[t.name]
                inner = dict(env)
                inner.update(zip(params, (self.resolve(a, env) for a in t.args)))
                return self.type(body, item, inner, depth + 1)
            if t.name in self.s.groups:  # a group used as a type: no item is a group
                return False
            if t.name.startswith("$"):
                return False  # an unextended socket: the empty choice
            raise CddlError(f"{t.name} is undefined")
        if isinstance(t, TRange):
            lo, hi = self.value_of(t.lo, env), self.value_of(t.hi, env)
            if not (_number(item) and _number(lo) and _number(hi)):
                return False
            # an integer range holds integers and a float range floats: 0 and 0.0 are two
            # data items (RFC 8949 §2), and RFC 8610 §2.2.2.1 ranges never mix them
            if isinstance(item, float) != (isinstance(lo, float) or isinstance(hi, float)):
                return False
            return lo <= item <= hi if t.inclusive else lo <= item < hi
        if isinstance(t, TControl):
            return self.control(t, item, env, depth)
        if isinstance(t, TMap):
            if not isinstance(item, B.CborMap):
                return False
            return self.map(t.group, list(item.pairs), env, depth)
        if isinstance(t, TArray):
            if not isinstance(item, list):
                return False
            return len(item) in self.seq_ends(t.group, item, 0, env, depth)
        if isinstance(t, TUnwrap):
            params, body = self.s.types[t.name]
            inner = dict(env)
            inner.update(zip(params, t.args))
            body = self.resolve(body, inner)
            if isinstance(body, TMap):
                return isinstance(item, B.CborMap) and self.map(
                    body.group, list(item.pairs), inner, depth
                )
            if isinstance(body, TArray):
                return isinstance(item, list) and len(item) in self.seq_ends(
                    body.group, item, 0, inner, depth
                )
            if isinstance(body, TTag):
                return self.type(body.item, item, inner, depth + 1)
            raise CddlError(f"~{t.name} unwraps neither a map, an array nor a tag")
        if isinstance(t, TEnum):
            return any(
                self.type(v, item, env, depth + 1) for v in self.enum_values(t.group, env, depth)
            )
        if isinstance(t, TTag):
            if not isinstance(item, B.Tag) or (t.number is not None and item.number != t.number):
                # the prelude's bignums arrive decoded as ints
                if t.number in (2, 3) and isinstance(item, int) and not isinstance(item, bool):
                    return (item >= 1 << 64) if t.number == 2 else (item < -(1 << 64))
                return False
            return self.type(t.item, item.item, env, depth + 1)
        if isinstance(t, TMajor):
            return _major(t, item)
        raise CddlError(f"no matching rule for {type(t).__name__}")

    def value_of(self, t, env):
        t = self.resolve(t, env)
        while isinstance(t, TRef) and t.name in self.s.types:
            t = self.s.types[t.name][1]
        if isinstance(t, TValue):
            return t.value
        raise CddlError("a range bound is a value, or a name of one")

    def enum_values(self, g, env, depth):
        if isinstance(g, GRef):
            g = self.s.groups[g.name][1]
        out = []
        for seq in g.seqs:
            for e in seq:
                e = self.as_group_ref(e)
                if isinstance(e, GEntry):
                    out.append(e.type)
                elif isinstance(e, GRef):
                    out.extend(self.enum_values(e, env, depth))
                elif isinstance(e, GParen):
                    out.extend(self.enum_values(e.group, env, depth))
        return out

    def control(self, t: TControl, item, env, depth) -> bool:
        op = t.op
        if op == "default":
            return self.type(t.target, item, env, depth + 1)
        if op in ("within", "and"):
            return self.type(t.target, item, env, depth + 1) and self.type(
                t.controller, item, env, depth + 1
            )
        if not self.type(t.target, item, env, depth + 1):
            return False
        if op == "size":
            if isinstance(item, (bytes, str)):
                n = len(item if isinstance(item, bytes) else item.encode("utf-8"))
                return self.type(t.controller, n, env, depth + 1)
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                c = self.resolve(t.controller, env)
                size = self.value_of(c, env) if not isinstance(c, TRange) else None
                if size is not None:
                    return item < 256**size
                return False
            return False
        if op == "bits":
            positions = [
                i
                for i in range(
                    max(item.bit_length() if isinstance(item, int) else len(item) * 8, 0)
                )
                if (
                    item >> i & 1
                    if isinstance(item, int)
                    else item[len(item) - 1 - i // 8] >> (i % 8) & 1
                )
            ]
            return all(self.type(t.controller, p, env, depth + 1) for p in positions)
        if op == "regexp":
            pattern = self.value_of(t.controller, env)
            return (
                isinstance(item, str)
                and isinstance(pattern, str)
                and re.fullmatch(pattern, item) is not None
            )
        if op in ("cbor", "cborseq"):
            if not isinstance(item, bytes):
                return False
            try:
                inner = B.decode(item) if op == "cbor" else _seq(item)
            except B.CborError:
                return False
            if op == "cbor":
                return self.type(t.controller, inner, env, depth + 1)
            return self.type(t.controller, inner, env, depth + 1)
        if op in ("lt", "le", "gt", "ge", "eq", "ne"):
            v = self.value_of(t.controller, env)
            if op in ("eq", "ne"):
                return _same(item, v) == (op == "eq")
            if not (_number(item) and _number(v)):
                return False
            return {"lt": item < v, "le": item <= v, "gt": item > v, "ge": item >= v}[op]
        raise CddlError(f"the control .{op} is not supported")

    # -- groups against arrays: every end position reachable, backtracking over occurrences -----

    def seq_ends(self, g, items: list, i: int, env, depth) -> set:
        if depth > MAX_DEPTH:
            raise CddlError(f"matching nests past {MAX_DEPTH}")
        ends: set = set()
        for seq in g.seqs:
            ends |= self.entries_ends(seq, 0, items, i, env, depth)
        return ends

    def entries_ends(self, seq, k: int, items, i: int, env, depth) -> set:
        if k == len(seq):
            return {i}
        out: set = set()
        for j in self.entry_ends(seq[k], items, i, env, depth):
            out |= self.entries_ends(seq, k + 1, items, j, env, depth)
        return out

    def entry_ends(self, e, items, i: int, env, depth) -> set:
        """Every position an entry can end at, matched between its occurrence's bounds from
        `i`. Past the minimum only new positions are explored, so an unbounded occurrence of
        an entry that can match nothing terminates."""
        lo, hi = e.lo, e.hi
        out = {i} if lo == 0 else set()
        frontier = {i}
        seen: set = set(out)
        count = 0
        while frontier and (hi is None or count < hi):
            count += 1
            nxt: set = set()
            for p in frontier:
                nxt |= self.one_ends(e, items, p, env, depth)
            if count >= lo:
                fresh = nxt - seen
                out |= nxt
                seen |= nxt
                frontier = fresh
            else:
                frontier = nxt
        return out

    def as_group_ref(self, e):
        """A keyless entry naming a group is that group's entries (RFC 8610's "preempted by
        above": the parser cannot tell, the rule table can); a keyless `~name` is the entries of
        the map or array it unwraps (§3.7), spliced into the enclosing group."""
        if (
            isinstance(e, GEntry)
            and e.key is None
            and isinstance(e.type, TRef)
            and e.type.name in self.s.groups
        ):
            return GRef(e.lo, e.hi, e.type.name, e.type.args)
        if isinstance(e, GEntry) and e.key is None and isinstance(e.type, TUnwrap):
            params, body = self.s.types[e.type.name]
            if params:
                raise CddlError(
                    f"~{e.type.name}: unwrapping a generic rule inside a group is not supported"
                )
            if isinstance(body, (TMap, TArray)):
                return GParen(e.lo, e.hi, body.group)
        return e

    def one_ends(self, e, items, i: int, env, depth) -> set:
        e = self.as_group_ref(e)
        if isinstance(e, GEntry):
            return (
                {i + 1} if i < len(items) and self.type(e.type, items[i], env, depth + 1) else set()
            )
        if isinstance(e, GRef):
            params, g = self.s.groups[e.name]
            inner = dict(env)
            inner.update(zip(params, e.args))
            return self.seq_ends(g, items, i, inner, depth + 1)
        return self.seq_ends(e.group, items, i, env, depth + 1)

    # -- groups against maps -------------------------------------------------------------------

    def map(self, g, pairs: list, env, depth) -> bool:
        return any(self.map_seq(seq, 0, pairs, env, depth) for seq in g.seqs)

    def map_seq(self, seq, k: int, pairs: list, env, depth) -> bool:
        if k == len(seq):
            return not pairs
        e = self.as_group_ref(seq[k])
        if isinstance(e, (GRef, GParen)):
            g = self.s.groups[e.name][1] if isinstance(e, GRef) else e.group
            inner = dict(env)
            if isinstance(e, GRef):
                inner.update(zip(self.s.groups[e.name][0], e.args))
            # inline the referenced group's sequences, repeated per the occurrence (bounded)
            lo, hi = e.lo, e.hi
            for seq2 in g.seqs:
                for n in range(lo, (hi if hi is not None else lo + len(pairs)) + 1):
                    if self.map_seq(
                        tuple(seq2) * n + tuple(seq[k + 1 :]), 0, pairs, inner, depth + 1
                    ):
                        return True
            return False
        matched, rest, cut_hit = [], [], False
        for kv in pairs:
            if (
                (e.hi is None or len(matched) < e.hi)
                and self.key_matches(e, kv[0], env, depth)
                and self.type(e.type, kv[1], env, depth + 1)
            ):
                matched.append(kv)
            else:
                if (
                    e.key
                    and e.key[0] == "type"
                    and e.key[2]
                    and self.key_matches(e, kv[0], env, depth)
                ):
                    cut_hit = True
                rest.append(kv)
        if cut_hit or len(matched) < e.lo:
            return False
        return self.map_seq(seq, k + 1, rest, env, depth)

    def key_matches(self, e: GEntry, key, env, depth) -> bool:
        if e.key is None:
            return False
        kind = e.key[0]
        if kind == "bare":
            return key == e.key[1] and isinstance(key, str)
        if kind == "value":
            return _same(e.key[1], key)
        return self.type(e.key[1], key, env, depth + 1)


def _seq(data: bytes):
    out = []
    i = 0
    while i < len(data):
        for j in range(i + 1, len(data) + 1):
            try:
                out.append(B.decode(data[i:j]))
                i = j
                break
            except B.CborError:
                continue
        else:
            raise B.CborError("not a CBOR sequence")
    return out


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if type(a) is not type(b) and not (_number(a) and _number(b)):
        return False
    if isinstance(a, float) != isinstance(b, float):
        return False
    return a == b


def _major(t: TMajor, item) -> bool:
    if t.major is None:
        return True
    m = t.major
    if m == 0:
        return (
            isinstance(item, int)
            and not isinstance(item, bool)
            and 0 <= item < 1 << 64
            and (t.ai is None or item == t.ai)
        )
    if m == 1:
        return (
            isinstance(item, int)
            and not isinstance(item, bool)
            and -(1 << 64) <= item < 0
            and (t.ai is None or -1 - item == t.ai)
        )
    if m == 2:
        return isinstance(item, bytes)
    if m == 3:
        return isinstance(item, str)
    if m == 4:
        return isinstance(item, list)
    if m == 5:
        return isinstance(item, B.CborMap)
    if m == 6:
        return isinstance(item, B.Tag) and (t.ai is None or item.number == t.ai)
    # major 7
    if t.ai is None:
        return isinstance(item, (bool, float, B.Simple)) or item is None or item is B.UNDEFINED
    if t.ai in (25, 26, 27):
        return isinstance(item, float) and _float_width(item) <= {25: 2, 26: 4, 27: 8}[t.ai]
    if t.ai == 20:
        return item is False
    if t.ai == 21:
        return item is True
    if t.ai == 22:
        return item is None
    if t.ai == 23:
        return item is B.UNDEFINED
    return isinstance(item, B.Simple) and item.value == t.ai


def _float_width(x: float) -> int:
    head = B.encode(x)
    return len(head) - 1


__all__ = ["CddlError", "Invalid", "PRELUDE", "Schema", "compile_cddl", "parse"]
