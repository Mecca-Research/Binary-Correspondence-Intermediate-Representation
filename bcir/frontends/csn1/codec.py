"""IF-13: the CSN.1 reference codec -- a description's received set decoded, its sent set encoded.

A CSN.1 description denotes sets of bit strings (TS 24.007 Annex B), two of them where spare parts
occur: the set a receiver accepts and the set a sender emits (rules B7 and B8). This module reads
the first and writes the second, from the syntax tree `notation` builds, over a `Grammar` that
resolves every reference.

Decoding is membership: a message decodes when the whole bit string is a member of the received
set, and the value is the labelled parts (rule A1) in the order they occur -- a list of `Entry`,
each a label and either its bits or, when its description holds labels of its own, the entries
inside it. A reference without a label contributes its parts to the enclosing list. Where the
received set admits a string in more than one way, Annex B lets any match be chosen; this decoder
takes the first in the description's order, with an indefinite exponent ("**", "(*)") taking as
many repetitions as can be taken -- and an error branch ("A ! B": B is received, labelled for error
handling) or a part received but never sent ("0 bit** = < no string >", a receiver's compatibility
with earlier releases) only when no parse without them exists, so a wrong turn early in a message is
never absorbed by an error branch late in it, and a message a current sender could send reads as
that sender sent it. The search is bounded (`STEPS`): a description that needs more is
refused, never answered late.

Encoding is the inverse over the sent set: the first string of the sent set whose labelled parts
are the given entries, in order, and every one of them used. A spare bit is sent as 0, "L" and "H"
as the padding pattern's bit at their position and its other value, "< spare padding >" fills to
the message length, an error branch ("! ...") and a part sent as "< no string >" are never sent,
and a "//" group is sent whole or, where only '0' would fall past the message's end, cut there.

The padding pattern of TS 44.060 is octet 00101011 repeated from an octet boundary; a codec can be
given another. Positions count from the start of the message, which `offset` places within its
octet-aligned block.

Three constructions of TS 44.060 behave as that specification says: "A & B" reads B over exactly
the bits A spans; "{ ... } //" may be cut by the end of the message, bits '0' assumed past it; and
"val(name)" is the value, as an unsigned binary number, of the last part labelled `name` before it.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from .notation import (
    AnyBit,
    BinOp,
    Bits,
    Choice,
    Concat,
    Csn1Error,
    Definition,
    Equals,
    Errors,
    Exclude,
    Label,
    Null,
    Num,
    Pad,
    Ref,
    Repeat,
    Send,
    Truncated,
    Val,
    Within,
    norm,
)

#: TS 44.060 clause 11: "a repetition of octet '00101011', starting on an octet boundary".
PATTERN_44060 = "00101011"

#: The most steps one decode or encode may take.
STEPS = 2_000_000

#: Annex B's predefined sets (B.1.3), the spare parts (B7, B8) and the empty set TS 44.060 uses.
BUILTINS = (
    "null",
    "bit",
    "octet",
    "half octet",
    "spare bit",
    "spare bits",
    "spare half octet",
    "spare L",
    "spare padding",
    "bit string",
    "octet string",
    "no string",
)
_BUILTIN = {norm(n) for n in BUILTINS}


@dataclass(frozen=True)
class Entry:
    """A labelled part: its label, and its bits (a str of '0' and '1') or the entries inside it."""

    name: str
    value: object

    def bits(self) -> str:
        if not isinstance(self.value, str):
            raise Csn1Error(f"{self.name} holds labelled parts, not bits")
        return self.value

    def int(self) -> int:
        b = self.bits()
        return int(b, 2) if b else 0


#: Marks, in the parts found so far, that an error branch was taken (never a part of the result).
_ERR = Entry("!", "")


def as_dict(entries) -> dict:
    """The entries as a dict, for reading: a label that occurs more than once becomes a list."""
    out: dict = {}
    for e in entries:
        v = e.value if isinstance(e.value, str) else as_dict(e.value)
        if e.name in out:
            if not isinstance(out[e.name], list) or not getattr(out[e.name], "_repeated", False):
                out[e.name] = _Many([out[e.name]])
            out[e.name].append(v)
        else:
            out[e.name] = v
    return {k: (list(v) if isinstance(v, _Many) else v) for k, v in out.items()}


class _Many(list):
    _repeated = True


class Grammar:
    """Definitions and how a reference resolves: first in the reference's own scope (the block it
    was read from); then in the nearest block of its own clause that defines it, the blocks after
    it before the blocks before it (a clause may print one description over two blocks, or two
    descriptions of one name, each beside the definition that uses it); then among the other
    definitions of its own source (its specification); then among every definition. Past its
    clause a name must have one description, so a name a specification defines twice, differently,
    resolves only within a clause that defines it, and a name two specifications define differently
    only within each of them."""

    def __init__(self, scopes, sources=None, clauses=None):
        """`scopes`: an iterable of lists of `Definition`, one list per block, in document order;
        `sources`: the source each scope was read from (one source for all when omitted); `clauses`:
        the clause each scope stands under (each scope its own clause when omitted)."""
        scopes = [list(s) for s in scopes]
        sources = list(sources) if sources is not None else [""] * len(scopes)
        clauses = list(clauses) if clauses is not None else [None] * len(scopes)
        if len(sources) != len(scopes) or len(clauses) != len(scopes):
            raise ValueError("one source and one clause per scope")
        self.scopes: list[dict] = []
        self.sources = sources
        self.clauses = clauses
        self.by_source: dict[str, dict[str, set]] = {}
        self.everywhere: dict[str, set] = {}
        self.home: dict[int, int] = {}  # id(body) -> its scope
        for k, defs in enumerate(scopes):
            local: dict = {}
            mine = self.by_source.setdefault(sources[k], {})
            for d in defs:
                key = norm(d.name)
                local.setdefault(key, d.body)  # a scope that defines a name twice keeps the first
                mine.setdefault(key, set()).add(d.body)
                self.everywhere.setdefault(key, set()).add(d.body)
                self.home.setdefault(id(d.body), k)
            self.scopes.append(local)
        self._labelled: dict = {}

    def names(self) -> set:
        return set(self.everywhere)

    def lookup(self, name: str, scope: int | None):
        key = norm(name)
        if scope is not None and 0 <= scope < len(self.scopes):
            if key in self.scopes[scope]:
                body = self.scopes[scope][key]
                return body, self.home[id(body)]
            near = self._clause(key, scope)
            if near is not None:
                body = self.scopes[near][key]
                return body, near
            found = self.by_source.get(self.sources[scope], {}).get(key)
            if found:
                return self._one(name, found)
        found = self.everywhere.get(key)
        if not found:
            return None, None
        return self._one(name, found)

    def _clause(self, key: str, scope: int):
        clause, source = self.clauses[scope], self.sources[scope]
        if clause is None:
            return None
        same = [
            k
            for k in range(len(self.scopes))
            if k != scope
            and self.clauses[k] == clause
            and self.sources[k] == source
            and key in self.scopes[k]
        ]
        after = [k for k in same if k > scope]
        before = [k for k in same if k < scope]
        if after:
            return min(after)
        return max(before) if before else None

    def _one(self, name, found):
        if len(found) > 1:
            raise Csn1Error(
                f"< {name} > has {len(found)} different descriptions and none in this scope"
            )
        body = next(iter(found))
        return body, self.home[id(body)]

    def definition(self, name: str, scope: int | None = None):
        body, home = self.lookup(name, scope)
        if body is None:
            raise Csn1Error(f"no definition of < {name} >")
        return body, home

    def scope_of(self, name: str, source: str | None = None):
        """The scope a top-level name is decoded in: the one block that defines it (in `source`)."""
        key = norm(name)
        hits = [
            k
            for k, local in enumerate(self.scopes)
            if key in local and (source is None or self.sources[k] == source)
        ]
        if not hits:
            raise Csn1Error(f"no definition of < {name} >")
        bodies = {id(self.scopes[k][key]) for k in hits}
        if len({self.scopes[k][key] for k in hits}) > 1 and len(bodies) > 1:
            raise Csn1Error(f"< {name} > has {len(hits)} different descriptions; name the scope")
        return hits[0]

    def unresolved(self, name: str, scope: int | None = None) -> dict:
        """Every reference reachable from `< name >` that resolves to nothing, and every "val(X)" no
        part labelled X can answer, with why."""
        out: dict = {}
        seen: set = set()
        labels: set = set()
        vals: set = set()
        work = [(Ref(name), scope)]
        while work:
            node, sc = work.pop()
            if (id(node), sc) in seen:
                continue
            seen.add((id(node), sc))
            t = type(node)
            if t is Label:
                labels.add(norm(node.name))
            if t is Repeat and node.count is not None:
                vals.update(_vals(node.count))
            if t is Ref:
                try:
                    b, h = self.lookup(node.name, sc)
                except Csn1Error as exc:
                    out.setdefault(node.name, str(exc))
                    continue
                if b is None:
                    if norm(node.name) not in _BUILTIN:
                        out.setdefault(node.name, "no definition")
                    continue
                work.append((b, h))
                continue
            work.extend((child, sc) for child in _children(node))
        for v in sorted(vals - labels):
            out.setdefault(f"val({v})", f"no part labelled {v}")
        return out

    # -- static properties -------------------------------------------------------------------

    def labelled(self, node, scope, seen=None) -> bool:
        """Whether a description can yield a labelled part (so a label around it holds entries)."""
        key = (id(node), scope)
        if key in self._labelled:
            return self._labelled[key]
        seen = seen or set()
        if key in seen:
            return False
        seen.add(key)
        t = type(node)
        if t is Label:
            out = True
        elif t is Ref:
            if norm(node.name) in _BUILTIN and self.lookup(node.name, scope)[0] is None:
                out = False
            else:
                try:
                    body, home = self.lookup(node.name, scope)
                except Csn1Error:
                    body = None
                out = body is not None and self.labelled(body, home, seen)
        elif t in (Concat,):
            out = any(self.labelled(i, scope, seen) for i in node.items)
        elif t is Choice:
            out = any(self.labelled(a, scope, seen) for a in node.alts)
        elif t is Errors:
            out = self.labelled(node.body, scope, seen) or any(
                self.labelled(b, scope, seen) for b in node.branches
            )
        elif t is Send:
            out = self.labelled(node.received, scope, seen)
        elif t is Within:
            out = self.labelled(node.span, scope, seen) or self.labelled(node.body, scope, seen)
        elif t in (Exclude, Repeat, Equals, Truncated):
            out = self.labelled(node.body, scope, seen)
        else:
            out = False
        self._labelled[key] = out
        return out

    def first(self, node, scope, seen=None) -> tuple[frozenset, bool]:
        """The labels a description's sent strings can start with, and whether it can send none."""
        seen = seen or set()
        key = (id(node), scope)
        if key in seen:
            return frozenset(), True
        seen = seen | {key}
        t = type(node)
        if t is Label:
            return frozenset({norm(node.name)}), False
        if t is Ref:
            try:
                body, home = self.lookup(node.name, scope)
            except Csn1Error:
                return frozenset(), True
            return self.first(body, home, seen) if body is not None else (frozenset(), True)
        if t is Concat:
            acc: set = set()
            for item in node.items:
                f, empty = self.first(item, scope, seen)
                acc |= f
                if not empty:
                    return frozenset(acc), False
            return frozenset(acc), True
        if t is Choice:
            acc, empty = set(), False
            for a in node.alts:
                f, e = self.first(a, scope, seen)
                acc |= f
                empty = empty or e
            return frozenset(acc), empty
        if t is Errors:
            return self.first(node.body, scope, seen)
        if t is Send:
            return self.first(node.sent, scope, seen)
        if t is Within:
            return self.first(node.body, scope, seen)
        if t is Repeat:
            f, e = self.first(node.body, scope, seen)
            return f, True if node.count is None else e
        if t in (Exclude, Equals, Truncated):
            return self.first(node.body, scope, seen)
        return frozenset(), True

    def sendable(self, node, scope, seen=None) -> bool:
        """Whether a description's sent set holds a string at all (an error branch or "= < no
        string >" everywhere in it makes it empty)."""
        seen = seen or set()
        key = (id(node), scope)
        if key in seen:
            return True
        seen = seen | {key}
        t = type(node)
        if t is Ref:
            if norm(node.name) == "no string" and self.lookup(node.name, scope)[0] is None:
                return False
            try:
                body, home = self.lookup(node.name, scope)
            except Csn1Error:
                return False
            return True if body is None else self.sendable(body, home, seen)
        if t is Concat:
            return all(self.sendable(i, scope, seen) for i in node.items)
        if t is Choice:
            return any(self.sendable(a, scope, seen) for a in node.alts)
        if t is Errors:
            return self.sendable(node.body, scope, seen)
        if t is Send:
            return self.sendable(node.sent, scope, seen)
        if t is Label:
            return self.sendable(node.body, scope, seen)
        if t is Within:
            return self.sendable(node.body, scope, seen)
        if t is Repeat:
            return node.count is None or self.sendable(node.body, scope, seen)
        if t in (Exclude, Equals, Truncated):
            return self.sendable(node.body, scope, seen)
        return True


def _vals(expr) -> set:
    t = type(expr)
    if t is Val:
        return {norm(expr.name)}
    if t is BinOp:
        return _vals(expr.left) | _vals(expr.right)
    return set()


def _children(node):
    t = type(node)
    if t is Concat:
        return node.items
    if t is Choice:
        return node.alts
    if t is Errors:
        return (node.body, *node.branches)
    if t is Send:
        return (node.received, node.sent)
    if t is Within:
        return (node.span, node.body)
    if t is Exclude:
        return (node.body, node.excluded)
    if t in (Label, Repeat, Equals, Truncated):
        return (node.body,)
    return ()


def grammar_of(definitions) -> Grammar:
    """A grammar of one scope (definitions read from one text)."""
    return Grammar([list(definitions)])


# --- the environment: the labelled parts so far ---------------------------------------------------


class _Cell:
    """One link of the persistent list of parts: an entry, or (entry None) the start of a label's
    own parts. `at` is where the entry's bits start, for the sender's lengths."""

    __slots__ = ("entry", "prev", "at")

    def __init__(self, entry, prev, at=-1):
        self.entry = entry
        self.prev = prev
        self.at = at


def _inner(env, mark) -> tuple:
    out = []
    while env is not mark:
        if env.entry is not None:
            out.append(env.entry)
        env = env.prev
    out.reverse()
    return tuple(out)


def _erred(env, mark) -> bool:
    while env is not mark:
        if env.entry is _ERR:
            return True
        env = env.prev
    return False


def _lookup(env, name: str):
    """The last part labelled `name` before here, looking out through enclosing labels, and then
    into the parts earlier labels hold."""
    key = norm(name)
    cell = env
    held = []
    while cell is not None:
        e = cell.entry
        if e is not None:
            if norm(e.name) == key:
                return e, cell
            if not isinstance(e.value, str):
                held.append(e)
        cell = cell.prev
    for e in held:  # the nearest first
        found = _find(e.value, key)
        if found is not None:
            return found, None
    return None, None


def _find(entries, key):
    for e in reversed(entries):
        if norm(e.name) == key:
            return e
        if not isinstance(e.value, str):
            got = _find(e.value, key)
            if got is not None:
                return got
    return None


def _count(expr, env) -> int:
    t = type(expr)
    if t is Num:
        return expr.value
    if t is Val:
        e, _ = _lookup(env, expr.name)
        if e is None:
            raise Csn1Error(f"val({expr.name}): no part labelled {expr.name} before it")
        return e.int()
    if t is BinOp:
        a, b = _count(expr.left, env), _count(expr.right, env)
        if expr.op == "+":
            return a + b
        if expr.op == "-":
            return a - b
        if expr.op == "*":
            return a * b
        if b == 0:
            raise Csn1Error("an exponent divides by zero")
        return a // b
    raise Csn1Error(f"no count: {expr!r}")


class _Frame:
    """The bits a description is read over: `end` the end of the message or of an "&" span; past
    it, a "//" group reads '0' up to `limit`."""

    __slots__ = ("bits", "end", "limit")

    def __init__(self, bits: str, end: int, limit: int | None = None):
        self.bits = bits
        self.end = end
        self.limit = end if limit is None else limit

    def read(self, pos: int, n: int):
        if pos + n <= self.end:
            return self.bits[pos : pos + n]
        if pos + n <= self.limit:
            have = self.bits[pos : self.end] if pos < self.end else ""
            return have + "0" * (n - len(have))
        return None


# --- the codec -----------------------------------------------------------------------------------


def _one_message(entry):
    """An entry of the codec, which reads or writes one message. A definition that stands within itself, as a list is often
    written, takes stack for each time, and a message can have it as often as it has bits: past the stack that there is
    (some 150 times), it is refused by name."""

    @functools.wraps(entry)
    def run(self, name, *args, **kw):
        try:
            return entry(self, name, *args, **kw)
        except RecursionError:
            raise Csn1Error(
                f"over the bound of nesting: < {name} > has definitions within definitions, too deep to follow"
            ) from None

    return run


class Codec:
    """Decode and encode over a `Grammar`."""

    def __init__(self, grammar: Grammar, pattern: str = PATTERN_44060, steps: int = STEPS):
        if not pattern or any(c not in "01" for c in pattern):
            raise ValueError("a padding pattern is a string of '0' and '1'")
        self.g = grammar
        self.pattern = pattern
        self.limit = steps
        self.steps = 0
        self.offset = 0
        self.errors = True  # whether decoding may take an error branch, or a part never sent
        self.erroneous = False  # whether the last decode took an error branch
        self.compatible = (
            False  # whether it read a part received but never sent (an earlier release's)
        )

    def _tick(self):
        self.steps += 1
        if self.steps > self.limit:
            raise Csn1Error(f"over the {self.limit}-step bound: the description is too ambiguous")

    def _pad(self, pos: int) -> str:
        return self.pattern[(pos + self.offset) % len(self.pattern)]

    # -- decoding ---------------------------------------------------------------------------

    @_one_message
    def decode(
        self, name: str, bits: str, scope: int | None = None, offset: int = 0
    ) -> list[Entry]:
        """The labelled parts of `bits` as a member of the received set of `< name >`. After it,
        `erroneous` says whether the parse took an error branch (the message is received, and
        erroneous), and `compatible` whether, without one, it read a part a current sender never
        sends (a message of an earlier release)."""
        if any(c not in "01" for c in bits):
            raise ValueError("bits are a string of '0' and '1'")
        body, home = self.g.definition(name, scope)
        self.steps, self.offset = 0, offset
        frame = _Frame(bits, len(bits))
        for errors in (False, True):  # a parse of the sent set's structure, if the string has one
            self.errors = errors
            for pos, env in self._dec(body, home, 0, None, frame):
                if pos == len(bits):
                    found = _inner(env, None)
                    self.erroneous = _ERR in found
                    self.compatible = errors and not self.erroneous
                    return [x for x in found if x is not _ERR]
        raise Csn1Error(f"not a member of the received set of < {name} >")

    def accepts(self, name: str, bits: str, scope: int | None = None, offset: int = 0) -> bool:
        try:
            self.decode(name, bits, scope, offset)
            return True
        except Csn1Error as exc:
            if "bound" in str(exc) or "no definition" in str(exc) or "descriptions" in str(exc):
                raise
            return False

    def _dec(self, node, scope, pos, env, fr):
        self._tick()
        t = type(node)
        if t is Bits:
            if fr.read(pos, len(node.value)) == node.value:
                yield pos + len(node.value), env
        elif t is Pad:
            b = fr.read(pos, 1)
            want = self._pad(pos)
            if node.which == "H":
                want = "1" if want == "0" else "0"
            if b == want:
                yield pos + 1, env
        elif t is Null:
            yield pos, env
        elif t is AnyBit:
            if fr.read(pos, node.width) is not None:
                yield pos + node.width, env
        elif t is Ref:
            yield from self._dec_ref(node, scope, pos, env, fr)
        elif t is Label:
            mark = _Cell(None, env)
            holds = self.g.labelled(node.body, scope)
            for p, e in self._dec(node.body, scope, pos, mark, fr):
                if holds:
                    value = tuple(x for x in _inner(e, mark) if x is not _ERR)
                else:
                    value = fr.read(pos, p - pos)
                cell = _Cell(Entry(node.name, value), env, pos)
                yield p, (_Cell(_ERR, cell) if _erred(e, mark) else cell)
        elif t is Concat:
            yield from self._dec_seq(node.items, 0, scope, pos, env, fr)
        elif t is Choice:
            for alt in node.alts:
                yield from self._dec(alt, scope, pos, env, fr)
        elif t is Errors:
            yield from self._dec(node.body, scope, pos, env, fr)
            if self.errors:
                for branch in node.branches:
                    for p, e in self._dec(branch, scope, pos, env, fr):
                        yield p, _Cell(_ERR, e)
        elif t is Send:
            if self.errors or self.g.sendable(node.sent, scope):
                yield from self._dec(node.received, scope, pos, env, fr)
        elif t is Within:
            for p, e in self._dec(node.span, scope, pos, env, fr):
                inner = _Frame(fr.bits, p)
                for q, e2 in self._dec(node.body, scope, pos, e, inner):
                    if q == p:
                        yield p, e2
        elif t is Exclude:
            for p, e in self._dec(node.body, scope, pos, env, fr):
                if not self._member(node.excluded, scope, pos, p, env, fr):
                    yield p, e
        elif t is Equals:
            for p, e in self._dec(node.body, scope, pos, env, fr):
                if fr.read(pos, p - pos) == node.value:
                    yield p, e
        elif t is Truncated:
            cut = _Frame(fr.bits, fr.end, fr.end + (1 << 16))
            for p, e in self._dec(node.body, scope, pos, env, cut):
                yield min(p, fr.end), e
        elif t is Repeat:
            yield from self._dec_repeat(node, scope, pos, env, fr)
        else:
            raise Csn1Error(f"no reading of {type(node).__name__}")

    def _dec_seq(self, items, i, scope, pos, env, fr):
        if i == len(items):
            yield pos, env
            return
        for p, e in self._dec(items[i], scope, pos, env, fr):
            yield from self._dec_seq(items, i + 1, scope, p, e, fr)

    def _member(self, node, scope, start, end, env, fr) -> bool:
        inner = _Frame(fr.bits, end)
        return any(p == end for p, _ in self._dec(node, scope, start, env, inner))

    def _dec_ref(self, node, scope, pos, env, fr):
        body, home = self.g.lookup(node.name, scope)
        if body is not None:
            yield from self._dec(body, home, pos, env, fr)
            return
        key = norm(node.name)
        if key == "null":
            yield pos, env
        elif key in ("bit", "spare bit", "spare l"):
            if fr.read(pos, 1) is not None:
                yield pos + 1, env
        elif key == "octet":
            if fr.read(pos, 8) is not None:
                yield pos + 8, env
        elif key in ("half octet", "spare half octet"):
            if fr.read(pos, 4) is not None:
                yield pos + 4, env
        elif key == "spare padding":  # one or more spare L: every bit to the end, received as any
            if pos < fr.end:
                yield fr.end, env
        elif key in ("spare bits", "bit string"):
            for p in range(fr.end, pos - 1, -1):
                yield p, env
        elif key == "octet string":
            for p in range(pos + 8 * ((fr.end - pos) // 8), pos - 1, -8):
                yield p, env
        elif key == "no string":
            return
        else:
            raise Csn1Error(f"no definition of < {node.name} >")

    def _dec_repeat(self, node, scope, pos, env, fr):
        body = node.body
        if node.count is None:
            lo, hi = 0, None
        else:
            n = _count(node.count, env)
            if n <= 0:  # rule A2: an exponent at or below zero is the null string
                yield pos, env
                return
            lo = hi = n
        width = self._fixed(body, scope)
        if width is not None:  # "bit (n)", "bit**", "octet**": no search
            if hi is not None:
                if fr.read(pos, width * hi) is not None:
                    yield pos + width * hi, env
                return
            top = (fr.end - pos) // width if fr.end >= pos else 0
            for k in range(top, -1, -1):
                yield pos + width * k, env
            return
        # a depth-first search over repetitions, kept on a stack: the most repetitions first
        stack = [(pos, env, 0, self._dec(body, scope, pos, env, fr))]
        while stack:
            p, e, k, it = stack[-1]
            got = next(it, None) if hi is None or k < hi else None
            if got is None:
                stack.pop()
                if k >= lo:
                    yield p, e
                continue
            q, e2 = got
            if q == p and hi is None:  # an indefinite exponent never repeats nothing
                continue
            if hi is None and q > fr.end:
                continue
            stack.append((q, e2, k + 1, self._dec(body, scope, q, e2, fr)))

    def _fixed(self, node, scope):
        """The width of a description that is one run of any bits and holds no label, or None."""
        if type(node) is AnyBit:
            return node.width
        if type(node) is Ref:
            key = norm(node.name)
            if self.g.lookup(node.name, scope)[0] is None and key in ("bit", "spare bit"):
                return 1
            if self.g.lookup(node.name, scope)[0] is None and key == "octet":
                return 8
        return None

    # -- encoding ---------------------------------------------------------------------------

    @_one_message
    def encode(
        self,
        name: str,
        entries,
        length: int | None = None,
        scope: int | None = None,
        offset: int = 0,
    ) -> str:
        """The first string of the sent set of `< name >` whose labelled parts are `entries`, in
        order, all of them used; `length` the message's length in bits where padding fills it."""
        body, home = self.g.definition(name, scope)
        self.steps, self.offset = 0, offset
        entries = tuple(entries)
        for out, k, _ in self._enc(body, home, "", 0, entries, None, length):
            if k == len(entries) and (length is None or len(out) == length):
                return out
        raise Csn1Error(f"no string of the sent set of < {name} > carries these parts")

    def _enc(self, node, scope, out, k, entries, env, target):
        """Yield (bits so far, entries used, environment) for each way to send `node`."""
        self._tick()
        t = type(node)
        if t is Bits:
            yield out + node.value, k, env
        elif t is Pad:
            b = self._pad(len(out))
            yield out + (b if node.which == "L" else ("1" if b == "0" else "0")), k, env
        elif t is Null:
            yield out, k, env
        elif t is AnyBit:
            yield out + "0" * node.width, k, env
        elif t is Ref:
            yield from self._enc_ref(node, scope, out, k, entries, env, target)
        elif t is Label:
            if k >= len(entries) or norm(entries[k].name) != norm(node.name):
                return
            entry = entries[k]
            if isinstance(entry.value, str):
                if self.g.labelled(node.body, scope) or not self.g.sendable(node.body, scope):
                    return
                if not self._carries(node.body, scope, entry.value, len(out), env):
                    return
                yield out + entry.value, k + 1, _Cell(entry, env, len(out))
                return
            if not self.g.labelled(node.body, scope):
                return
            mark = _Cell(None, env)
            inner = tuple(entry.value)
            for o, j, e in self._enc(node.body, scope, out, 0, inner, mark, target):
                if j == len(inner):
                    yield o, k + 1, _Cell(entry, env, len(out))
        elif t is Concat:
            yield from self._enc_seq(node.items, 0, scope, out, k, entries, env, target)
        elif t is Choice:
            nxt = norm(entries[k].name) if k < len(entries) else None
            ranked = sorted(
                range(len(node.alts)),
                key=lambda i: (
                    0 if nxt is not None and nxt in self.g.first(node.alts[i], scope)[0] else 1,
                    i,
                ),
            )
            for i in ranked:
                yield from self._enc(node.alts[i], scope, out, k, entries, env, target)
        elif t is Errors:
            yield from self._enc(node.body, scope, out, k, entries, env, target)
        elif t is Send:
            yield from self._enc(node.sent, scope, out, k, entries, env, target)
        elif t is Within:
            n = self._span(node.span, scope, env)
            if n is None:
                return
            end = len(out) + n
            for o, j, e in self._enc(node.body, scope, out, k, entries, env, end):
                if len(o) == end:
                    yield o, j, e
        elif t is Exclude:
            for o, j, e in self._enc(node.body, scope, out, k, entries, env, target):
                if not self._member(node.excluded, scope, len(out), len(o), env, _Frame(o, len(o))):
                    yield o, j, e
        elif t is Equals:
            for o, j, e in self._enc(node.body, scope, out, k, entries, env, target):
                if o[len(out) :] == node.value:
                    yield o, j, e
                    return
            if self._fixed_len(node.body, scope, env) == len(node.value):
                yield out + node.value, k, env
        elif t is Truncated:
            # "//": sent whole, or cut at the end of the message where only '0' falls past it (the
            # receiver assumes those bits)
            yield from self._enc(node.body, scope, out, k, entries, env, target)
            if target is not None:
                for o, j, e in self._enc(node.body, scope, out, k, entries, env, None):
                    if len(o) > target and "1" not in o[target:]:
                        yield o[:target], j, e
        elif t is Repeat:
            yield from self._enc_repeat(node, scope, out, k, entries, env, target)
        else:
            raise Csn1Error(f"no sending of {type(node).__name__}")

    def _enc_seq(self, items, i, scope, out, k, entries, env, target):
        if i == len(items):
            yield out, k, env
            return
        for o, j, e in self._enc(items[i], scope, out, k, entries, env, target):
            if target is not None and len(o) > target:
                continue
            yield from self._enc_seq(items, i + 1, scope, o, j, entries, e, target)

    def _enc_ref(self, node, scope, out, k, entries, env, target):
        body, home = self.g.lookup(node.name, scope)
        if body is not None:
            yield from self._enc(body, home, out, k, entries, env, target)
            return
        key = norm(node.name)
        if key == "null":
            yield out, k, env
        elif key in ("bit", "spare bit"):
            yield out + "0", k, env
        elif key == "spare l":
            yield out + self._pad(len(out)), k, env
        elif key == "octet":
            yield out + "0" * 8, k, env
        elif key in ("half octet", "spare half octet"):
            yield out + "0000", k, env
        elif key == "spare padding":  # one or more spare L, up to the end
            end = target if target is not None else len(out) + (-len(out)) % 8
            if end > len(out):
                yield out + "".join(self._pad(p) for p in range(len(out), end)), k, env
        elif key in ("spare bits", "bit string", "octet string"):
            step = 8 if key == "octet string" else 1
            top = (target - len(out)) if target is not None else 0
            for n in range(0, max(top, 0) + 1, step):
                yield out + "0" * n, k, env
        elif key == "no string":
            return
        else:
            raise Csn1Error(f"no definition of < {node.name} >")

    def _enc_repeat(self, node, scope, out, k, entries, env, target):
        body = node.body
        if node.count is not None:
            n = _count(node.count, env)
            if n <= 0:
                yield out, k, env
                return
            stack = [(out, k, env, 0, self._enc(body, scope, out, k, entries, env, target))]
            while stack:
                o, j, e, done, it = stack[-1]
                if done == n:
                    stack.pop()
                    yield o, j, e
                    continue
                got = next(it, None)
                if got is None:
                    stack.pop()
                    continue
                o2, j2, e2 = got
                if target is not None and len(o2) > target:
                    continue
                stack.append(
                    (o2, j2, e2, done + 1, self._enc(body, scope, o2, j2, entries, e2, target))
                )
            return
        firsts, _ = self.g.first(body, scope)
        if firsts:  # parts to send: one more repetition while the next part can start one
            stack = [(out, k, env, self._enc(body, scope, out, k, entries, env, target))]
            while stack:
                o, j, e, it = stack[-1]
                nxt = norm(entries[j].name) if j < len(entries) else None
                got = next(it, None) if nxt in firsts else None
                if got is None:
                    stack.pop()
                    yield o, j, e
                    continue
                o2, j2, e2 = got
                if j2 == j or (target is not None and len(o2) > target):
                    continue
                stack.append((o2, j2, e2, self._enc(body, scope, o2, j2, entries, e2, target)))
            return
        # no parts: the fewest repetitions first, as many as the end allows
        bound = target if target is not None else len(out)
        frontier = [(out, k, env)]
        while frontier:
            nxt_frontier = []
            for o, j, e in frontier:
                yield o, j, e
                for o2, j2, e2 in self._enc(body, scope, o, j, entries, e, target):
                    if len(o2) > len(o) and len(o2) <= bound:
                        nxt_frontier.append((o2, j2, e2))
                        break
            frontier = nxt_frontier

    def _span(self, node, scope, env):
        """The length an "&" span sends: "bit (n)" or "< bit (n) >" with n known here."""
        if (
            type(node) is Repeat
            and node.count is not None
            and self._fixed(node.body, scope) is not None
        ):
            return self._fixed(node.body, scope) * _count(node.count, env)
        if type(node) is AnyBit:
            return node.width
        if type(node) is Ref and self._fixed(node, scope) is not None:
            return self._fixed(node, scope)
        return None

    def _fixed_len(self, node, scope, env):
        w = self._span(node, scope, env)
        return w

    def _carries(self, node, scope, value: str, at: int, env) -> bool:
        """Whether `value`, placed at `at`, is a member of the received set of `node`."""
        saved = self.offset
        try:
            self.offset = saved + at  # the pattern's phase where the value sits
            frame = _Frame(value, len(value))
            return any(p == len(value) for p, _ in self._dec(node, scope, 0, env, frame))
        finally:
            self.offset = saved


def definitions_by_name(defs: list[Definition]) -> dict:
    return {norm(d.name): d for d in defs}


# --- sampling: random members of the sent set ------------------------------------------------------


class _Sample:
    """One attempt to send a random member of a description's sent set (`Codec.sample`)."""

    def __init__(self, codec: Codec, rng, target: int | None):
        self.c = codec
        self.rng = rng
        self.target = target
        self.out: list[str] = []
        self.labels: list[list] = []  # [name, start, width] of every labelled part, nested ones too
        self.depth = 0

    def pos(self) -> int:
        return sum(map(len, self.out))

    def emit(self, bits: str):
        self.out.append(bits)

    def value(self, name: str):
        key = norm(name)
        for rec in reversed(self.labels):
            if norm(rec[0]) == key:
                return rec
        return None

    def count(self, expr) -> int:
        t = type(expr)
        if t is Num:
            return expr.value
        if t is Val:
            rec = self.value(expr.name)
            if rec is None:
                raise Csn1Error(f"val({expr.name}) before any part labelled {expr.name}")
            bits = "".join(self.out)[rec[1] : rec[1] + rec[2]]
            return int(bits, 2) if bits else 0
        if t is BinOp:
            a, b = self.count(expr.left), self.count(expr.right)
            return {"+": a + b, "-": a - b, "*": a * b}.get(expr.op, a // b if b else 0)
        raise Csn1Error(f"no count: {expr!r}")

    def patch(self, expr, want: int) -> bool:
        """Set the field an "&" span's length names so the span is `want` bits: "val(X)", or
        "val(X) + c" and "val(X) - c" for a number c."""
        c = 0
        if type(expr) is BinOp and expr.op in "+-" and type(expr.right) is Num:
            c = expr.right.value if expr.op == "+" else -expr.right.value
            expr = expr.left
        if type(expr) is not Val:
            return False
        rec = self.value(expr.name)
        v = want - c
        if rec is None or v < 0 or v >= (1 << rec[2]):
            return False
        flat = "".join(self.out)
        flat = (
            flat[: rec[1]] + format(v, f"0{rec[2]}b") + flat[rec[1] + rec[2] :] if rec[2] else flat
        )
        self.out = [flat]
        return True

    def run(self, node, scope) -> bool:
        self.c._tick()
        self.depth += 1
        try:
            if self.depth > 200:
                return False
            return self._run(node, scope)
        finally:
            self.depth -= 1

    def _run(self, node, scope) -> bool:
        t = type(node)
        rng = self.rng
        if t is Bits:
            self.emit(node.value)
        elif t is Pad:
            b = self.c._pad(self.pos())
            self.emit(b if node.which == "L" else ("1" if b == "0" else "0"))
        elif t is Null:
            pass
        elif t is AnyBit:
            self.emit("".join(rng.choice("01") for _ in range(node.width)))
        elif t is Ref:
            return self._ref(node, scope)
        elif t is Label:
            start, mark = self.pos(), len(self.labels)
            if not self.run(node.body, scope):
                return False
            self.labels.insert(mark, [node.name, start, self.pos() - start])
        elif t is Concat:
            return all(self.run(i, scope) for i in node.items)
        elif t is Choice:
            alts = [a for a in node.alts if self.c.g.sendable(a, scope)]
            if not alts:
                return False
            if self.target is not None and len(alts) > 1 and rng.random() < 0.85:
                full = [a for a in alts if type(a) is not Null]  # toward the padding
                alts = full or alts
            return self.run(rng.choice(alts), scope)
        elif t is Errors:
            return self.run(node.body, scope)
        elif t is Send:
            return self.run(node.sent, scope)
        elif t is Within:
            span = node.span
            start = self.pos()
            if not self.run(node.body, scope):
                return False
            got = self.pos() - start
            if (
                type(span) is Repeat
                and span.count is not None
                and self.c._fixed(span.body, scope) == 1
            ):
                try:
                    if self.count(span.count) == got:
                        return True
                except Csn1Error:
                    pass
                return self.patch(span.count, got)
            return self.c._span(span, scope, None) == got if type(span) is AnyBit else False
        elif t is Exclude:
            for _ in range(8):
                mark, labels = list(self.out), list(self.labels)
                start = self.pos()
                if not self.run(node.body, scope):
                    return False
                got = "".join(self.out)[start:]
                if not self.c._member(
                    node.excluded, scope, 0, len(got), None, _Frame(got, len(got))
                ):
                    return True
                self.out, self.labels = mark, labels
            return False
        elif t is Equals:
            self.emit(node.value)
        elif t is Truncated:
            return self.run(node.body, scope)
        elif t is Repeat:
            if node.count is None:
                n = rng.choice((0, 0, 1, 1, 2, 3)) if self.c.g.sendable(node.body, scope) else 0
            else:
                n = self.count(node.count)
            for _ in range(max(n, 0)):
                if self.target is not None and self.pos() > self.target:
                    return False
                if not self.run(node.body, scope):
                    return False
        else:
            raise Csn1Error(f"no sending of {type(node).__name__}")
        return True

    def _ref(self, node, scope) -> bool:
        body, home = self.c.g.lookup(node.name, scope)
        if body is not None:
            return self.run(body, home)
        key = norm(node.name)
        if key == "null":
            return True
        if key in ("bit", "octet", "half octet"):
            self.emit(
                "".join(self.rng.choice("01") for _ in range({"bit": 1, "octet": 8}.get(key, 4)))
            )
        elif key == "spare bit":
            self.emit("0")
        elif key == "spare half octet":
            self.emit("0000")
        elif key == "spare l":
            self.emit(self.c._pad(self.pos()))
        elif key == "spare padding":
            here = self.pos()
            end = self.target if self.target is not None else here + (-here) % 8
            if end <= here:
                return False
            self.emit("".join(self.c._pad(p) for p in range(here, end)))
        elif key in ("spare bits", "bit string", "octet string"):
            pass  # sent as the null string
        elif key == "no string":
            return False
        else:
            raise Csn1Error(f"no definition of < {node.name} >")
        return True


def _sample_method(
    self, name: str, rng, length: int | None = None, scope=None, offset: int = 0, tries: int = 400
):
    """A random member of the sent set of `< name >` (of `length` bits when given), or None when
    `tries` attempts found none. Every choice is drawn among its sendable alternatives, a field is
    random bits, an indefinite exponent repeats up to three times, and a length an "&" span is read
    over is written back into the field that gives it."""
    body, home = self.g.definition(name, scope)
    return self.sample_node(body, home, rng, length, offset, tries)


def _sample_node(
    self, body, home, rng, length: int | None = None, offset: int = 0, tries: int = 400
):
    """`sample` for a description given as a node of the scope `home` (one alternative of a
    dispatcher, say)."""
    self.offset = offset
    for _ in range(tries):
        self.steps = 0
        s = _Sample(self, rng, length)
        try:
            ok = s.run(body, home)
        except RecursionError:
            continue
        except Csn1Error as exc:
            if "bound" in str(exc):
                continue
            raise
        bits = "".join(s.out)
        if ok and (length is None or len(bits) == length):
            return bits
    return None


Codec.sample = _sample_method
Codec.sample_node = _sample_node
