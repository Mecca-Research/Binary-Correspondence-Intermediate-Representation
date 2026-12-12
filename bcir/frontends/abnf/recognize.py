"""ABNF-3 and ABNF-4: bounded reference recognition, every alternative explored, streamed.

The recognizer is an Earley chart parser (Earley 1970) over a grammar lowered from the ABNF model:
every alternation becomes a nonterminal with one production per alternative, every terminal a set
of octets, and every repetition `m*n x` a *counted* nonterminal whose items carry how many
iterations they have matched. Earley explores every alternative at once -- there is no ordered
choice to fall into, so a later alternative is never hidden by an earlier one that matched first
(the PEG reading RFC 5234 does not have). Left recursion, right recursion and ambiguity are all
admitted, and the chart is what is counted afterwards.

**What a derivation is.** A derivation is a parse tree of the ABNF as written. To keep the count
finite and the same on every rail, an iteration of `m*n x` past the m-th must consume at least one
octet: an empty iteration past the minimum changes no matched text, and admitting it would give
`*(*"a")` infinitely many derivations of the empty string. This loses no input from the language
(an empty iteration past the minimum can always be dropped), and ABNF-2 refuses the one other
source of unbounded counts, a rule deriving itself without consuming input. The count is held to
`bcir/tests/abnf_oracles.py`, which counts the same trees by a span recursion that shares nothing
with this code.

**Verdicts** use BCIR-GEN's ABI statuses (docs/languages/BCIR_GRAMMAR_ABI.md §3):

* `COMPLETE` -- the input is in the root rule's language with exactly one derivation;
* `AMBIGUOUS` -- it is, with more than one (`derivations` counts them, saturating at
  `COUNT_CAP`); never resolved silently to one of them;
* `NEED_INPUT` -- a streamed prefix that some continuation could complete (ABNF-4);
* `SYNTAX` -- no continuation can: `offset` is the first octet that cannot be consumed, or the
  input's length with `reason == "truncated"` when the input ended inside a rule;
* `LIMIT` -- a step, chart, input or depth budget ran out first.

**Streaming (ABNF-4).** `Recognizer.feed(window, base, at_end)` takes BCIR-GEN's window protocol:
the window must start at or before `retain_from` and run past what was fed. Earley needs no octet
behind the cursor, so `retain_from` is the cursor itself: a caller may drop every octet already
fed, and a CRLF split across two windows is two octets fed in two calls. The verdict depends on
the octets alone, never on how they were split (`bcir/tests/test_abnf.py` feeds every split).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from bcir.gen.lexer import Status

from . import grammar as G
from . import reader as R

#: Counts saturate here: two is all a verdict needs, the rest is reported, never worked for.
COUNT_CAP = (1 << 64) - 1

_TERM, _NT = 0, 1
_LETTERS = {c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz"}


@dataclass(frozen=True)
class Limits:
    """The recognizer's budgets: Earley items processed, items held in the chart, octets read,
    and the depth of the derivation walks (counting and the tree)."""

    steps: int = 1 << 24
    items: int = 1 << 22
    input: int = 1 << 20
    depth: int = 1 << 16


@dataclass
class _Program:
    names: list  # nonterminal display names (rule spelling, or "" for a lowered helper)
    rule_of: list  # nonterminal -> rule name (lower) or None
    kind: list  # "p" (productions) or "r" (counted repetition)
    prods: list  # nonterminal -> [production index]
    rep: list  # nonterminal -> (symbol, min, max) for "r"
    syms: list  # production -> tuple of symbols
    lhs: list  # production -> nonterminal
    root: int = 0
    rule_ids: dict = field(default_factory=dict)


def _char_mask(ch: str, sensitive: bool) -> int:
    code = ord(ch)
    if not sensitive and ch.lower() in _LETTERS:
        return 1 << ord(ch.lower()) | 1 << ord(ch.upper())
    return 1 << code


def _octet(value: int, where: str) -> int:
    if value > 0xFF:
        raise G.AbnfGrammarError(
            f"{where}: the terminal value {value:#x} is not an octet; this recognizer reads "
            f"octets (RFC 5234 Appendix B.2), and a grammar over Unicode scalar values waits for "
            f"an encoding profile (UC-n)",
            [where],
        )
    return value


#: The encoding profiles: what a terminal value means as input octets.
#:   "octet" -- a value is one octet (RFC 5234 Appendix B.2); a value past 0xFF is refused.
#:   "utf-8" -- a value is a Unicode scalar value, matched as its UTF-8 octets (RFC 3629 §3:
#:              arithmetic only, no character database; a range skips the surrogates, which have
#:              no UTF-8 form). RFC 8259 writes JSON's grammar so (`%x5D-10FFFF`, §8.1: UTF-8).
ENCODINGS = ("octet", "utf-8")
_UTF8_SPANS = (
    (0, 0x7F, 1),
    (0x80, 0x7FF, 2),
    (0x800, 0xD7FF, 3),
    (0xE000, 0xFFFF, 3),
    (0x10000, 0x10FFFF, 4),
)


def _utf8(cp: int) -> list:
    return list(chr(cp).encode("utf-8"))


def _byte_seqs(a: list, b: list) -> list:
    """The byte-range sequences matching exactly the UTF-8 forms from `a` to `b` (equal length)."""
    if len(a) == 1:
        return [[(a[0], b[0])]]
    if a[0] == b[0]:
        return [[(a[0], a[0])] + t for t in _byte_seqs(a[1:], b[1:])]
    k = len(a) - 1
    lo_tail, hi_tail = [0x80] * k, [0xBF] * k
    out = []
    first, last = a[0], b[0]
    if a[1:] != lo_tail:
        out += [[(a[0], a[0])] + t for t in _byte_seqs(a[1:], hi_tail)]
        first += 1
    tail = []
    if b[1:] != hi_tail:
        tail = [[(b[0], b[0])] + t for t in _byte_seqs(lo_tail, b[1:])]
        last -= 1
    if first <= last:
        out.append([(first, last)] + [(0x80, 0xBF)] * k)
    return out + tail


def utf8_sequences(lo: int, hi: int) -> list:
    """The scalar values lo..hi as disjoint byte-range sequences (one per UTF-8 length span)."""
    if hi > 0x10FFFF:
        raise ValueError(f"{hi:#x} is past the last Unicode scalar value")
    out = []
    for a, b, _ in _UTF8_SPANS:
        x, y = max(lo, a), min(hi, b)
        if x <= y:
            out += _byte_seqs(_utf8(x), _utf8(y))
    return out


def _mask(lo: int, hi: int) -> int:
    return ((1 << (hi + 1)) - 1) & ~((1 << lo) - 1)


class _Lowering:
    def __init__(self, g: G.Grammar, encoding: str = "octet"):
        self.g = g
        self.encoding = encoding
        self.p = _Program([], [], [], [], [], [], [])

    def scalar(self, lo: int, hi: int) -> list:
        """The symbols for the values lo..hi under the encoding profile."""
        if self.encoding == "octet" or hi <= 0x7F:
            return [(_TERM, _mask(_octet(lo, self.where), _octet(hi, self.where)))]
        if hi > 0x10FFFF:
            raise G.AbnfGrammarError(
                f"{self.where}: {hi:#x} is past the last Unicode scalar value (RFC 3629)",
                [self.where],
            )
        seqs = utf8_sequences(lo, hi)
        if not seqs:
            raise G.AbnfGrammarError(
                f"{self.where}: %x{lo:X}-{hi:X} holds only surrogates, which have no UTF-8 form",
                [self.where],
            )
        alts = [[(_TERM, _mask(a, b)) for a, b in seq] for seq in seqs]
        if len(alts) == 1:
            return alts[0]
        nt = self.nonterminal("", None, "p")
        for syms in alts:
            self.production(nt, syms)
        return [(_NT, nt, False)]

    def nonterminal(self, name: str, rule: str | None, kind: str) -> int:
        p = self.p
        p.names.append(name)
        p.rule_of.append(rule)
        p.kind.append(kind)
        p.prods.append([])
        p.rep.append(None)
        return len(p.names) - 1

    def production(self, nt: int, syms) -> None:
        p = self.p
        p.syms.append(tuple(syms))
        p.lhs.append(nt)
        p.prods[nt].append(len(p.syms) - 1)

    def rule(self, owner: G.Grammar, name: str) -> int:
        """The nonterminal of rule `name` as `owner` resolves it (its own rules, imports, core)."""
        p = self.p
        hit = owner.lookup(name)
        if hit is None:
            raise G.AbnfGrammarError(f"undefined rule {name}", [name])
        holder, definition = hit
        key = (id(holder), name)
        if key in p.rule_ids:
            return p.rule_ids[key]
        nt = self.nonterminal(holder.spelled.get(name, name), name, "p")
        p.rule_ids[key] = nt
        self._pending.append((nt, holder, name, definition))
        return nt

    def lower_all(self, root: str) -> _Program:
        self._pending: list = []
        self.p.root = self.rule(self.g, root)
        while self._pending:
            nt, holder, name, definition = self._pending.pop()
            self.where = name
            self.owner = holder
            for alt in definition.items if isinstance(definition, R.Alt) else (definition,):
                self.production(nt, self.seq(alt))
        return self.p

    def single(self, node):
        """One symbol for `node`: itself when it lowers to one, else a helper nonterminal."""
        syms = self.seq(node)
        if len(syms) == 1:
            return syms[0]
        nt = self.nonterminal("", None, "p")
        self.production(nt, syms)
        return (_NT, nt, False)

    def seq(self, node) -> list:
        if isinstance(node, R.Cat):
            out = []
            for i in node.items:
                out.extend(self.seq(i))
            return out
        if isinstance(node, R.Group):
            return self.seq(node.item)
        if isinstance(node, R.Alt):
            nt = self.nonterminal("", None, "p")
            for i in node.items:
                self.production(nt, self.seq(i))
            return [(_NT, nt, False)]
        if isinstance(node, R.Rep):
            if node.max == 0:
                return []
            if node.min == 1 and node.max == 1:
                return self.seq(node.item)
            child = self.single(node.item)
            nt = self.nonterminal("", None, "r")
            self.p.rep[nt] = (child, node.min, node.max)
            return [(_NT, nt, False)]
        if isinstance(node, R.Ref):
            return [(_NT, self.rule(self.owner, node.name), False)]
        if isinstance(node, R.Str):
            return [(_TERM, _char_mask(c, node.sensitive)) for c in node.text]
        if isinstance(node, R.Num):
            out = []
            for v in node.values:
                out.extend(self.scalar(v, v))
            return out
        if isinstance(node, R.Range):
            return self.scalar(node.lo, node.hi)
        if isinstance(node, R.Prose):
            raise G.AbnfGrammarError(
                f"{self.where}: the prose value <{node.text}> is unbound; recognition cannot "
                f"reach a description (bind it first)",
                [self.where],
            )
        raise TypeError(type(node).__name__)  # pragma: no cover


@dataclass(frozen=True)
class Node:
    """One rule's match in the derivation: the rule as spelled, its span, and its sub-rules."""

    rule: str
    begin: int
    end: int
    children: tuple = ()


@dataclass
class Result:
    status: Status
    offset: int = 0
    derivations: int = 0
    reason: str = ""
    consumed: int = 0
    tree: Node | None = None
    steps: int = 0

    @property
    def accepted(self) -> bool:
        return self.status in (Status.COMPLETE, Status.AMBIGUOUS)


class Compiled:
    """A grammar lowered once for one root, validated by ABNF-2 first."""

    def __init__(self, g: G.Grammar, root: str, encoding: str = "octet"):
        if encoding not in ENCODINGS:
            raise G.AbnfGrammarError(f"no encoding profile {encoding!r}; one of {ENCODINGS}")
        G.validate(g, [root])
        self.grammar = g
        self.root = root.lower()
        self.encoding = encoding
        self.program = _Lowering(g, encoding).lower_all(self.root)
        p = self.program
        self.reps = {nt: p.rep[nt] for nt in range(len(p.kind)) if p.kind[nt] == "r"}

    def recognizer(self, limits: Limits | None = None) -> Recognizer:
        return Recognizer(self, limits or Limits())

    def recognize(
        self, data: bytes, limits: Limits | None = None, tree: bool | str = False
    ) -> Result:
        r = self.recognizer(limits)
        r.feed(data, 0, True)
        return r.result(tree=tree)


def compile_grammar(g: G.Grammar | str, root: str, encoding: str = "octet", **kw) -> Compiled:
    if isinstance(g, str):
        g = G.load(g, **kw)
    return Compiled(g, root, encoding)


class Recognizer:
    """One stream through a compiled grammar (ABNF-4's window protocol)."""

    def __init__(self, compiled: Compiled, limits: Limits):
        self.c = compiled
        self.limits = limits
        self.cursor = 0
        self.steps = 0
        self.held = 0
        self.status = Status.NEED_INPUT
        self.offset = 0
        self.reason = ""
        # the chart: per position, items (ordered dict), completed origins per nonterminal
        self.sets: list[dict] = []
        self.done: list[dict] = []
        self.ends: list[int] = []  # every position where the root completed from origin 0
        self._scan: list = []
        self._open(0)

    @property
    def retain_from(self) -> int:
        return self.cursor

    # -- the Earley closure of one set --------------------------------------------------------

    def _open(self, i: int) -> None:
        self.sets.append({})
        self.done.append({})
        self._waiting: dict = {}
        self._empty: set = set()
        self._predicted: set = set()
        self._work: list = []
        self._scan = []
        if i == 0:
            self._predict(self.c.program.root, 0)
        self._close(i)

    def _add(self, item, i: int) -> None:
        s = self.sets[i]
        if item in s:
            return
        s[item] = None
        self.held += 1
        self._work.append(item)

    def _predict(self, nt: int, i: int) -> None:
        if nt in self._predicted:
            return
        self._predicted.add(nt)
        p = self.c.program
        if p.kind[nt] == "r":
            self._add(("r", nt, 0, i), i)
        else:
            for prod in p.prods[nt]:
                self._add(("p", prod, 0, i), i)

    def _complete(self, nt: int, origin: int, i: int) -> None:
        origins = self.done[i].setdefault(nt, set())
        if origin in origins:
            return
        origins.add(origin)
        if nt == self.c.program.root and origin == 0:
            self.ends.append(i)
        if origin == i:
            self._empty.add(nt)
            waiting = self._waiting.get(nt, ())
        else:
            waiting = self._waiting_at[origin].get(nt, ())
        for item, nonempty in list(waiting):
            if nonempty and origin == i:
                continue
            self._add(_advance(item, self.c.reps), i)

    def _expect(self, item, sym, nonempty: bool, i: int) -> None:
        if sym[0] == _TERM:
            self._scan.append((sym[1], item))
            return
        nt = sym[1]
        self._waiting.setdefault(nt, []).append((item, nonempty))
        self._predict(nt, i)
        if not nonempty and nt in self._empty:
            self._add(_advance(item, self.c.reps), i)

    def _close(self, i: int) -> None:
        p = self.c.program
        reps = self.c.reps
        lim = self.limits
        work = self._work
        if not hasattr(self, "_waiting_at"):
            self._waiting_at = []
        self._waiting_at.append(self._waiting)
        while work:
            self.steps += 1
            if self.steps > lim.steps or self.held > lim.items:
                self._fail(Status.LIMIT, i, "steps" if self.steps > lim.steps else "items")
                return
            item = work.pop()
            if item[0] == "p":
                _, prod, dot, origin = item
                syms = p.syms[prod]
                if dot < len(syms):
                    self._expect(item, syms[dot], False, i)
                else:
                    self._complete(p.lhs[prod], origin, i)
            else:
                _, nt, count, origin = item
                child, lo, hi = reps[nt]
                if hi is None or count < hi:
                    self._expect(item, child, count + 1 > lo, i)
                if count >= lo:
                    self._complete(nt, origin, i)

    def _fail(self, status: Status, offset: int, reason: str) -> None:
        self.status = status
        self.offset = offset
        self.reason = reason

    # -- the window protocol ------------------------------------------------------------------

    def feed(self, window: bytes, base: int = 0, at_end: bool = True) -> Status:
        if self.status not in (Status.NEED_INPUT,):
            return self.status
        end = base + len(window)
        if base > self.cursor or end < self.cursor:
            self._fail(Status.STALE, self.cursor, "window")
            return self.status
        while self.cursor < end:
            if self.cursor >= self.limits.input:
                self._fail(Status.LIMIT, self.cursor, "input")
                return self.status
            octet = window[self.cursor - base]
            i = self.cursor
            nxt = [_advance(item, self.c.reps) for mask, item in self._scan if mask >> octet & 1]
            if not nxt:
                self._fail(Status.SYNTAX, i, "invalid")
                return self.status
            self.cursor = i + 1
            self.sets.append({})
            self.done.append({})
            self._waiting = {}
            self._empty = set()
            self._predicted = set()
            self._work = []
            self._scan = []
            for item in nxt:
                self._add(item, i + 1)
            self._close(i + 1)
            if self.status != Status.NEED_INPUT:
                return self.status
        if not at_end:
            return Status.NEED_INPUT
        n = self.cursor
        if not (self.ends and self.ends[-1] == n):
            self._fail(Status.SYNTAX, n, "truncated")
            return self.status
        self.status = Status.COMPLETE  # settled by result(): COMPLETE or AMBIGUOUS
        return self.status

    # -- the verdict, the count and the tree --------------------------------------------------

    def result(self, tree: bool | str = False) -> Result:
        """The verdict, the count and -- with `tree` -- the derivation. `tree=True` gives the
        tree of an input with exactly one derivation; `tree="any"` gives one derivation of an
        ambiguous input too (the first live one in chart order), for a caller whose question every
        derivation answers alike (a span that all of them share); the status still says
        `AMBIGUOUS`."""
        if self.status == Status.NEED_INPUT:
            return Result(Status.NEED_INPUT, self.cursor, 0, "", 0, None, self.steps)
        if self.status != Status.COMPLETE:
            return Result(self.status, self.offset, 0, self.reason, 0, None, self.steps)
        n = self.cursor
        counter = _Counter(self, self.limits.depth)
        total = counter.nt(self.c.program.root, 0, n)
        if total is None:
            return Result(Status.LIMIT, n, 0, "depth", n, None, self.steps)
        status = Status.COMPLETE if total == 1 else Status.AMBIGUOUS
        want = tree == "any" or (tree and total == 1)
        node = counter.tree(self.c.program.root, 0, n) if want else None
        if want and node is None:
            return Result(Status.LIMIT, n, 0, "depth", n, None, self.steps)
        return Result(status, 0, total, "", n, node, self.steps)


def _advance(item, reps):
    if item[0] == "p":
        return ("p", item[1], item[2] + 1, item[3])
    _, nt, count, origin = item
    _, lo, hi = reps[nt]
    count += 1
    if hi is None and count > lo + 1:
        count = lo + 1
    return ("r", nt, count, origin)


class _Counter:
    """Counts the derivations the chart holds, by an explicit-stack post-order walk; and, for
    an input with exactly one, extracts the tree."""

    def __init__(self, r: Recognizer, depth: int):
        self.r = r
        self.p = r.c.program
        self.reps = r.c.reps
        self.depth = depth
        self.memo: dict = {}

    # The terms of a count: each is a list of (sub-key, sub-key) products, or a constant.
    def _terms(self, key):
        r, p = self.r, self.p
        if key[0] == "nt":
            _, nt, j, i = key
            s = r.sets[i]
            if p.kind[nt] == "r":
                _, lo, hi = self.reps[nt]
                top = (lo + 1) if hi is None else hi
                return [
                    (("it", ("r", nt, c, j), i), None)
                    for c in range(lo, top + 1)
                    if ("r", nt, c, j) in s
                ]
            return [
                (("it", ("p", prod, len(p.syms[prod]), j), i), None)
                for prod in p.prods[nt]
                if ("p", prod, len(p.syms[prod]), j) in s
            ]
        _, item, i = key
        if item[0] == "p":
            _, prod, dot, origin = item
            if dot == 0:
                return 1 if i == origin else 0
            pred = ("p", prod, dot - 1, origin)
            return self._joins(pred, p.syms[prod][dot - 1], False, origin, i)
        _, nt, count, origin = item
        if count == 0:
            return 1 if i == origin else 0
        child, lo, hi = self.reps[nt]
        preds = [count - 1]
        if hi is None and count == lo + 1:
            preds.append(count)
        out = []
        for c in preds:
            if c < 0:
                continue
            out.extend(self._joins(("r", nt, c, origin), child, c + 1 > lo, origin, i))
        return out

    def _joins(self, pred, sym, nonempty: bool, origin: int, i: int):
        r = self.r
        if sym[0] == _TERM:
            if i - 1 >= origin and pred in r.sets[i - 1]:
                return [(("it", pred, i - 1), None)]
            return []
        nt = sym[1]
        out = []
        for j in sorted(r.done[i].get(nt, ())):
            if j < origin or (nonempty and j == i):
                continue
            if pred in r.sets[j]:
                out.append((("it", pred, j), ("nt", nt, j, i)))
        return out

    def count(self, key):
        """The count for `key`, or None when the depth budget ran out."""
        memo = self.memo
        if key in memo:
            return memo[key]
        stack = [(key, None)]
        active = {key}
        while stack:
            k, terms = stack[-1]
            if terms is None:
                terms = self._terms(k)
                stack[-1] = (k, terms)
            if isinstance(terms, int):
                memo[k] = terms
                active.discard(k)
                stack.pop()
                continue
            pending = None
            for a, b in terms:
                for sub in (a, b):
                    if sub is not None and sub not in memo:
                        pending = sub
                        break
                if pending is not None:
                    break
            if pending is not None:
                if pending in active:  # a cycle ABNF-2 should have refused: unbounded
                    memo[pending] = COUNT_CAP
                    continue
                if len(stack) >= self.depth:
                    return None
                active.add(pending)
                stack.append((pending, None))
                continue
            total = 0
            for a, b in terms:
                v = memo[a] * (memo[b] if b is not None else 1)
                total = min(COUNT_CAP, total + v)
            memo[k] = total
            active.discard(k)
            stack.pop()
        return memo[key]

    def nt(self, nt: int, j: int, i: int):
        return self.count(("nt", nt, j, i))

    def tree(self, nt: int, j: int, i: int):
        """The one derivation (counts already 1 along it), as rule nodes; None past the depth."""
        out: list = []
        # iterative: each frame is (key, children list to fill, parent list)
        root_children: list = []
        stack = [(("nt", nt, j, i), root_children)]
        made = []
        while stack:
            if len(stack) > self.depth or len(made) > self.depth * 16:
                return None
            key, sink = stack.pop()
            if key[0] == "nt":
                _, n, a, b = key
                if self.p.rule_of[n] is not None:
                    kids: list = []
                    node_slot = [self.p.names[n], a, b, kids]
                    sink.append(node_slot)
                    made.append(node_slot)
                    sink = kids
                for t, _ in self._live(key):
                    stack.append((t, sink))
                continue
            terms = self._live(key)
            # visit the predecessor before the child so children come out in order
            for a, b in reversed(terms):
                if b is not None:
                    stack.append((b, sink))
                stack.append((a, sink))
        del out

        def build(slot):
            name, a, b, kids = slot
            return Node(name, a, b, tuple(build(k) for k in kids))

        return build(root_children[0]) if root_children else None

    def _live(self, key):
        terms = self._terms(key)
        if isinstance(terms, int):
            return []
        live = []
        for a, b in terms:
            va = self.count(a)
            vb = 1 if b is None else self.count(b)
            if va and vb:
                live.append((a, b))
        return live[:1]


def recognize(
    text: str, root: str, data: bytes, *, imports=(), bindings=None, tree=False
) -> Result:
    """One-shot: read `text`, compile it for `root`, recognize `data`."""
    g = G.load(text, imports=imports, bindings=bindings)
    return Compiled(g, root).recognize(data, tree=tree)


__all__ = [
    "COUNT_CAP",
    "ENCODINGS",
    "utf8_sequences",
    "Compiled",
    "Limits",
    "Node",
    "Recognizer",
    "Result",
    "compile_grammar",
    "recognize",
]
