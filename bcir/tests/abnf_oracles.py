"""Independent oracles for ABNF-3: they share nothing with `bcir.frontends.abnf.recognize`.

* `count_derivations` counts the derivations of a span by recursion over the reader's model
  directly -- no lowering, no chart -- under the same definition the recognizer states (an
  iteration of `m*n x` past the m-th consumes at least one octet). A span recursion is a CYK-style
  chart of its own: memoized on (node, begin, end), cycle-checked, exponential nowhere.
* `derivative_accepts` decides membership for a grammar with no recursion by Brzozowski
  derivatives (Brzozowski 1964): references are inlined, a repetition `m*n x` unrolls by one
  iteration per derivative, and a string is accepted when the residue is nullable. It counts
  nothing; it is the regular-subset oracle the roadmap names.
* `random_grammar` and `strings` draw grammars and inputs over a three-letter alphabet, so the
  differential can try every string up to a length, not a sample of them.
"""

from __future__ import annotations

import random

from bcir.frontends.abnf import grammar as G
from bcir.frontends.abnf import reader as R


class OracleError(Exception):
    pass


# --- counting by span recursion -------------------------------------------------------------


def _terminal_match(node, data: bytes, i: int, j: int) -> int:
    if isinstance(node, R.Str):
        if j - i != len(node.text):
            return 0
        for k, ch in enumerate(node.text):
            b = data[i + k]
            if node.sensitive or not ch.isalpha():
                if b != ord(ch):
                    return 0
            elif chr(b).lower() != ch.lower():
                return 0
        return 1
    if isinstance(node, R.Num):
        return int(
            j - i == len(node.values) and all(data[i + k] == v for k, v in enumerate(node.values))
        )
    if isinstance(node, R.Range):
        return int(j - i == 1 and node.lo <= data[i] <= node.hi)
    raise OracleError(type(node).__name__)


class _Count:
    """One round of the span recursion. A span asked for while it is being computed (left
    recursion over its own span, met inside a product whose other factor is zero) reads the
    previous round's value; `count_derivations` repeats rounds until every value holds -- Kleene
    iteration to the least fixpoint, which is finite for the grammars ABNF-2 admits."""

    def __init__(self, g: G.Grammar, data: bytes, cap: int, prev: dict):
        self.g = g
        self.data = data
        self.cap = cap
        self.memo: dict = {}
        self.active: set = set()
        self.prev = prev
        self.cyclic = False

    def ref(self, owner: G.Grammar, name: str, i: int, j: int) -> int:
        hit = owner.lookup(name)
        if hit is None:
            raise OracleError(f"undefined {name}")
        holder, definition = hit
        key = ("ref", id(holder), name, i, j)
        if key in self.memo:
            return self.memo[key]
        if key in self.active:
            self.cyclic = True
            return self.prev.get(key, 0)
        self.active.add(key)
        v = self.node(holder, definition, i, j)
        self.active.discard(key)
        self.memo[key] = v
        return v

    def node(self, owner, n, i: int, j: int) -> int:
        if isinstance(n, R.Ref):
            return self.ref(owner, n.name, i, j)
        if isinstance(n, R.Group):
            return self.node(owner, n.item, i, j)
        if isinstance(n, R.Alt):
            return min(self.cap, sum(self.node(owner, x, i, j) for x in n.items))
        if isinstance(n, R.Cat):
            return self.seq(owner, n.items, 0, i, j)
        if isinstance(n, R.Rep):
            return self.rep(owner, n, 0, i, j)
        if isinstance(n, R.Prose):
            raise OracleError("prose")
        return _terminal_match(n, self.data, i, j)

    def seq(self, owner, items, k: int, i: int, j: int) -> int:
        key = ("seq", id(items), k, i, j)
        if key in self.memo:
            return self.memo[key]
        if k == len(items):
            v = int(i == j)
        else:
            v = 0
            for m in range(i, j + 1):
                # the rest first: a left-recursive item over its own span is asked for only
                # when what follows it can match the empty string after it
                right = self.seq(owner, items, k + 1, m, j)
                if right:
                    v = min(self.cap, v + self.node(owner, items[k], i, m) * right)
        self.memo[key] = v
        return v

    def rep(self, owner, n: R.Rep, done: int, i: int, j: int) -> int:
        """Ways to finish `n` over [i, j) with `done` iterations already matched."""
        if n.max is None and done > n.min + 1:
            done = n.min + 1
        key = ("rep", id(n), done, i, j)
        if key in self.memo:
            return self.memo[key]
        v = int(done >= n.min and i == j)
        if n.max is None or done < n.max:
            nonempty = done + 1 > n.min
            for m in range(i + (1 if nonempty else 0), j + 1):
                rest = self.rep(owner, n, done + 1, m, j)
                if rest:
                    v = min(self.cap, v + self.node(owner, n.item, i, m) * rest)
        self.memo[key] = v
        return v


def count_derivations(
    g: G.Grammar, root: str, data: bytes, cap: int = (1 << 64) - 1, encoding: str = "octet"
) -> int:
    """The number of derivations of `data` from `root` (0: not in the language), saturating at
    `cap`; `OracleError` on a grammar the recognizer refuses (prose, cycles, undefined). Under
    the utf-8 profile the input is decoded first by Python's strict UTF-8 codec (an independent
    decoder: it refuses overlong forms and surrogates) and matched as scalar values."""
    if encoding == "utf-8":
        try:
            data = [ord(c) for c in data.decode("utf-8")]
        except UnicodeDecodeError:
            return 0
    prev: dict = {}
    for _ in range(64):
        c = _Count(g, data, cap, prev)
        total = c.ref(g, root.lower(), 0, len(data))
        if not c.cyclic or c.memo == prev:
            return total
        prev = c.memo
    raise OracleError(f"no fixpoint for {root}: a derivation cycle")


# --- membership by derivatives (regular grammars) --------------------------------------------

_EMPTY = ("empty",)  # matches nothing
_EPS = ("eps",)  # matches only the empty string


def _inline(g: G.Grammar, owner, node, active=()):
    """The model with every reference replaced by its definition, as derivative terms."""
    if isinstance(node, R.Ref):
        hit = owner.lookup(node.name)
        if hit is None:
            raise OracleError(f"undefined {node.name}")
        key = (id(hit[0]), node.name)
        if key in active:
            raise OracleError(f"{node.name} is recursive: not a regular grammar")
        return _inline(g, hit[0], hit[1], active + (key,))
    if isinstance(node, R.Group):
        return _inline(g, owner, node.item, active)
    if isinstance(node, R.Alt):
        return ("alt", tuple(_inline(g, owner, x, active) for x in node.items))
    if isinstance(node, R.Cat):
        return ("cat", tuple(_inline(g, owner, x, active) for x in node.items))
    if isinstance(node, R.Rep):
        return ("rep", node.min, node.max, _inline(g, owner, node.item, active))
    if isinstance(node, R.Str):
        out = []
        for ch in node.text:
            if node.sensitive or not ch.isalpha():
                out.append(("set", frozenset([ord(ch)])))
            else:
                out.append(("set", frozenset([ord(ch.lower()), ord(ch.upper())])))
        return ("cat", tuple(out))
    if isinstance(node, R.Num):
        return ("cat", tuple(("set", frozenset([v])) for v in node.values))
    if isinstance(node, R.Range):
        return ("set", frozenset(range(node.lo, node.hi + 1)))
    raise OracleError(type(node).__name__)


def _nullable(t) -> bool:
    tag = t[0]
    if tag == "eps":
        return True
    if tag in ("empty", "set"):
        return False
    if tag == "alt":
        return any(_nullable(x) for x in t[1])
    if tag == "cat":
        return all(_nullable(x) for x in t[1])
    if tag == "rep":
        return t[1] == 0 or _nullable(t[3])
    raise OracleError(tag)


def _cat(a, b):
    if a == _EMPTY or b == _EMPTY:
        return _EMPTY
    if a == _EPS:
        return b
    if b == _EPS:
        return a
    return ("cat", (a, b))


def _alt(xs):
    xs = [x for x in xs if x != _EMPTY]
    uniq = []
    for x in xs:
        if x not in uniq:
            uniq.append(x)
    if not uniq:
        return _EMPTY
    return uniq[0] if len(uniq) == 1 else ("alt", tuple(uniq))


def _deriv(t, b: int):
    tag = t[0]
    if tag in ("eps", "empty"):
        return _EMPTY
    if tag == "set":
        return _EPS if b in t[1] else _EMPTY
    if tag == "alt":
        return _alt([_deriv(x, b) for x in t[1]])
    if tag == "cat":
        items = t[1]
        if not items:
            return _EMPTY
        head, rest = items[0], ("cat", items[1:]) if len(items) > 1 else _EPS
        out = [_cat(_deriv(head, b), rest)]
        if _nullable(head):
            out.append(_deriv(rest, b))
        return _alt(out)
    if tag == "rep":
        lo, hi, x = t[1], t[2], t[3]
        if hi == 0:
            return _EMPTY
        rest = ("rep", max(0, lo - 1), None if hi is None else hi - 1, x)
        return _cat(_deriv(x, b), rest)
    raise OracleError(tag)


def derivative_accepts(g: G.Grammar, root: str, data: bytes) -> bool:
    """Membership of `data` in `root`'s language for a grammar without recursion."""
    hit = g.lookup(root.lower())
    if hit is None:
        raise OracleError(f"undefined {root}")
    t = _inline(g, hit[0], hit[1], ((id(hit[0]), root.lower()),))
    for b in data:
        t = _deriv(t, b)
        if t == _EMPTY:
            return False
    return _nullable(t)


# --- random grammars and inputs ---------------------------------------------------------------


def _element(rng: random.Random, names: list[str], depth: int) -> str:
    roll = rng.random()
    if depth > 2 or roll < 0.35:
        pick = rng.random()
        if pick < 0.3 and names:
            return rng.choice(names)
        if pick < 0.55:
            return '"' + "".join(rng.choice("abAB") for _ in range(rng.randint(0, 2))) + '"'
        if pick < 0.65:
            return '%s"' + "".join(rng.choice("abAB") for _ in range(rng.randint(1, 2))) + '"'
        if pick < 0.8:
            return "%x" + format(rng.choice(b"abc"), "X")
        if pick < 0.9:
            lo = rng.choice(b"abc")
            return f"%x{lo:X}-{rng.randint(lo, ord('c')):X}"
        return "%d" + ".".join(str(rng.choice(b"abc")) for _ in range(rng.randint(1, 2)))
    if roll < 0.55:
        return "(" + _alternation(rng, names, depth + 1) + ")"
    if roll < 0.7:
        return "[" + _alternation(rng, names, depth + 1) + "]"
    lo = rng.randint(0, 2)
    hi = rng.choice([None, lo, lo + 1, lo + 2])
    rep = f"{lo}*" + ("" if hi is None else str(hi)) if rng.random() < 0.8 else str(max(lo, 1))
    inner = _element(rng, names, depth + 1)
    if inner[0] in "0123456789*":  # a repetition repeats an element, never another repetition
        inner = f"({inner})"
    return rep + inner


def _concatenation(rng, names, depth) -> str:
    return " ".join(_element(rng, names, depth) for _ in range(rng.randint(1, 3)))


def _alternation(rng, names, depth) -> str:
    return " / ".join(_concatenation(rng, names, depth) for _ in range(rng.randint(1, 3)))


def random_grammar(rng: random.Random, rules: int = 3, recursive: bool = True) -> str:
    """A grammar text of `rules` rules over the letters a, b and c; rule r0 is the root. A rule
    references only later rules unless `recursive`, so a non-recursive grammar is regular."""
    names = [f"r{k}" for k in range(rules)]
    lines = []
    for k, name in enumerate(names):
        visible = names if recursive else names[k + 1 :]
        lines.append(f"{name} = {_alternation(rng, visible, 0)}")
    return "\n".join(lines) + "\n"


def strings(alphabet: bytes, longest: int):
    """Every string over `alphabet` up to `longest` octets, shortest first."""
    layer = [b""]
    yield b""
    for _ in range(longest):
        layer = [s + bytes([c]) for s in layer for c in alphabet]
        yield from layer


# --- sentences of a grammar ---------------------------------------------------------------------


def sample(
    g: G.Grammar,
    root: str,
    rng: random.Random,
    *,
    longest: int = 512,
    depth: int = 24,
    utf8: bool = False,
) -> bytes | None:
    """A random word of `root`'s language, by random expansion over the reader's model: each
    alternative and repeat count drawn uniformly, a repeat past its minimum stopped with
    probability one half, recursion past `depth` steered to the first alternative that does not
    recurse. None when the draw ran past `longest` octets or `depth`; the caller draws again."""
    out = bytearray()

    def emit(owner, node, d: int) -> None:
        if len(out) > longest or d > depth:
            raise _TooLong
        if isinstance(node, R.Ref):
            hit = owner.lookup(node.name)
            emit(hit[0], hit[1], d + 1)
        elif isinstance(node, R.Group):
            emit(owner, node.item, d)
        elif isinstance(node, R.Alt):
            emit(owner, rng.choice(node.items), d + 1)
        elif isinstance(node, R.Cat):
            for x in node.items:
                emit(owner, x, d)
        elif isinstance(node, R.Rep):
            n = node.min
            while node.max is None or n < node.max:
                if n >= node.min and rng.random() < 0.5:
                    break
                n += 1
            for _ in range(n):
                emit(owner, node.item, d + 1)
        elif isinstance(node, R.Str):
            for ch in node.text:
                c = (
                    ch
                    if node.sensitive or not ch.isalpha()
                    else rng.choice((ch.lower(), ch.upper()))
                )
                out.append(ord(c))
        elif isinstance(node, R.Num):
            for v in node.values:
                out.extend(chr(v).encode("utf-8") if utf8 and v > 0x7F else bytes([v]))
        elif isinstance(node, R.Range):
            lo, hi = node.lo, node.hi
            if utf8 and hi > 0x7F:
                while True:
                    v = rng.randint(lo, min(hi, 0x10FFFF))
                    if not 0xD800 <= v <= 0xDFFF:
                        break
                out.extend(chr(v).encode("utf-8"))
            else:
                out.append(rng.randint(lo, min(hi, 0xFF)))
        else:
            raise OracleError(type(node).__name__)

    hit = g.lookup(root.lower())
    try:
        emit(hit[0], hit[1], 0)
    except _TooLong:
        return None
    return bytes(out)


class _TooLong(Exception):
    pass


def mutate(data: bytes, rng: random.Random, alphabet: bytes) -> bytes:
    """`data` with one to three octets replaced, inserted or deleted."""
    b = bytearray(data)
    for _ in range(rng.randint(1, 3)):
        k = rng.randrange(len(b) + 1)
        op = rng.random()
        if op < 0.4 and b:
            b[min(k, len(b) - 1)] = rng.choice(alphabet)
        elif op < 0.7:
            b.insert(k, rng.choice(alphabet))
        elif b:
            del b[min(k, len(b) - 1)]
    return bytes(b)
