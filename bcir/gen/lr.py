"""BCIR-PAR LR construction (GEN-9, GEN-10): canonical LR(1), LALR(1), precedence, conflicts.

* `canonical_lr1` builds Knuth's canonical LR(1) collection -- the deterministic reference
  semantics -- bounded by ``limits.lr_states`` (its state count can explode; the refusal is GL16).
* `lalr1` builds the LR(0) collection and computes LALR(1) lookaheads by propagating them to a
  fixpoint over it; the result is the canonical collection with states of equal core merged
  (DeRemer's characterisation). IELR(1), which keeps canonical LR(1)'s power at near-LALR size, is
  the roadmap's GEN-10b.
* `tables` turns a collection into ACTION/GOTO and resolves shift/reduce conflicts with Yacc's
  rules: a production's precedence is its ``prec`` marker's, else its last terminal's (Bison
  manual §5.3.5); the higher precedence wins; at equal precedence ``left`` reduces, ``right``
  shifts and ``nonassoc`` makes the pair a syntax error. Every resolution is recorded.

What Yacc and Bison resolve silently -- a shift/reduce conflict without precedence on both sides
(Bison shifts) and every reduce/reduce conflict (Bison takes the earlier production) -- BCIR
refuses under ``ambiguity = reject_unresolved``, naming the state's items, the lookahead and both
actions (GL5). Precedence belongs to the grammar's semantics; the optimizer never picks a tree
because it is cheaper.

The action encoding is shared with the C rail: 0 is an error, otherwise ``(x << 2) | tag`` with
tag 1 shift to state x, tag 2 reduce by production x, tag 3 accept. There are no default
reductions, so both rails detect an error on the first token that cannot follow.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import analysis as an
from . import gir
from .automata import LimitError
from .gir import GrammarError

SHIFT, REDUCE, ACCEPT = 1, 2, 3
ACCEPT_ACTION = ACCEPT


def encode(tag: int, x: int = 0) -> int:
    return (x << 2) | tag


def decode(value: int) -> tuple[int, int]:
    return value & 3, value >> 2


@dataclass(frozen=True)
class Item:
    prod: int  # production index; len(productions) is the augmented `$accept : start`
    dot: int


@dataclass
class Collection:
    """States as kernels {item: lookaheads}, and their transitions."""

    kind: str  # "lr1" | "lalr1"
    kernels: list  # list of dict[Item, frozenset]
    goto: list  # list of dict[symbol, state]


@dataclass
class Tables:
    strategy: str
    states: int
    terminals: tuple  # column order: "$end" then every token by kind (skip tokens never match)
    action: tuple  # [state][kind] -> encoded action
    goto: tuple  # [state][nonterminal index] -> state + 1, 0 = none
    resolved: tuple = field(default=())  # ((state, terminal, production, verdict), ...)


class _Grammar:
    """The augmented grammar's views the constructions need."""

    def __init__(self, g: gir.Grammar, a: an.Analysis):
        self.g = g
        self.a = a
        self.aug = len(g.productions)
        self.rhs = [p.rhs for p in g.productions] + [(g.start,)]
        self.lhs = [p.lhs for p in g.productions] + ["$accept"]
        self.by_lhs: dict[str, list[int]] = {}
        for p in g.productions:
            self.by_lhs.setdefault(p.lhs, []).append(p.index)

    def after(self, item: Item):
        rhs = self.rhs[item.prod]
        return rhs[item.dot] if item.dot < len(rhs) else None

    def closure(self, kernel: dict) -> dict:
        """{item: set of lookaheads} closed under prediction."""
        items: dict[Item, set] = {i: set(la) for i, la in kernel.items()}
        work = list(items)
        while work:
            item = work.pop()
            sym = self.after(item)
            if sym is None or self.g.is_terminal(sym):
                continue
            beta = self.rhs[item.prod][item.dot + 1 :]
            first, null = self.a.first_of(self.g, beta)
            la = set(first) | (items[item] if null else set())
            for q in self.by_lhs[sym]:
                new = Item(q, 0)
                if new not in items:
                    items[new] = set(la)
                    work.append(new)
                elif not la <= items[new]:
                    items[new] |= la
                    work.append(new)
        return items

    def transitions(self, closed: dict) -> dict:
        """symbol -> successor kernel {item: lookaheads}, symbols in a stable order."""
        out: dict[str, dict] = {}
        for item in sorted(closed, key=lambda i: (i.prod, i.dot)):
            sym = self.after(item)
            if sym is None:
                continue
            out.setdefault(sym, {})[Item(item.prod, item.dot + 1)] = set(closed[item])
        return out


def _key(kernel: dict, with_la: bool):
    if with_la:
        return frozenset((i, frozenset(la)) for i, la in kernel.items())
    return frozenset(kernel)


def canonical_lr1(g: gir.Grammar, a: an.Analysis | None = None) -> Collection:
    G = _Grammar(g, a or an.analyze(g))
    limit = g.limits["lr_states"]
    start = {Item(G.aug, 0): {gir.EOF_NAME}}
    kernels = [start]
    index = {_key(start, True): 0}
    gotos: list[dict] = []
    i = 0
    while i < len(kernels):
        row = {}
        for sym, kernel in G.transitions(G.closure(kernels[i])).items():
            key = _key(kernel, True)
            if key not in index:
                if len(kernels) >= limit:
                    raise LimitError(
                        f"canonical LR(1) needs more than limits.lr_states = {limit} states"
                    )
                index[key] = len(kernels)
                kernels.append(kernel)
            row[sym] = index[key]
        gotos.append(row)
        i += 1
    return Collection(
        "lr1", [{k: frozenset(v) for k, v in kern.items()} for kern in kernels], gotos
    )


def lalr1(g: gir.Grammar, a: an.Analysis | None = None) -> Collection:
    G = _Grammar(g, a or an.analyze(g))
    limit = g.limits["lr_states"]
    # the LR(0) collection (cores), then lookaheads propagated to a fixpoint over it
    start = {Item(G.aug, 0): set()}
    cores = [start]
    index = {_key(start, False): 0}
    gotos: list[dict] = []
    i = 0
    while i < len(cores):
        row = {}
        for sym, kernel in G.transitions(G.closure({k: set() for k in cores[i]})).items():
            key = _key(kernel, False)
            if key not in index:
                if len(cores) >= limit:
                    raise LimitError(f"LALR(1) needs more than limits.lr_states = {limit} states")
                index[key] = len(cores)
                cores.append({k: set() for k in kernel})
            row[sym] = index[key]
        gotos.append(row)
        i += 1
    la: list[dict] = [{k: set() for k in core} for core in cores]
    la[0][Item(G.aug, 0)].add(gir.EOF_NAME)
    dirty = [True] * len(cores)
    while any(dirty):
        for s in range(len(cores)):
            if not dirty[s]:
                continue
            dirty[s] = False
            for sym, kernel in G.transitions(G.closure(la[s])).items():
                t = gotos[s][sym]
                for item, look in kernel.items():
                    if not look <= la[t][item]:
                        la[t][item] |= look
                        dirty[t] = True
    return Collection("lalr1", [{k: frozenset(v) for k, v in kern.items()} for kern in la], gotos)


def _describe(G: _Grammar, item: Item) -> str:
    rhs = list(G.rhs[item.prod])
    rhs.insert(item.dot, ".")
    return f"{G.lhs[item.prod]} : {' '.join(rhs)}"


def tables(g: gir.Grammar, coll: Collection, a: an.Analysis | None = None) -> Tables:
    """ACTION/GOTO for a collection; raises GL5 on any conflict precedence does not resolve."""
    G = _Grammar(g, a or an.analyze(g))
    width = len(g.tokens) + 1
    names = (gir.EOF_NAME,) + tuple(t.name for t in g.tokens)
    kind_of = {n: k for k, n in enumerate(names)}
    nts = {n: i for i, n in enumerate(g.nonterminals)}
    action_rows: list[list[int]] = []
    goto_rows: list[list[int]] = []
    resolved: list[tuple] = []
    unresolved: list[str] = []
    for s, kernel in enumerate(coll.kernels):
        closed = G.closure({k: set(v) for k, v in kernel.items()})
        row = [0] * width
        reduces: dict[str, list[int]] = {}
        accept = False
        for item, look in closed.items():
            if G.after(item) is not None:
                continue
            if item.prod == G.aug:
                accept = True
                continue
            for t in look:
                reduces.setdefault(t, []).append(item.prod)
        for sym, target in coll.goto[s].items():
            if g.is_terminal(sym):
                row[kind_of[sym]] = encode(SHIFT, target)
        if accept:
            row[0] = encode(ACCEPT)
        for t in sorted(reduces, key=lambda n: kind_of[n]):
            prods = sorted(reduces[t])
            col = kind_of[t]
            if len(prods) > 1 or (row[col] and decode(row[col])[0] == ACCEPT):
                items = "; ".join(_describe(G, Item(p, len(G.rhs[p]))) for p in prods)
                unresolved.append(f"state {s} on `{t}`: reduce/reduce between {items}")
                continue
            p = prods[0]
            if row[col] == 0:
                row[col] = encode(REDUCE, p)
                continue
            # shift/reduce: Yacc's precedence rules, or a refusal
            tok = g.precedence_of(t)
            rule = g.production_precedence(g.productions[p])
            if tok is None or rule is None:
                shifts = "; ".join(_describe(G, i) for i in closed if G.after(i) == t)
                unresolved.append(
                    f"state {s} on `{t}`: shift ({shifts}) or reduce ({_describe(G, Item(p, len(G.rhs[p])))})"
                )
                continue
            if rule[0] > tok[0]:
                verdict = "reduce"
            elif tok[0] > rule[0]:
                verdict = "shift"
            else:
                verdict = {"left": "reduce", "right": "shift", "nonassoc": "error"}[tok[1]]
            if verdict == "reduce":
                row[col] = encode(REDUCE, p)
            elif verdict == "error":
                row[col] = 0
            resolved.append((s, t, p, verdict))
        action_rows.append(row)
        grow = [0] * len(g.nonterminals)
        for sym, target in coll.goto[s].items():
            if not g.is_terminal(sym):
                grow[nts[sym]] = target + 1
        goto_rows.append(grow)
    if unresolved:
        more = f" (and {len(unresolved) - 4} more)" if len(unresolved) > 4 else ""
        raise GrammarError(
            "GL5",
            f"{coll.kind}: unresolved conflict{'s' if len(unresolved) > 1 else ''}: "
            + " | ".join(unresolved[:4])
            + more,
        )
    return Tables(
        coll.kind,
        len(coll.kernels),
        names,
        tuple(tuple(r) for r in action_rows),
        tuple(tuple(r) for r in goto_rows),
        tuple(resolved),
    )
