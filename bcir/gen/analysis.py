"""BCIR-PAR grammar analysis (GEN-7) and the LL(1) strategy (GEN-8).

`analyze` computes nullable, FIRST and FOLLOW as least fixpoints and refuses, with evidence, the
grammars no strategy can serve:

* GL2  a nonterminal the start symbol never reaches (a definition nothing uses);
* GL10 a nonterminal that derives no terminal string (a parse through it could never finish),
       and a derivation cycle ``A =>+ A`` that consumes nothing (it makes every parse through ``A``
       infinitely ambiguous and a predictive parser loop).

`ll1` builds the LL(1) prediction table and reports each conflict -- the nonterminal, the
lookahead and the competing productions -- so that an inadmissible strategy is refused with its
evidence rather than silently patched (the blueprint's "illegal strategies: refuse with
evidence"). `LL1Parser` runs the table with an explicit, bounded stack and builds the same tree
the LR parser does, from the same actions: the two strategies are a differential on any grammar
both admit (bcir/tests/test_gen_parser.py).
"""

from __future__ import annotations

from dataclasses import dataclass

from . import gir
from .gir import GrammarError


@dataclass(frozen=True)
class Analysis:
    nullable: frozenset
    first: dict  # nonterminal -> frozenset of terminals
    follow: dict  # nonterminal -> frozenset of terminals
    left_recursive: frozenset

    def first_of(self, g: gir.Grammar, seq) -> tuple[frozenset, bool]:
        """FIRST of a symbol string and whether it is nullable."""
        out: set[str] = set()
        for sym in seq:
            if g.is_terminal(sym):
                out.add(sym)
                return frozenset(out), False
            out |= self.first[sym]
            if sym not in self.nullable:
                return frozenset(out), False
        return frozenset(out), True


def _sccs_with_cycles(nodes, edges: dict) -> list[list[str]]:
    """Strongly connected components that contain a cycle (Tarjan, iterative)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on: set[str] = set()
    stack: list[str] = []
    out: list[list[str]] = []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        work = [(root, 0)]
        while work:
            v, i = work.pop()
            if i == 0:
                index[v] = low[v] = counter
                counter += 1
                stack.append(v)
                on.add(v)
            succ = sorted(edges.get(v, ()))
            if i < len(succ):
                work.append((v, i + 1))
                w = succ[i]
                if w not in index:
                    work.append((w, 0))
                elif w in on:
                    low[v] = min(low[v], index[w])
                continue
            for w in succ:
                if w in on:
                    low[v] = min(low[v], low[w])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1 or v in edges.get(v, ()):
                    out.append(sorted(comp))
    return out


def analyze(g: gir.Grammar) -> Analysis:
    if not g.productions:
        raise GrammarError("GL2", "the grammar has no parser section")
    by_lhs: dict[str, list[gir.Production]] = {n: [] for n in g.nonterminals}
    for p in g.productions:
        by_lhs[p.lhs].append(p)

    # reachability from the start (GL2)
    reach = {g.start}
    work = [g.start]
    while work:
        n = work.pop()
        for p in by_lhs[n]:
            for s in p.rhs:
                if not g.is_terminal(s) and s not in reach:
                    reach.add(s)
                    work.append(s)
    for n in g.nonterminals:
        if n not in reach:
            raise GrammarError(
                "GL2", f"nonterminal `{n}` is unreachable from start symbol `{g.start}`"
            )

    # productivity (GL10)
    productive: set[str] = set()
    changed = True
    while changed:
        changed = False
        for p in g.productions:
            if p.lhs not in productive and all(g.is_terminal(s) or s in productive for s in p.rhs):
                productive.add(p.lhs)
                changed = True
    for n in g.nonterminals:
        if n not in productive:
            raise GrammarError(
                "GL10",
                f"nonterminal `{n}` derives no string of tokens: no parse through it can finish",
            )

    # nullable and FIRST
    nullable: set[str] = set()
    first: dict[str, set] = {n: set() for n in g.nonterminals}
    changed = True
    while changed:
        changed = False
        for p in g.productions:
            all_null = True
            for s in p.rhs:
                if g.is_terminal(s):
                    if s not in first[p.lhs]:
                        first[p.lhs].add(s)
                        changed = True
                    all_null = False
                    break
                if not first[s] <= first[p.lhs]:
                    first[p.lhs] |= first[s]
                    changed = True
                if s not in nullable:
                    all_null = False
                    break
            if all_null and p.lhs not in nullable:
                nullable.add(p.lhs)
                changed = True

    # derivation cycles that consume nothing (GL10): A -> alpha B beta, alpha and beta nullable
    unit: dict[str, set] = {n: set() for n in g.nonterminals}
    for p in g.productions:
        for i, s in enumerate(p.rhs):
            if g.is_terminal(s):
                continue
            others = p.rhs[:i] + p.rhs[i + 1 :]
            if all(not g.is_terminal(o) and o in nullable for o in others):
                unit[p.lhs].add(s)
    cycles = _sccs_with_cycles(g.nonterminals, unit)
    if cycles:
        raise GrammarError(
            "GL10",
            f"a derivation cycle that consumes no input: {' => '.join(cycles[0] + cycles[0][:1])}",
        )

    # FOLLOW
    follow: dict[str, set] = {n: set() for n in g.nonterminals}
    follow[g.start].add(gir.EOF_NAME)
    changed = True
    while changed:
        changed = False
        for p in g.productions:
            trailer = set(follow[p.lhs])
            for s in reversed(p.rhs):
                if g.is_terminal(s):
                    trailer = {s}
                    continue
                if not trailer <= follow[s]:
                    follow[s] |= trailer
                    changed = True
                trailer = trailer | first[s] if s in nullable else set(first[s])

    # left recursion (A =>+ A gamma), reported for LL(1)'s refusal evidence
    left: dict[str, set] = {n: set() for n in g.nonterminals}
    for p in g.productions:
        for s in p.rhs:
            if g.is_terminal(s):
                break
            left[p.lhs].add(s)
            if s not in nullable:
                break
    left_rec = {n for comp in _sccs_with_cycles(g.nonterminals, left) for n in comp}
    return Analysis(
        frozenset(nullable),
        {k: frozenset(v) for k, v in first.items()},
        {k: frozenset(v) for k, v in follow.items()},
        frozenset(left_rec),
    )


@dataclass(frozen=True)
class LL1:
    table: dict  # (nonterminal, terminal) -> production index
    conflicts: tuple  # ((nonterminal, terminal, (production indices...)), ...)

    @property
    def admissible(self) -> bool:
        return not self.conflicts


def ll1(g: gir.Grammar, a: Analysis | None = None) -> LL1:
    a = a or analyze(g)
    cells: dict[tuple[str, str], list[int]] = {}
    for p in g.productions:
        first, null = a.first_of(g, p.rhs)
        look = set(first) | (set(a.follow[p.lhs]) if null else set())
        for t in sorted(look):
            cells.setdefault((p.lhs, t), []).append(p.index)
    table = {k: v[0] for k, v in cells.items() if len(v) == 1}
    conflicts = tuple((k[0], k[1], tuple(v)) for k, v in sorted(cells.items()) if len(v) > 1)
    return LL1(table, conflicts)


def ll1_evidence(g: gir.Grammar, table: LL1, a: Analysis) -> str:
    """The refusal's evidence, in the grammar's own words."""
    lines = []
    for lhs, t, prods in table.conflicts[:8]:
        bodies = " | ".join(" ".join(g.productions[i].rhs) or "empty" for i in prods)
        why = " (left-recursive)" if lhs in a.left_recursive else ""
        lines.append(f"`{lhs}`{why} on `{t}`: {bodies}")
    more = len(table.conflicts) - len(lines)
    return "; ".join(lines) + (f"; and {more} more" if more > 0 else "")
