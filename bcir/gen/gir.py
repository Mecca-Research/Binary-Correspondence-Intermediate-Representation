"""BCIR-GIR, the canonical grammar representation (GEN-1).

    G = (Σ, T, N, P, S, A, M, C, Ω)

A `Grammar` is the one authoritative representation of a language specification: its input
alphabet Σ (the encoding profile), the token registry T, nonterminals N, productions P, the start
symbol S, typed semantic actions A, lexical modes M, precedence constraints C and the limits and
ambiguity policy Ω. Every entity has a stable registry identity -- a token kind, a production
index, a node kind -- assigned in declaration order, and the whole grammar has a content address,
`Grammar.digest`, over its canonical JSON form.

The canonical form is of the *semantics*, not the spelling: white space, comments, fragment names
(fragments are inlined) and the equivalent regular-expression spellings `regex.normalize` folds
leave it unchanged; any change to what the grammar accepts, how it tokenizes, how it resolves a
conflict or what tree it builds changes it (`bcir/tests/test_gen_gir.py` drives both halves).

`check` holds the registry laws before anything is built from it (docs/languages/
BCIR_GENERATOR_ROADMAP.md §5): GL1 unique identities, GL2 every reference resolves, GL12 typed
and linear semantic actions, and the reachability of every declared mode. Analyses that need the
automata or the parse tables (GL3-GL5, GL10) live with them.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from . import regex

FORMAT_VERSION = 1
INITIAL = "INITIAL"
EOF_NAME = "$end"
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}", re.ASCII)
#: Words of the notation that cannot name a symbol, a mode or a node kind.
RESERVED = frozenset(
    {
        "grammar",
        "version",
        "encoding",
        "start",
        "limits",
        "lexer",
        "precedence",
        "parser",
        "target",
        "fragment",
        "skip",
        "mode",
        "push",
        "pop",
        "empty",
        "prec",
        "span",
        "append",
        "left",
        "right",
        "nonassoc",
        INITIAL,
    }
)

#: Each limit: (default, hard maximum). The hard maxima are what the generated C's integer
#: widths carry; the notation refuses a value past one rather than truncating it.
LIMITS: dict[str, tuple[int, int]] = {
    "input_bytes": (16 * 1024 * 1024, 1 << 40),
    "token_bytes": (4096, 1 << 30),
    "tokens": (1 << 20, (1 << 32) - 1),
    "stack_depth": (256, 65535),
    "mode_depth": (16, 255),
    "nodes": (1 << 20, (1 << 32) - 2),
    "nfa_states": (65536, 1 << 20),
    "dfa_states": (4096, 65535),
    "lr_states": (4096, 65535),
}

#: The target block's keys and their admitted values; the first value is the default.
TARGET: dict[str, tuple[str, ...]] = {
    "language": ("C23",),
    "allocation": ("caller_arena",),
    "ambiguity": ("reject_unresolved",),
    "strategy": ("auto", "lalr1", "lr1", "ll1"),
    "optimize": ("latency", "size", "throughput"),
    "dispatch": ("auto", "table", "switch"),
    "backup": ("report", "bounded"),
}


class GrammarError(ValueError):
    """A grammar the generator refuses. ``law`` names the Grammar Law it breaks (GL1..GL16, or
    ``syntax`` for the notation itself); ``line`` is 1-based, 0 for the grammar as a whole."""

    def __init__(self, law: str, message: str, line: int = 0) -> None:
        where = f"line {line}: " if line else ""
        super().__init__(f"{where}{law}: {message}")
        self.law = law
        self.message = message
        self.line = line


# --- actions (A) -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Ref:
    """``$i``: the value of the i-th body symbol (1-based)."""

    index: int


@dataclass(frozen=True)
class SpanOf:
    """``span($i)``: the source range of the i-th body symbol, which must be a terminal."""

    index: int


@dataclass(frozen=True)
class Pass:
    """``=> $i``: the production's value is the i-th body symbol's value."""

    index: int


@dataclass(frozen=True)
class Make:
    """``=> Kind(arg, ...)``: a new node of a registered kind (``node.create``)."""

    kind: str
    args: tuple  # of Ref | SpanOf


@dataclass(frozen=True)
class Append:
    """``=> append($i, arg, ...)``: the i-th value, a node, with the arguments appended as
    children (``node.append``); the i-th symbol is a nonterminal whose values are nodes."""

    index: int
    args: tuple  # of Ref | SpanOf


Action = Pass | Make | Append


def action_text(action: Action) -> str:
    """The canonical spelling of an action (the digest covers it)."""

    def arg(a: Ref | SpanOf) -> str:
        return f"${a.index}" if isinstance(a, Ref) else f"span(${a.index})"

    if isinstance(action, Pass):
        return f"${action.index}"
    if isinstance(action, Make):
        return f"{action.kind}({', '.join(arg(a) for a in action.args)})"
    return f"append(${action.index}{''.join(', ' + arg(a) for a in action.args)})"


# --- the registry entities -------------------------------------------------------------------


@dataclass(frozen=True)
class TokenRule:
    """A lexical rule. ``kind`` is its token identity (1..n; 0 is end of input). Rules compete
    by longest match, then by ``kind`` -- the earlier declaration wins a tie (GL3)."""

    name: str
    kind: int
    mode: str
    skip: bool
    pattern: regex.Node
    action: tuple  # () | ("push", mode) | ("pop",) | ("mode", mode)
    line: int = 0


@dataclass(frozen=True)
class Production:
    """``lhs : rhs`` with its effective action (a default action is expanded: a node of kind
    ``lhs`` with every body value as a child, so the two spellings share one identity)."""

    index: int
    lhs: str
    rhs: tuple
    action: Action
    prec: str | None = None
    line: int = 0


@dataclass(frozen=True)
class PrecLevel:
    assoc: str  # "left" | "right" | "nonassoc"
    names: tuple


@dataclass(frozen=True)
class Grammar:
    name: str
    version: int
    encoding: str
    start: str | None
    limits: dict
    modes: tuple  # INITIAL first, then declaration order
    tokens: tuple  # TokenRule, by kind
    precedence: tuple  # PrecLevel, lowest first
    productions: tuple  # Production, by index
    nonterminals: tuple  # first-definition order
    target: dict
    node_kinds: tuple = field(default=())  # registry: first appearance in productions

    # -- identities --------------------------------------------------------------------------

    @property
    def alphabet(self) -> int:
        return regex.ALPHABETS[self.encoding]

    def token(self, name: str) -> TokenRule:
        for t in self.tokens:
            if t.name == name:
                return t
        raise KeyError(name)

    @property
    def terminals(self) -> tuple:
        """The parser's terminals: ``$end`` then every non-skip token, by kind."""
        return (EOF_NAME,) + tuple(t.name for t in self.tokens if not t.skip)

    def is_terminal(self, name: str) -> bool:
        return name == EOF_NAME or any(t.name == name and not t.skip for t in self.tokens)

    def canonical(self) -> dict:
        return {
            "bcir_gen": FORMAT_VERSION,
            "name": self.name,
            "version": self.version,
            "encoding": self.encoding,
            "start": self.start,
            "limits": dict(sorted(self.limits.items())),
            "modes": list(self.modes),
            "tokens": [
                {
                    "name": t.name,
                    "kind": t.kind,
                    "mode": t.mode,
                    "skip": t.skip,
                    "pattern": regex.to_text(t.pattern),
                    "action": list(t.action),
                }
                for t in self.tokens
            ],
            "precedence": [[p.assoc, list(p.names)] for p in self.precedence],
            "productions": [
                {
                    "lhs": p.lhs,
                    "rhs": list(p.rhs),
                    "action": action_text(p.action),
                    "prec": p.prec,
                }
                for p in self.productions
            ],
            "node_kinds": list(self.node_kinds),
            "target": dict(sorted(self.target.items())),
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.canonical(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")

    @property
    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(self.canonical_bytes()).hexdigest()

    # -- precedence --------------------------------------------------------------------------

    def precedence_of(self, name: str) -> tuple[int, str] | None:
        """(level, assoc) of a terminal or a ``prec`` marker; level 1 is the lowest."""
        for level, p in enumerate(self.precedence, start=1):
            if name in p.names:
                return level, p.assoc
        return None

    def production_precedence(self, prod: Production) -> tuple[int, str] | None:
        """A ``prec`` clause's level, else the level of the body's LAST terminal, as Bison
        assigns it ("each rule gets its precedence from the last terminal symbol mentioned in
        the components", Bison manual §5.3.5) -- None when that terminal has none."""
        if prod.prec is not None:
            return self.precedence_of(prod.prec)
        for sym in reversed(prod.rhs):
            if self.is_terminal(sym):
                return self.precedence_of(sym)
        return None


# --- the registry laws -----------------------------------------------------------------------


def _name(kind: str, name: str, line: int) -> None:
    if not NAME.fullmatch(name):
        raise GrammarError(
            "GL1", f"{kind} name `{name}` is not an identifier of at most 64 characters", line
        )
    if name in RESERVED:
        raise GrammarError("GL1", f"`{name}` is a reserved word and cannot name a {kind}", line)


def result_kinds(g: Grammar) -> dict[str, frozenset]:
    """What each nonterminal's value can be: ``("node", K)`` or ``("token", T)``, a least
    fixpoint over the actions (a pass-through takes its symbol's kinds, an append keeps its
    target's)."""
    out: dict[str, set] = {n: set() for n in g.nonterminals}

    def of(sym: str) -> set:
        return {("token", sym)} if g.is_terminal(sym) else out[sym]

    changed = True
    while changed:
        changed = False
        for p in g.productions:
            a = p.action
            if isinstance(a, Make):
                new = {("node", a.kind)}
            elif isinstance(a, Pass):
                new = set(of(p.rhs[a.index - 1]))
            else:
                new = set(of(p.rhs[a.index - 1]))
            if not new <= out[p.lhs]:
                out[p.lhs] |= new
                changed = True
    return {k: frozenset(v) for k, v in out.items()}


def _check_action(g: Grammar, p: Production) -> None:
    n = len(p.rhs)
    a = p.action
    refs: list[int] = []
    if isinstance(a, Pass):
        refs.append(a.index)
    else:
        if isinstance(a, Append):
            refs.append(a.index)
        else:
            _name("node kind", a.kind, p.line)
            if any(t.name == a.kind for t in g.tokens):
                raise GrammarError("GL1", f"node kind `{a.kind}` is also a token's name", p.line)
        for arg in a.args:
            refs.append(arg.index)
            if (
                isinstance(arg, SpanOf)
                and 1 <= arg.index <= n
                and not g.is_terminal(p.rhs[arg.index - 1])
            ):
                raise GrammarError(
                    "GL12",
                    f"span(${arg.index}) names `{p.rhs[arg.index - 1]}`, a nonterminal: a span is a token's",
                    p.line,
                )
    for i in refs:
        if not 1 <= i <= n:
            raise GrammarError(
                "GL12", f"`${i}` is outside the body of `{p.lhs}` ({n} symbols)", p.line
            )
    if len(refs) != len(set(refs)):
        raise GrammarError(
            "GL12", "an action uses each body value at most once (values are linear)", p.line
        )
    if isinstance(a, Append) and g.is_terminal(p.rhs[a.index - 1]):
        raise GrammarError(
            "GL12", f"append(${a.index}, ...) targets a token: append extends a node", p.line
        )


def _children(n: int) -> str:
    return "1 child" if n == 1 else f"{n} children"


def check(g: Grammar) -> Grammar:
    """Hold GL1, GL2 and GL12 over the registry; return the grammar with its node-kind
    registry filled, or raise `GrammarError`."""
    # GL1: identities
    seen: dict[str, str] = {}
    for m in g.modes:
        if m != INITIAL:
            _name("mode", m, 0)
    if len(set(g.modes)) != len(g.modes):
        raise GrammarError("GL1", "a mode is declared twice")
    for t in g.tokens:
        _name("token", t.name, t.line)
        if t.name in seen:
            raise GrammarError("GL1", f"`{t.name}` is declared twice", t.line)
        seen[t.name] = "token"
    for n in g.nonterminals:
        _name("nonterminal", n, 0)
        if n in seen:
            raise GrammarError("GL1", f"`{n}` names both a token and a nonterminal")
        seen[n] = "nonterminal"
    if [t.kind for t in g.tokens] != list(range(1, len(g.tokens) + 1)):
        raise GrammarError("GL1", "token kinds are 1..n in declaration order")
    if [p.index for p in g.productions] != list(range(len(g.productions))):
        raise GrammarError("GL1", "production indices are 0..n-1 in declaration order")
    bodies = set()
    for p in g.productions:
        if (p.lhs, p.rhs) in bodies:
            raise GrammarError(
                "GL1", f"`{p.lhs} : {' '.join(p.rhs) or 'empty'}` is declared twice", p.line
            )
        bodies.add((p.lhs, p.rhs))

    # GL2: references (and every mode reachable, every mode non-empty)
    entered = {INITIAL}
    for t in g.tokens:
        if t.mode not in g.modes:
            raise GrammarError("GL2", f"token `{t.name}` is in undeclared mode `{t.mode}`", t.line)
        if t.action and t.action[0] in ("push", "mode"):
            if t.action[1] not in g.modes:
                raise GrammarError(
                    "GL2", f"`{t.name}` enters undeclared mode `{t.action[1]}`", t.line
                )
            entered.add(t.action[1])
    for m in g.modes:
        if not any(t.mode == m for t in g.tokens):
            raise GrammarError("GL2", f"mode `{m}` has no rules")
        if m not in entered:
            raise GrammarError(
                "GL2", f"mode `{m}` is never entered (no rule pushes or switches to it)"
            )
    if g.productions:
        if g.start not in g.nonterminals:
            raise GrammarError(
                "GL2", f"start symbol `{g.start}` is not a nonterminal of the parser"
            )
    elif g.start is not None:
        raise GrammarError("GL2", "a start symbol without a parser section")
    for p in g.productions:
        if p.lhs not in g.nonterminals:
            raise GrammarError("GL2", f"`{p.lhs}` has a production but is not registered", p.line)
        for sym in p.rhs:
            if sym in g.nonterminals:
                continue
            if any(t.name == sym for t in g.tokens):
                if g.token(sym).skip:
                    raise GrammarError(
                        "GL2", f"`{sym}` is a skip token: the parser never sees it", p.line
                    )
                continue
            raise GrammarError("GL2", f"`{sym}` is neither a token nor a nonterminal", p.line)
    prec_names: set[str] = set()
    markers = {p.prec for p in g.productions if p.prec is not None}
    for level in g.precedence:
        for name in level.names:
            if name in prec_names:
                raise GrammarError("GL1", f"`{name}` appears twice in the precedence block")
            prec_names.add(name)
            if name in seen and seen[name] == "nonterminal":
                raise GrammarError("GL2", f"`{name}` in the precedence block is a nonterminal")
            if name in seen and g.token(name).skip:
                raise GrammarError("GL2", f"`{name}` in the precedence block is a skip token")
            if name not in seen:
                _name("precedence marker", name, 0)
                if name not in markers:
                    raise GrammarError(
                        "GL2",
                        f"`{name}` in the precedence block is no token and no production's `prec`",
                    )
    for p in g.productions:
        if p.prec is not None and p.prec not in prec_names:
            raise GrammarError("GL2", f"`prec {p.prec}` names no precedence level", p.line)

    # GL12: typed, linear actions
    for p in g.productions:
        _check_action(g, p)
    kinds_of = result_kinds(g) if g.productions else {}
    variadic: set[str] = set(g.nonterminals)  # parse-tree kinds (a nonterminal's name) are variadic
    for p in g.productions:
        if isinstance(p.action, Append):
            target = p.rhs[p.action.index - 1]
            results = kinds_of[target]
            if not results:
                raise GrammarError(
                    "GL12",
                    f"the value of `{target}` is never determined (it only passes itself on)",
                    p.line,
                )
            for what, kind in results:
                if what != "node":
                    raise GrammarError(
                        "GL12",
                        f"append(${p.action.index}, ...) may receive token `{kind}`, not a node",
                        p.line,
                    )
                variadic.add(kind)
    arity: dict[str, tuple[int, int]] = {}
    kinds: list[str] = []
    for p in g.productions:
        if isinstance(p.action, Make):
            if p.action.kind not in kinds:
                kinds.append(p.action.kind)
            if p.action.kind in variadic:
                continue
            got = len(p.action.args)
            if p.action.kind in arity and arity[p.action.kind][0] != got:
                first = arity[p.action.kind]
                raise GrammarError(
                    "GL12",
                    f"node kind `{p.action.kind}` is built with {_children(got)} here and {_children(first[0])} at line {first[1]}",
                    p.line,
                )
            arity.setdefault(p.action.kind, (got, p.line))
    return Grammar(**{**g.__dict__, "node_kinds": tuple(kinds)})
