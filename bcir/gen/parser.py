"""The reference parser (GEN-9..GEN-12): strategy selection, typed actions, the bounded push parser.

`compile_parser` establishes which strategies a grammar admits before it considers any of them
(the blueprint's order: admissibility, then price):

    analyze (GEN-7) -> LL(1) table, LALR(1) and canonical LR(1) tables, each admitted or refused
    with its evidence -> a requested strategy that is inadmissible is a refusal; ``auto`` takes
    the admissible LR strategy with the smaller table (LALR(1) when both are admitted)

`Parser` is a push parser: the caller hands it one token at a time (``$end`` last) and it never
holds a token array, so a scanner and a parser compose with no intermediate buffer (the
blueprint's fused mode; `parse_bytes` is that composition). Its stack is bounded by
``limits.stack_depth`` and its tree by ``limits.nodes``; running out of either is ``LIMIT``, never
``SYNTAX`` -- exceeding a budget says nothing about the input's grammaticality.

The tree is built from the grammar's typed actions only (GL12): a node of a registered kind, a
pass-through, an append to a node, a token leaf and a token's span. No action executes host code.
Values are linear, so ``append`` extends its node in place. The node budget counts records the
way the C rail allocates them: one per created node, one per token or span placed as a child, and
one for an accepted bare token.

The canonical printed form, shared by both rails' differential:

    (Kind child ...)     a node        NAME@begin+length   a token      @begin+length   a span
"""

from __future__ import annotations

from dataclasses import dataclass

from . import analysis as an
from . import gir, lr
from .gir import GrammarError
from .lexer import LexTables, Scanner, Status, Token

#: Production action opcodes and argument kinds, shared with the C tables.
ACT_PASS, ACT_MAKE, ACT_APPEND = 0, 1, 2
ARG_REF, ARG_SPAN = 0, 1


class Node:
    __slots__ = ("kind", "children")

    def __init__(self, kind: str, children: list):
        self.kind = kind
        self.children = children


@dataclass(frozen=True)
class Span:
    begin: int
    length: int


def sexpr(value, names) -> str:
    """The canonical text of a value (iterative: trees can be deep)."""
    out: list[str] = []
    stack: list = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, Token):
            out.append(f"{names[v.kind]}@{v.begin}+{v.length}")
        elif isinstance(v, Span):
            out.append(f"@{v.begin}+{v.length}")
        else:
            out.append("(" + v.kind)
            stack.append(")")
            for child in reversed(v.children):
                stack.append(child)
                stack.append(" ")
    return "".join(out)


@dataclass(frozen=True)
class ParseTables:
    strategy: str
    states: int
    action: tuple
    goto: tuple
    nonterminals: tuple
    node_kinds: tuple
    prod_lhs: tuple  # nonterminal index
    prod_len: tuple
    prod_op: tuple  # ACT_*
    prod_kind: tuple  # node kind index for ACT_MAKE
    prod_target: tuple  # body index (0-based) for ACT_PASS / ACT_APPEND
    prod_args: tuple  # tuple of ((ARG_*, body index 0-based), ...)
    limits: dict
    resolved: tuple
    verdicts: dict  # strategy -> "admitted" | refusal evidence

    @property
    def table_cells(self) -> int:
        return self.states * (len(self.action[0]) + len(self.goto[0]))


def _encode_actions(g: gir.Grammar):
    nts = {n: i for i, n in enumerate(g.nonterminals)}
    kinds = {k: i for i, k in enumerate(g.node_kinds)}
    lhs, length, op, kind, target, args = [], [], [], [], [], []
    for p in g.productions:
        a = p.action
        lhs.append(nts[p.lhs])
        length.append(len(p.rhs))
        if isinstance(a, gir.Pass):
            op.append(ACT_PASS)
            kind.append(0)
            target.append(a.index - 1)
            args.append(())
            continue
        op.append(ACT_MAKE if isinstance(a, gir.Make) else ACT_APPEND)
        kind.append(kinds[a.kind] if isinstance(a, gir.Make) else 0)
        target.append(a.index - 1 if isinstance(a, gir.Append) else 0)
        args.append(
            tuple((ARG_SPAN if isinstance(x, gir.SpanOf) else ARG_REF, x.index - 1) for x in a.args)
        )
    return tuple(lhs), tuple(length), tuple(op), tuple(kind), tuple(target), tuple(args)


def compile_parser(g: gir.Grammar, strategy: str | None = None) -> ParseTables:
    """Admit, then choose, then build. ``strategy`` overrides the grammar's ``target.strategy``."""
    strategy = strategy or g.target["strategy"]
    a = an.analyze(g)
    verdicts: dict[str, str] = {}
    built: dict[str, lr.Tables] = {}
    ll = an.ll1(g, a)
    verdicts["ll1"] = "admitted" if ll.admissible else "refused: " + an.ll1_evidence(g, ll, a)
    for name, construct in (("lalr1", lr.lalr1), ("lr1", lr.canonical_lr1)):
        if strategy not in ("auto", name):
            continue
        try:
            built[name] = lr.tables(g, construct(g, a), a)
            verdicts[name] = "admitted"
        except GrammarError as exc:
            if exc.law == "GL16" and strategy == name:
                raise
            verdicts[name] = f"refused: {exc.law}: {exc.message}"
    if strategy == "ll1":
        if not ll.admissible:
            raise GrammarError("GL5", "strategy ll1 is inadmissible: " + an.ll1_evidence(g, ll, a))
        raise GrammarError(
            "GL5",
            "strategy ll1 is admitted by the analysis; its table driver is the reference (LL1Parser), "
            "and generated code for it is GEN-8b: use lalr1 or lr1 to emit",
        )
    if strategy in ("lalr1", "lr1") and strategy not in built:
        raise GrammarError("GL5", f"strategy {strategy} is inadmissible: {verdicts[strategy]}")
    if not built:
        raise GrammarError(
            "GL5",
            "no LR strategy is admissible: " + "; ".join(f"{k}: {v}" for k, v in verdicts.items()),
        )
    chosen = min(built, key=lambda k: (built[k].states, k != "lalr1"))
    t = built[chosen]
    lhs, length, op, kind, target, args = _encode_actions(g)
    return ParseTables(
        strategy=chosen,
        states=t.states,
        action=t.action,
        goto=t.goto,
        nonterminals=g.nonterminals,
        node_kinds=g.node_kinds,
        prod_lhs=lhs,
        prod_len=length,
        prod_op=op,
        prod_kind=kind,
        prod_target=target,
        prod_args=args,
        limits=dict(g.limits),
        resolved=t.resolved,
        verdicts=verdicts,
    )


def apply_action(
    t: ParseTables, body: list, p: int, records: int, budget: int
) -> tuple[bool, object, int]:
    """Production ``p``'s typed action over its body values: ``(within budget, value, records)``.
    The one implementation both drivers use (LR and LL(1)), mirrored by the C rail's reduce."""
    op = t.prod_op[p]
    if op == ACT_PASS:
        return True, body[t.prod_target[p]], records
    if op == ACT_MAKE:
        if records >= budget:
            return False, None, records
        records += 1
    children = []
    for what, i in t.prod_args[p]:
        v = body[i]
        if what == ARG_SPAN:
            v = Span(v.begin, v.length)
        if not isinstance(v, Node):
            if records >= budget:
                return False, None, records
            records += 1
        children.append(v)
    if op == ACT_MAKE:
        return True, Node(t.node_kinds[t.prod_kind[p]], children), records
    node = body[t.prod_target[p]]
    node.children.extend(children)
    return True, node, records


class Parser:
    """The LR push parser: `push` one token at a time; ``$end`` is a Token of kind 0."""

    def __init__(self, tables: ParseTables, capacity: int | None = None):
        self.t = tables
        #: the record budget: limits.nodes, or a smaller caller arena (the C rail's capacity)
        self.budget = min(
            tables.limits["nodes"], tables.limits["nodes"] if capacity is None else capacity
        )
        self.states = [0]
        self.values: list = [None]
        self.records = 0
        self.status = Status.OK
        self.error_offset = 0
        self.result = None

    def _fail(self, status: Status, offset: int) -> Status:
        self.status = status
        self.error_offset = offset
        return status

    def push(self, token: Token) -> Status:
        if self.status != Status.OK:
            return self.status
        t = self.t
        while True:
            value = t.action[self.states[-1]][token.kind] if token.kind < len(t.action[0]) else 0
            tag, x = lr.decode(value)
            if tag == lr.SHIFT:
                if len(self.states) - 1 >= t.limits["stack_depth"]:
                    return self._fail(Status.LIMIT, token.begin)
                self.states.append(x)
                self.values.append(token)
                return Status.OK
            if tag == lr.REDUCE:
                n = t.prod_len[x]
                ok, value, self.records = apply_action(
                    t,
                    self.values[len(self.values) - n :] if n else [],
                    x,
                    self.records,
                    self.budget,
                )
                if not ok:
                    return self._fail(Status.LIMIT, token.begin)
                if n:
                    del self.states[-n:]
                    del self.values[-n:]
                if len(self.states) - 1 >= t.limits["stack_depth"]:
                    return self._fail(Status.LIMIT, token.begin)
                target = t.goto[self.states[-1]][t.prod_lhs[x]]
                if target == 0:  # no LR table built here has this; the C rail checks it too
                    return self._fail(Status.INTERNAL, token.begin)
                self.states.append(target - 1)
                self.values.append(value)
                continue
            if tag == lr.ACCEPT:
                result = self.values[-1]
                if not isinstance(result, Node):
                    if self.records >= self.budget:
                        return self._fail(Status.LIMIT, token.begin)
                    self.records += 1
                self.result = result
                self.status = Status.COMPLETE
                return Status.COMPLETE
            return self._fail(Status.SYNTAX, token.begin)


def parse_bytes(
    lex: LexTables, tables: ParseTables, data: bytes, sizes=None, capacity: int | None = None
):
    """The fused pipeline: scanner -> push parser, no token array. Returns
    ``(status, offset, tree)``; with ``sizes`` the input arrives in chunks of those sizes, and
    ``capacity`` bounds the tree's records as a caller arena does."""
    scanner = Scanner(lex)
    parser = Parser(tables, capacity)
    fed = len(data) if sizes is None else 0
    sizes = list(sizes or [1])
    i = 0
    while True:
        base = scanner.retain_from
        status, tok = scanner.next(data[base:fed], base, fed >= len(data))
        if status == Status.NEED_INPUT:
            fed = min(len(data), fed + max(1, sizes[i % len(sizes)]))
            i += 1
            continue
        if status == Status.COMPLETE:
            tok = Token(0, len(data), 0)
        elif status != Status.OK:
            return status, scanner.error_offset, None
        verdict = parser.push(tok)
        if verdict == Status.COMPLETE:
            return Status.COMPLETE, 0, parser.result
        if verdict != Status.OK:
            return verdict, parser.error_offset, None


class LL1Parser:
    """The LL(1) table driver (GEN-8's reference), building the same tree as `Parser`.

    Prediction pushes a production's body and a reduce marker; the marker applies the same
    action the LR parser applies (`apply_action`), so on a grammar both admit the two trees are
    identical. Its prediction stack -- symbols and markers together -- holds at most twice
    ``limits.stack_depth`` entries."""

    def __init__(self, g: gir.Grammar, tables: ParseTables, table: an.LL1):
        if not table.admissible:
            raise GrammarError("GL5", "strategy ll1 is inadmissible for this grammar")
        self.g = g
        self.t = tables
        self.table = table
        self.names = (gir.EOF_NAME,) + tuple(tok.name for tok in g.tokens)
        self.stack: list = [("sym", g.start)]
        self.values: list = []
        self.records = 0
        self.status = Status.OK
        self.error_offset = 0
        self.result = None

    def push(self, token: Token) -> Status:
        if self.status != Status.OK:
            return self.status
        name = self.names[token.kind]
        limit = self.t.limits["stack_depth"]
        while True:
            if not self.stack:
                if token.kind == 0:
                    self.result = self.values[-1]
                    if not isinstance(self.result, Node):
                        if self.records >= self.t.limits["nodes"]:
                            self.status, self.error_offset = Status.LIMIT, token.begin
                            return self.status
                        self.records += 1
                    self.status = Status.COMPLETE
                    return Status.COMPLETE
                self.status, self.error_offset = Status.SYNTAX, token.begin
                return self.status
            what, x = self.stack.pop()
            if what == "reduce":
                n = self.t.prod_len[x]
                ok, value, self.records = apply_action(
                    self.t,
                    self.values[len(self.values) - n :] if n else [],
                    x,
                    self.records,
                    self.t.limits["nodes"],
                )
                if not ok:
                    self.status, self.error_offset = Status.LIMIT, token.begin
                    return self.status
                if n:
                    del self.values[-n:]
                self.values.append(value)
                continue
            if self.g.is_terminal(x):
                if x != name:
                    self.status, self.error_offset = Status.SYNTAX, token.begin
                    return self.status
                self.values.append(token)
                return Status.OK
            p = self.table.table.get((x, name))
            if p is None:
                self.status, self.error_offset = Status.SYNTAX, token.begin
                return self.status
            self.stack.append(("reduce", p))
            self.stack.extend(("sym", s) for s in reversed(self.g.productions[p].rhs))
            if len(self.stack) > 2 * limit:
                self.status, self.error_offset = Status.LIMIT, token.begin
                return self.status
