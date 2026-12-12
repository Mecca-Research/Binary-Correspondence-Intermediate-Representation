"""ABNF-8: generated C recognition through BCIR-GEN's C rail (GEN-18's ABNF importer, first cut).

A **regular** root -- one whose closure has no recursion -- inlines to a regular expression over
octets, and BCIR-GEN compiles it as it compiles any lexer: Thompson NFA, subset construction,
minimization, tables, and the C emitter (`bcir.gen.cemit`), never hand-written C. The importer
declares two token rules:

1. `root` -- the root's language, less the empty string (a token rule matches at least one octet);
2. `viable` -- every non-empty prefix of a word of that language (`prefixes`, a syntactic prefix
   closure).

BCIR-GEN's scanner takes the longest match, and a tie goes to the earlier rule. So the first token
over an input is `root` covering all of it exactly when the input is in the language. Otherwise
it is the longest viable prefix: that token's end is the first octet nothing can consume (ABNF-3's
`SYNTAX`, "invalid"), or the input's end ("truncated"). The empty input is the grammar's own
nullability, which the generator records. A prefix-closed language makes `viable` redundant (GL3
refuses a rule no input reaches), and then only `root` is declared.

`P_abnf_recognize` (written by `driver_c`, over the generated `P_lex_next`) answers in BCIR-GEN's
statuses. `recognize_reference` runs the same plan over the Python scanner
(`bcir.gen.lexer.Scanner`), so three rails give one verdict and one offset: ABNF-3's chart, the
Python tables, and the generated C (`bcir/tests/test_abnf_native.py`).

**What the C rail does not do yet, stated.** It decides membership. Counting derivations
(`AMBIGUOUS`) and captures for a binding stay on the reference rail, since BCIR-GEN's captures are
GEN-6's. A root whose closure recurses is refused at generation by name: a DFA cannot recognize
it, and a character-level LR import is GEN-18's next format.
"""

from __future__ import annotations

from bcir.gen import cemit, gir, lexer
from bcir.gen import regex as X

from . import grammar as G
from . import recognize as RC


class NotRegular(G.AbnfGrammarError):
    """A root ABNF-8's DFA rail cannot take, named."""


def _mask(lo: int, hi: int) -> int:
    return ((1 << (hi + 1)) - 1) & ~((1 << lo) - 1)


def to_regex(g: G.Grammar, root: str, encoding: str = "octet"):
    """The root's language as a BCIR-GEN regular expression, references inlined."""
    compiled = RC.Compiled(g, root, encoding)  # ABNF-2's validation and the octet lowering
    p = compiled.program
    active: list = []
    memo: dict = {}

    def nt(n: int):
        if n in memo:
            return memo[n]
        if n in active:
            names = [p.names[a] or "(group)" for a in active[active.index(n) :] if p.rule_of[a]]
            raise NotRegular(
                f"rule {' -> '.join(names) or p.names[n]} is recursive, so {root} is not regular: "
                f"ABNF-8's DFA rail takes a root whose closure does not recurse",
                [root],
            )
        active.append(n)
        if p.kind[n] == "r":
            child, lo, hi = p.rep[n]
            if (hi or lo) > X.MAX_REPEAT:
                raise NotRegular(
                    f"a repeat bound past {X.MAX_REPEAT} (BCIR-GEN's regex bound)", [root]
                )
            out = X.Rep(sym(child), lo, hi)
        else:
            arms = [
                X.Cat(tuple(sym(s) for s in p.syms[prod])) if p.syms[prod] else X.Eps()
                for prod in p.prods[n]
            ]
            out = arms[0] if len(arms) == 1 else X.Alt(tuple(arms))
        active.pop()
        memo[n] = out
        return out

    def sym(s):
        return X.Sym(s[1]) if s[0] == RC._TERM else nt(s[1])

    return X.normalize(nt(p.root)), compiled


_EMPTY = None  # the empty language


def _cat(a, b):
    if a is _EMPTY or b is _EMPTY:
        return _EMPTY
    return X.Cat((a, b))


def _alt(*xs):
    xs = [x for x in xs if x is not _EMPTY]
    if not xs:
        return _EMPTY
    return xs[0] if len(xs) == 1 else X.Alt(tuple(xs))


def nonempty(r):
    """The non-empty words of `r` (None for none)."""
    if isinstance(r, X.Sym):
        return r
    if isinstance(r, X.Eps):
        return _EMPTY
    if isinstance(r, X.Alt):
        return _alt(*(nonempty(x) for x in r.items))
    if isinstance(r, X.Cat):
        head, rest = r.items[0], (X.Cat(r.items[1:]) if len(r.items) > 2 else r.items[1])
        first = _cat(nonempty(head), rest)
        return _alt(first, nonempty(rest)) if X.nullable(head) else first
    if isinstance(r, X.Rep):
        if r.hi == 0:
            return _EMPTY
        tail = X.Rep(r.item, max(r.lo - 1, 0), None if r.hi is None else r.hi - 1)
        return _cat(nonempty(r.item), tail)
    raise TypeError(type(r).__name__)  # pragma: no cover


def prefixes(r):
    """Every prefix of a word of `r`, the empty one included (a syntactic prefix closure)."""
    if isinstance(r, X.Sym):
        return X.Alt((X.Eps(), r))
    if isinstance(r, X.Eps):
        return r
    if isinstance(r, X.Alt):
        return X.Alt(tuple(prefixes(x) for x in r.items))
    if isinstance(r, X.Cat):
        head, rest = r.items[0], (X.Cat(r.items[1:]) if len(r.items) > 2 else r.items[1])
        return X.Alt((prefixes(head), X.Cat((head, prefixes(rest)))))
    if isinstance(r, X.Rep):
        if r.hi == 0:
            return X.Eps()
        return X.Cat((X.Rep(r.item, 0, None if r.hi is None else r.hi - 1), prefixes(r.item)))
    raise TypeError(type(r).__name__)  # pragma: no cover


#: BCIR-GEN's budgets for an imported root: inputs and tokens as long as the stream (a token is
#: the whole message), automata held to BCIR-GEN's defaults -- a bounded repeat nested in a bounded
#: repeat multiplies in a Thompson NFA, and past the budget BCIR-GEN refuses the root by name
#: (GL16) rather than spend the memory.
_BIG = {"input_bytes": 1 << 40, "token_bytes": 1 << 30}


class Plan:
    """A regular root, imported: the BCIR-GEN grammar, its tables, and the root's nullability."""

    def __init__(
        self, g: G.Grammar, root: str, name: str = "abnf", encoding: str = "octet", budget=None
    ):
        pattern, compiled = to_regex(g, root, encoding)
        self.root = root
        self.compiled = compiled
        self.nullable = X.nullable(pattern)
        body = nonempty(pattern)
        if body is _EMPTY:
            raise NotRegular(
                f"{root} matches only the empty string; there is no token to scan", [root]
            )
        viable = nonempty(prefixes(pattern))
        limits = {k: v[0] for k, v in gir.LIMITS.items()} | _BIG | dict(budget or {})
        self.grammar = None
        for rules in ((("root", body), ("viable", viable)), (("root", body),)):
            g2 = gir.Grammar(
                name=name,
                version=1,
                encoding="BYTE",
                start=None,
                limits=limits,
                modes=(gir.INITIAL,),
                tokens=tuple(
                    gir.TokenRule(n, k + 1, gir.INITIAL, False, X.normalize(pat), ())
                    for k, (n, pat) in enumerate(rules)
                ),
                precedence=(),
                productions=(),
                nonterminals=(),
                target={},
            )
            try:
                g2 = gir.check(g2)
                self.tables = lexer.LexTables.build(g2)
            except gir.GrammarError as exc:
                if "GL3" in str(exc):
                    continue  # a prefix-closed language: `viable` adds nothing
                raise NotRegular(f"BCIR-GEN refused {root}: {exc}", [root]) from None
            self.grammar = g2
            break
        self.prefix_closed = len(self.grammar.tokens) == 1


def recognize_reference(plan: Plan, data: bytes, cuts=()) -> tuple:
    """(status, offset, reason) by the plan over BCIR-GEN's Python scanner, fed in windows split at
    `cuts`: ABNF-3's verdict less the count (COMPLETE for every accepted input)."""
    from bcir.gen.lexer import Status

    if not data:
        return (Status.COMPLETE, 0, "") if plan.nullable else (Status.SYNTAX, 0, "truncated")
    s = lexer.Scanner(plan.tables)
    bounds = sorted({c for c in cuts if 0 < c < len(data)}) + [len(data)]
    fed = 0
    k = 0
    while True:
        base = s.retain_from
        fed = bounds[k]
        status, tok = s.next(data[base:fed], base, fed == len(data))
        if status == Status.NEED_INPUT:
            k += 1
            continue
        break
    if status == Status.OK:
        if tok.kind == 1 and tok.length == len(data):
            return (Status.COMPLETE, 0, "")
        end = tok.begin + tok.length
        return (Status.SYNTAX, end, "truncated" if end == len(data) else "invalid")
    if status == Status.SYNTAX:
        return (Status.SYNTAX, 0, "invalid")
    return (status, s.error_offset, status.name.lower())


def driver_c(prefix: str, plan: Plan) -> str:
    """The ABNF recognition entry point over the generated scanner, fed one window at a time."""
    P, U = prefix, prefix.upper()
    return f"""/* {P}_abnf.c -- ABNF-8's recognition entry over the BCIR-GEN scanner {P}.c (generated by
 * bcir.frontends.abnf.native from root `{plan.root}`; do not edit). Token 1 is the root's
 * language less the empty string{"" if plan.prefix_closed else ", token 2 its non-empty viable prefixes"}. */
#include "{P}.h"

/* Statuses as BCIR-GEN's; *offset as ABNF-3's: the first octet nothing can consume, or the
 * length when the input ends inside the root (*truncated set). */
int {P}_abnf_recognize(const uint8_t *data, size_t n, const size_t *cuts, size_t ncuts,
                      uint64_t *offset, int *truncated) {{
    {P}_lexer lx;
    bcir_token_v1 tok;
    size_t k = 0, fed;
    *offset = 0;
    *truncated = 0;
    if (n == 0) {{
        *truncated = {0 if plan.nullable else 1};
        return {"BCIR_PARSE_COMPLETE" if plan.nullable else "BCIR_PARSE_SYNTAX"};
    }}
    {P}_lexer_init(&lx, 0);
    for (;;) {{
        uint64_t base = {P}_lexer_retain_from(&lx);
        bcir_window_v1 w;
        int st;
        fed = (k < ncuts && cuts[k] > base && cuts[k] < n) ? cuts[k] : n;
        w.data = data + base;
        w.base = base;
        w.length = (size_t)(fed - base);
        w.generation = 0;
        w.at_end = fed == n;
        st = (int){P}_lex_next(&lx, &w, &tok);
        if (st == BCIR_PARSE_NEED_INPUT) {{
            k++;
            continue;
        }}
        if (st == BCIR_PARSE_OK) {{
            uint64_t end = tok.begin + tok.length;
            if (tok.kind == {U}_TOK_root && tok.length == n) return BCIR_PARSE_COMPLETE;
            *offset = end;
            *truncated = end == n;
            return BCIR_PARSE_SYNTAX;
        }}
        if (st == BCIR_PARSE_SYNTAX) return BCIR_PARSE_SYNTAX;
        *offset = lx.error_offset;
        return st;
    }}
}}
"""


def emit(plan: Plan, prefix: str = "abnf") -> dict:
    """The generated C: BCIR-GEN's scanner (`<prefix>.h`, `<prefix>.c`) and the entry point."""
    files = cemit.emit(plan.grammar, plan.tables, None, prefix=prefix)
    files[f"{prefix}_abnf.c"] = driver_c(prefix, plan)
    return files


def plan_for(text: str, root: str, **kw) -> Plan:
    return Plan(G.load(text), root, **kw)


__all__ = [
    "NotRegular",
    "Plan",
    "driver_c",
    "emit",
    "nonempty",
    "plan_for",
    "prefixes",
    "recognize_reference",
    "to_regex",
]
