"""The BCIR-GEN pipeline in one call, its report, and the packaged grammars.

`compile_text` runs GEN-1 (notation -> GIR), GEN-3 (automata), GEN-5 (modes, in the tables) and,
when the grammar has a parser section, GEN-7..GEN-10 (analysis, admission, LR tables). `report`
states what was built in exact, deterministic numbers -- counts and table sizes at the emitted
integer widths -- the ``exact`` rows a later K_BCIR pricing (GEN-13) starts from. Sizes are
static: no number here is a measurement of speed, and none is labelled one.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

from . import automata, cemit, gir, notation
from .lexer import LexTables
from .parser import ParseTables, compile_parser

#: The grammars that ship with the package (`bcir/gen/grammars/*.bgr`), by name.
BUILTIN = ("arithmetic", "json", "asn1_lexical")


def builtin(name: str) -> str:
    if name not in BUILTIN:
        raise KeyError(f"no packaged grammar {name!r} (one of {', '.join(BUILTIN)})")
    return (
        resources.files("bcir.gen").joinpath("grammars", f"{name}.bgr").read_text(encoding="ascii")
    )


@dataclass(frozen=True)
class Compiled:
    grammar: gir.Grammar
    automaton: automata.Automaton
    lex: LexTables
    parse: ParseTables | None


def compile_grammar(g: gir.Grammar, strategy: str | None = None) -> Compiled:
    auto = automata.compile_lexer(g)
    lex = LexTables.build(g, auto)
    parse = compile_parser(g, strategy) if g.productions else None
    return Compiled(g, auto, lex, parse)


def compile_text(text: str, strategy: str | None = None) -> Compiled:
    return compile_grammar(notation.parse(text), strategy)


def _width(maximum: int) -> int:
    return 1 if maximum <= 0xFF else 2 if maximum <= 0xFFFF else 4


def report(c: Compiled) -> dict:
    """What was built, in exact numbers (deterministic: the same grammar, the same report)."""
    a = c.automaton
    states, classes = a.states, a.partition.count
    w = _width(states - 1)
    live = sum(1 for row in a.trans for t in row if t != automata.DEAD)
    lex = {
        "tokens": len(c.grammar.tokens),
        "modes": list(c.grammar.modes),
        "nfa_states": a.nfa_states,
        "subset_states": a.subset_states,
        "dfa_states": states,
        "octet_classes": classes,
        "max_backup": {m: b for m, b in zip(c.grammar.modes, a.backup)},
        "linear": a.max_backup is not None,
        "table_bytes": {
            # the blueprint's transition-table laboratory, at the emitted widths
            "dense_octet": states * 256 * w,
            "class_compressed": 256 + states * classes * w,
            "sparse_model": 8 * live + 4 * states,
        },
        "live_transitions": live,
    }
    out = {
        "grammar": c.grammar.name,
        "version": c.grammar.version,
        "digest": c.grammar.digest,
        "encoding": c.grammar.encoding,
        "lexer": lex,
    }
    if c.parse is not None:
        p = c.parse
        av = max((v for row in p.action for v in row), default=0)
        gv = max((v for row in p.goto for v in row), default=0)
        out["parser"] = {
            "strategy": p.strategy,
            "verdicts": p.verdicts,
            "states": p.states,
            "productions": len(p.prod_len),
            "nonterminals": len(p.nonterminals),
            "node_kinds": list(p.node_kinds),
            "resolved_by_precedence": len(p.resolved),
            "table_bytes": {
                "action": p.states * len(p.action[0]) * _width(av),
                "goto": p.states * max(1, len(p.goto[0])) * _width(gv),
            },
        }
    out["artifacts"] = {
        layout: cemit.artifact_digest(cemit.emit(c.grammar, c.lex, c.parse, layout=layout))
        for layout in cemit.LAYOUTS
    }
    return out
