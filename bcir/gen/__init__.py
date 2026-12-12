"""BCIR-GEN: the grammar compiler (docs/languages/BCIR_GENERATOR_ROADMAP.md).

Lexical analysis, parsing and state-machine execution as one optimizable pipeline:

    notation (.bgr) --notation--> GIR (gir) --automata--> minimal DFA --lexer--> tokens
                                      \\--analysis / lr / ll1--> parse tables --parser--> AST
    tables --cemit--> freestanding, heap-free C23 (the second rail, held to this one)

The Python modules are the executable reference. `python -m bcir.gen` is the command line.
"""

from __future__ import annotations

from .gir import Grammar, GrammarError
from .notation import parse as parse_grammar

__all__ = ["Grammar", "GrammarError", "parse_grammar"]
