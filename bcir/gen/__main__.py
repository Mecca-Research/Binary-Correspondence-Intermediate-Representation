"""``python -m bcir.gen`` (``bcir-gen``): check, run and emit BCIR-GEN grammars.

    bcir-gen check GRAMMAR [--strategy S]            the report, as JSON
    bcir-gen tokenize GRAMMAR INPUT                  one ``NAME begin length`` line per token
    bcir-gen parse GRAMMAR INPUT [--strategy S]      the tree as an s-expression
    bcir-gen emit-c GRAMMAR --out DIR [--prefix P] [--dispatch table|switch] [--driver]

GRAMMAR is a ``.bgr`` path or ``builtin:NAME`` (arithmetic, json, asn1_lexical). Every exit is a
verdict: 0 the grammar was admitted and the input accepted; 1 the grammar was refused or the input
rejected (the status and offset, or the law and line, are printed); 2 the command could not run
(a usage error, an unreadable file).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import cemit, compiler
from .gir import GrammarError
from .lexer import Status, tokenize
from .parser import parse_bytes, sexpr


def _grammar_text(spec: str) -> str:
    if spec.startswith("builtin:"):
        return compiler.builtin(spec[len("builtin:") :])
    with open(spec, encoding="ascii", newline="") as f:
        return f.read()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bcir-gen", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "tokenize", "parse", "emit-c"):
        p = sub.add_parser(name)
        p.add_argument("grammar")
        if name in ("tokenize", "parse"):
            p.add_argument("input")
        if name in ("check", "parse", "emit-c"):
            p.add_argument("--strategy", choices=("auto", "lalr1", "lr1", "ll1"))
        if name == "emit-c":
            p.add_argument("--out", required=True)
            p.add_argument("--prefix")
            p.add_argument("--dispatch", choices=cemit.LAYOUTS)
            p.add_argument(
                "--driver", action="store_true", help="also write the hosted test harness"
            )
    args = ap.parse_args(argv)
    try:
        text = _grammar_text(args.grammar)
    except (OSError, UnicodeDecodeError, KeyError) as exc:
        print(f"bcir-gen: cannot read grammar: {exc}", file=sys.stderr)
        return 2
    try:
        c = compiler.compile_text(text, getattr(args, "strategy", None))
    except GrammarError as exc:
        print(f"bcir-gen: grammar refused: {exc}", file=sys.stderr)
        return 1
    if args.cmd == "check":
        json.dump(compiler.report(c), sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0
    if args.cmd == "emit-c":
        try:
            files = cemit.emit(c.grammar, c.lex, c.parse, prefix=args.prefix, layout=args.dispatch)
            if args.driver:
                prefix = next(iter(files))[:-2]
                files[f"{prefix}_driver.c"] = cemit.emit_driver(prefix, c.parse is not None)
        except GrammarError as exc:
            print(f"bcir-gen: {exc}", file=sys.stderr)
            return 2
        try:
            os.makedirs(args.out, exist_ok=True)
            for name, body in files.items():
                with open(os.path.join(args.out, name), "w", encoding="ascii", newline="\n") as f:
                    f.write(body)
        except OSError as exc:
            print(f"bcir-gen: cannot write: {exc}", file=sys.stderr)
            return 2
        print(
            cemit.artifact_digest({k: v for k, v in files.items() if not k.endswith("_driver.c")})
        )
        return 0
    try:
        with open(args.input, "rb") as f:
            data = f.read()
    except OSError as exc:
        print(f"bcir-gen: cannot read input: {exc}", file=sys.stderr)
        return 2
    if args.cmd == "tokenize":
        toks, status, offset = tokenize(c.lex, data)
        for t in toks:
            print(f"{c.lex.names[t.kind]} {t.begin} {t.length}")
        print(f"status {status.name} {offset}")
        return 0 if status == Status.COMPLETE else 1
    if c.parse is None:
        print("bcir-gen: this grammar has no parser section", file=sys.stderr)
        return 2
    status, offset, tree = parse_bytes(c.lex, c.parse, data)
    print(f"status {status.name} {offset}")
    if tree is not None:
        print("tree " + sexpr(tree, c.lex.names))
    return 0 if status == Status.COMPLETE else 1


if __name__ == "__main__":
    sys.exit(main())
