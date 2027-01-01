#!/usr/bin/env python3
"""asn1 -- transcode, validate and lay out ASN.1 values under every rule BCIR builds (IF-7).

    python3 tools/asn1/cli.py transcode -m MODULE.asn1 [-m ...] -t TYPE --from RULE --to RULE
    python3 tools/asn1/cli.py validate  -m MODULE.asn1 [-m ...] -t TYPE --rule RULE
    python3 tools/asn1/cli.py layout    -m MODULE.asn1 [-m ...] -t TYPE --rule uper|aper|coer [--json]
    python3 tools/asn1/cli.py view      -m MODULE.asn1 [-m ...] -t TYPE [--rule uper|coer] [--prefix P]
    python3 tools/asn1/cli.py rules

The input is read from stdin and the output written to stdout, as octets, or as hex text with
`--hex`. RULE is one of der, ber (decode only), coer, boer, uper, aper, buper, baper, cxer, xer,
cjer, jer: a canonical rule's decoder is strict, so a second spelling is refused. The JSON rules follow
the JER encoding instructions that a module gives; XER's are EXTENDED-XER's, which is none of the rules, and a
module with any is read without them, which stderr says. `view` writes the C header that reads a field of a type
where it lies (`bcir/asn1/views.py`): a record's under COER, an array's under UPER or COER.

Exit status (every exit a verdict):
    0  transcoded, valid, laid out, or the header written
    1  the input is refused: not an encoding under the rule, or a value outside its constraints; or the type has
       no fixed places, so it has no view
    2  the request could not be run: a module that does not compile, an unknown type or rule
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(
    0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
)


#: What `--earlier` says: a form that an earlier edition of X.680 allowed (`parser.EARLIER`).
_EARLIER = (
    'a form of an earlier edition of X.680 to read, by the clause that refuses it ("X.680 51.8.3")'
)


def _types(paths: list[str], earlier: list[str]) -> dict:
    from bcir.frontends.asn1 import compile_module
    from bcir.frontends.asn1.parser import earlier_readings

    read = earlier_readings(earlier)
    types: dict = {}
    for path in paths:
        with open(path, encoding="utf-8-sig") as f:  # a byte order mark is no part of the text
            lowered = compile_module(f.read(), path, None, read)
        types.update(lowered.module.types)
        for said in lowered.index.node.passed_over():
            print(f"asn1: {path}:{said}", file=sys.stderr)
    return types


def _read(args) -> bytes:
    data = sys.stdin.buffer.read()
    if args.hex:
        return bytes.fromhex(data.decode("ascii").strip() or "")
    return data


def _write(args, octets: bytes) -> None:
    if args.hex:
        sys.stdout.write(octets.hex() + "\n")
    else:
        sys.stdout.buffer.write(octets)


def main(argv: list[str] | None = None) -> int:
    from bcir.asn1 import tool
    from bcir.asn1.layout import LAYOUT_RULES, layout
    from bcir.asn1.tags import Asn1Error

    parser = argparse.ArgumentParser(prog="asn1", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("transcode", "validate", "layout"):
        p = sub.add_parser(name)
        p.add_argument("-m", "--module", action="append", required=True, help="an ASN.1 module")
        p.add_argument("-t", "--type", required=True, help="the type the value is of")
        p.add_argument("--hex", action="store_true", help="hex text in and out, not octets")
        p.add_argument("--earlier", action="append", default=[], metavar="FORM", help=_EARLIER)
        if name == "transcode":
            p.add_argument("--from", dest="source", required=True, choices=tool.RULE_NAMES)
            p.add_argument("--to", dest="target", required=True, choices=tool.RULE_NAMES)
        elif name == "validate":
            p.add_argument("--rule", required=True, choices=tool.RULE_NAMES)
        else:
            p.add_argument("--rule", required=True, choices=tuple(LAYOUT_RULES))
            p.add_argument("--json", action="store_true", help="the report as JSON")
    p = sub.add_parser("view")
    p.add_argument("-m", "--module", action="append", required=True, help="an ASN.1 module")
    p.add_argument("-t", "--type", required=True, help="the type whose encodings have fixed places")
    p.add_argument("--rule", choices=("uper", "coer"), help="an array's rule; a record's is coer")
    p.add_argument("--prefix", default="v_", help="what the header's names begin with")
    p.add_argument("--earlier", action="append", default=[], metavar="FORM", help=_EARLIER)
    sub.add_parser("rules")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    if args.command == "rules":
        print("\n".join(tool.RULE_NAMES))
        return 0
    try:
        types = _types(args.module, args.earlier)
    except (OSError, Asn1Error, Exception) as exc:  # noqa: BLE001 - a module that does not compile
        print(f"asn1: {exc}", file=sys.stderr)
        return 2
    if args.type not in types:
        print(f"asn1: no type {args.type!r} in {', '.join(args.module)}", file=sys.stderr)
        return 2
    kind = types[args.type]
    if args.command == "view":
        from bcir.asn1 import views

        try:
            sys.stdout.write(
                views.view(types, args.type, prefix=args.prefix, rule=args.rule).header
            )
        except Asn1Error as exc:
            print(f"asn1: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "layout":
        report = layout(kind, args.rule, args.type)
        print(json.dumps(report.as_dict(), indent=2) if args.json else report.text())
        return 0
    try:
        data = _read(args)
    except ValueError as exc:
        print(f"asn1: the input is not hex: {exc}", file=sys.stderr)
        return 2
    if args.command == "validate":
        verdict = tool.validate(kind, data, args.rule, args.type)
        print(json.dumps(verdict.as_dict(), indent=2))
        return 0 if verdict.valid else 1
    if args.target == "ber":
        print("asn1: ber is decode-only; its canonical writer is der", file=sys.stderr)
        return 2
    try:
        octets = tool.transcode(kind, data, args.source, args.target, args.type)
    except (Asn1Error, RecursionError, ValueError) as exc:
        print(f"asn1: {exc}", file=sys.stderr)
        return 1
    _write(args, octets)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:  # the reader closed the output: what was asked could not be written
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(2)
