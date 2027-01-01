"""Administer an offline source registry. Only explicitly supplied local inputs are read."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from db import engine, sources


def _input(path):
    with path.open("rb") as stream:
        return sources.parse_json(stream.read(sources.MAX_LOG_BYTES + 1))


def _apply(reg, args):
    events = _input(args.events)
    if (args.catalog is None) != (args.chunks is None):
        raise ValueError("supply --catalog and --chunks together")
    catalog = engine.open_catalog(args.catalog, args.chunks) if args.catalog is not None else None
    payloads = {}
    for spec in args.payload:
        name, sep, path = spec.partition("=")
        if not sep or not name or name in payloads:
            raise ValueError("expected a unique --payload NAME=FILE")
        payloads[name] = Path(path).read_bytes()
    head = reg.apply(
        events, base=None if args.base == "new" else args.base, payloads=payloads, catalog=catalog
    )
    return reg.verify(head)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    apply = commands.add_parser("apply", help="publish one batch against the named head")
    apply.add_argument("events", type=Path, help="local JSON array")
    apply.add_argument("--base", required=True, help="current digest or new")
    apply.add_argument("--payload", action="append", default=[], metavar="NAME=FILE")
    apply.add_argument("--catalog", type=Path)
    apply.add_argument("--chunks", type=Path)
    commands.add_parser("verify").add_argument("--generation")
    show = commands.add_parser("describe", help="publisher metadata")
    decide = commands.add_parser("decide", help="emit a receipt, exit 3 on denial")
    for sub in (show, decide):
        sub.add_argument("--org", required=True)
        sub.add_argument("--source", required=True)
        sub.add_argument("--object", required=sub is decide)
    decide.add_argument("--user", required=True)
    decide.add_argument("--purpose", choices=sources.PURPOSES, required=True)
    decide.add_argument("--at", type=int, required=True)
    commands.add_parser("replay", help="verify a past decision only").add_argument(
        "receipt", type=Path
    )
    args = parser.parse_args(argv)
    try:
        reg = sources.Registry(args.root)
        if args.command == "apply":
            result = _apply(reg, args)
        elif args.command == "verify":
            result = reg.verify(args.generation)
        elif args.command == "describe":
            result = reg.describe(org=args.org, source=args.source, object=args.object)
        elif args.command == "decide":
            result = reg.decide(
                org=args.org,
                source=args.source,
                object=args.object,
                user=args.user,
                purpose=args.purpose,
                at=args.at,
            )
        else:
            result = {"historical_match": reg.replay(_input(args.receipt))}
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"source_registry: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 3 if args.command == "decide" and not result["allowed"] else 0


if __name__ == "__main__":
    sys.exit(main())
