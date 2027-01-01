#!/usr/bin/env python3
"""placement -- where each ASN.1 encoding rule fits: the record written, and held to the code.

    python3 tools/asn1/placement.py --check              # the record and the store are what the code computes
    python3 tools/asn1/placement.py --text               # each boundary with its verdict, on stdout
    python3 tools/asn1/placement.py --write              # rewrite the store and the record
    python3 tools/asn1/placement.py --write --measure    # time the generated C on this host first

The exact part is `bcir.asn1.placement.report()`: properties, sizes and verdicts, the same on every host. It is
what `--check` compares. The measurement (`--measure`) is of the host that runs it and is kept as it was taken:
the record marks it as indicative, and nothing decides by it.

Exit status (every exit a verdict):
    0  checked, printed or written
    1  the record or the store is not what the code computes: run --write
    2  the request could not be run: no compiler for --measure, or a file that cannot be read or written
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _ROOT)


def _stored(placement) -> dict | None:
    try:
        with open(os.path.join(_ROOT, placement.STORE), encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def _dump(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--text", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args(argv)
    if not (args.check or args.text or args.write):
        parser.print_usage(sys.stderr)
        return 2
    if args.measure and not args.write:
        print(
            "placement: --measure goes with --write, which keeps what was measured", file=sys.stderr
        )
        return 2

    from bcir.asn1 import placement
    from bcir.asn1.tags import Asn1Error

    try:
        exact = placement.report()
        stored = _stored(placement)
    except (Asn1Error, OSError, ValueError) as exc:
        print(f"placement: {exc}", file=sys.stderr)
        return 2
    indicative = None if stored is None else stored.get("indicative")

    if args.text:
        for b in exact["boundaries"]:
            left = ", ".join(b["admissible"]) or "none"
            print(f"{b['name']:18} {b['placed']:26} {b['decided']:12} left: {left}")

    if args.write:
        if args.measure:
            from bcir.toolchain import host_c_compiler

            cc = host_c_compiler()
            if cc is None:
                print("placement: --measure needs a C compiler, and none is here", file=sys.stderr)
                return 2
            try:
                indicative = placement.native(cc, rounds=args.rounds)
            except Asn1Error as exc:
                print(f"placement: {exc}", file=sys.stderr)
                return 2
        try:
            with open(
                os.path.join(_ROOT, placement.STORE), "w", encoding="utf-8", newline="\n"
            ) as fh:
                fh.write(_dump({"exact": exact, "indicative": indicative}))
            with open(
                os.path.join(_ROOT, placement.RECORD), "w", encoding="utf-8", newline="\n"
            ) as fh:
                fh.write(placement.render(exact, indicative))
        except OSError as exc:
            print(f"placement: {exc}", file=sys.stderr)
            return 2
        print(f"placement: wrote {placement.STORE} and {placement.RECORD}")

    if args.check:
        stale = []
        if stored is None or stored.get("exact") != json.loads(_dump(exact)):
            stale.append(placement.STORE)
        try:
            with open(os.path.join(_ROOT, placement.RECORD), encoding="utf-8") as fh:
                if fh.read() != placement.render(exact, indicative):
                    stale.append(placement.RECORD)
        except FileNotFoundError:
            stale.append(placement.RECORD)
        if stale and not args.write:
            for path in stale:
                print(
                    f"placement: {path} is not what the code computes: run --write", file=sys.stderr
                )
            return 1
        if not args.write:
            print(f"placement: {placement.STORE} and {placement.RECORD} are current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
