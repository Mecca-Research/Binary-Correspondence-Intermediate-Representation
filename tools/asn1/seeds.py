#!/usr/bin/env python3
"""IF-3's fuzz seeds: the DER encodings of schema-generated values of the IF-1 corpus.

    python3 tools/asn1/seeds.py DIR [--per-type N] [--max-len BYTES] [--limit FILES]

A libFuzzer campaign that starts from arbitrary bytes spends its first runs learning that a
TLV is a tag, a length and contents; one that starts from real encodings mutates inside the
format from the first run. `tools/c/fuzz_streampack.sh` seeds the X.690 target from StreamPack
projections and X.690's worked examples; this adds what `bcir.asn1.generate.random_value`
produces for every compiled type of the vendored corpus -- certificates, CMS structures, PKCS
packages -- each a value the constraint checker admits, DER-encoded by the oracle.

Deterministic: the same corpus and arguments write the same files, named
`if3-<index>.der`, so a seed set is reproducible from the commit alone. Bounded: at most
`--per-type` values per type, none longer than `--max-len` octets (the X.690 target's
`-max_len`, runtime/manifest.json), at most `--limit` files. Every exit is a verdict (laws.md
L1): a type whose value DER refuses is counted and skipped, never a traceback.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def seeds(per_type: int, max_len: int, limit: int) -> tuple[list[bytes], dict]:
    """The seed encodings, in a fixed order, and a tally of what was skipped and why."""
    from bcir.asn1.generate import der_seeds
    from bcir.frontends.asn1.corpus import compiled_vendored

    return der_seeds(compiled_vendored(), per_type=per_type, max_len=max_len, limit=limit)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("directory")
    ap.add_argument("--per-type", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=600)
    args = ap.parse_args(argv)
    if args.per_type < 1 or args.max_len < 1 or args.limit < 1:
        print(
            "seeds: --per-type, --max-len and --limit must be positive (a zero seed set is vacuous)"
        )
        return 2
    try:
        found, tally = seeds(args.per_type, args.max_len, args.limit)
        os.makedirs(args.directory, exist_ok=True)
        for index, octets in enumerate(found):
            with open(os.path.join(args.directory, f"if3-{index:04d}.der"), "wb") as f:
                f.write(octets)
    except Exception as exc:  # noqa: BLE001 -- every exit is a verdict (laws.md L1)
        print(f"seeds: FAIL {type(exc).__name__}: {exc}")
        return 1
    if not found:
        print("seeds: FAIL no seed was written (an empty corpus seeds nothing)")
        return 1
    print(
        f"seeds: wrote {len(found)} DER seeds from {tally['types']} types "
        f"({tally['refused']} refused by DER, {tally['too-long']} longer than {args.max_len})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
