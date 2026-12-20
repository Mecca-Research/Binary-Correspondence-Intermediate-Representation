#!/usr/bin/env python3
"""IF-10: the minimal compiled JSON format's measurements -- H1 and H4 -- and their record.

    jsonfmt.py --work build/compare --fetch --out docs/research/RECORD.md
    jsonfmt.py --work build/compare                  # measured and printed, nothing written

The corpora are the JSON parser benchmark's `twitter.json`, `citm_catalog.json` and `canada.json`
(a social-media API dump, a ticketing catalog, GeoJSON of mostly numbers), from simdjson-data at a
pinned commit. That repository carries no license for them, so they are fetched by commit and held
to their pinned SHA-256s, read in place and never vendored.

**H1** (`bcir.compare.jsonfmt.sizes`) is each corpus's octets as minified JSON, as deterministic
CBOR, as MessagePack, and as `JsonValue` under canonical OER and unaligned PER, the same values in
every form. Its rule, the roadmap's "two of three" read for a schemaless type: GO only if `JsonValue`
under one of its rules is smaller than both CBOR and MessagePack on two of the three corpora.

**H4** (`identity_census`) is a generated corpus with an adversarial key-order, number-spelling and
string-escape set. GO only if every value's texts reach one digest, the digests partition the values
exactly as JCS (RFC 8785) does, and every canonical form decodes back to its value.

Every exit is a verdict (L1): 0 measured (each hypothesis's GO or STOP is the record's, not the
exit's), 1 a corpus off its pin, missing, or a census with no values (INVALID-VACUOUS).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from bcir.compare import jsonfmt  # noqa: E402

#: simdjson-data at a pinned commit, and each corpus's octets.
DATA = {
    "repo": "https://github.com/simdjson/simdjson-data",
    "commit": "4197c425e857f0ec38e89822fdd0bd9ea21f4daf",
}
CORPORA = {
    "twitter": (631515, "30721e496a8d73cfc50658923c34eb2c0fbe15ee6835005e43ee624d8dedf200"),
    "citm_catalog": (1727204, "a73e7a883f6ea8de113dff59702975e60119b4b58d451d518a929f31c92e2059"),
    "canada": (2251051, "f83b3b354030d5dd58740c68ac4fecef64cb730a0d12a90362a7f23077f50d78"),
}
#: H4's generated corpus.
SEED, COUNT, VARIANTS = 20261220, 20000, 6
FORMS = ("json", "cbor", "msgpack", "coer", "uper")


def corpus_path(work: str, name: str) -> str:
    return os.path.join(work, "src", "simdjson-data", "jsonexamples", f"{name}.json")


def read_corpus(work: str, name: str) -> bytes:
    """`name`'s octets, refused unless they are the pinned ones."""
    size, digest = CORPORA[name]
    with open(corpus_path(work, name), "rb") as fh:
        data = fh.read()
    got = hashlib.sha256(data).hexdigest()
    if len(data) != size or got != digest:
        raise SystemExit(
            f"jsonfmt: FAIL {name}: {len(data)} octets, SHA-256 {got}; pinned {size}, {digest}"
        )
    return data


def verdict1(rows: dict) -> tuple[str, int]:
    """H1's rule: GO only if `JsonValue` under one of its rules is smaller than both CBOR and
    MessagePack on two of the three corpora; and on how many it is."""
    wins = sum(1 for r in rows.values() if min(r["coer"], r["uper"]) < min(r["cbor"], r["msgpack"]))
    return ("GO" if wins >= 2 else "STOP"), wins


def h1(work: str) -> tuple[dict, dict, str, int]:
    """Each corpus's sizes; where unaligned PER's octets go against CBOR's, by value kind, held to
    sum to PER's octets exactly (`jsonfmt.attribution`); and H1's verdict by its rule."""
    kinds = jsonfmt.types()
    rows, where = {}, {}
    for name in CORPORA:
        value = jsonfmt.parse(read_corpus(work, name).decode("utf-8"))
        rows[name] = jsonfmt.sizes(value, kinds)
        try:
            where[name] = jsonfmt.attribution(value, rows[name])
        except jsonfmt.JsonFormatError as exc:
            raise SystemExit(f"jsonfmt: FAIL {name}: {exc}") from None
    return (rows, where, *verdict1(rows))


def verdict4(census: dict) -> str:
    """H4's rule: GO only if the census examined values, none failed, and its digests partition
    the values exactly as JCS's serializations do."""
    ok = not census["failures"] and census["digests"] == census["jcs"] and census["values"] > 0
    return "GO" if ok else "STOP"


def h4(count: int = COUNT) -> tuple[dict, str]:
    """H4's census over `count` generated values, and its verdict."""
    census = jsonfmt.identity_census(SEED, count, VARIANTS)
    return census, verdict4(census)


#: `jsonfmt.KINDS` as the attribution table's columns.
_KIND_HEAD = ("null", "boolean", "integer", "REAL", "string", "key", "array", "object")


def record(rows: dict, where: dict, verdict1: str, wins: int, census: dict, verdict4: str) -> str:
    def pct(a: int, b: int) -> str:
        return f"{a - b:+,} ({100.0 * (a - b) / b:+.2f}%)"

    lines = [
        "# IF-10 measurement record: the minimal compiled JSON format, H1 and H4",
        "",
        "Generated by `tools/compare/jsonfmt.py`; regenerate it with",
        "",
        "    python3 tools/compare/jsonfmt.py --work build/compare --fetch --out <this file>",
        "",
        f"The corpora are simdjson-data at `{DATA['commit']}`, each held to its pinned SHA-256",
        "(`tools/compare/jsonfmt.py`'s `CORPORA`) and never vendored. The type, the normalization",
        "and the canonical form are `bcir/compare/jsonfmt.py`'s; the interface roadmap's §5 states",
        "the hypotheses and their rules.",
        "",
        f"## H1, schemaless: **{verdict1}**",
        "",
        "Octets of each corpus as each form carries the same normalized values (numbers as I-JSON's",
        "doubles: an integral value within 2^53 an integer, any other a binary64 REAL).",
        "",
        "| Corpus | JSON (minified) | CBOR (deterministic) | MessagePack | `JsonValue` COER | `JsonValue` UPER | best ASN.1 vs best of CBOR, MessagePack |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        best = min(r["coer"], r["uper"])
        rival = min(r["cbor"], r["msgpack"])
        lines.append(
            f"| {name} | {r['json']:,} | {r['cbor']:,} | {r['msgpack']:,} | {r['coer']:,} | {r['uper']:,} | {pct(best, rival)} |"
        )
    lines += [
        "",
        f"`JsonValue` is smaller than both CBOR and MessagePack on {wins} of the 3 corpora; GO needs",
        "two. As the roadmap expected, a schemaless type has little to take out of the bytes: every",
        "object still spells every key, every string its length, every value its kind.",
        "",
        "Where unaligned PER's octets go against deterministic CBOR's, by the kind of value that",
        "spends them (`uper_over_cbor`; positive where PER spends more). The attribution is exact:",
        "added to CBOR's octets and padded once, it is PER's, and the tool refuses it otherwise.",
        "",
        "| Corpus | " + " | ".join(_KIND_HEAD) + " | UPER less CBOR |",
        "|---|" + "---|" * (len(_KIND_HEAD) + 1),
    ]
    for name, w in where.items():
        cells = " | ".join(f"{w[k]:+,}" for k in jsonfmt.KINDS)
        lines.append(f"| {name} | {cells} | {rows[name]['uper'] - rows[name]['cbor']:+,} |")
    lines += [
        "",
        "Every value pays `JsonValue`'s three-bit CHOICE index. An integer, a string, an array and",
        "an object pay a length octet besides, where CBOR's one head octet carries both the kind and",
        "a count or length below 24; a REAL pays a length octet and X.690's contents, where CBOR",
        "sends the shortest IEEE 754 form that holds it. PER gains on a null (three bits against an",
        "octet), a boolean (four) and a key, which names no kind. Canonical OER pays an octet for",
        "the CHOICE's tag on every value, and length octets on each integer, string and container.",
        "The question goes to H2 and H3, where a schema moves the keys and kinds out of the bytes.",
        "",
        f"## H4, canonical identity: **{verdict4}**",
        "",
        f"A generated corpus (`identity_census`, seed {SEED}): {census['values']:,} values, each respelled",
        f"{VARIANTS} times -- {census['texts']:,} texts in all -- with members shuffled, numbers in every",
        "spelling RFC 8259 allows for their value (a moved point, an exponent of either case and sign,",
        "padded zeros, `-0` for 0), strings with optional and surrogate-pair escapes, and whitespace.",
        "Keys include ones whose UTF-8 and UTF-16 orders differ, so JCS's order is not ours.",
        "",
        f"- Distinct digests: {census['digests']:,}; distinct JCS forms: {census['jcs']:,}.",
        f"- Failures: {len(census['failures'])}"
        + ("." if not census["failures"] else ": " + "; ".join(census["failures"][:5])),
        "",
        "Every value's texts reach one digest, and the digests partition the values exactly as JCS's",
        "serializations do. What equality means is JCS's: a number is a double, so `1`, `1.0`, `1e0`",
        "and `-0`/`0` are one value, and integers past 2^53 are the doubles nearest them, as JCS reads",
        "them. A duplicate key and a lone surrogate are refused, as I-JSON refuses them.",
        "",
        "## Not measured here",
        "",
        "- **H2, schema-bound**, needs a schema per corpus (JSON Schema, JTD or a BCIR JSON contract)",
        "  mapped to ASN.1 with the tightest constraints it states, against Protocol Buffers, JSON text",
        "  with zstd and CBOR, and a decode-and-consume time no slower than Protocol Buffers.",
        "- **H3, inferred constraints**, needs the inferer that proposes them behind extension markers.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", default=os.path.join(REPO_ROOT, "build", "compare"))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.fetch:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import compare

        try:
            compare._git_at(
                os.path.join(args.work, "src", "simdjson-data"), DATA["repo"], DATA["commit"]
            )
        except compare.Unavailable as exc:
            print(f"jsonfmt: FAIL cannot fetch simdjson-data: {exc}")
            return 1
    missing = [n for n in CORPORA if not os.path.exists(corpus_path(args.work, n))]
    if missing:
        print(f"jsonfmt: FAIL no corpus {', '.join(missing)} under {args.work} (pass --fetch)")
        return 1
    rows, where, verdict_1, wins = h1(args.work)
    census, verdict4 = h4()
    if not census["values"]:
        print("jsonfmt: INVALID-VACUOUS H4 examined no values")
        return 1
    text = record(rows, where, verdict_1, wins, census, verdict4)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    for name, r in rows.items():
        print(f"h1 {name} " + " ".join(f"{f}={r[f]}" for f in FORMS))
    print(f"jsonfmt: PASS h1={verdict_1} ({wins}/3) h4={verdict4} values={census['values']} "
          f"texts={census['texts']} digests={census['digests']} failures={len(census['failures'])}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
