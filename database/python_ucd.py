"""Explicit Python UCD import. Reject version or property drift before publishing."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = json.loads((HERE / "pins/characters.json").read_bytes())["ucd_version"]


def provider():
    import unicodedata

    if unicodedata.unidata_version != VERSION:
        raise ValueError(
            f"Unicode version drift: Python {unicodedata.unidata_version}, BCIR {VERSION}"
        )
    return unicodedata


def properties(db, code):
    char = chr(code)
    return {
        2: db.category(char),
        3: str(db.combining(char)),
        4: db.bidirectional(char),
        5: db.decomposition(char),
        6: str(db.decimal(char, "")),
        7: str(db.digit(char, "")),
        9: "Y" if db.mirrored(char) else "N",
    }


def regenerate(raw, db):
    """Use Python for representable fields. Keep range markers, rational numbers,
    historical names and simple case maps exactly as specified by the UCD.
    """
    out = bytearray()
    for line in raw.splitlines():
        fields = line.decode("ascii").split(";")
        code = int(fields[0], 16)
        derived = properties(db, code)
        if 0xAC00 <= code <= 0xD7A3:
            # Python 3.15 exposes algorithmic Hangul decompositions. UCD
            # range endpoints must leave this column blank (UAX #15).
            expected = " ".join(f"{ord(c):04X}" for c in db.normalize("NFD", chr(code)))
            if derived[5] not in ("", expected):
                raise ValueError(f"Python Hangul decomposition drift at U+{code:04X}")
            derived[5] = ""
        if not fields[1].startswith("<"):
            derived[1] = db.name(chr(code), "")
        for column, value in derived.items():
            if value != fields[column]:
                raise ValueError(f"Python UCD drift at U+{code:04X} field {column}")
            fields[column] = value
        out.extend((";".join(fields) + "\n").encode("ascii"))
    if out != raw:
        raise ValueError("UnicodeData framing drift")
    return bytes(out)


def export_table(path, db):
    """A standalone, Python-only projection. No inferred UCA, script or break fields."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        print(
            json.dumps(
                {
                    "schema": "bcir/python-ucd/v1",
                    "unicode": VERSION,
                    "fields": [
                        "cp",
                        "name",
                        "gc",
                        "ccc",
                        "bidi",
                        "decomp",
                        "decimal",
                        "digit",
                        "mirrored",
                    ],
                }
            ),
            file=stream,
        )
        for code in range(0x110000):
            char = chr(code)
            if db.category(char) in ("Cn", "Cs"):
                continue
            print(
                json.dumps(
                    [code, db.name(char, ""), *properties(db, code).values()], separators=(",", ":")
                ),
                file=stream,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--table", type=Path, help="write standalone assigned scalar JSONL")
    group.add_argument("--sources", type=Path, help="verified source tree for full generation")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile")
    args = parser.parse_args()
    if bool(args.sources) != bool(args.output) or (args.profile and not args.sources):
        parser.error("use --output and optional --profile with --sources")
    db = provider()
    if args.table:
        export_table(args.table, db)
    if args.sources:
        os.environ["BCIR_UNICODE_ROOT"] = str(args.sources.resolve())
        sys.path[:0] = [str(HERE / "tools/unicode"), str(HERE / "tools"), str(HERE.parent)]
        import generation

        name = args.profile or generation.PROFILE
        source = generation.fetch.character_input(name, rebuild=lambda raw: regenerate(raw, db))
        shot = generation._publish(args.output, source)
        print(shot.profile, shot.digest)
    print("Python UCD", db.unidata_version, "matches BCIR", VERSION)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
