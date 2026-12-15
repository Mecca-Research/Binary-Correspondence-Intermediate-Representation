#!/usr/bin/env python3
"""Build the UC-1a catalog from verified UCD bytes and query it by code point."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tempfile
from pathlib import Path

import fetch

sys.path.insert(0, str(fetch.TRAINING / "tools"))
from build_chunks import canonical_json
from db import engine, relational

catalog = engine.catalog()
schema = engine.load("schema")
ROW = "bcir-training/unicode-block/v1"
TABLE = schema.Table(
    (
        schema.Column("schema", "string", "structural", domain=(ROW,)),
        schema.Column("ucd_version", "string", "structural", domain=(fetch.VERSION,)),
        schema.Column("record_id", "string", "key"),
        schema.Column("block_path", "string", "path"),
        schema.Column("plane", "string", "indexed"),
        schema.Column("first", "integer", "numeric", minimum=0),
        schema.Column("last", "integer", "numeric", minimum=0),
        schema.Column("name", "string", "text"),
    ),
    license_id=fetch.LICENSE,
)
RANGE = re.compile(rb"([0-9A-F]{4,6})\.\.([0-9A-F]{4,6}); ([A-Za-z0-9]+(?:[ -][A-Za-z0-9]+)*)")
MISSING = b"# @missing: 0000..10FFFF; No_Block"


def parse(data: bytes) -> list[dict]:
    """Blocks-17.0.0 only. These ranges partition neither characters nor scripts."""
    rows = []
    names = set()
    previous = -1
    default = False
    for number, line in enumerate(data.split(b"\n"), 1):
        at = f"Blocks.txt:{number}"
        if line.startswith(b"# @missing:"):
            if default or line != MISSING:
                raise ValueError(f"{at}: invalid or duplicate default")
            default = True
        if not line or line.startswith(b"#"):
            continue
        match = RANGE.fullmatch(line)
        if not match:
            raise ValueError(f"{at}: expected FIRST..LAST; Block Name")
        first, last = (int(field, 16) for field in match.group(1, 2))
        name = match[3].decode("ascii")
        if (
            not previous < first <= last <= 0x10FFFF
            or first % 16
            or last % 16 != 15
            or first >> 16 != last >> 16
            or name in names
        ):
            raise ValueError(f"{at}: invalid range, order or duplicate name")
        previous = last
        names.add(name)
        plane = str(first >> 16)
        rows.append(
            {
                "schema": ROW,
                "ucd_version": fetch.VERSION,
                "record_id": f"U+{first:06X}",
                "block_path": f"blocks/{plane}/{first:06X}",
                "plane": plane,
                "first": first,
                "last": last,
                "name": name,
            }
        )
    if not rows or not default:
        raise ValueError("Blocks.txt: no ranges or missing No_Block default")
    return rows


def lookup(db, point: int) -> dict | None:
    """Both ends are inclusive. An omitted range has the No_Block property."""
    if type(point) is not int or not 0 <= point <= 0x10FFFF:
        raise ValueError("expected a code point in U+0000..U+10FFFF")
    hits = relational.resolve_selection(db, [f"first<={point}", f"last>={point}"]).rows
    if not hits:
        return None
    if len(hits) != 1:
        raise ValueError("overlapping Unicode blocks")
    return db.fetch(hits)[hits[0]]


def build(out: Path, source: Path = fetch.ROOT) -> dict:
    if out.exists() or out.is_symlink():
        raise ValueError("use a new output directory")
    raw, files = fetch.verified(source)
    data = files["Blocks.txt"]
    rows = parse(data)
    encoded = "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "blocks"
        chunks = stage / "chunks"
        chunks.mkdir(parents=True)
        (chunks / "blocks.chunks.jsonl").write_bytes(encoded)
        publication = catalog.write(catalog.build(chunks, TABLE), stage / "catalog")
        receipt = {
            "schema": "bcir-training/unicode-block-build/v1",
            "ucd_version": fetch.VERSION,
            "license": fetch.LICENSE,
            "row_schema": ROW,
            "rows": len(rows),
            "pins_sha256": hashlib.sha256(raw).hexdigest(),
            "source_sha256": hashlib.sha256(data).hexdigest(),
            "rows_sha256": hashlib.sha256(encoded).hexdigest(),
            "publication_id": publication.parent.name,
            "catalog_sha256": hashlib.sha256(publication.read_bytes()).hexdigest(),
        }
        (stage / "manifest.json").write_bytes((canonical_json(receipt) + "\n").encode())
        (stage / "LICENSE").write_bytes(files["LICENSE"])
        stage.rename(out)
    return receipt


def open_blocks(out: Path, receipt: dict):
    """Bind the publication to the caller's build receipt, not a moving CURRENT."""
    if (
        fetch.read(out / "manifest.json", fetch.MAX_BYTES)
        != (canonical_json(receipt) + "\n").encode()
    ):
        raise ValueError("changed block manifest")
    db = catalog.Catalog.load(
        out / "catalog",
        out / "chunks",
        table=TABLE,
        expected_manifest_sha256=receipt["catalog_sha256"],
    )
    if (
        db.set_dir.name != receipt["publication_id"]
        or db.rows_total != receipt["rows"]
        or len(db.files) != 1
        or db.manifest["files"][0]["sha256"] != receipt["rows_sha256"]
    ):
        raise ValueError("wrong block publication")
    return db


def codepoint(text: str) -> int:
    if not re.fullmatch(r"U\+[0-9A-F]{4,6}", text) or int(text[2:], 16) > 0x10FFFF:
        raise argparse.ArgumentTypeError("expected U+0000..U+10FFFF")
    return int(text[2:], 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--lookup", type=codepoint, action="append", default=[])
    args = parser.parse_args()
    try:
        receipt = build(args.out)
        db = open_blocks(args.out, receipt)
        print(canonical_json(receipt))
        for point in args.lookup:
            record = lookup(db, point)
            print(
                canonical_json(
                    {"point": f"U+{point:04X}", "block": record["name"] if record else "No_Block"}
                )
            )
    except (OSError, ValueError, catalog.CatalogError) as error:
        sys.exit(f"Unicode catalog: FAILED\n  - blocks: {error}")
