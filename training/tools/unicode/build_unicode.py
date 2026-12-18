#!/usr/bin/env python3
"""Build a standalone Latin character catalog from the seven offline UCD profiles."""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from collections import Counter
from itertools import chain, groupby
from pathlib import Path

import fetch
import records
from schema_unicode import ROW, UNICODE_TABLE, row_of

from build_chunks import canonical_json
from db import engine

catalog = engine.catalog()


def _write_rows(chunks: Path, characters: tuple[records.CharacterRecord, ...]) -> str:
    """One contiguous file per block; filenames sort by first point, not display label."""
    if Counter(r.block for r in characters) != records.LATIN_BLOCKS:
        raise ValueError("incomplete Latin character inventory")
    digest = hashlib.sha256()
    ordered = sorted(characters, key=records.unicode_row_sort_key)
    for _, group in groupby(ordered, key=lambda r: r.block):
        first = next(group)
        path = chunks / f"{first.code_point:06X}.chunks.jsonl"
        with path.open("xb") as stream:
            for record in chain((first,), group):
                line = (canonical_json(row_of(record)) + "\n").encode("utf-8")
                digest.update(line)
                stream.write(line)
    return digest.hexdigest()


def build(out: Path) -> dict:
    """Stage rows, UCD notice and the declared catalog before exposing a new directory."""
    if out.exists() or out.is_symlink():
        raise ValueError("use a new output directory")
    characters = fetch.latin_records()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "unicode"
        chunks = stage / "chunks"
        chunks.mkdir(parents=True)
        rows_sha256 = _write_rows(chunks, characters)
        built = catalog.build(chunks, table=UNICODE_TABLE)
        if built[0]["rows_total"] != len(characters) or len(built[0]["files"]) != len(
            records.LATIN_BLOCKS
        ):
            raise ValueError("wrong Latin character partition")
        publication = catalog.write(built, stage / "catalog")
        receipt = {
            "row_schema": ROW,
            "ucd_version": fetch.VERSION,
            "license": UNICODE_TABLE.license_id,
            "rows": len(characters),
            "rows_sha256": rows_sha256,
            "publication_id": publication.parent.name,
            "catalog_sha256": hashlib.sha256(publication.read_bytes()).hexdigest(),
        }
        (stage / "LICENSE").write_bytes(fetch.verified()[1]["LICENSE"])
        (stage / "manifest.json").write_bytes((canonical_json(receipt) + "\n").encode())
        stage.rename(out)
    return receipt


def open_characters(out: Path, receipt: dict):
    """Check the caller's receipt against the selected set before answering queries."""
    if (
        fetch.read(out / "manifest.json", fetch.MAX_BYTES)
        != (canonical_json(receipt) + "\n").encode()
    ):
        raise ValueError("changed character manifest")
    db = catalog.Catalog.load(
        out / "catalog",
        out / "chunks",
        table=UNICODE_TABLE,
        expected_manifest_sha256=receipt["catalog_sha256"],
    )
    if db.set_dir.name != receipt["publication_id"] or db.rows_total != receipt["rows"]:
        raise ValueError("wrong character publication")
    return db


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    try:
        receipt = build(args.out)
        open_characters(args.out, receipt)
        print(canonical_json(receipt))
    except (OSError, ValueError, catalog.CatalogError) as error:
        sys.exit(f"Unicode catalog: FAILED\n  - build: {error}")
