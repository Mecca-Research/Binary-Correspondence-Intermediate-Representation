#!/usr/bin/env python3
"""Build a standalone character catalog from verified UCD and UCA profiles."""

from __future__ import annotations

import argparse
import hashlib
import os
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


def _write_rows(chunks: Path, source: fetch.CharacterInput) -> str:
    """One contiguous file per block; filenames sort by first point, not display label."""
    characters = source.characters
    if Counter(r.block for r in characters) != records.REPERTOIRES[source.profile]:
        raise ValueError("incomplete character inventory")
    digest = hashlib.sha256()
    ordered = sorted(characters, key=records.unicode_row_sort_key)
    for _, group in groupby(ordered, key=lambda r: r.block):
        first = next(group)
        path = chunks / f"{first.code_point:06X}.chunks.jsonl"
        with path.open("xb") as stream:
            for record in chain((first,), group):
                weights = source.collator.weights(record.code_point)
                fields = source.security.fields(record.code_point)
                line = (
                    canonical_json(
                        row_of(record, weights, fields, source.idna.lookup(record.code_point))
                    )
                    + "\n"
                ).encode("utf-8")
                digest.update(line)
                stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
    return digest.hexdigest()


def catalog_receipt(publication: Path, rows: int, rows_sha256: str) -> dict:
    return {
        "row_schema": ROW,
        "ucd_version": fetch.VERSION,
        "license": UNICODE_TABLE.license_id,
        "rows": rows,
        "rows_sha256": rows_sha256,
        "publication_id": publication.parent.name,
        "catalog_sha256": hashlib.sha256(publication.read_bytes()).hexdigest(),
    }


def write_catalog(
    stage: Path, source: fetch.CharacterInput, *, records_sha256: str | None = None
) -> dict:
    """Write the same durable set inside either publisher's private staging area."""
    characters = source.characters
    chunks = stage / "chunks"
    chunks.mkdir(parents=True)
    rows_sha256 = _write_rows(chunks, source)
    built = catalog.build(chunks, table=UNICODE_TABLE)
    if built[0]["rows_total"] != len(characters) or len(built[0]["files"]) != len(
        records.REPERTOIRES[source.profile]
    ):
        raise ValueError("wrong character partition")
    publication = catalog.write(built, stage / "catalog")
    receipt = catalog_receipt(publication, len(characters), rows_sha256)
    if records_sha256 is not None:
        receipt["records_sha256"] = records_sha256
    catalog._publish(stage, "LICENSE", source.notice)
    catalog._publish(stage, "manifest.json", (canonical_json(receipt) + "\n").encode())
    return receipt


def build(out: Path, *, profile: str = records.LATIN_PROFILE) -> dict:
    """Stage rows, UCD notice and the declared catalog before exposing a new directory."""
    if out.exists() or out.is_symlink():
        raise ValueError("use a new output directory")
    source = fetch.character_input(profile)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "unicode"
        receipt = write_catalog(stage, source)
        stage.rename(out)
    return receipt


def open_characters(out: Path, receipt: dict, *, table=UNICODE_TABLE):
    """Check the caller's receipt against the selected set before answering queries."""
    if (
        fetch.read(out / "manifest.json", fetch.MAX_BYTES)
        != (canonical_json(receipt) + "\n").encode()
    ):
        raise ValueError("changed character manifest")
    db = catalog.Catalog.load(
        out / "catalog",
        out / "chunks",
        table=table,
        expected_manifest_sha256=receipt["catalog_sha256"],
    )
    if db.set_dir.name != receipt["publication_id"] or db.rows_total != receipt["rows"]:
        raise ValueError("wrong character publication")
    return db


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--profile", choices=records.REPERTOIRES, default=records.LATIN_PROFILE)
    args = parser.parse_args()
    try:
        receipt = build(args.out, profile=args.profile)
        open_characters(args.out, receipt)
        print(canonical_json(receipt))
    except (OSError, ValueError, catalog.CatalogError) as error:
        sys.exit(f"Unicode catalog: FAILED\n  - build: {error}")
