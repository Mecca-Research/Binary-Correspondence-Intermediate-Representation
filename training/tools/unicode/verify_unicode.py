#!/usr/bin/env python3
"""Offline conformance gate for Unicode source and database slices."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import blocks
import fetch
import verify_unicode_langref

catalog = blocks.catalog


def require(condition, message):
    if not condition:
        raise ValueError(message)


def refuses(function, *args, error=ValueError):
    try:
        function(*args)
    except error:
        return
    raise ValueError(f"{function.__name__} accepted invalid input")


def check_pins(directory: Path):
    raw, files = fetch.verified()
    source = directory / "source"
    shutil.copytree(fetch.ROOT, source)
    target = source / "Blocks.txt"
    original = files[target.name]
    for data in (original[:-1], original.replace(b"Basic Latin", b"Basic LatiX"), original + b"\n"):
        target.write_bytes(data)
        refuses(fetch.verified, source)
    target.unlink()
    refuses(fetch.verified, source)
    target.write_bytes(original)
    extra = source / "extra"
    extra.touch()
    refuses(fetch.verified, source)
    extra.unlink()
    for bad in (
        b"{}",
        raw.replace(b'"files":', b'"files": {}, "files":'),
        raw.replace(b"17.0.0", b"16.0.0"),
        raw.replace(b"www.unicode.org", b"invalid.example"),
    ):
        refuses(fetch.pins, bad)
    doc = json.loads(raw)
    doc["files"] = {}
    refuses(fetch.pins, json.dumps(doc).encode())
    out = directory / "partial"
    with patch.object(fetch, "download", side_effect=[original, ValueError("interrupted")]):
        refuses(fetch.reproduce, out)
    require(not out.exists(), "partial download published")
    with patch.object(fetch, "download", side_effect=lambda name, pin: files[name]):
        fetch.reproduce(out)
        refuses(fetch.reproduce, out)
    require(fetch.verified(out) == (raw, files), "reproduced bytes differ")


def check_ranges(directory: Path):
    prefix = blocks.MISSING + b"\n"
    valid = b"0000..007F; Basic Latin\n"
    require(len(blocks.parse(prefix + valid)) == 1, "one legal range refused")
    for bad in (
        valid,
        prefix,
        prefix + prefix + valid,
        prefix + valid + valid,
        prefix + valid + b"0070..00FF; Other",
        prefix + b"0000..000E; Misaligned",
        prefix + b"0O00..007F; Typo",
        prefix + b"110000..11000F; Overflow",
        prefix + b"0100..000F; Reversed",
        prefix + b"0000..007F Basic Latin",
    ):
        refuses(blocks.parse, bad)
    _, files = fetch.verified()
    rows = blocks.parse(files["Blocks.txt"])
    require(len(rows) == 346, "unexpected number of UCD 17.0.0 ranges")
    require(sum(r["last"] - r["first"] + 1 for r in rows) == 303808, "coverage changed")


def check_catalog(directory: Path):
    out = directory / "blocks"
    receipt = blocks.build(out)
    require(receipt == blocks.build(directory / "repeat"), "non-reproducible publication")
    db = blocks.open_blocks(out, receipt)
    refuses(catalog.Catalog.load, out / "catalog", out / "chunks", error=catalog.CatalogError)
    wrong = blocks.TABLE.relaxed(first={"minimum": 1})
    refuses(
        lambda: catalog.Catalog.load(out / "catalog", out / "chunks", table=wrong),
        error=catalog.CatalogError,
    )

    # Compare the relational path and locator against every source interval,
    # including both closed endpoints and the gaps between adjacent intervals.
    _, files = fetch.verified()
    rows = blocks.parse(files["Blocks.txt"])
    require(db.rows_total == len(rows) and db.rows_total > 0, "row count mismatch")
    require(db.ids == [r["record_id"] for r in rows], "key order changed")
    require(db.fetch(range(len(rows))) == dict(enumerate(rows)), "locator changed a row")
    for row in rows:
        for endpoint in (row["first"], row["last"]):
            require(blocks.lookup(db, endpoint) == row, f"wrong block at {endpoint}")
    for left, right in zip(rows, rows[1:]):
        gap = left["last"] + 1
        if gap < right["first"]:
            require(blocks.lookup(db, gap) is None, f"invented block at {gap}")
    for cp, name in (
        (65, "Basic Latin"),
        (0xD800, "High Surrogates"),
        (0x1F600, "Emoticons"),
        (0x323B0, "CJK Unified Ideographs Extension J"),
        (0x10FFFF, "Supplementary Private Use Area-B"),
    ):
        require(blocks.lookup(db, cp)["name"] == name, f"wrong U+{cp:04X}")
    for cp in (-1, 0x110000, True):
        refuses(blocks.lookup, db, cp)
    for plane in db.distinct("plane"):
        expected = tuple(i for i, r in enumerate(rows) if r["plane"] == plane)
        require(expected, "phantom plane posting")
        for term in (f"plane={plane}", f"block_path^=blocks/{plane}/"):
            selected = blocks.relational.resolve_selection(db, [term])
            require(selected.rows == expected, f"wrong selection: {term}")
    require(sum(db.distinct("plane").values()) == len(rows), "postings missing")
    require(db.row_of("U+000000") == 0, "failed reverse lookup")
    require(blocks.lookup(db, 0x2FE0) is None, "expected No_Block")
    require(
        receipt["rows_sha256"]
        == "ae4f62ca61111669a4bbb1463405435a1797de160095405a4142e0c2e28ed9ad",
        "unexpected canonical rows for Blocks-17.0.0",
    )

    # A reversed input must fetch rows by key order, not by byte offset.
    split = directory / "split"
    split.mkdir()

    def emit(stem, entries):
        (split / f"{stem}.chunks.jsonl").write_bytes(
            "".join(blocks.canonical_json(row) + "\n" for row in entries).encode()
        )

    emit("a", [rows[2], rows[1]])
    emit("b", [rows[3]])
    target = directory / "ordered"
    catalog.write(catalog.build(split, blocks.TABLE), target)
    ordered = catalog.Catalog.load(target, split, table=blocks.TABLE)
    require(ordered.fetch(range(3)) == dict(enumerate(rows[1:4])), "key/locator disagreement")
    for invalid in (rows[2], rows[0], dict(rows[3], record_id="bad\nkey")):
        emit("b", [invalid])
        refuses(catalog.build, split, blocks.TABLE, error=catalog.CatalogError)

    manifest = db.set_dir / catalog.CATALOG_FILE
    old = manifest.read_bytes()
    manifest.write_bytes(old + b" ")
    refuses(blocks.open_blocks, out, receipt, error=catalog.CatalogError)
    manifest.write_bytes(old)
    path = db.files[0]
    path.write_bytes(path.read_bytes().replace(b"Basic Latin", b"Basic LatiX"))
    refuses(blocks.open_blocks, out, receipt, error=catalog.CatalogError)


def check_langref(directory: Path):
    verify_unicode_langref.check(CHECKS)


CHECKS = {
    "pins": check_pins,
    "ranges": check_ranges,
    "block-catalog": check_catalog,
    "langref": check_langref,
}


def main():
    if not CHECKS:
        sys.exit("Unicode gate: FAILED\n  - groups: no checks")
    for group, check in CHECKS.items():
        try:
            with tempfile.TemporaryDirectory() as tmp:
                check(Path(tmp))
        except Exception as error:
            sys.exit(f"Unicode gate: FAILED\n  - {group}: {error}")
    print(f"Unicode gate: PASSED ({', '.join(CHECKS)})")


if __name__ == "__main__":
    main()
