#!/usr/bin/env python3
"""Offline conformance gate for Unicode source and database slices."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import blocks
import fetch
import ucd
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
    with patch.object(fetch, "download", side_effect=lambda name, pin, spec: files[name]):
        fetch.reproduce(out)
        refuses(fetch.reproduce, out)
    require(fetch.verified(out) == (raw, files), "reproduced bytes differ")


def check_character_pins(directory: Path):
    profile = "characters"
    raw, files = fetch.verified(profile=profile)
    require(files["LICENSE"] == fetch.verified()[1]["LICENSE"], "notices disagree")
    source = directory / "inputs"
    shutil.copytree(fetch.ROOTS[profile], source)
    refuses(fetch.pins, raw)
    refuses(fetch.pins, fetch.verified()[0], profile)
    header = files["DerivedAge.txt"].replace(b"17.0.0", b"16.0.0", 1)
    wrong_release = dict(
        json.loads(raw)["files"]["DerivedAge.txt"], sha256=hashlib.sha256(header).hexdigest()
    )
    refuses(
        fetch.checked,
        "DerivedAge.txt",
        header,
        wrong_release,
        fetch.PROFILES[profile]["DerivedAge.txt"],
    )
    for name in ("UnicodeData.txt", "DerivedAge.txt"):
        for field, value in (
            ("bytes", fetch.PROFILES[profile][name].limit + 1),
            ("bytes", True),
            ("url", f"https://www.unicode.org/Public/16.0.0/ucd/{name}"),
        ):
            changed = json.loads(raw)
            changed["files"][name][field] = value
            refuses(fetch.pins, json.dumps(changed).encode(), profile)
        changed = json.loads(raw)
        del changed["files"][name]
        refuses(fetch.pins, json.dumps(changed).encode(), profile)

    for name in ("DerivedAge.txt", fetch.PARTS[2], "LICENSE"):
        part = source / name
        original = part.read_bytes()
        part.unlink()
        refuses(fetch.verified, source, profile)
        for altered in (
            original[:-2] + b"\n",
            b"X" + original[1:],
            original.replace(b"\n", b"\r\n", 1),
        ):
            part.write_bytes(altered)
            refuses(fetch.verified, source, profile)
        part.write_bytes(original)
    # Same bytes and whole-file digest, but a noncanonical physical partition.
    first, second = (source / part for part in fetch.PARTS[:2])
    a, b = first.read_bytes(), second.read_bytes()
    line, rest = b.split(b"\n", 1)
    first.write_bytes(a + line + b"\n")
    second.write_bytes(rest)
    refuses(fetch.verified, source, profile)
    first.write_bytes(a)
    second.write_bytes(b)
    (source / "UnicodeData-005.txt").touch()
    refuses(fetch.verified, source, profile)

    out = directory / "reproduced"
    with patch.object(
        fetch,
        "download",
        side_effect=[files["DerivedAge.txt"], files["LICENSE"], ValueError("interrupted")],
    ):
        refuses(fetch.reproduce, out, profile)
    require(not out.exists(), "partial character inventory published")
    with patch.object(fetch, "download", side_effect=lambda name, pin, spec: files[name]):
        fetch.reproduce(out, profile)
        refuses(fetch.reproduce, out, profile)
    require(fetch.verified(out, profile) == (raw, files), "character reproduction drift")


def check_unicode_data(directory: Path):
    def rows(data):
        return list(ucd.unicode_rows(data))

    line = b"0041;LATIN CAPITAL LETTER A;Lu;0;L;;;;;N;;;;0061;\n"
    require(rows(line)[0][0] == 65, "bad source point")
    require(
        rows(b"0F33;TIBETAN DIGIT HALF ZERO;No;0;L;;;;-1/2;N;;;;;\n")[0][1][8] == b"-1/2",
        "fraction lost",
    )
    for bad in (
        line[:-2] + b"\n",
        line + b"\n",
        line + line,
        line + line.replace(b"0041", b"0040"),
        line.replace(b"0041", b"0O41"),
        line.replace(b"0041", b"110000"),
        line.replace(b";Lu;", b";ZZ;"),
        line.replace(b";Lu;", b";Nd;"),
        line.replace(b";0;", b";256;"),
        line.replace(b";N;", b";X;"),
        line.replace(b";0061;", b";D800;"),
        line.replace(b";L;;", b";L;<fake> 0030;"),
        line.replace(b";;;;N", b";;;1/0;N"),
    ):
        refuses(rows, bad)
    _, files = fetch.verified(profile="characters")
    points = [point for point, _ in ucd.unicode_rows(files["UnicodeData.txt"])]
    require((len(points), points[0], points[-1]) == (40575, 0, 0x10FFFD), "source census drift")
    # U+0378 is absent from DerivedAge. Keep row count and order unchanged.
    altered = files["UnicodeData.txt"].replace(b"0377;GREEK", b"0378;GREEK", 1)
    require(altered != files["UnicodeData.txt"], "missing age coverage witness")
    refuses(ucd.validate, {**files, "UnicodeData.txt": altered})


def check_ages(directory: Path):
    prefix = ucd.MISSING + b"\n"
    interval = b"0041..005A ; 1.1 # Latin\n"
    valid = prefix + interval
    require(
        ucd.age_ranges(valid + b"0000 ; 2.0\n") == [(0, 0, b"2.0"), (65, 90, b"1.1")],
        "age ordering",
    )
    for bad in (
        interval,
        prefix,
        prefix + valid,
        valid + interval,
        valid + b"005A..0061 ; 2.0",
        prefix + b"005A..0041 ; 1.1",
        prefix + b"110000 ; 1.1",
        prefix + b"000G ; 1.1",
        prefix + b"0041 ; 18.0",
        prefix + b"0041 ; 1.1 trailing",
        prefix + b"0041 1.1",
    ):
        refuses(ucd.age_ranges, bad)
    _, files = fetch.verified(profile="characters")
    ages = ucd.age_ranges(files["DerivedAge.txt"])
    for point, expected in (
        (65, b"1.1"),
        (0x1F600, b"6.1"),
        (0x323B0, b"17.0"),
        (0x10FFFF, b"2.0"),
        (0x378, None),
    ):
        actual = next((age for first, last, age in ages if first <= point <= last), None)
        require(expected == actual, f"wrong age at U+{point:04X}")


def check_expansion(directory: Path):
    first = b"0041;<Test, First>;Lo;0;L;;;;;N;;;;;\n"
    last = b"0043;<Test, Last>;Lo;0;L;;;;;N;;;;;\n"
    middle = b"0042;LETTER B;Lo;0;L;;;;;N;;;;;\n"
    age = ucd.MISSING + b"\n0041..0042 ; 1.1\n0043..0044 ; 2.0\n"

    def expand(data, spans=age):
        return list(ucd.expanded_rows({"UnicodeData.txt": data, "DerivedAge.txt": spans}))

    pair = expand(first + last)
    source = ucd.SourceRange(1, 65, 67, None, b"Test", tuple(first.rstrip().split(b";")[2:]))
    require(
        [(r.point, r.age) for r in pair] == [(65, b"1.1"), (66, b"1.1"), (67, b"2.0")]
        and all(r.source == source for r in pair),
        "range boundaries, provenance or age changed",
    )
    for bad in (
        first,
        last,
        first + middle + last,
        first + first.replace(b"0041", b"0042") + last,
        first + last.replace(b"Test", b"Other"),
        first + last.replace(b";Lo;", b";Ll;"),
        first + last.replace(b";N;", b";Y;"),
        (first + last).replace(b"Test", b" "),
        first + last.replace(b"0043", b"0O43"),
        first + last.replace(b"0043", b"110000"),
        first + last.replace(b"0043", b"0041"),
        first.replace(b"0041", b"0043") + last.replace(b"0043", b"0041"),
        first + last + middle,
        first + last + first.replace(b"0041", b"0043") + last.replace(b"0043", b"0044"),
    ):
        refuses(expand, bad)
    refuses(expand, first + last, age.replace(b"0041..0042", b"0041"))

    _, files = fetch.verified(profile="characters")
    # Both corruptions preserve the UC-1b inventories and explicit key coverage.
    data = files["UnicodeData.txt"]
    wrong = data.replace(b"Extension A, Last>", b"Extension B, Last>", 1)
    refuses(ucd.validate, {**files, "UnicodeData.txt": wrong})
    ages = files["DerivedAge.txt"]
    hole = ages.replace(b"3400..4DB5", b"3400..4DB4").replace(b"0376..0377", b"0376..0378")
    refuses(ucd.validate, {**files, "DerivedAge.txt": hole})

    # Independent key oracle: expand Age, not UnicodeData. Age includes the
    # 32 noncharacters at FDD0..FDEF and the final two positions of each plane.
    expected = (
        (point, version)
        for start, end, version in ucd.age_ranges(ages)
        for point in range(start, end + 1)
        if not 0xFDD0 <= point <= 0xFDEF and (point & 0xFFFF) < 0xFFFE
    )
    count = surrogates = private = 0
    digest = hashlib.sha256()
    for row, key in zip(ucd.expanded_rows(files), expected, strict=True):
        if (row.point, row.age) != key:
            raise ValueError(f"expected U+{key[0]:04X} age {key[1]!r}, got {row}")
        source = row.source
        if not source.first <= row.point <= source.last:
            raise ValueError(f"point outside its source span: {row}")
        count += 1
        surrogates += source.properties[0] == b"Cs"
        private += source.properties[0] == b"Co"
        fields = (
            b"%04X" % row.point,
            source.name or b"",
            source.stem or b"",
            *source.properties,
            row.age,
        )
        digest.update(b";".join(fields) + b"\n")
    require((count, surrogates, private) == (299382, 2048, 137468), "source coverage drift")
    require(
        digest.hexdigest() == "029e7671b6f925d3b20f717cf51a9684776a99d379a30a09d1edfe49b96d3e98",
        "expanded 17.0.0 fields differ from the independent reference",
    )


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
    "character-pins": check_character_pins,
    "unicode-data": check_unicode_data,
    "ages": check_ages,
    "expansion": check_expansion,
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
