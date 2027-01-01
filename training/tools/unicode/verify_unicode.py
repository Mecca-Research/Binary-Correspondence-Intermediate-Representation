#!/usr/bin/env python3
"""Offline conformance gate for Unicode source and database slices."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch

import aliases
import blocks
import build_unicode
import casing
import collate
import core
import fetch
import generation
import idna
import normalize
import proplist
import records
import schema_unicode as characters
import scripts
import security
import segment
import ucd
import verify_unicode_langref
from bcir.hosted.training.unicode_idna import (
    Entry,
    Options,
    Result,
    punycode_decode,
    punycode_encode,
)
from db import analytics, engine, relational, retrieval
from slm import prealign_data
from unicode import (
    armenian_georgian_checks,
    armenian_georgian_notices,
    batch_checks,
    join_checks,
    bidi_checks,
    hebrew_arabic_checks,
    hebrew_arabic_notices,
    cyrillic_checks,
    cyrillic_notices,
    document_checks,
    epoch_checks,
    envelope_checks,
    fusion_checks,
    greek_checks,
    lookup_checks,
    bengali_checks,
    bengali_notices,
    devanagari_checks,
    devanagari_notices,
    gurmukhi_checks,
    gurmukhi_notices,
    gujarati_checks,
    gujarati_notices,
    nko_notices,
    odia_checks,
    odia_notices,
    tamil_checks,
    tamil_notices,
    telugu_checks,
    telugu_notices,
    kannada_checks,
    kannada_notices,
    malayalam_checks,
    malayalam_notices,
    query_checks,
    sinhala_checks,
    sinhala_notices,
    thai_checks,
    thai_notices,
    lao_checks,
    lao_notices,
    tibetan_checks,
    tibetan_notices,
    hangul_storage_checks,
    hangul_checks,
    hangul_notices,
    projection_checks,
    rag_checks,
    syriac_notices,
    thaana_notices,
    verified_search,
)

catalog = blocks.catalog


def require(condition, message):
    if not condition:
        raise ValueError(message)


def refuses(function, *args, error=ValueError, **kwargs):
    try:
        function(*args, **kwargs)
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

    parts = fetch.parts("UnicodeData.txt")
    for name in ("DerivedAge.txt", parts[2], "LICENSE"):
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
    first, second = (source / part for part in parts[:2])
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


def check_profile(directory: Path, profile: str, name: str, old: bytes, new: bytes):
    raw, files = fetch.verified(profile=profile)
    require(files["LICENSE"] == fetch.verified()[1]["LICENSE"], f"{profile} notice differs")
    root = directory / profile
    shutil.copytree(fetch.ROOTS[profile], root)
    for filename, original in files.items():
        for part in fetch.parts(filename):
            path = root / part
            data = path.read_bytes()
            path.unlink()
            refuses(fetch.verified, root, profile)
            path.write_bytes(data[:-2] + b"!\n")
            refuses(fetch.verified, root, profile)
            path.write_bytes(data)
        if filename != "LICENSE":
            # Check the declared header even when the version lives elsewhere.
            header = fetch.PROFILES[profile][filename].header.encode()
            stale = (
                original.replace(b"17.0.0", b"16.0.0", 1)
                if b"17.0.0" in header
                else b"!" + original[1:]
            )
            pin = dict(json.loads(raw)["files"][filename], sha256=hashlib.sha256(stale).hexdigest())
            refuses(fetch.checked, filename, stale, pin, fetch.PROFILES[profile][filename])
    (root / "unlisted").touch()
    refuses(fetch.verified, root, profile)
    (root / "unlisted").unlink()
    # A matching digest alone must not admit a broken source.
    require(old in files[name] and len(old) == len(new) and old != new, "invalid source mutation")
    for part in fetch.parts(name):
        path = root / part
        data = path.read_bytes()
        if old in data:
            path.write_bytes(data.replace(old, new, 1))
            break
    else:
        raise ValueError("mutation did not land in a source part")
    bad = files[name].replace(old, new, 1)
    manifest = json.loads(raw)
    manifest["files"][name]["sha256"] = hashlib.sha256(bad).hexdigest()
    (root / fetch.MANIFEST).write_text(json.dumps(manifest) + "\n", encoding="utf-8", newline="\n")
    refuses(fetch.verified, root, profile)
    out = directory / "reproduced"
    first = next(iter(json.loads(raw)["files"]))
    with patch.object(fetch, "download", side_effect=[files[first], ValueError("interrupted")]):
        refuses(fetch.reproduce, out, profile)
    require(not out.exists(), f"partial {profile} profile published")
    with patch.object(fetch, "download", side_effect=lambda name, pin, spec: files[name]):
        fetch.reproduce(out, profile)
    require(fetch.verified(out, profile) == (raw, files), f"{profile} reproduction drift")


def check_alias_pins(directory: Path):
    check_profile(directory, "aliases", aliases.NAMES, b"0001;SOH;", b"0001;NUL;")


def check_script_pins(directory: Path):
    check_profile(directory, "scripts", scripts.SCRIPTS, b"; Latin #", b"; Lxtin #")


def check_core_pins(directory: Path):
    check_profile(directory, "core", core.NAME, b"; InCB; Linker #", b"; InCB; BadVal #")
    root = directory / "reproduced"
    parts = [root / part for part in fetch.parts(core.NAME)]
    counts = [path.read_bytes().count(b"\n") for path in parts]
    require(counts == [4096, 4096, 4096, 1313], "noncanonical core partition")
    # Move a line without changing the reconstructed bytes or their digest.
    left, right = parts[-2:]
    a, b = left.read_bytes(), right.read_bytes()
    first, rest = b.split(b"\n", 1)
    left.write_bytes(a + first + b"\n")
    right.write_bytes(rest)
    refuses(fetch.verified, root, "core")
    left.write_bytes(a)
    right.write_bytes(b)
    (root / core.NAME).touch()
    refuses(fetch.verified, root, "core")


def check_proplist_pins(directory: Path):
    check_profile(directory, "proplist", proplist.NAME, b"; White_Space #", b"; White_SpXce #")


def check_case_pins(directory: Path):
    check_profile(directory, "case", casing.SPECIAL, b"Final_Sigma;", b"Final_Sigmx;")
    # Reject an unassigned target even if it is valid hex and the manifest
    # has been rehashed. Neither entry point may expose the modified table.
    root = directory / "reproduced"
    path = root / casing.FOLDING
    data = path.read_bytes()
    bad = data.replace(b"0041; C; 0061;", b"0041; C; 0378;", 1)
    require(bad != data, "missing case target fixture")
    path.write_bytes(bad)
    manifest = root / fetch.MANIFEST
    pins = json.loads(manifest.read_bytes())
    pins["files"][casing.FOLDING]["sha256"] = hashlib.sha256(bad).hexdigest()
    manifest.write_text(json.dumps(pins) + "\n", encoding="utf-8", newline="\n")
    refuses(fetch.verified, root, "case")
    refuses(fetch.case_index, root)


def check_alias_grammar(files):
    # Change one field, not the inventory size. A refusal must locate the
    # problematic row, not just fail a final count or a source digest.
    for filename, old, new in (
        (aliases.PROPERTIES, b"White_Space", b"White Space"),
        (aliases.PROPERTIES, b"; space\n", b";\n"),
        (aliases.PROPERTIES, b"; space\n", b"; GeneralCategory\n"),
        (aliases.PROPERTIES, b"; space\n", b"; WSpace\n"),
        (aliases.VALUES, b"sc ; Latn", b"XX ; Latn"),
        (aliases.VALUES, b"sc ; Latn", b"Script ; Latn"),
        (aliases.VALUES, b"sc ; Latn", b"sc ; ZINH"),
        (aliases.VALUES, b"ccc; 228;", b"ccc; 256;"),
        (aliases.VALUES, b"ccc; 228;", b"ccc; 02A;"),
        (aliases.VALUES, b"ccc; 228;", b"ccc;"),
        (aliases.VALUES, b"age; 1.1 ", b"age; 1.2 "),
        (aliases.VALUES, b"age; 1.1 ", b"age; 2.0 "),
        (aliases.NAMES, b"0000;NULL;", b"0O00;NULL;"),
        (aliases.NAMES, b"FE00;VS1;", b"D800;VS1;"),
        (aliases.NAMES, b"E01EF;VS256;", b"110000;VS256;"),
        (aliases.NAMES, b"FEFF;BOM;", b"FEFF;BO_M;"),
        (aliases.NAMES, b"0000;NULL;control", b"0000;NULL;other"),
        (aliases.NAMES, b"0001;SOH;", b"0001;N-U-L;"),
        (aliases.NAMES, b"0001;SOH;", b"0000;SOH;"),
        (aliases.NAMES, b"0001;SOH;", b"0001;SOH;extra;"),
    ):
        data = files[filename]
        require(old in data, f"missing fixture: {old!r}")
        try:
            aliases.parse({**files, filename: data.replace(old, new, 1)})
        except ValueError as exc:
            message = str(exc)
            require(
                message.startswith(filename + ":") and "byte " in message,
                f"unlocated refusal for {new!r}: {exc}",
            )
            if new == b"0O00;NULL;":
                require("byte 1:" in message, "hex diagnostic missed the invalid O")
            if new == b"FEFF;BO_M;":
                require("byte 7:" in message, "name diagnostic missed the invalid underscore")
        else:
            raise ValueError(f"{filename} accepted {new!r}")


def check_aliases(directory: Path):
    _, files = fetch.verified(profile="aliases")
    check_alias_grammar(files)
    index = aliases.parse(files)
    # Independently read the literal fields, then round-trip every spelling
    # through the public lookups. Keep duplicates within a row and file order.
    digest = hashlib.sha256()
    names = {}
    for filename in (aliases.PROPERTIES, aliases.VALUES, aliases.NAMES):
        for line in files[filename].decode().splitlines():
            data = line.partition("#")[0].strip()
            if not data:
                continue
            fields = [s.strip() for s in data.split(";")]
            if filename == aliases.NAMES:
                point = int(fields[0], 16)
                entry = index.name(fields[1])
                require(entry == (point, *fields[1:]), f"bad name alias: {data}")
                names.setdefault(point, []).append(entry)
                record = [f"{entry.point:04X}", entry.name, entry.kind]
            else:
                scope = fields.pop(0) if filename == aliases.VALUES else None
                hits = [index.value(scope, s) if scope else index.property(s) for s in fields]
                row = hits[0]
                require(row is not None and all(hit == row for hit in hits), f"alias drift: {data}")
                record = [row.short, row.long, *row.extra]
                if row.number is not None:
                    record.insert(0, str(row.number))
                require(record == fields, f"changed preferred alias: {data}")
                if scope:
                    record.insert(0, scope)
            digest.update((";".join(record) + "\n").encode("ascii"))
    require(
        digest.hexdigest() == "77d87a639be5e810371ab100772e8878efaaec843f01bf77b5b5e66d33fca390",
        "alias record digest changed",
    )
    require(
        tuple(map(len, index)) == (277, 2261, 481, 388)
        and len({scope for scope, _ in index.values}) == 99,
        "empty or changed alias namespace",
    )
    require(all(index.names(cp) == tuple(rows) for cp, rows in names.items()), "lost name or type")
    require(index.property("is-white_space").short == "WSpace", "loose property lookup")
    require(index.property("isC").short == "isc", "ISO_Comment confused with a category")
    for prop, value, expected in (
        ("bc", "AL", "Arabic_Letter"),
        ("Canonical Combining Class", "al", "Above_Left"),
        ("Line-Break", "is_AL", "Alphabetic"),
        ("lb", "IS", "Infix_Numeric"),
        ("gc", "isC", "Other"),
        ("General_Category", "Sc", "Currency_Symbol"),
        ("Script", "Qaai", "Inherited"),
        ("space", "true", "Yes"),
    ):
        require(index.value(prop, value).long == expected, f"wrong scope: {prop}={value}")
    require(index.value("ccc", "0228.00").number == 228, "numeric combining class alias")
    require(index.name("locking_shift one").point == 14, "medial hyphen")
    require(index.name("tibetan mark bka shog gi mgo rgyan") is None, "non-medial hyphen")
    for prop, value in (("sc", "AL"), ("fake", "Y"), ("ccc", "-228"), ("ccc", "228.1"), ("lb", "")):
        require(index.value(prop, value) is None, f"invented alias: {prop}={value}")
    require(index.property("is_is_gc") is None and not index.names(65), "phantom alias")
    for bad in (-1, True, 0x110000):
        refuses(index.names, bad)

    # Check the joins available now without drawing assignments from block names.
    blocks_seen = {
        index.value("blk", r["name"]).short for r in blocks.parse(fetch.verified()[1]["Blocks.txt"])
    }
    require(len(blocks_seen) == 346, "block name aliases collided")
    _, characters = fetch.verified(profile="characters")
    missing = set(names)
    vocab = {"gc": set(), "ccc": set(), "bc": set(), "age": ucd.VERSIONS}
    for point, fields in ucd.unicode_rows(characters["UnicodeData.txt"]):
        missing.discard(point)
        vocab["gc"].add(fields[2])
        vocab["ccc"].add(fields[3])
        vocab["bc"].add(fields[4])
        if index.name(fields[1].decode("ascii")) is not None:
            raise ValueError(f"alias collides with character name at U+{point:04X}")
    require(not missing, "character alias without a UnicodeData source key")
    for prop, symbols in vocab.items():
        for value in symbols:
            row = index.value(prop, value.decode("ascii"))
            actual = str(row.number) if prop == "ccc" else row.short
            require(actual.encode("ascii") == value, f"unresolved {prop} value: {value!r}")


def check_script_grammar(files):
    sc, scx = scripts.SCRIPTS, scripts.EXTENSIONS
    vocabulary = fetch.alias_index()
    for name, old, new in (
        (sc, b"0000..001F", b"0O00..001F"),
        (sc, b"0000..001F", b"0000..110000"),
        (sc, b"0000..001F", b"0000..001f"),
        (sc, b"0000..001F", b"0000.."),
        (sc, b"0041..005A", b"005A..0041"),
        (sc, b"0041..005A", b"0041..0041"),
        (sc, b"0041..005A", b"0041..005B"),  # Common precedes Latin in file order.
        (sc, b"; Latin #", b"; Latn #"),
        (sc, b"; Latin #", b"; Latin Greek #"),
        (sc, b"; Latin #", b"; Unknown #"),
        (sc, b"; Latin #", b"; Katakana_Or_Hiragana #"),
        (sc, b"; Latin #", b": Latin #"),
        (scx, b"; Hira Kana", b"; Hira Hira"),
        (scx, b"; Hira Kana", b"; Hira Zyyy"),
        (scx, b"; Hira Kana", b"; Hira Fake"),
        (scx, b"; Hira Kana", b"; Hiragana Kana"),
        (scx, b"; Hira Kana", b"; Hira  Kana"),
        (scx, b"; Hira Kana", b"; Hira Hrkt"),
        (scx, b"; Hira Kana", b"; Hira; Kana"),
        (scx, b"; Hira Kana", b";"),
        (scx, b"02C9..02CB", b"02C9..02CD"),
        (scx, b"0342 ", b"0378 "),  # No explicit Script.
        (scx, b"1133B..1133C  ; Gran Taml", b"1133B..1133C  ; Deva Taml"),
    ):
        data = files[name]
        require(old in data, f"missing fixture: {old!r}")
        try:
            scripts.parse({**files, name: data.replace(old, new, 1)}, vocabulary)
        except ValueError as exc:
            message = str(exc)
            require(message.startswith(name + ":") and "byte " in message, f"unlocated: {exc}")
            if new.startswith(b"0O"):
                require("byte 1:" in message, "missed non-hex byte")
            if new.endswith(b"001f"):
                require("byte 9:" in message, "missed lowercase endpoint byte")
            if new.startswith(b"1133B"):
                require("U+1133C" in message, "did not check the end of the extension range")
        else:
            raise ValueError(f"{name} accepted {new!r}")
    for name, default in scripts.DEFAULTS.items():
        data = files[name]
        for bad in (b"", default + b"\n" + default, default.replace(b"10FFFF", b"10FFFE")):
            refuses(scripts.parse, {**files, name: data.replace(default, bad)}, vocabulary)
        refuses(scripts.parse, {**files, name: default}, vocabulary)
    # A set has no preferred input order, but output must be deterministic.
    reverse = files[scx].replace(b"Hira Kana", b"Kana Hira")
    reordered = scripts.parse({**files, scx: reverse}, vocabulary)
    require(reordered.lookup(0x30FC).extensions == ("Hira", "Kana"), "order leaked from source")


def check_scripts(directory: Path):
    _, files = fetch.verified(profile="scripts")
    check_script_grammar(files)
    index = fetch.script_index()
    for point, primary, extensions in (
        (0x0041, "Latn", ("Latn",)),
        (0x0020, "Zyyy", ("Zyyy",)),
        (0x200D, "Zinh", ("Zinh",)),
        (0x0342, "Zinh", ("Grek",)),
        (0x0660, "Arab", ("Arab", "Thaa", "Yezi")),
        (0x0669, "Arab", ("Arab", "Thaa", "Yezi")),
        (0x30FC, "Zyyy", ("Hira", "Kana")),
        (0x1133B, "Zinh", ("Gran", "Taml")),
        (0x1133C, "Gran", ("Gran", "Taml")),
        (0x16EA0, "Berf", ("Berf",)),
        (0x33479, "Hani", ("Hani",)),
    ):
        require(index.lookup(point) == (primary, extensions), f"script mismatch at U+{point:04X}")
    for point in (0x0378, 0xD800, 0xE000, 0xFDD0, 0x10FFFF):
        require(index.lookup(point) == ("Zzzz", ("Zzzz",)), f"script invented at U+{point:04X}")
    for bad in (-1, True, 0x110000):
        refuses(index.lookup, bad)

    # Compare every explicit key to an independent stream from UnicodeData.
    _, characters = fetch.verified(profile="characters")
    source = (
        row.point
        for row in ucd.expanded_rows(characters)
        if row.source.properties[0] not in (b"Cs", b"Co")
    )
    actual = (p for span in index.scripts for p in range(span.first, span.last + 1))
    for expected, point in zip(source, actual, strict=True):
        if expected != point:
            raise ValueError(f"Script coverage: expected U+{expected:04X}, got U+{point:04X}")

    # Reference digest from a separate direct expansion of the two pinned
    # files. Exercise lookup at both endpoints, every interior and every gap.
    digest = hashlib.sha256()
    single = multi = 0
    for point in range(0x110000):
        primary, extensions = index.lookup(point)
        if len(extensions) > 1:
            multi += 1
        elif extensions != (primary,):
            single += 1
        digest.update(f"{point:04X};{primary};{' '.join(extensions)}\n".encode("ascii"))
    require((single, multi) == (284, 385), "Script_Extensions override census drift")
    require(
        digest.hexdigest() == "a329409580187dd1b88eb0e9bb5df96b977b0c465173a802be35bfd4a5ac7e45",
        "Unicode 17 script lookup digest changed",
    )


def check_core_grammar(files):
    vocabulary = fetch.alias_index()
    prefix = core.MISSING + b"\n"
    # Require a located grammar failure, not an incidental census mismatch.
    for bad in (
        b"00O1 ; Alphabetic",
        b"110000 ; Math",
        b"0041.. ; Math",
        b"005A..0041 ; Alphabetic",
        b"0041 Alphabetic",
        b"0041 ; Alpha",
        b"0041 ; White_Space",  # A real alias, but outside this profile.
        b"0041 ; Alphabetic; Y",
        b"0041 ; Alphabetic;",
        b"094D ; InCB",
        b"094D ; InCB; None",
        b"094D ; InCB; linker",
        b"094D ; InCB; Extend; Linker",
        b"094D ; Indic_Conjunct_Break; Linker",
        b"0041..005A ; Alphabetic\n005A ; Alphabetic",
        b"094D ; InCB; Linker\n094C..094D ; InCB; Extend",
    ):
        try:
            core.parse({core.NAME: prefix + bad + b"\n"}, vocabulary)
        except ValueError as error:
            message = str(error)
            require(
                message.startswith(core.NAME + ":") and "byte " in message, f"unlocated: {error}"
            )
            if b"\n" in bad:
                require("overlap" in message, f"missed property overlap: {error}")
        else:
            raise ValueError(f"accepted invalid derived property: {bad!r}")
    data = files[core.NAME]
    # An alias lookup must be scoped to InCB, even for familiar value names.
    values = dict(vocabulary.values)
    del values["InCB", "extend"]
    refuses(core.parse, files, vocabulary._replace(values=values))
    for default in (b"", prefix + prefix, prefix.replace(b"None", b"Extend")):
        refuses(core.parse, {core.NAME: data.replace(prefix, default)}, vocabulary)
    refuses(core.parse, {core.NAME: prefix}, vocabulary)
    # A syntactically valid loss of one position must fail the property census.
    changed = data.replace(b"003C..003E", b"003C..003D", 1)
    require(changed != data, "missing core coverage fixture")
    refuses(core.parse, {core.NAME: changed}, vocabulary)


def check_core(directory: Path):
    _, files = fetch.verified(profile="core")
    check_core_grammar(files)
    index = fetch.core_index()
    for point, flags, incb in (
        (0x0041, "Alpha CWCF CWCM CWL Cased Gr_Base IDC IDS Upper XIDC XIDS", "None"),
        (0x0030, "Gr_Base IDC XIDC", "None"),
        (0x0915, "Alpha Gr_Base IDC IDS XIDC XIDS", "Consonant"),
        (0x094D, "CI Gr_Ext Gr_Link IDC XIDC", "Linker"),
        (0x200D, "CI DI IDC XIDC", "Extend"),
        (0x2065, "DI", "None"),
        (0xE0FFF, "DI", "None"),
        (0xE1000, "", "None"),
        (0x10FFFF, "", "None"),
    ):
        require(
            index.lookup(point) == (tuple(flags.split()), incb),
            f"wrong properties at U+{point:04X}",
        )
    for bad in (-1, True, 0x110000):
        refuses(index.lookup, bad)

    # Unlike Scripts.txt, this file deliberately gives DI to some reserved
    # positions. Walk the two ordered streams without making a full bitmap.
    _, characters = fetch.verified(profile="characters")
    points = (row.point for row in ucd.expanded_rows(characters))
    current = next(points, None)
    reserved = flagged = explicit = 0
    digest = hashlib.sha256()
    for point in range(0x110000):
        flags, incb = index.lookup(point)
        if current == point:
            current = next(points, None)
        elif flags or incb != "None":
            require(flags == ("DI",) and incb == "None", f"unexpected reserved U+{point:04X}")
            reserved += 1
        flagged += bool(flags)
        explicit += incb != "None"
        digest.update(f"{point:04X};{' '.join(flags)};{incb}\n".encode("ascii"))
    require(
        current is None and (flagged, explicit, reserved) == (163568, 3148, 3769),
        "core coverage drift",
    )
    # Reference: direct expansion of each upstream row into per-point sets,
    # independent of the boundary sweep and lookup algorithm.
    require(
        digest.hexdigest() == "e6107a472d67c12ed054b45e78fcaf6735e9ce57da9ea86fba2971653321c4a7",
        "Unicode 17 core lookup digest changed",
    )


def check_proplist_grammar(files):
    vocabulary = fetch.alias_index()
    # A final inventory mismatch is not a substitute for rejecting a bad row.
    for bad, line, offset in (
        (b"0O41 ; White_Space", 1, 1),
        (b"110000 ; Dash", 1, 0),
        (b"0009..0008 ; White_Space", 1, 6),
        (b"0009.. ; White_Space", 1, 6),
        (b"0009 White_Space", 1, 16),
        (b"0009 ; WSpace", 1, 7),  # A query alias, not the preferred wire name.
        (b"0009 ; white_space", 1, 7),
        (b"0009 ; Alphabetic", 1, 7),  # A derived core flag.
        (b"0009 ; InCB; Extend", 1, 7),
        (b"0009 ; White_Space; Y", 1, 18),
        (b"0009 ; White_Space;", 1, 18),
        (b"# @missing: 0000..10FFFF; White_Space; Yes", 1, 0),
        (b"0009..000D ; White_Space\n000D ; White_Space", 2, 0),
    ):
        try:
            proplist.parse({proplist.NAME: bad + b"\n"}, vocabulary)
        except ValueError as error:
            where = f"{proplist.NAME}:{line}: byte {offset}:"
            require(str(error).startswith(where), f"expected {where} got {error}")
        else:
            raise ValueError(f"accepted invalid PropList row: {bad!r}")

    for key in ("y", "n"):
        values = dict(vocabulary.values)
        del values["WSpace", key]
        refuses(proplist.parse, files, vocabulary._replace(values=values))
    values = dict(vocabulary.values)
    values["WSpace", "n"] = values["WSpace", "y"]
    refuses(proplist.parse, files, vocabulary._replace(values=values))
    names = dict(vocabulary.properties)
    del names["patternwhitespace"]
    refuses(proplist.parse, files, vocabulary._replace(properties=names))
    data = files[proplist.NAME]
    changed = data.replace(b"0009..000D", b"0009..000C", 1)
    require(changed != data, "missing PropList coverage fixture")
    refuses(proplist.parse, {proplist.NAME: changed}, vocabulary)
    refuses(proplist.parse, {proplist.NAME: b"# empty\n"}, vocabulary)


def check_proplist(directory: Path):
    _, files = fetch.verified(profile="proplist")
    check_proplist_grammar(files)
    index = fetch.proplist_index()
    require(len(index.starts) == 1792, "PropList run count drift")
    for point, flags in (
        (0x0008, ""),
        (0x0009, "Pat_WS WSpace"),
        (0x000D, "Pat_WS WSpace"),
        (0x000E, ""),
        (0x002D, "Dash Hyphen Pat_Syn"),
        (0x0041, "AHex Hex"),
        (0x00A0, "WSpace"),
        (0x0654, "MCM OAlpha"),
        (0x200E, "Bidi_C Pat_WS"),
        (0x2065, "ODI"),
        (0x242A, "Pat_Syn"),
        (0x4E00, "Ideo UIdeo"),
        (0xD800, ""),
        (0xE01EF, "VS"),
        (0xE01F0, "ODI"),
        (0x10FFFD, ""),
        (0x10FFFF, "NChar"),
    ):
        require(index.lookup(point) == tuple(flags.split()), f"wrong PropList U+{point:04X}")
    for bad in (-1, True, 0x110000):
        refuses(index.lookup, bad)

    # Walk UnicodeData in parallel. Noncharacters, Other_Default_Ignorable
    # and Pattern_Syntax can all occur outside the base character stream.
    _, characters = fetch.verified(profile="characters")
    points = (row.point for row in ucd.expanded_rows(characters))
    current = next(points)
    outside = Counter()
    digest = hashlib.sha256()
    flagged = memberships = 0
    for point in range(0x110000):
        flags = index.lookup(point)
        if current == point:
            current = next(points, None)
        elif flags:
            outside[flags] += 1
        flagged += bool(flags)
        memberships += len(flags)
        digest.update(f"{point:04X};{' '.join(flags)}\n".encode("ascii"))
    require(
        current is None and (flagged, memberships) == (122697, 225784),
        "PropList coverage drift",
    )
    require(
        outside == {("ODI",): 3769, ("Pat_Syn",): 79, ("NChar",): 66},
        "PropList keys outside UnicodeData changed",
    )
    # Independent reference: expand each original row directly into per-point
    # sets, then emit sorted short names at every key, including empty gaps.
    require(
        digest.hexdigest() == "625356b4dcb390394ed7d8c23f18f1ccacd4fb12b17c5d33fe02ca6095a718a2",
        "Unicode 17 PropList lookup digest changed",
    )


def check_case_grammar(files, characters):
    # Each rejection must identify a broken row, not just fail a release total.
    for name, bad_rows in (
        (
            casing.FOLDING,
            (
                b"00O1; C; 0061;",
                b"D800; C; 0061;",
                b"0041; C; DFFF;",
                b"0041; C; 110000;",
                b"0041; C; 0061",
                b"0041; C; 0061; extra;",
                b"0041; C; 0061 0062;",
                b"0041; C; ;",
                b"0041; X; 0061;",
                b"0041; F; 0061;",
                b"0041; F; 0061 0062 0063 0064;",
                b"0041; S; 0061;",
                b"0041; C; 0061;\n0041; C; 0062;",
                b"0041; C; 0061;\n0041; T; 0062;",
                b"0042; C; 0062;\n0041; C; 0061;",
            ),
        ),
        (
            casing.SPECIAL,
            (
                b"00DF; 00DF; 0053 0073; 0053 0053",
                b"00DF; 00DF; 0053 0073;",
                b"00DF; 00DF; 0053 0073; 0053 0053; ;",
                b"00DF; 00DF; 0053 0073; 0053 D800;",
                b"00DF; 00DF; 0053  0073; 0053 0053;",
                b"00DF; 00DF; ; 0053 0053;",
                b"0307; 0307; 0307; 0307; tr After_I;",
                b"0049; 0131; 0049; 0049; tr Before_Dot;",
                b"0049; 0131; 0049; 0049; tr az;",
                b"0049; 0131; 0049; 0049; tr; Not_Before_Dot;",
                b"0130; 0069; 0130; 0130; tr;\n0130; 0069; 0130; 0130; tr;",
                b"# @missing: 0000..10FFFF; identity",
            ),
        ),
    ):
        for bad in bad_rows:
            line = bad.count(b"\n") + 1
            try:
                casing.parse({**files, name: bad + b"\n"}, characters)
            except ValueError as error:
                require(str(error).startswith(f"{name}:{line}: byte "), f"unlocated: {error}")
            else:
                raise ValueError(f"accepted invalid {name} row {bad!r}")
        refuses(casing.parse, {**files, name: b"# empty\n"}, characters)

    # Both substitutions preserve valid syntax, key counts and all statuses.
    for old, new in ((b"03A3; 03C2;", b"0378; 03C2;"), (b"03A3; 03C2;", b"03A3; E000;")):
        changed = files[casing.SPECIAL].replace(old, new, 1)
        require(changed != files[casing.SPECIAL], "missing special mapping fixture")
        refuses(casing.parse, {**files, casing.SPECIAL: changed}, characters)


def check_case(directory: Path):
    _, files = fetch.verified(profile="case")
    _, characters = fetch.verified(profile="characters")
    check_case_grammar(files, characters)
    index = fetch.case_index()
    for bad in (-1, True, 0x110000):
        refuses(index.lookup, bad)
    require(index.lookup(0x0061) == ((), ()), "invented explicit identity")
    require(
        index.lookup(0x1E9E).folds == (("F", (0x73, 0x73)), ("S", (0xDF,)))
        and index.lookup(0x0049).folds == (("C", (0x69,)), ("T", (0x131,)))
        and index.lookup(0x0130).folds == (("F", (0x69, 0x307)), ("T", (0x69,)))
        and index.lookup(0x10400).folds == (("C", (0x10428,)),),
        "folding alternatives or supplementary mapping lost",
    )
    require(
        index.lookup(0x0307).special
        == (
            ((0x307,), (), (), ("lt", "After_Soft_Dotted")),
            ((), (0x307,), (0x307,), ("tr", "After_I")),
            ((), (0x307,), (0x307,), ("az", "After_I")),
        )
        and index.lookup(0x03A3).special[0].conditions == ("Final_Sigma",)
        and index.lookup(0x0049).special[1].conditions == ("tr", "Not_Before_Dot")
        and index.lookup(0xFB03).special[0].title == (0x46, 0x66, 0x69),
        "conditional, empty or multi-point mapping lost",
    )

    # Compare one-to-one unconditional special mappings with the simple
    # UnicodeData columns, whose order is upper/lower/title, not lower/title/upper.
    compared = 0
    for base in ucd.expanded_rows(characters):
        for rule in index.lookup(base.point).special:
            if rule.conditions:
                continue
            upper, lower, title = base.source.properties[-3:]
            for seq, simple in zip(rule[:3], (lower, title, upper), strict=True):
                if len(seq) == 1:
                    expected = int(simple, 16) if simple else base.point
                    require(seq == (expected,), f"simple case drift at U+{base.point:04X}")
                    compared += 1
    require(compared == 158, "incomplete simple case comparison")

    # Reference digest from the upstream text, grouped by numeric key and
    # retaining file order within each group, independent of the parser.
    def sequence(points):
        return " ".join(f"{p:04X}" for p in points)

    digest = hashlib.sha256()
    referenced = set(index.by_point)
    for point in sorted(index.by_point):
        info = index.lookup(point)
        for fold in info.folds:
            referenced.update(fold.mapping)
            row = f"F;{point:04X};{fold.status};{sequence(fold.mapping)}\n"
            digest.update(row.encode("ascii"))
        for rule in info.special:
            referenced.update(rule.lower, rule.title, rule.upper)
            fields = [sequence(s) for s in (rule.lower, rule.title, rule.upper)]
            fields.append(" ".join(rule.conditions))
            digest.update(f"S;{point:04X};{';'.join(fields)}\n".encode("ascii"))
    require((len(index.by_point), len(referenced)) == (1587, 3049), "case coverage drift")
    require(
        digest.hexdigest() == "3c8a1d6de57d1d849cdb0717913fbafd8546cd59e1042f664cf8d792650400c2",
        "Unicode 17 case lookup digest changed",
    )


def check_grammar(directory: Path):
    # Exercise the public join, even for a defect after the last admitted block.
    # Re-pin each broken specimen so a digest mismatch cannot stand in for parsing.
    root = directory / "characters"
    shutil.copytree(fetch.ROOTS["characters"], root)
    parts = [root / name for name in fetch.parts("UnicodeData.txt")]
    manifest = root / fetch.MANIFEST
    pins = json.loads(manifest.read_bytes())
    for part, before, after, diagnostic in (
        (parts[0], b"0041;LATIN", b"0O41;LATIN", "66: invalid field 0"),
        (parts[0], b"0041;LATIN", b"0041 LATIN", "66: expected 15 fields"),
        (
            parts[-1],
            parts[-1].read_bytes().splitlines(keepends=True)[-1],
            b"",
            "40574: First without Last",
        ),
    ):
        original = part.read_bytes()
        require(original.count(before) == 1, "missing grammar witness")
        part.write_bytes(original.replace(before, after))
        data = b"".join(p.read_bytes() for p in parts)
        pins["files"]["UnicodeData.txt"].update(
            bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
        )
        manifest.write_bytes(json.dumps(pins).encode() + b"\n")
        with patch.dict(fetch.ROOTS, characters=root):
            try:
                fetch.latin_records()
            except ValueError as error:
                require(str(error).startswith(f"UnicodeData.txt:{diagnostic}"), str(error))
            else:
                raise ValueError(f"join accepted corrupt UnicodeData.txt:{diagnostic}")
        part.write_bytes(original)


def _host_ucd():
    """The only host Unicode import: supply the two differential witnesses."""
    import unicodedata

    return unicodedata


def check_differential(
    rows,
    *,
    count=2285,
    decompositions=2532,
    cyrillic=False,
    arabic=False,
    devanagari=False,
    telugu=False,
    kannada=False,
    lao=False,
):
    """Compare the host's single-character answers, never use them to fill a record."""
    unicodedata = _host_ucd()
    host = tuple(map(int, unicodedata.unidata_version.split(".")[:2]))
    # U+226D changed Bidi_Mirrored in 17.0. The capital of U+019B was
    # introduced in 16.0. Require both values of every difference, not a skip.
    expected = {}
    if host < (17, 0):
        expected[0x226D, "mirrored"] = (1, 0)
    if host < (16, 0):
        expected[0x019B, "upper"] = expected[0x019B, "title"] = ("\ua7dc", "\u019b")

    tags = {
        "Com": "compat",
        "Iso": "isolated",
        "Init": "initial",
        "Med": "medial",
        "Fin": "final",
        "Font": "font",
        "Fra": "fraction",
        "Nb": "noBreak",
        "Sup": "super",
        "Sub": "sub",
    }
    compared = normalized = 0
    differences = {}
    # CPython 3.15 exposes algorithmic Hangul decompositions. Older APIs
    # expose only the literal UnicodeData field. Require a consistent API
    # across the entire range and check all four forms on either host.
    reports_hangul = bool(unicodedata.decomposition("가"))
    syllables = hangul_checks.syllables()
    for row in rows:
        if tuple(map(int, row.age.split("."))) > host:
            continue
        compared += 1
        char = chr(row.code_point)
        decomposition = " ".join(f"{p:04X}" for p in row.decomposition)
        if row.decomposition_type not in ("Can", "None"):
            decomposition = f"<{tags[row.decomposition_type]}> {decomposition}"
        if 0xAC00 <= row.code_point <= 0xD7A3:
            syllable, lv, tail = next(syllables)
            require(char == syllable and not decomposition, "Hangul range or stored mapping")
            sequence = lv + tail
            if reports_hangul:
                decomposition = " ".join(f"{ord(part):04X}" for part in sequence)
            for form in ("NFD", "NFKD", "NFC", "NFKC"):
                target = sequence if form.endswith("D") else char
                require(
                    unicodedata.normalize(form, char)
                    == unicodedata.normalize(form, sequence)
                    == target,
                    f"{row.record_id}: inconsistent algorithmic {form}",
                )
                normalized += 1
        elif row.decomposition:
            sequence = "".join(map(chr, row.decomposition))
            forms = ("NFKD", "NFKC")
            if row.decomposition_type == "Can":
                forms += ("NFD", "NFC")
            for form in forms:
                require(
                    unicodedata.normalize(form, char) == unicodedata.normalize(form, sequence),
                    f"{row.record_id}: inconsistent {form} decomposition",
                )
                normalized += 1
        rule = next((s for s in row.special if not s.conditions), None)
        fold = next((f.mapping for f in row.folds if f.status in ("C", "F")), (row.code_point,))
        for field, pinned, actual in (
            (
                "name",
                None if row.name == "<control>" else row.resolved_name,
                unicodedata.name(char, None),
            ),
            ("category", row.general_category, unicodedata.category(char)),
            ("ccc", row.ccc, unicodedata.combining(char)),
            ("bidi", row.bidi_class, unicodedata.bidirectional(char)),
            ("mirrored", int(row.bidi_mirrored), unicodedata.mirrored(char)),
            ("decomposition", decomposition, unicodedata.decomposition(char)),
            ("decimal", row.decimal, unicodedata.decimal(char, None)),
            ("digit", row.digit, unicodedata.digit(char, None)),
            (
                "numeric",
                row.numeric[0] / row.numeric[1] if row.numeric else None,
                unicodedata.numeric(char, None),
            ),
            ("upper", "".join(map(chr, rule.upper)) if rule else chr(row.case_upper), char.upper()),
            ("lower", "".join(map(chr, rule.lower)) if rule else chr(row.case_lower), char.lower()),
            ("title", "".join(map(chr, rule.title)) if rule else chr(row.case_title), char.title()),
            ("fold", "".join(map(chr, fold)), char.casefold()),
        ):
            if pinned != actual:
                differences[row.code_point, field] = (pinned, actual)
    # Two case partners were assigned in 16.0. Extended-D added 63
    # characters in 15.0, including 62 compatibility decompositions.
    if cyrillic and host < (16, 0):
        count -= 2
    if cyrillic and host < (15, 0):
        count -= 63
        decompositions -= 124
    if arabic:
        # Arabic Extended-C and newly assigned presentation forms, with no decompositions.
        for version, additions in ((15, 3), (16, 5), (17, 40)):
            if host < (version, 0):
                count -= additions
    if devanagari and host < (15, 0):
        # U+11B00..U+11B09 entered Devanagari Extended-A in 15.0.
        count -= 10
    if telugu and host < (17, 0):
        # U+0C5C TELUGU ARCHAIC SHRII entered the block in Unicode 17.
        count -= 1
    if kannada:
        # U+0CF3 was added in Unicode 15 and U+0CDC in Unicode 17.
        count -= int(host < (15, 0)) + int(host < (17, 0))
    if lao and host < (15, 0):
        # U+0ECE LAO YAMAKKAN was first assigned in Unicode 15.0.
        count -= 1
    require(compared == count - int(host < (17, 0)), f"host coverage drift: {compared}")
    require(normalized == decompositions, f"normalization coverage drift: {normalized}")
    require(
        differences == expected, f"UCD {host} differences: {differences!a}, expected {expected!a}"
    )
    print(
        f"Host UCD {unicodedata.unidata_version}: {compared} records, {normalized} normalization pairs, {len(differences)} expected differences"
    )


def check_records(directory: Path):
    rows = fetch.latin_records()
    # In these blocks DerivedAge covers exactly the assigned characters.
    # Use it independently of UnicodeData and the join, including all gaps.
    candidates = {
        p: name
        for lo, hi, name in ucd.block_ranges(fetch.verified()[1]["Blocks.txt"])
        if name in records.LATIN_BLOCKS
        for p in range(lo, hi + 1)
    }
    ages = ucd.age_ranges(fetch.verified(profile="characters")[1]["DerivedAge.txt"])
    expected = [
        (p, candidates[p], age.decode("ascii"))
        for lo, hi, age in ages
        for p in range(lo, hi + 1)
        if p in candidates
    ]
    require(len(candidates) == 2304 and len(expected) == 2285, "Latin-stage coverage drift")
    require(
        [(r.code_point, r.block, r.age) for r in rows] == expected,
        "wrong Latin-stage keys, order, blocks or ages",
    )
    require(
        not any(records.eligible(gc) for gc in (b"Cn", b"Cs", b"Co")),
        "unassigned, surrogate or private-use category eligible",
    )
    digest = hashlib.sha256()
    for r in rows:
        require(
            records.unicode_row_sort_key(r) == (r.code_point,)
            and r.record_id == f"U+{r.code_point:04X}"
            and r.utf8_length == 1 + (r.code_point >= 128) + (r.code_point >= 2048)
            and r.properties == tuple(sorted(set(r.core_flags) | set(r.proplist_flags))),
            f"wrong derived fields at U+{r.code_point:04X}",
        )
        digest.update((blocks.canonical_json(r._asdict()) + "\n").encode("utf-8"))
    index = {r.code_point: r for r in rows}
    require(
        index[0].name == "<control>"
        and index[0].name_aliases == ((0, "NULL", "control"), (0, "NUL", "abbreviation"))
        and not index[0].properties
        and index[0].incb == "None"
        and index[0].script_extensions == ("Zyyy",)
        and index[0x0342].script == "Zinh"
        and index[0x0342].script_extensions == ("Grek",)
        and index[0x2126].script == "Grek"
        and index[0x2126].decomposition == (0x03A9,)
        and index[0x2153].numeric == (1, 3)
        and index[0x20C1].age == "17.0",
        "wrong name, defaults, script, mapping, fraction or age",
    )
    require(
        index[0x019B].case_title == index[0x019B].case_upper == 0xA7DC
        and index[0x00DF].case_upper == 0x00DF
        and index[0x00DF].special[0].upper == (0x53, 0x53)
        and index[0x0049].folds == (("C", (0x69,)), ("T", (0x131,)))
        and index[0x0307].special[1].lower == ()
        and not index[0x0061].special,
        "lost case distinction, deletion or out-of-stage target",
    )
    require(
        digest.hexdigest() == "e7b0d22751018beec74aa6d3d2ce178adf0cbd594bb2293e7a346847c4d8fd9a",
        f"Latin character replay drift: {digest.hexdigest()}",
    )
    check_differential(rows)


def check_schema(directory: Path):
    """Reconcile both declarations, including the nested and indexed domains."""
    table = characters.UNICODE_TABLE
    raw = fetch.read(characters.JSON_SCHEMA, fetch.MAX_BYTES)
    twin = fetch.strict_json_loads(raw.decode(), "character schema", max_depth=10)
    require(
        twin["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        and twin["$id"] == "https://bcir.dev/schemas/training/unicode-character-v1.json"
        and twin["type"] == "object"
        and twin["additionalProperties"] is False
        and twin["x-order-by"] == table.order_by == "code_point"
        and twin["required"] == list(twin["properties"]) == list(table.by_name)
        and len(table.columns) == 41
        and all(c.required for c in table.columns)
        and table.license_id == fetch.LICENSE
        and characters.VERSION == fetch.VERSION,
        "wrong character table, order or required fields",
    )
    rules = table.constraints()
    for c in table.columns:
        spec = {"type": [c.type, "null"] if c.nullable else c.type, "x-role": c.role}
        if c.domain is not None:
            spec["enum"] = list(c.domain)
        if c.minimum is not None:
            spec["minimum"] = c.minimum
        if c.name in rules["maximum"]:
            spec["maximum"] = rules["maximum"][c.name]
        if c.name in rules["patterns"]:
            spec["pattern"] = "^" + rules["patterns"][c.name] + "$"
        if c.name in rules["flags"]:
            spec["x-property"] = rules["flags"][c.name]
        if c.name == "properties":
            spec.update(uniqueItems=True, items={"enum": rules["properties"]})
        if c.name == "identifier_type":
            spec.update(
                uniqueItems=True, minItems=1, maxItems=3, items={"enum": rules["identifier_types"]}
            )
        if c.name == "name_aliases":
            spec.update(
                uniqueItems=True,
                items={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "kind"],
                    "properties": {
                        "name": {"type": "string", "pattern": "^" + rules["alias_name"] + "$"},
                        "kind": {"enum": list(rules["alias_kinds"])},
                    },
                },
            )
        require(twin["properties"][c.name] == spec, f"character schema drift: {c.name}")

    vocabulary = fetch.alias_index()
    for column, scope, excluded in (
        ("script", "sc", {"Hrkt", "Zzzz"}),
        ("bidi_class", "bc", set()),
        ("age", "age", {"NA"}),
        ("decomposition_type", "dt", set()),
        ("general_category", "gc", set("C Cn Co Cs L LC M N P S Z".split())),
    ):
        values = {v.short for (s, _), v in vocabulary.values.items() if s == scope}
        require(set(table.column(column).domain) == values - excluded, f"bad {scope} domain")
    require(
        set(rules["properties"]) == core.BINARY.keys() | proplist.BINARY.keys()
        and set(rules["alias_kinds"]) == {k.decode() for k in aliases.TYPES},
        "property or name alias domain drift",
    )
    for key, short in rules["flags"].items():
        prop = "Default_Ignorable_Code_Point" if key == "default_ignorable" else key
        require(vocabulary.property(prop).short == short, f"wrong Unicode flag: {key}")

    # Test the actual file intake, not a projection that never reaches the builder.
    source = directory / "bad.chunks.jsonl"
    record = fetch.latin_records()[65]
    weights = collate.Weights(0x23EC, 32, 8, False)
    fields = security.Fields(65, "Allowed", ("Recommended",))
    domain = Entry("mapped", "a")
    row = characters.row_of(record, weights, fields, domain)
    require(row["record_id"] == "U+0041" and list(row) == list(table.by_name), "projection drift")

    def reject(bad):
        source.write_bytes((blocks.canonical_json(bad) + "\n").encode())
        refuses(catalog.build, directory, table, error=catalog.CatalogError)

    for column in table.columns:
        reject({k: v for k, v in row.items() if k != column.name})
        if not column.nullable:
            reject(dict(row, **{column.name: None}))
    for changes in (
        {"undeclared": 1},
        {"record_id": "U+000041"},
        {"record_id": "U+0042"},
        {"source_path": "blocks/1/basic-latin"},
        {"block": "Basic Latin"},
        {"code_point": True},
        {"ccc": 256},
        {"uca_primary": 2**32},
        {"uca_primary": -1},
        {"uca_secondary": 65536},
        {"uca_tertiary": True},
        {"uca_variable": "yes"},
        {"confusable_class": 66},
        {"confusable_class": -1},
        {"confusable_class": True},
        {"identifier_status": "Restricted"},
        {"identifier_status": "Unknown"},
        {"identifier_type": []},
        {"identifier_type": ["Recommended", "Recommended"]},
        {"identifier_type": ["Recommended", "Not_XID"]},
        {"identifier_type": ["Foreign"], "identifier_status": "Restricted"},
        {"identifier_type": ["Technical", "Not_XID"], "identifier_status": "Restricted"},
        {"idna_status": "valid"},
        {"idna_status": "unknown"},
        {"idna_status": "deviation"},
        {"idna_mapping": ""},
        {"idna_mapping": "D800"},
        {"idna_mapping": "110000"},
        {"idna_mapping": "0041 "},
        {"idna_mapping": " ".join(["0041"] * 19)},
        {"script": "Xxxx"},
        {"general_category": "Co"},
        {"case_upper": "D800"},
        {"age": "18.0"},
        {"decomposition": "0041 0300"},
        {"decomposition_type": "Can", "decomposition": "110000"},
        {"numeric_num": 0},
        {"numeric_den": 2},
        {"numeric_num": 1, "numeric_den": 0},
        {"numeric_num": 2, "numeric_den": 4},
        {"numeric_num": -(2**63), "numeric_den": 1},
        {"alphabetic": "0"},
        {"math": False},
        {"utf8_length": 2},
        {"properties": ["Alpha", "Alpha"]},
        {"properties": ["Alpha", "Bogus"]},
        {"name_aliases": [{"kind": "bogus", "name": "A"}]},
    ):
        reject({**row, **changes})
    source.write_text('{"name":"duplicate",' + blocks.canonical_json(row)[1:], encoding="utf-8")
    refuses(catalog.build, directory, table, error=catalog.CatalogError)
    signed = characters.row_of(record._replace(numeric=(-1, 2)), weights, fields, domain)
    table.check_row(signed)
    require((signed["numeric_num"], signed["numeric_den"]) == (-1, 2), "lost signed fraction")


def check_order(directory: Path):
    """The Latin repertoire alone cannot witness the 4/5 digit transition."""
    table = characters.UNICODE_TABLE
    template = fetch.latin_records()[65]

    def sample(point):
        return characters.row_of(
            template._replace(code_point=point, name=None, block="Example"),
            collate.Weights(0, 0, 0, False),
            security.Fields(point, "Restricted", ("Not_XID",)),
            Entry("valid", ""),
        )

    for cp in (0xD800, 0xE000, 0xFDD0, 0xFFFF, 0x10FFFF):
        refuses(
            table.check_row,
            dict(
                sample(65),
                code_point=cp,
                record_id=f"U+{cp:04X}",
                utf8_length=3 if cp <= 65535 else 4,
                source_path=f"blocks/{cp >> 16}/example",
            ),
            error=characters.schema.SchemaError,
        )
    for name in ("record_id", "numeric_num", "unknown"):
        refuses(
            characters.schema.Table,
            table.columns,
            order_by=name,
            error=characters.schema.SchemaError,
        )
    # Unicode planes 1..14 still have five digits. No eligible character
    # has six: the last two planes are private-use and noncharacters.
    rows = [sample(cp) for cp in (0x41, 0xFFFD, 0x10000, 0x1F600, 0xE0100)]

    def write(name, values):
        (directory / f"{name}.chunks.jsonl").write_bytes(
            "".join(blocks.canonical_json(row) + "\n" for row in values).encode()
        )

    write("a", reversed(rows))
    target = directory / "catalog"
    original = catalog.write(catalog.build(directory, table), target)
    db = catalog.Catalog.load(target, directory, table=table)
    require(
        db.ids == [r["record_id"] for r in rows] and db.fetch(range(5)) == dict(enumerate(rows)),
        "variable-width keys sorted as text or stale locator",
    )
    require(
        relational.resolve_selection(db, ["source_path^=blocks/1/"]).rows == (2, 3),
        "plane prefix leaked another plane",
    )
    # The same bytes and declaration, but a different order or minimum.
    for wrong in (
        characters.CharacterTable(table.columns, license_id=table.license_id),
        characters.schema.Table(table.columns, license_id=table.license_id, order_by="code_point"),
        table.relaxed(code_point={"minimum": 1}),
    ):
        refuses(catalog.Catalog.load, target, directory, table=wrong, error=catalog.CatalogError)
        changed = catalog.write(catalog.build(directory, wrong), directory / "other")
        require(
            changed.parent.name != original.parent.name, "schema-only change reused publication"
        )
    write("a", rows[:2])
    write("b", rows[2:])
    require(catalog.build(directory, table)[3].splitlines() == db.ids, "valid plane split refused")
    for first, second in ((rows[2], rows[1]), (rows[0], rows[0])):
        write("a", [first])
        write("b", [second])
        refuses(catalog.build, directory, table, error=catalog.CatalogError)


def check_build(directory: Path):
    """Read the actual JSONL in full, then demand the same answers from the catalog."""
    out = directory / "characters"
    receipt = build_unicode.build(out)
    refuses(build_unicode.build, out)
    require(receipt == build_unicode.build(directory / "repeat"), "unstable character publication")
    db = build_unicode.open_characters(out, receipt)
    require(db.table is characters.UNICODE_TABLE, "wrong character declaration")
    refuses(catalog.Catalog.load, out / "catalog", out / "chunks", error=catalog.CatalogError)
    paths = sorted((out / "chunks").glob("*.chunks.jsonl"))
    stream = b"".join(p.read_bytes() for p in paths)
    rows = [json.loads(line) for line in stream.splitlines()]
    require(
        len(paths) == 16
        and len(rows) == db.rows_total == 2285
        and hashlib.sha256(stream).hexdigest()
        == receipt["rows_sha256"]
        == "0691414678da3cb6705cafcc2d305530f535103037b7a3205519ee42813efb6d",
        "character JSONL or partition drift",
    )
    admission = fetch.latin_input()
    require(
        rows
        == [
            characters.row_of(
                r,
                admission.collator.weights(r.code_point),
                admission.security.fields(r.code_point),
                admission.idna.lookup(r.code_point),
            )
            for r in admission.characters
        ]
        and db.ids == [r["record_id"] for r in rows]
        and all(db.row_of(r["record_id"]) == i for i, r in enumerate(rows))
        and db.fetch(range(len(rows))) == dict(enumerate(rows)),
        "projection, ids or locators disagree with the joined records",
    )
    refuses(db.row_of, "U+2065", error=KeyError)
    check_uca_order(db, rows, admission.collator)
    require(
        len({r["confusable_class"] for r in rows}) == 2004
        and db.distinct("identifier_status") == {"Allowed": 436, "Restricted": 1849}
        and all(r["confusable_class"] == 49 for r in rows if r["code_point"] in (49, 73, 108)),
        "security column inventory",
    )
    refuses(
        relational.resolve_selection,
        db,
        ["identifier_type=Inclusion"],
        error=engine.planner().PlanError,
    )
    require(
        db.distinct("idna_status")
        == {"valid": 1704, "mapped": 516, "disallowed": 48, "ignored": 14, "deviation": 3},
        "IDNA status inventory",
    )
    refuses(
        relational.resolve_selection, db, ["idna_mapping=0061"], error=engine.planner().PlanError
    )
    for name in db.table.indexed:
        counts = Counter(r[name] for r in rows)
        groups, scanned = analytics.group_counts(db, name)
        require(not scanned and dict(groups) == counts, f"incorrect statistics for {name}")
        require(
            db.postings["columns"][name]
            == {v: [i for i, r in enumerate(rows) if r[name] == v] for v in counts},
            f"incorrect postings for {name}",
        )
    for name in db.table.numeric:
        values = [r[name] for r in rows if r[name] is not None]
        summary = db.aggregate(name)
        require(
            (summary["count"], summary["nulls"], summary["min"], summary["max"], summary["sum"])
            == (len(values), len(rows) - len(values), min(values), max(values), sum(values)),
            f"incorrect numeric aggregate for {name}",
        )
    upper = ["script=Latn", "general_category=Lu"]
    for terms, matches in (
        (upper, lambda r: r["script"] == "Latn" and r["general_category"] == "Lu"),
        (["script=Grek"], lambda r: r["script"] == "Grek"),
        (
            ["source_path^=blocks/0/latin-"],
            lambda r: r["source_path"].startswith("blocks/0/latin-"),
        ),
        (["code_point>=127", "code_point<=128"], lambda r: 127 <= r["code_point"] <= 128),
        (["ideographic=1"], lambda r: r["ideographic"] == "1"),
        (["identifier_status=Allowed"], lambda r: r["identifier_status"] == "Allowed"),
        (["idna_status=deviation"], lambda r: r["idna_status"] == "deviation"),
        (["confusable_class>=49", "confusable_class<=49"], lambda r: r["confusable_class"] == 49),
        (["uca_variable=1"], lambda r: r["uca_variable"] == "1"),
        (["uca_primary>=9196", "uca_primary<=9196"], lambda r: r["uca_primary"] == 9196),
        (["numeric_num=?"], lambda r: r["numeric_num"] is not None),
        (["numeric_den!=?"], lambda r: r["numeric_den"] is None),
        (["numeric_num<=0"], lambda r: r["numeric_num"] == 0),
    ):
        expected = [i for i, row in enumerate(rows) if matches(row)]
        selection = relational.resolve_selection(db, terms)
        require(selection.rows == tuple(expected), f"wrong character selection: {terms}")
        groups, _ = analytics.group_counts(db, "block", selection)
        require(
            dict(groups) == Counter(rows[i]["block"] for i in expected), f"wrong groups: {terms}"
        )
        ordered = relational.ordered_rows(db, selection, "code_point", True)
        require(ordered == expected[::-1], f"wrong descending page: {terms}")
        window = ordered[:8]
        fetched = retrieval.records(db, window)
        require(fetched == {i: rows[i] for i in window}, f"wrong page contents: {terms}")
    require(db.count_pair("script", "Latn", "general_category", "Lu") == 350, "joint count drift")
    refuses(relational.resolve_selection, db, ["name=OHM SIGN"], error=engine.planner().PlanError)

    search = engine.load("search_chunks")
    location = ["--catalog", str(out / "catalog"), "--chunks", str(out / "chunks")]

    def query(*options, status=0):
        capture = io.StringIO()
        with redirect_stdout(capture), redirect_stderr(capture):
            actual = search.main([*location, "--table", "unicode-character", *options])
        require(actual == status, f"unexpected CLI status: {capture.getvalue()}")
        return capture.getvalue().splitlines()

    grouped = query("--where", upper[0], "--where", upper[1], "--count", "--group-by", "block")
    by_block = Counter(
        r["block"] for r in rows if r["script"] == "Latn" and r["general_category"] == "Lu"
    )
    require(
        [line.split() for line in grouped[1:]]
        == [[k, str(n)] for k, n in sorted(by_block.items(), key=lambda p: (-p[1], p[0]))]
        + [["TOTAL", "350"]],
        "CLI filtered groups differ from scan",
    )
    page = query(
        "--order-by",
        "code_point",
        "--offset",
        "127",
        "--top-k",
        "3",
        "--select",
        "record_id,block,ccc",
    )
    require(
        page[1:]
        == [
            f"  {i}. record_id={r['record_id']}  block={r['block']}  ccc={r['ccc']}"
            for i, r in enumerate(rows[127:130], 128)
        ],
        "CLI projection differs from scan",
    )
    for bad in ("unknown", "ucd_version"):
        query(
            "--where",
            "ideographic=1",
            "--order-by",
            "code_point",
            "--select",
            bad,
            status=search.EXIT_USAGE,
        )
    query("--query", "latin", status=search.EXIT_USAGE)
    paths[0].write_bytes(paths[0].read_bytes().replace(b"NULL", b"NULX", 1))
    refuses(build_unicode.open_characters, out, receipt, error=catalog.CatalogError)
    query("--order-by", "code_point", status=search.EXIT_BACKEND_UNAVAILABLE)
    print(
        f"Unicode characters: {db.rows_total} rows, {len(paths)} blocks, {len(db.table.indexed)} indexes, publication {receipt['publication_id']}"
    )


def check_legacy_generation(root: Path, data: Path, profile: str, original: str, width: int):
    """Recover earlier bytes from the common columns and compare their known full digest."""
    key = "g-" + original[:16]
    sources, table = generation.PROFILES[profile]
    path = root / key
    old = path / "data"
    (old / "chunks").mkdir(parents=True)
    digest = hashlib.sha256()
    for part in catalog.chunk_files(data / "chunks"):
        with (old / "chunks" / part.name).open("wb") as stream:
            for line in part.read_bytes().splitlines():
                row = {k: v for k, v in json.loads(line).items() if k in table.by_name}
                raw = (blocks.canonical_json(row) + "\n").encode()
                stream.write(raw)
                digest.update(raw)
    built = catalog.build(old / "chunks", table=table)
    publication = catalog.write(built, old / "catalog")
    receipt = build_unicode.catalog_receipt(publication, 2285, digest.hexdigest())
    generation._write(old / "manifest.json", receipt)
    shutil.copyfile(data / "LICENSE", old / "LICENSE")
    (old / "pins").mkdir()
    pins = []
    for name in sources:
        pin = f"pins/{name}.json"
        shutil.copyfile(data / pin, old / pin)
        pins.append((old / pin).read_bytes())
    db = build_unicode.open_characters(old, receipt, table=table)
    generation._write(old / "profile.json", generation._profile(b"".join(pins), db, profile))
    generation._write(
        path / "manifest.json",
        dict(schema=generation.SCHEMA, generation_id=key, digest=original, parent=None),
    )
    with patch.dict(fetch.ROOTS, clear=True):
        replay = generation.open_generation(root, key, expected_digest=original)
        require(
            len(replay.catalog.table.columns) == width
            and ("uca_primary" in replay.catalog.table.by_name) == (width >= 36)
            and ("identifier_status" in replay.catalog.table.by_name) == (width >= 39)
            and ("idna_status" in replay.catalog.table.by_name) == (width >= 41)
            and replay.records_sha256 is None,
            "legacy projection changed",
        )
        if width < 41:
            refuses(
                relational.resolve_selection,
                replay.catalog,
                ["idna_status=valid"],
                error=engine.planner().PlanError,
            )
        if width < 39:
            refuses(
                relational.resolve_selection,
                replay.catalog,
                ["identifier_status=Allowed"],
                error=engine.planner().PlanError,
            )


def check_generation(directory: Path):
    """A pin-only publication and a changing row are different witnesses."""
    import wire

    root = directory / "generations"
    history = generation.history
    current = root / history.CURRENT_FILE
    first = generation.publish(root)
    first_dir = root / first.generation_id
    data = first_dir / "data"
    require(
        first.parent is None
        and first.digest == "10d1b427d12456d115819fa517b9371471c59f75934946c6c9fbf527bf4840e4"
        and first.generation_id == "g-10d1b427d12456d1"
        and first.pins_sha256 == "35b889104dcd4a2f1840356d2fc2de1bba3b0c4d6641ac3a6d3d01b75b076dac"
        and first.catalog.set_dir.name == "91fed2c9c897a0bd324b851b986c058d"
        and current.read_bytes() == (first.generation_id + "\n").encode(),
        "host-dependent generation, pins or catalog",
    )
    # An explicit profile pins all eleven receipts in declaration order.
    for name in fetch.LATIN_PROFILES:
        path = fetch.ROOTS[name]
        require(
            (data / "pins" / f"{name}.json").read_bytes() == (path / fetch.MANIFEST).read_bytes(),
            f"wrong archived {name} pins",
        )
    again = generation.publish(directory / "independent")
    require(again.digest == first.digest, "generation depends on checkout or clock")
    check_legacy_generation(
        directory / "independent",
        data,
        "latin-v1",
        "ed4dcc5d97f5f79134f0d21854e0386da061fe14c2d95c3090716d38937f8513",
        32,
    )
    check_legacy_generation(
        directory / "independent",
        data,
        "latin-v2",
        "19e012f4af1037bea3fc5438995efade5d4018efb8fe8b66cd59f7421717d972",
        36,
    )
    check_legacy_generation(
        directory / "independent",
        data,
        "latin-v3",
        "5ebc6830e8de871c1f273938262c6be0fb2b33908ac4dce64b294b84549ad34e",
        39,
    )
    check_legacy_generation(
        directory / "independent",
        data,
        "latin-v4",
        "79ef3ca326b1589119dd1cc4549d40954cf5668334e1ae06a77ce4fc5017cdff",
        41,
    )
    # The short id alone cannot enforce the full digest.
    outer = first_dir / history.MANIFEST_FILE
    valid = outer.read_bytes()
    outer.write_bytes(valid.replace(first.records_sha256.encode(), b"0" * 64))
    refuses(generation.open_generation, root)
    outer.write_bytes(valid.replace(first.digest.encode(), (first.digest[:16] + "0" * 48).encode()))
    refuses(generation.open_generation, root)
    outer.write_bytes(valid)
    refuses(history.read, root, first.generation_id, error=history.GenerationError)
    refuses(generation.open_generation, root, "../" + first.generation_id)
    refuses(generation.open_generation, root, expected_digest=first.digest[:16] + "0" * 48)
    refuses(generation.open_generation, root, expected_pins="0" * 64)

    # Change a single valid pin date. All admitted UCD data, JSONL,
    # sidecars and the standalone receipt must remain byte-identical.
    source = directory / "aliases"
    shutil.copytree(fetch.ROOTS["aliases"], source)
    pin_path = source / fetch.MANIFEST
    raw = pin_path.read_bytes()
    date = json.loads(raw)["pinned_on"].encode()
    changed = raw.replace(date, b"2000-01-01")
    require(raw != changed, "no pin change")
    pin_path.write_bytes(changed)
    with patch.dict(fetch.ROOTS, aliases=source):
        second = generation.publish(root)
        require(
            second.parent == first.generation_id
            and second.generation_id != first.generation_id
            and second.pins_sha256 != first.pins_sha256
            and second.catalog.set_dir.name == first.catalog.set_dir.name,
            "pin-only change lost the generation or moved the catalog",
        )
        saved = root / second.generation_id / "data"
        different = {
            p.relative_to(data).as_posix()
            for p in data.rglob("*")
            if p.is_file() and p.read_bytes() != (saved / p.relative_to(data)).read_bytes()
        }
        require(different == {"pins/aliases.json", "profile.json"}, "pin-only witness changed data")
        refuses(generation.open_generation, root, expected_pins=first.pins_sha256)

        # Change a visible row as well. A torn commit must leave the prior
        # pointer readable and retry must adopt the fully synced directory.
        aliases_path = source / "NameAliases.txt"
        modified = aliases_path.read_bytes().replace(b"0000;NULL;", b"0000;NULX;")
        aliases_path.write_bytes(modified)
        refuses(generation.publish, root)  # stale source pin
        doc = json.loads(changed)
        doc["files"]["NameAliases.txt"]["sha256"] = hashlib.sha256(modified).hexdigest()
        pin_path.write_bytes(json.dumps(doc).encode() + b"\n")

        real_replace = os.replace

        def interrupt(before, after):
            if Path(after) == current:
                raise OSError("interrupted CURRENT replacement")
            real_replace(before, after)

        with patch.object(os, "replace", interrupt):
            refuses(generation.publish, root, error=OSError)
        require(
            generation.open_generation(root).generation_id == second.generation_id
            and len(list(root.glob("g-*"))) == 3
            and not list(root.glob(".*")),
            "interrupted publication moved CURRENT or left temporary files",
        )

        # Force the interleaving at the real query boundary: a second
        # thread publishes between predicate selection and materialization.
        old = generation.open_generation(root)
        selected = relational.resolve_selection(old.catalog, ["code_point<=0"])
        require(selected.rows == (0,), "missing NUL boundary row")
        with ThreadPoolExecutor(max_workers=1) as writer:
            third = writer.submit(generation.publish, root).result()
        require(
            third.parent == second.generation_id
            and third.catalog.set_dir != old.catalog.set_dir
            and generation.open_generation(root).digest == third.digest,
            "new generation is not current",
        )

        def name(db):
            return retrieval.records(db, selected.rows)[0]["name_aliases"][0]["name"]

        require(name(old.catalog) == "NULL" and name(third.catalog) == "NULX", "torn reader")
        with patch.dict(fetch.ROOTS, clear=True):
            replay = generation.open_generation(root, third.parent, expected_digest=second.digest)
        require(replay.digest == second.digest and name(replay.catalog) == "NULL", "replay drift")
        require(
            first.catalog.fetch(range(2285)) == replay.catalog.fetch(range(2285)), "old rows moved"
        )
        search = engine.load("search_chunks")

        def query(*flags, status=0):
            capture = io.StringIO()
            with redirect_stdout(capture), redirect_stderr(capture):
                result = search.main(
                    [
                        "--table",
                        "unicode-character",
                        "--generation-root",
                        str(root),
                        "--order-by",
                        "code_point",
                        "--select",
                        "name_aliases",
                        "--top-k",
                        "1",
                        *flags,
                    ]
                )
            require(result == status, capture.getvalue())
            return capture.getvalue()

        require(
            '"NULL"' in query("--generation", first.generation_id) and '"NULX"' in query(),
            "CLI did not pin the named generation",
        )
        query("--chunks", str(data / "chunks"), status=search.EXIT_USAGE)
        query("--generation", "../invalid", status=search.EXIT_BACKEND_UNAVAILABLE)

    # Returning to an old id cannot rewrite its original history or data.
    old_manifest = (first_dir / history.MANIFEST_FILE).read_bytes()
    restored = generation.publish(root)
    require(
        restored.digest == first.digest
        and restored.parent is None
        and (first_dir / history.MANIFEST_FILE).read_bytes() == old_manifest
        and len(list(root.glob("g-*"))) == 3,
        "republish rewrote a generation",
    )
    print(
        f"Unicode generations: {first.generation_id} -> {second.generation_id} (pins only) -> {third.generation_id} (changed row); replay OK"
    )

    # Do not trust the directory name, or even a newly computed tree
    # digest, as evidence that a reader supports this combination of files.
    def readdress(edit):
        candidate = directory / "candidate"
        shutil.copytree(first_dir, candidate)
        copied = candidate / "data"
        edit(copied)
        digest = history.tree_digest(copied, schema=generation.SCHEMA)
        key = f"g-{digest[: history.ID_DIGITS]}"
        manifest = candidate / history.MANIFEST_FILE
        doc = json.loads(manifest.read_bytes())
        doc.update(generation_id=key, digest=digest)
        manifest.write_bytes((blocks.canonical_json(doc) + "\n").encode())
        other = directory / "foreign"
        other.mkdir(exist_ok=True)
        candidate.rename(other / key)
        refuses(generation.open_generation, other, key)
        shutil.rmtree(other / key)

    def wrong_profile(field, value, copy):
        spec = copy / "profile.json"
        doc = json.loads(spec.read_bytes())
        doc[field] = value
        spec.write_bytes((blocks.canonical_json(doc) + "\n").encode())

    for field, value in (
        ("profile", "future"),
        ("profile", "latin-v1"),
        ("profile", "latin-v2"),
        ("profile", "latin-v3"),
        ("profile", "latin-v4"),
        ("ucd_version", "18.0.0"),
        ("order_by", "record_id"),
        ("columns_sha256", "0" * 64),
        ("blocks", []),
        ("ids_sha256", "f" * 64),
    ):
        readdress(partial(wrong_profile, field, value))
    readdress(lambda copy: shutil.copyfile(saved / "pins/aliases.json", copy / "pins/aliases.json"))
    readdress(lambda copy: (copy / "extra").touch())
    readdress(lambda copy: (copy / wire.FILE).unlink())
    readdress(lambda copy: (copy / wire.FILE).write_bytes(b"\x30\x00"))
    readdress(lambda copy: (copy / "pins/collation.json").unlink())
    readdress(lambda copy: (copy / "pins/security.json").unlink())
    readdress(lambda copy: (copy / "pins/idna.json").unlink())
    readdress(lambda copy: (copy / "pins/normalization.json").unlink())
    readdress(lambda copy: (copy / "LICENSE").write_bytes(b"wrong notice\n"))
    readdress(lambda copy: (copy / "catalog/CURRENT").write_bytes(b"../escape\n"))
    readdress(lambda copy: (copy / "chunks/000000.chunks.jsonl").unlink())
    readdress(lambda copy: (catalog.current_set(copy / "catalog") / catalog.NUMERIC_FILE).unlink())

    def mixed_sidecars(copy):
        nested = copy / "catalog"
        old_set = catalog.current_set(nested)
        # Recompute both outer receipts so it is the stale locator itself
        # that must be rejected, even for a query that would not load it.
        path = old_set / catalog.LOCATOR_FILE
        path.write_bytes(path.read_bytes()[:-1])
        key = catalog.publication_id({p.name: p.read_bytes() for p in old_set.iterdir()})
        old_set.rename(old_set.with_name(key))
        (nested / catalog.CURRENT_FILE).write_bytes((key + "\n").encode())
        receipt = copy / "manifest.json"
        doc = json.loads(receipt.read_bytes())
        doc["publication_id"] = key
        receipt.write_bytes((blocks.canonical_json(doc) + "\n").encode())

    readdress(mixed_sidecars)
    # A chunk publication has a different schema. Neither publisher may
    # silently adopt the other's root, even on an otherwise valid pointer.
    chunk_root = directory / "chunks"
    chunk_root.mkdir()
    sample = engine.load("verify_database").valid_record()
    (chunk_root / "sample.chunks.jsonl").write_bytes(
        (blocks.canonical_json(sample) + "\n").encode()
    )
    chunks = directory / "history"
    legacy = history.publish(chunks, chunk_root)
    refuses(history.publish, root, chunk_root, error=history.GenerationError)
    require(
        legacy.generation_id == "g-" + catalog.fingerprint(chunk_root)[:16],
        "chunk generation identity changed",
    )
    refuses(generation.open_generation, chunks)
    refuses(generation.publish, chunks)
    # Same-size damage and a swapped CURRENT must fail closed on reopen.
    target = data / "pins/aliases.json"
    target.write_bytes(changed)
    refuses(generation.open_generation, root)
    refuses(generation.publish, root)
    target.write_bytes(raw)
    current.write_bytes(b"../bad\n")
    refuses(generation.open_generation, root)
    require(
        generation.open_generation(root, first.generation_id).digest == first.digest,
        "explicit replay consulted CURRENT",
    )


def check_normalization_pins(directory: Path):
    check_profile(directory, "normalization", normalize.PROPERTIES, b"NFD_QC; N #", b"NFD_QC; M #")
    files = fetch._profile(None, "normalization")[1]
    for name, old, new in (
        (normalize.EXCLUSIONS, b"\n0958 ", b"\n0959 "),
        (normalize.PROPERTIES, b"0000..10FFFF; NFC_QC; Yes", b"0000..10FFFF; NFC_QC; No"),
        (normalize.PROPERTIES, b"0300..0304    ; NFC_QC; M", b"0340..0344    ; NFC_QC; M"),
        (normalize.PROPERTIES, b"NFKC_CF; 0061 ", b"NFKC_CF; D800 "),
        (normalize.PROPERTIES, b"00AD          ; NFKC_CF;", b"00AD          ; NFKC_CF"),
        (normalize.TESTS, b"@Part4", b"@Part5"),
        (normalize.TESTS, b"1E0A;1E0A;", b"1E0A;D800;"),
        (normalize.TESTS, b"1E0A;1E0A;", b"1E0A;;"),
        (normalize.TESTS, b"1E0A;1E0A;", b"1E0A;"),
    ):
        require(old in files[name], f"{name}: missing mutation fixture")
        refuses(normalize.parse, files | {name: files[name].replace(old, new, 1)})


def check_normalize(directory: Path):
    engine = normalize.check(_host_ucd())
    for operation in (engine.normalize, engine.quick_check, engine.is_normalized):
        refuses(operation, "nfc", "ASCII")
        refuses(operation, "NFC", "\u0340\ud800")  # even after a definite No
        refuses(operation, "NFC", b"ascii", error=TypeError)
    refuses(engine.normalize, "NFC", "\udfff", quick=False)
    refuses(engine.normalize, "unknown", "", quick=False)
    refuses(engine.casefold, "\udc00")
    refuses(engine.nfkc_casefold, "\ud800")
    require(
        engine.quick_check("NFC", "") == "Y"
        and engine.quick_check("NFC", "\u030a") == engine.quick_check("NFC", "A\u030a") == "M"
        and engine.is_normalized("NFC", "\u030a")
        and not engine.is_normalized("NFC", "A\u030a")
        and engine.quick_check("NFC", "\u0315\u0300") == "N",
        "quick check lost order or context",
    )
    require(
        engine.normalize("NFC", "\uac00\u11a7") == "\uac00\u11a7"
        and engine.normalize("NFC", "\u1112\u1175\u11c2") == "\ud7a3"
        and engine.normalize("NFC", "\U00016d63\U00016d67\U00016d67") == "\U00016d6a",
        "Jamo boundary or chained composition",
    )
    # Equal-class marks retain their order. No stream-safe insertion or truncation.
    run = "\u0300\u0301" * 1000
    require(engine.normalize("NFD", run + "\u0323") == "\u0323" + run, "long leading run")


def check_collation_pins(directory: Path):
    raw, files = fetch.verified(profile="collation")
    require(files["LICENSE"] == fetch.verified()[1]["LICENSE"], "wrong UCA notice")
    root = directory / "uca"
    shutil.copytree(fetch.ROOTS["collation"], root)
    manifest = json.loads(raw)
    for name in files:
        for part in fetch.parts(name):
            path = root / part
            data = path.read_bytes()
            path.unlink()
            refuses(fetch.verified, root, "collation")
            path.write_bytes(data[:-2] + b"!\n")
            refuses(fetch.verified, root, "collation")
            path.write_bytes(data)
    (root / "extra").touch()
    refuses(fetch.verified, root, "collation")
    (root / "extra").unlink()
    for name, old, new in (
        (collate.ALLKEYS, b"[*0201.", b"[!0201."),
        (fetch.SHORT[0], b"0338 0334\n", b"0338 033X\n"),
        (fetch.SHORT[1], b"UCA Version: 17", b"UCA Version: 16"),
    ):
        path = root / fetch.parts(name)[0]
        data = path.read_bytes()
        require(old in data, f"{name}: missing source mutation")
        path.write_bytes(data.replace(old, new, 1))
        bad = json.loads(raw)
        bad["files"][name]["sha256"] = hashlib.sha256(files[name].replace(old, new, 1)).hexdigest()
        (root / fetch.MANIFEST).write_bytes(json.dumps(bad).encode() + b"\n")
        refuses(fetch.verified, root, "collation")
        path.write_bytes(data)
    for field, value in (("url", "other"), ("bytes", 0), ("sha256", "0")):
        bad = json.loads(raw)
        bad["archive"][field] = value
        refuses(fetch.pins, json.dumps(bad).encode(), "collation")

    # A synthetic ZIP exercises the same bounded reader without vendoring the container.
    def pack(names):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            for name in names:
                z.writestr("CollationTest/" + name, files[name])
        data = stream.getvalue()
        pin = dict(manifest["archive"], bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        return data, dict(manifest, archive=pin)

    refuses(fetch.short_members, *pack(fetch.SHORT[:1]))
    data, pins = pack(fetch.SHORT)
    refuses(fetch.short_members, data[:-1] + b"!", pins)
    wrong = json.loads(json.dumps(pins))
    wrong["files"][fetch.SHORT[0]]["sha256"] = "0" * 64
    refuses(fetch.short_members, data, wrong)
    (root / fetch.MANIFEST).write_bytes(json.dumps(pins).encode() + b"\n")
    out = directory / "reproduced"
    with patch.dict(fetch.ROOTS, collation=root):
        with patch.object(fetch, "download", side_effect=[data, ValueError("interrupted")]):
            refuses(fetch.reproduce, out, "collation")
            require(not out.exists(), "partial UCA profile")
        with patch.object(
            fetch,
            "download",
            side_effect=lambda name, pin, spec: data if name == fetch.ARCHIVE else files[name],
        ):
            fetch.reproduce(out, "collation")
        require(fetch.verified(out, "collation")[1] == files, "UCA reproduction drift")

    for old, new in (
        (b"@version 17", b"@version 16"),
        (b"FB03 # Khitan", b"FB02 # Khitan"),
        (b"\n0000  ;", b"\n0001  ;"),
        (b"\n0001  ;", b"\nD800  ;"),
        (b"\n0001  ;", b"\n0001  :"),
        (b".0000.0000]", b".0000.00X0]"),
        (b".0000.0000]", b".0000.0000]junk"),
    ):
        original = files[collate.ALLKEYS]
        require(old in original, "missing allkeys mutation")
        refuses(collate.parse, original.replace(old, new, 1))
    try:
        collate.parse(files[collate.ALLKEYS].replace(b"[*0201.", b"[*020X.", 1))
    except ValueError as error:
        require(str(error).startswith("allkeys.txt:504: byte 13:"), "wrong DUCET byte location")
    else:
        raise ValueError("non-hex DUCET primary accepted")


def check_collate(directory: Path):
    engine = collate.build()
    Element = collate.Element
    for point, hi, lo in (
        (0x4E00, 0xFB40, 0xCE00),
        (0xFA0E, 0xFB41, 0xFA0E),
        (0x3400, 0xFB80, 0xB400),
        (0x20000, 0xFB84, 0x8000),
        (0x323B0, 0xFB86, 0xA3B0),
        (0x17000, 0xFB00, 0x8000),
        (0x18D00, 0xFB00, 0x9D00),
        (0x18800, 0xFB01, 0x8000),
        (0x18D80, 0xFB01, 0x8580),
        (0x1B170, 0xFB02, 0x8000),
        (0x18B00, 0xFB03, 0x8000),
        (0x18CD6, 0xFBC3, 0x8CD6),
        (0x1B2FC, 0xFBC3, 0xB2FC),
        (0x0378, 0xFBC0, 0x8378),
        (0x10FFFF, 0xFBE1, 0xFFFF),
    ):
        expected = (Element(hi, 32, 2), Element(lo, 0, 0))
        require(
            engine.implicit(point) == expected == engine.elements(chr(point)),
            f"U+{point:04X} implicit weights",
        )
        if chr(point) not in engine.table.entries:
            require(
                engine.weights(point).primary == (hi << 16) | lo, f"U+{point:04X} packed primary"
            )
    refuses(engine.implicit, -1)
    refuses(engine.implicit, 0x110000)
    refuses(engine.sort_key, "\ud800")
    refuses(engine.sort_key, b"abc", error=TypeError)
    files = fetch.verified(profile="collation")[1]
    for name in reversed(fetch.SHORT):
        collate.check_suite(engine, name, files[name])
    require(
        engine.sort_key("") == (0, 0) and engine.sort_key("", shifted=True) == (0, 0, 0),
        "empty levels",
    )
    require(
        engine.elements("\u0fb2\u0f71\u0f80")
        == engine.elements("\u0fb2\u0f81")
        == (Element(0x3855, 32, 2),)
        and engine.elements("\u0fb2\u0334\u0f80") == (Element(0x3854, 32, 2), Element(0, 74, 2))
        and engine.elements("\u0fb2\u0f7a\u0f80")
        == tuple(Element(p, 32, 2) for p in (0x3837, 0x3858, 0x3850)),
        "longest, discontiguous or blocked Tibetan contraction",
    )
    require(
        engine.sort_key("æ") == (0x23EC, 0x2453, 0, 32, 0x11F, 32, 0, 4, 4, 4)
        and engine.sort_key("a")
        < engine.sort_key("A")
        < engine.sort_key("Å")
        == engine.sort_key("A\u030a")
        and engine.sort_key("a ") != engine.sort_key("a")
        and engine.sort_key("A \u0301a", shifted=True)
        == (0x23EC, 0x23EC, 0, 32, 32, 0, 8, 2, 0, 0xFFFF, 0x209, 0xFFFF),
        "expansion, canonical equivalence or shifted variable run",
    )


def check_uca_order(db, rows, engine, *, primaries=1265, ignorables=184):
    """Compare actual ORDER BY groups with full L1 keys, including every pair across ties."""
    selection = relational.resolve_selection(db, [])
    ordered = relational.ordered_rows(db, selection, "uca_primary", False)
    require(
        ordered == sorted(range(len(rows)), key=lambda i: rows[i]["uca_primary"]),
        "uca_primary index order",
    )
    groups = {}
    for i in ordered:
        row = rows[i]
        text = chr(row["code_point"])
        key = engine.sort_key(text)
        level = key[: key.index(0)]
        elements = engine.elements(text)
        p = row["uca_primary"]
        require(
            p == (level[0] if level else 0)
            and row["uca_secondary"] == elements[0].secondary
            and row["uca_tertiary"] == elements[0].tertiary
            and row["uca_variable"] == ("1" if any(e.variable for e in elements) else "0"),
            f"{row['record_id']}: collation projection drift",
        )
        groups.setdefault(p, []).append(level)
    # Adjacent extrema suffice by transitivity. Within a first-primary tie,
    # expansions may differ and row order deliberately breaks the tie.
    previous = ()
    for values in groups.values():
        require(previous <= min(values), "uca_primary inverts a level-1 key")
        previous = max(values)
    require(
        len(groups) == primaries and len(groups[0]) == ignorables and len(set(groups[0x23EC])) > 1,
        "lost primary ties",
    )
    print(
        f"DUCET catalog: {len(ordered)} rows, {len(groups)} primary groups, {len(groups[0])} primary ignorables"
    )


def check_security_pins(directory: Path):
    raw, files = fetch.verified(profile="security")
    root = directory / "security"
    shutil.copytree(fetch.ROOTS["security"], root)
    require(files["LICENSE"] == fetch.verified()[1]["LICENSE"], "security notice mismatch")
    for name in files:
        for part in fetch.parts(name):
            target = root / part
            good = target.read_bytes()
            target.write_bytes(good[:-1] + b"!\n")
            refuses(fetch.verified, root, "security")
            target.write_bytes(good)
    # Update the digest too. A pin failure cannot substitute for parsing.
    for name, old, new in (
        (security.MAPPINGS, b"05AD ;", b"D800 ;"),
        (security.MAPPINGS, b"0596 ;\tMA", b"0596 ;\tSL"),
        (security.MAPPINGS, b"1AB4 ;\t06DB", b"1AB4 ;\t0313"),
        (security.SUMMARY, b"\t1680\t", b"\t1681\t"),
        (security.INTENTIONAL, b"0021 ;\t01C3", b"0021 ;\t01C4"),
        (security.STATUS, b"0027          ;", b"0028          ;"),
        (security.STATUS, b"002D..002E", b"0027..0028"),
        (security.STATUS, b"; Restricted\n", b"; Restricte!\n"),
        (security.TYPES, b"Version: 17.0.0", b"Version: 16.0.0"),
        (security.TYPES, b"; Recommended  ", b"; Unknown_Type "),
    ):
        path = root / fetch.parts(name)[0]
        good = path.read_bytes()
        changed = good.replace(old, new, 1)
        require(good != changed and len(good) == len(changed), f"missed {name} specimen")
        path.write_bytes(changed)
        manifest = json.loads(raw)
        manifest["files"][name]["sha256"] = hashlib.sha256(
            files[name].replace(old, new, 1)
        ).hexdigest()
        (root / fetch.MANIFEST).write_bytes(json.dumps(manifest).encode() + b"\n")
        refuses(fetch.verified, root, "security")
        path.write_bytes(good)
        (root / fetch.MANIFEST).write_bytes(raw)
    try:
        security.parse(
            {
                **files,
                security.MAPPINGS: files[security.MAPPINGS].replace(
                    b"05AD ;\t0596", b"05AD ;\t05XZ", 1
                ),
            }
        )
    except ValueError as exc:
        require("confusables.txt:12: byte 9:" in str(exc), str(exc))
    else:
        raise ValueError("accepted malformed target")
    out = directory / "copy"
    with patch.object(fetch, "download", side_effect=lambda name, pin, spec: files[name]):
        fetch.reproduce(out, "security")
    require(fetch.verified(out, "security") == (raw, files), "security reproduction drift")


def check_security(directory: Path):
    engine = security.build()
    profile = engine.profile
    key = engine.internal_skeleton
    require(
        key("\u320e") == "(\u1100\u1161)"
        and key("Å") == key("A\u030a") == "A\u030a"
        and key("x\u200dy\ufe0f") == "xy"
        and engine.confusable("m", "rn")
        and engine.confusable("paypal", "p\u0430ypal")
        and not engine.confusable("a", "A")
        and not engine.confusable("\u0227", "å"),
        "normalization, expansion, case or ignorable drift",
    )
    for text in ("aא", "اب", "a\u202eb", "\u0378"):
        refuses(engine.skeleton, text)
    require(all(key(x) == key(y) for x, y in profile.intentional), "intentional pair split")

    # Raw source classes were compared with the published summary on intake.
    # Compare every logical key independently of that relation. The Unicode
    # 17 file contains pairs whose source decomposes before it can map.
    def codes(text):
        return " ".join(f"{ord(c):04X}" for c in text)

    data = fetch.verified(profile="security")[1][security.SUMMARY]
    classes = security._summary(data, profile.mapping, profile.intentional)
    digest = hashlib.sha256()
    for member, root in sorted(classes.items()):
        if member != root:
            digest.update(f"{codes(member)};{codes(root)}\n".encode())
    require(
        digest.hexdigest() == "c8e6d61246a14bfef1c6927aa7c75d367814c1295b015fc71bde3dd4559f3ea1",
        "summary member drift",
    )
    digest = hashlib.sha256()
    equal = 0
    for a, b in sorted(profile.mapping.items()):
        ka, kb = key(a), key(b)
        equal += ka == kb
        digest.update(f"{ord(a):04X};{codes(b)};{codes(ka)};{codes(kb)}\n".encode())
    require(
        equal == 6530
        and digest.hexdigest()
        == "70b95868644da8555912462142d712307c595477f3f438c3f0f2b94e75b2ab17",
        "mapping or normalized pair drift",
    )

    # Independent scan: group every assigned scalar in numeric order,
    # then check a reserved default-ignorable point separately.
    first = {}
    status_digest = hashlib.sha256()
    count = allowed = 0
    for rec in ucd.expanded_rows(fetch.verified(profile="characters")[1]):
        point = rec.point
        if not records.eligible(rec.source.properties[0]):
            continue
        k = key(chr(point))
        first.setdefault(k, point)
        if engine.confusable_class(point) != first[k]:
            raise ValueError(f"U+{point:04X}: wrong class minimum")
        types = profile.identifier_type(point)
        if types != ("Not_Character",):
            status = profile.identifier_status(point)
            count += 1
            allowed += status == "Allowed"
            status_digest.update(f"{point:04X};{status};{' '.join(types)}\n".encode())
    require(
        (count, allowed) == (159807, 33791)
        and status_digest.hexdigest()
        == "17a33bd411a5fbe4e6b5e54efe618f09708901769a14bca915a0e8d38943a9f0",
        "identifier status/type drift",
    )
    require(
        engine.confusable_class(0x2065) == 0xAD
        and engine.confusable_class(0x212B) == 0xC5
        and engine.confusable_class(0x391) == engine.confusable_class(0x410) == 65
        and profile.identifier_type(0x20DD) == ("Not_XID", "Technical")
        and profile.identifier_type(0x0378)
        == profile.identifier_type(0x10FFFF)
        == ("Not_Character",)
        and profile.identifier_status(0x0378) == "Restricted"
        and profile.identifier_status(0x2D) == "Allowed",
        "default, multi-type, inclusion or class lookup",
    )
    for bad in (-1, True, 0x110000):
        refuses(profile.identifier_type, bad)
        refuses(engine.confusable_class, bad)
    refuses(engine.confusable_class, 0xDFFF)
    for fn in (
        key,
        engine.skeleton,
        engine.restriction_level,
        engine.mixed_numbers,
        engine.mixed_script,
    ):
        refuses(fn, b"a", error=TypeError)
        refuses(fn, "\ud800")
    for text in ("", "123", "漢あア", "漢가", "漢ㄅ", "a\u0301"):
        require(not engine.mixed_script(text), f"false script mixing: {text!a}")
    for text in ("aー", "p\u0430ypal", "漢あ가"):
        require(engine.mixed_script(text), f"missed script mixing: {text!a}")
    for level, examples in zip(
        security.LEVELS,
        (
            ("a_01", "BCIR"),
            ("é", "e\u0301", "a·b", "Ĕ", "آ", "漢あア", "ا١٢"),
            ("aー", "a漢ひら", "a漢한"),
            ("aԱ", "aא", "aदेव"),
            ("aЖ", "aΩ", "aαب", "a漢あ가"),
            ("a𐐀", "a\u200d", "aａ"),
        ),
        strict=True,
    ):
        for text in examples:
            require(engine.restriction_level(text) == level, f"{text!a}: expected {level}")
            if level in security.LEVELS[:3]:
                require(engine.check_identifier(text) == level, f"refused {text!a}")
            else:
                refuses(engine.check_identifier, text)
    for invalid in ("", "_abc", "\u0301a", "3abc", "a-b", "a b", "a\x00b", "a!", "a\U0001f600"):
        refuses(engine.restriction_level, invalid)
    require(
        engine.mixed_numbers("ا1٢") and not engine.mixed_numbers("ا١٢"), "mixed decimal systems"
    )
    refuses(engine.check_identifier, "ا1٢")
    print(
        f"UTS #39: {len(profile.mapping)} mappings, {equal} equal logical keys, {len(profile.intentional)} intentional pairs; {count} typed, {allowed} allowed; {len(security.LEVELS)} levels"
    )


def check_idna_pins(directory: Path):
    # Re-pin a malformed file so the header, not a hash mismatch, must stop it.
    check_profile(directory, "idna", idna.TESTS, b"Column 6: toAsciiT", b"Column 6: toAsciiN")
    files = fetch.verified(profile="idna")[1]
    for name, old, new in (
        (idna.TABLE, b"0000..002C", b"0001..002D"),
        (idna.TABLE, b"0041          ; mapped", b"0040          ; mapped"),
        (idna.TABLE, b"valid      ;      ; NV8", b"valid      ;      ; NV9"),
        (idna.TABLE, b"mapped     ; 0061", b"mapped     ; D800"),
        (idna.TABLE, b"mapped     ; 0061", b"mapped     ; "),
        (idna.TABLE, b"mapped     ; 0061", b"mapped     ; 110000"),
        (idna.TABLE, b"ignored ", b"unknown "),
        (idna.TABLE, b"Version: 17", b"Version: 16"),
        (idna.TESTS, b"Version: 17", b"Version: 16"),
        (idna.JOINING, b"Non_Joining\n", b"Left_Joining\n"),
        (idna.JOINING, b"0640          ; C", b"07FA          ; C"),
        (idna.JOINING, b"0640          ; C", b"0640          ; Z"),
        (idna.TESTS, b"fass.de; ; ; ; ; ;", b"fass.de; ; ; ; ;"),
        (idna.TESTS, b"; [B5, B6];", b"; [B5, B7];"),
        (idna.TESTS, rb"\u05D0", rb"\u05X0"),
    ):
        changed = files[name].replace(old, new, 1)
        require(changed != files[name], f"missing IDNA witness {old!r}")
        refuses(idna.parse, {**files, name: changed})
    require(idna._text(r"\x{1F600}", "escape") == "\U0001f600", "hex escape drift")


def check_punycode(directory: Path):
    # RFC 3492 §7.1 A–S. I has an optional uppercase annotation in the
    # delta stream. Preserve literal case and use canonical lowercase digits.
    vectors = (
        (
            "\u0644\u064a\u0647\u0645\u0627\u0628\u062a\u0643\u0644\u0645\u0648\u0634\u0639\u0631\u0628\u064a\u061f",
            "egbpdaj6bu4bxfgehfvwxn",
        ),
        ("他们为什么不说中文", "ihqwcrb4cv8a8dqg056pqjye"),
        ("他們爲什麽不說中文", "ihqwctvzc91f659drss3x8bo0yb"),
        ("Pročprostěnemluvíčesky", "Proprostnemluvesky-uyb24dma41a"),
        (
            "\u05dc\u05de\u05d4\u05d4\u05dd\u05e4\u05e9\u05d5\u05d8\u05dc\u05d0\u05de\u05d3\u05d1\u05e8\u05d9\u05dd\u05e2\u05d1\u05e8\u05d9\u05ea",
            "4dbcagdahymbxekheh6e0a7fei0b",
        ),
        ("यहलोगहिन्दीक्योंनहींबोलसकतेहैं", "i1baa7eci9glrd9b2ae1bj0hfcgg6iyaf8o0a1dig0cd"),
        ("なぜみんな日本語を話してくれないのか", "n8jok5ay5dzabd5bym9f0cm5685rrjetr6pdxa"),
        (
            "세계의모든사람들이한국어를이해한다면얼마나좋을까",
            "989aomsvi5e83db1d2a355cv1e0vak1dwrv93d5xbh15a0dt30a5jpsd879ccm6fea98c",
        ),
        ("почемужеонинеговорятпорусски", "b1abfaaepdrnnbgefbaDotcwatmq2g4l"),
        (
            "PorquénopuedensimplementehablarenEspañol",
            "PorqunopuedensimplementehablarenEspaol-fmd56a",
        ),
        ("TạisaohọkhôngthểchỉnóitiếngViệt", "TisaohkhngthchnitingVit-kjcr8268qyxafd2f1b9g"),
        ("3年B組金八先生", "3B-ww4c5e180e575a65lsy2b"),
        ("安室奈美恵-with-SUPER-MONKEYS", "-with-SUPER-MONKEYS-pc58ag80a8qai00g7n9n"),
        ("Hello-Another-Way-それぞれの場所", "Hello-Another-Way--fc4qua05auwb3674vfr0b"),
        ("ひとつ屋根の下2", "2-u9tlzr9756bt3uc0v"),
        ("MajiでKoiする5秒前", "MajiKoi5-783gue6qz075azm5e"),
        ("パフィーdeルンバ", "de-jg4avhby1noc0d"),
        ("そのスピードで", "d9juau41awczczp"),
        ("-> $1.00 <-", "-> $1.00 <--"),
    )
    require(len(vectors) == 19, "incomplete RFC 3492 sample set")
    for source, wire in vectors:
        encoded = punycode_encode(source)
        basic, delim, digits = wire.rpartition("-")
        require(
            encoded == basic + delim + digits.lower()
            and punycode_decode(wire) == source
            and punycode_decode(encoded) == source,
            f"RFC 3492: {wire}",
        )
    for text in ("", "a-", "A", "a-b", "\x00", "\x80", "\U0010ffff", "fféé", "ü-ø-ü"):
        require(punycode_decode(punycode_encode(text)) == text, "Punycode boundary failed")
    for bad in ("-", "a-0", "é", "!", "ib9b", "en32g", "9" * 24, "a" * 4097 + "-", "a" * 4097):
        refuses(punycode_decode, bad)
    for bad in ("\ud800", "x" * 4097, "a" * 4000 + "\U0010ffff"):
        refuses(punycode_encode, bad)
    print(f"RFC 3492: {len(vectors)} samples, scalar, digit, size and overflow checks")


def check_idna(directory: Path):
    from dataclasses import replace

    domain = idna.build()
    opts = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    convert = partial(domain.to_ascii, verify_dns_length=True)
    files = fetch.verified(profile="idna")[1]
    vectors = idna.parse(files)[-1]
    unicode_ok = ascii_ok = ill_formed = 0
    for line, source, u, a in vectors:
        if any(0xD800 <= ord(c) <= 0xDFFF for c in source):
            # The only non-scalar rows explicitly require two failures.
            require(
                u.failed and a.failed and "\ud900" in u.text and "\ud900" in a.text,
                "bad surrogate vector",
            )
            refuses(domain.to_unicode, source, opts)
            refuses(convert, source, opts)
            ill_formed += 1
            continue
        result = domain.to_unicode(source, opts)
        wire = domain.ascii_result(source, opts, verify_dns_length=True)
        require(
            (result, wire) == (u, a),
            f"{idna.TESTS}:{line}: got {result!a}, {wire!a}, expected {u!a}, {a!a}",
        )
        unicode_ok += not u.failed
        ascii_ok += not a.failed
    require(
        (len(vectors), unicode_ok, ascii_ok, ill_formed) == (6391, 661, 549, 2),
        "IDNA conformance coverage",
    )

    for flag, text in (
        ("use_std3_ascii_rules", "\uff3fabc"),
        ("check_hyphens", "ab--cd"),
        ("check_hyphens", "-abc"),
        ("check_joiners", "a\u200cb"),
        ("check_joiners", "a\u200db"),
        ("check_bidi", "0.xn--4db"),
        ("check_bidi", "\u05d0\u06600"),
    ):
        refuses(convert, text, opts)
        relaxed = replace(opts, **{flag: False})
        require(
            convert(text, relaxed).isascii() and not domain.to_unicode(text, relaxed).failed, flag
        )
        refuses(replace, opts, error=TypeError, **{flag: 0})
    for text in (
        "a\u094d\u200d",
        "a\u094d\u200c",
        "\u0628\u064e\u200c\u064e\u0628",
        "a\u00b7a",
        "faß.de",
    ):
        require(
            domain.to_unicode(convert(text, opts), opts) == Result(text, False),
            "ContextJ or deviation drift",
        )
    for text in (
        "\u0301a",
        "\u0903a",
        "xn--",
        "xn--abc-",
        "xn--0",
        "xn--é",
        "xn--e-xbb",
        "a..b",
        "a\u200c",
        "\u200da",
        "a\u200c\u0628",
        "\u0628\u200d\u0628",
    ):
        refuses(convert, text, opts)
    # When CheckHyphens is off V4 still rejects a nested ACE prefix.
    refuses(convert, "xn--xn---epa", replace(opts, check_hyphens=False))
    require(convert("Fa\u00adẞ\u3002DE", opts) == "xn--fa-hia.de", "IDNA map or deviation drift")
    longest = ".".join(["a" * 63] * 3 + ["a" * 61])
    require(
        convert(longest, opts) == longest and len(convert("ü" * 57, opts)) == 63, "valid DNS limit"
    )
    for bad in (longest + "a", "x" * 64, "ü" * 58, "a."):
        refuses(convert, bad, opts)
        domain.to_ascii(bad, opts, verify_dns_length=False)
    refuses(domain.to_ascii, "valid", opts, verify_dns_length=1, error=TypeError)
    refuses(domain.to_unicode, "a", None, error=TypeError)
    require(domain.to_unicode("a.", opts) == Result("a.", False), "Unicode root dot")
    for bad_point in (-1, True, 0x110000):
        refuses(domain.lookup, bad_point)
    print(
        f"UTS #46: {len(vectors)} rows, {unicode_ok} ToUnicode and {ascii_ok} ToASCII successes, {ill_formed} non-scalar refusals; nontransitional"
    )


def check_training_imports(directory: Path):
    from bcir.tests.test_unicode_training import test_host_unicode_only_in_differential

    test_host_unicode_only_in_differential()


def check_training_tables(directory: Path):
    from dataclasses import replace

    import package_tables
    from bcir.hosted.training import unicode_normalize, unicode_tables

    source = fetch.latin_input()
    snapshot = generation._publish(directory, source)
    expected = package_tables.render(source, snapshot)
    for name, raw in expected.items():
        require((package_tables.PACKAGE / name).read_bytes() == raw, f"stale package: {name}")
    refuses(package_tables.render, source, replace(snapshot, pins_sha256="0" * 64))
    # Both a pin-only generation change and damage to the installed bytes
    # must fail, including when the caller only needs the ASCII fast path.
    load = unicode_normalize.packaged
    try:
        for field in ("GENERATION_SHA256", "PINS_SHA256", "TABLES_SHA256"):
            with patch.object(unicode_tables, field, "0" * 64):
                load.cache_clear()
                refuses(unicode_normalize.nfc_lf, "ASCII")
    finally:
        load.cache_clear()
    tables = load()
    require(tables.engine == source.collator.normalizer, "packaged mappings differ from UC-4")
    require(
        set(map(ord, tables.whitespace))
        == {
            *range(9, 14),
            32,
            0x85,
            0xA0,
            0x1680,
            *range(0x2000, 0x200B),
            0x2028,
            0x2029,
            0x202F,
            0x205F,
            0x3000,
        },
        "White_Space membership drift",
    )
    print(
        f"Packaged Unicode {tables.engine.version}: {snapshot.generation_id}, {len(expected['unicode_tables.json'])} bytes, SHA-256 {unicode_tables.TABLES_SHA256}"
    )


def check_training_text(directory: Path):
    from types import SimpleNamespace

    from bcir.tests import test_unicode_training as witness

    witness.test_pinned_training_bytes()
    witness.test_v1_remains_unversioned_and_mixed_pins_refuse()
    witness.test_pinned_controls_and_whitespace()
    embed = engine.load("embed_chunks")
    provider = embed.build_provider("lexical-hash-v1", dim=64, revision=None)
    require(provider.revision == "2", "unversioned lexical tables")
    search = engine.load("search_chunks")
    memory = engine.load("build_index_memory")
    for project in (search.embed_query_float, memory.project_query):
        saved = SimpleNamespace(dim=64, manifest={"model": provider.name, "revision": "2"})
        require(len(project("sample", saved)) == 64, "pinned query failed")
        for stale in ("1", None, "", 2):
            saved.manifest["revision"] = stale
            refuses(project, "sample", saved, error=SystemExit)
    original = "\u3000ＦＩ\u001cStraße\u00a0\u2028\ua7ce\u00ad\t"
    folded = "fi strasse \ua7cf\u00ad"
    require(provider._normalize_text(original) == folded, "wrong NFKC, fold or whitespace")
    a, b = provider.encode([original, folded])
    require(a == b and any(a), "lexical features bypass packaged normalization")
    print(
        f"Training text: corpus {witness._fixture().digest}, byte_bpe.v2, {provider.name} rev {provider.revision}"
    )


def check_records_der(directory: Path):
    import wire
    from bcir.tests import test_asn1_unicode as witness

    der = wire.der
    witness.test_unicode_record_contract()
    witness.test_unicode_record_schema()
    witness.test_unicode_record_refusals()
    blocks17 = ucd.block_ranges(fetch.verified()[1]["Blocks.txt"])
    require(all(blocks17[i][2] == name for i, name in wire.BLOCKS.items()), "wrong block ordinal")
    source = fetch.latin_input()
    snap = generation._publish(directory, source)
    data = directory / snap.generation_id / "data"
    path = data / wire.FILE
    digest = snap.records_sha256
    require(
        digest == "f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a",
        "DER digest drift",
    )
    raw = path.read_bytes()
    values = der.load_records(path, records_sha256=digest)
    require(len(values) == snap.catalog.rows_total == 2285, "wrong record count")
    require(der.encode_records(values) == raw, "noncanonical record bytes")
    require(der.encode_records(values[:256]) == witness.FIXTURE.read_bytes(), "stale wheel fixture")
    parsed = witness.compiled()
    require(
        parsed.encode(der.ROOT, values) == raw and parsed.decode(der.ROOT, raw) == values,
        "X.680 and hand-bound records differ",
    )
    rows = snap.catalog.fetch(range(len(values)))
    for i, value in enumerate(values):
        require(wire.value_of(source, source.characters[i]) == value, f"record round trip {i}")
        require(wire.row_of(value) == rows[i], f"DER/JSONL mismatch at row {i}")

    # A valid but different record stream with recomputed hashes must still
    # disagree with the published rows. Exercise the inner check directly.
    values[0]["aliases"][0]["name"] = "NULX"
    swapped = der.encode_records(values)
    path.write_bytes(swapped)
    receipt = data / "manifest.json"
    doc = json.loads(receipt.read_bytes())
    doc["records_sha256"] = hashlib.sha256(swapped).hexdigest()
    generation._write(receipt, doc)
    changed = generation.history.tree_digest(data, schema=generation.SCHEMA)
    refuses(generation._load, data, changed)
    print(
        f"BCIR-Unicode: {len(values)} records, {len(rows[0])} columns, {len(raw)} DER bytes, SHA-256 {digest}"
    )


def check_segment_pins(directory: Path):
    check_profile(directory, "segment", segment.GCB, b"0600..0605", b"0600..0600")
    files = fetch.verified(profile="segment")[1]
    for name, old, new in (
        (segment.GCB, b"0600..0605", b"0600..0604"),
        (segment.GCB, b"0600..0605", b"0600..060x"),
        (segment.GCB, b"0000..10FFFF; Other", b"0000..10FFFF; None"),
        (segment.GCB, b"; Prepend", b"; Unknown"),
        (segment.WB, b"1F1E6..1F1FF", b"110000..110001"),
        (segment.WB, b"1F1E6..1F1FF", b"0000..0019"),
        (segment.EMOJI, b"# Version: 17.0", b"# Version: 16.0"),
        (segment.EMOJI, b"; Extended_Pictographic#", b"; Extended_Pictographic;#"),
        (segment.GT, "÷ 000D ÷ 000D ÷".encode(), "× 000D ÷ 000D ÷".encode()),
        (segment.WT, "÷ 000D ÷ 000D ÷".encode(), "÷ 000D ÷ 000D ×".encode()),
        (segment.WT, "÷ 000D ÷".encode(), "÷ D800 ÷".encode()),
        (segment.GT, "÷ 000D ÷".encode(), "÷ 00gD ÷".encode()),
    ):
        changed = files[name].replace(old, new, 1)
        require(changed != files[name], f"missing segmentation witness {old!r}")
        refuses(segment.parse, {**files, name: changed})
    for name in (segment.GT, segment.WT):
        refuses(segment.parse, {**files, name: b"# empty\n"})


def check_segment(directory: Path):
    from bcir.hosted.training import unicode_breaks, unicode_segment
    from bcir.tests.test_unicode_training import test_packaged_segmentation

    profile = segment.parse(fetch.verified(profile="segment")[1])
    engine = segment.from_sources(profile, fetch.core_index())
    for name, raw in segment.render().items():
        require(Path(unicode_segment.__file__).with_name(name).read_bytes() == raw, f"stale {name}")
    load = unicode_segment.packaged
    try:
        for field in ("TABLES_SHA256", "PINS_SHA256"):
            with patch.object(unicode_breaks, field, "0" * 64):
                load.cache_clear()
                refuses(load)
    finally:
        load.cache_clear()
    require(engine == load() and len(engine.starts) == 3297, "installed segmentation mismatch")
    test_packaged_segmentation()
    for bad in (-1, True, 0xD800, 0x110000):
        refuses(engine.lookup, bad)
    for kind, name, vectors in (
        ("grapheme", segment.GT, profile.grapheme_tests),
        ("word", segment.WT, profile.word_tests),
    ):
        scalars = octets = 0
        for line, text, breaks in vectors:
            at = f"{name}:{line}"
            data = text.encode()
            expected = [(i, len(text[:i].encode())) for i in breaks]
            require(list(engine.boundaries([text], kind=kind)) == expected, f"{at}: boundaries")
            for i in range(len(text) + 1):
                chunks = (text[:i], "", text[i:])
                require(
                    list(engine.boundaries(chunks, kind=kind)) == expected,
                    f"{at}: scalar split {i}",
                )
                scalars += 1
            for i in range(len(data) + 1):
                pieces = (data[:i], b"", data[i:])
                require(
                    list(engine.utf8_boundaries(pieces, kind=kind)) == expected,
                    f"{at}: byte split {i}",
                )
                octets += 1
        require(
            len(vectors) == segment.ROWS[name] and octets >= scalars > 0, "missing break vectors"
        )
        print(f"{name}: {len(vectors)} rows, {scalars} scalar splits, {octets} UTF-8 splits")
    # Long ignored runs must preserve lookahead and GB9c state over many chunks.
    marks = "\u0308" * 8192
    for kind, chunks in (("word", ["a.", marks, "b"]), ("grapheme", ["क्", marks, "ष"])):
        text = "".join(chunks)
        require(
            list(engine.boundaries(chunks, kind=kind)) == [(0, 0), (len(text), len(text.encode()))],
            f"{kind}: lost state across nonstarters",
        )


def check_slm1(directory: Path):
    """Offline SLM-1 study profile. Does not require the archived trainer or NumPy."""
    slm = Path(__file__).resolve().parents[1] / "slm"
    sys.path.insert(0, str(slm))
    try:
        import record_profile as rp
    finally:
        sys.path.pop(0)
    from bcir.hosted.training.bpe import BytePairTokenizer

    generation.publish(directory)
    rows = rp.records(directory)
    prefix, _, _ = rp.alphabet(rows)
    profile = rp.UnicodeRecordInterface(
        rp.learn(["abc abc abc café café\n"] * 3, rows, 260 + len(prefix) + 2), rows
    )
    raw = profile.to_json()
    loaded = rp.UnicodeRecordInterface.from_json(raw, rows)
    require(
        loaded.digest == profile.digest and loaded.features == profile.features, "profile replay"
    )
    require(
        loaded.bpe.pad_token_id == 0
        and loaded.bpe.bos_token_id == 1
        and loaded.bpe.eos_token_id == 2,
        "special token layout",
    )
    # Exercise every stable scalar, including each of the 16 admitted blocks.
    stable = [chr(cp) for cp in sorted(rows) if rp.nfc_lf(chr(cp)) == chr(cp)]
    require(len({rows[ord(c)]["block"] for c in stable}) == 16, "missing block")
    text = " ".join(stable)
    require(loaded.bpe.decode(loaded.encode(text.encode())) == text, "scalar round trip")
    for part in ("café", "cafe\u0301", "A\u0315\u0300", "\u0344", "a\r\nb", "abc", "abc→"):
        tokens = list(loaded.aligned(part.encode()))
        for tok, (start, end), origins, row in tokens:
            actual = rp.nfc_lf(part).encode()[start:end].decode("utf-8")
            require(
                actual == loaded.payload[tok].decode() and rp.reduce_token(actual, rows) == row,
                "feature drift",
            )
            require(all(part.encode()[a:b].decode() for a, b in origins), "incomplete raw scalar")

    def mapping(text):
        return [item[2] for item in loaded.aligned(text.encode())]

    require(mapping("e\u0301") == [((0, 1), (1, 3))], "composition origin")
    require(mapping("\r\n") == [((0, 2),)], "CRLF origin")
    require(mapping("\u0344") == [((0, 2),), ((0, 2),)], "expansion origin")
    require(mapping("A\u0315\u0300") == [((0, 1), (3, 5)), ((1, 3),)], "reordered mark origin")
    require(rp.reduce_token("A→", rows)["script"] == "MIXED", "mixed script")
    require(rp.reduce_token("A\u0315", rows)["ccc"] == 232, "lost combining class")
    require(rp.reduce_token("a\u2024", rows)["idna"] == "disallowed", "weaker domain status")
    refuses(loaded.encode, b"\xe2\x82", error=UnicodeDecodeError)
    refuses(loaded.encode, "漢".encode())
    refuses(rp.UnicodeRecordInterface.from_json, loaded.bpe.to_json(), rows)
    refuses(
        rp.UnicodeRecordInterface.from_json,
        BytePairTokenizer((), normalization="NFC+LF").to_json(),
        rows,
    )
    for pin in (rp.GENERATION, rp.RECORDS):
        try:
            rp.UnicodeRecordInterface.from_json(raw.replace(pin, "0" * 64), rows)
        except ValueError as exc:
            require("digest mismatch" in str(exc), "wrong refusal for substituted pin")
        else:
            raise ValueError("accepted substituted pin")
    invalid = BytePairTokenizer(tuple(prefix + [(69, 199, 260 + len(prefix))]))
    refuses(rp.UnicodeRecordInterface, invalid, rows)
    # A trailing unfinished word spanning whitespace is not an admitted candidate.
    i = 260 + len(prefix)
    bad = BytePairTokenizer(tuple(prefix + [(69, 36, i), (i, 70, i + 1)]))
    refuses(rp.UnicodeRecordInterface, bad, rows)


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
    "alias-pins": check_alias_pins,
    "aliases": check_aliases,
    "script-pins": check_script_pins,
    "scripts": check_scripts,
    "core-pins": check_core_pins,
    "core": check_core,
    "proplist-pins": check_proplist_pins,
    "proplist": check_proplist,
    "case-pins": check_case_pins,
    "case": check_case,
    "grammar": check_grammar,
    "records": check_records,
    "idna-pins": check_idna_pins,
    "punycode": check_punycode,
    "schema": check_schema,
    "character-order": check_order,
    "normalization-pins": check_normalization_pins,
    "normalize": check_normalize,
    "collation-pins": check_collation_pins,
    "security-pins": check_security_pins,
    "security": check_security,
    "idna": check_idna,
    "build": check_build,
    "collate": check_collate,
    "generation": check_generation,
    "training-imports": check_training_imports,
    "training-tables": check_training_tables,
    "training-text": check_training_text,
    "records-der": check_records_der,
    "segment-pins": check_segment_pins,
    "segment": check_segment,
    "slm-1": check_slm1,
    "legality": lookup_checks.legality,
    "pricing": lookup_checks.pricing,
    "fusion": fusion_checks.fusion,
    "envelope": envelope_checks.envelope,
    "projection": projection_checks.projection,
    "offline-rag": rag_checks.check,
    "reasoning": verified_search.check,
    "prealign": prealign_data.check,
    "greek": partial(greek_checks.check, differential=check_differential, order=check_uca_order),
    "cyrillic": partial(
        cyrillic_checks.check, differential=check_differential, order=check_uca_order
    ),
    "cyrillic-notices": cyrillic_notices.check,
    "armenian": partial(
        armenian_georgian_checks.armenian, differential=check_differential, order=check_uca_order
    ),
    "georgian": partial(
        armenian_georgian_checks.georgian, differential=check_differential, order=check_uca_order
    ),
    "armenian-georgian-notices": armenian_georgian_notices.check,
    "bidi": bidi_checks.check,
    "hebrew": partial(
        hebrew_arabic_checks.hebrew, differential=check_differential, order=check_uca_order
    ),
    "arabic": partial(
        hebrew_arabic_checks.arabic, differential=check_differential, order=check_uca_order
    ),
    "hebrew-arabic-notices": hebrew_arabic_notices.check,
    "syriac": partial(
        hebrew_arabic_checks.syriac, differential=check_differential, order=check_uca_order
    ),
    "syriac-notices": syriac_notices.check,
    "thaana": partial(
        hebrew_arabic_checks.thaana, differential=check_differential, order=check_uca_order
    ),
    "thaana-notices": thaana_notices.check,
    "nko": partial(
        hebrew_arabic_checks.nko, differential=check_differential, order=check_uca_order
    ),
    "nko-notices": nko_notices.check,
    "devanagari": partial(
        devanagari_checks.check, differential=check_differential, order=check_uca_order
    ),
    "devanagari-notices": devanagari_notices.check,
    "bengali": partial(
        bengali_checks.check, differential=check_differential, order=check_uca_order
    ),
    "bengali-notices": bengali_notices.check,
    "gurmukhi": partial(
        gurmukhi_checks.check, differential=check_differential, order=check_uca_order
    ),
    "gurmukhi-notices": gurmukhi_notices.check,
    "gujarati": partial(
        gujarati_checks.check, differential=check_differential, order=check_uca_order
    ),
    "gujarati-notices": gujarati_notices.check,
    "odia": partial(odia_checks.check, differential=check_differential, order=check_uca_order),
    "odia-notices": odia_notices.check,
    "tamil": partial(tamil_checks.check, differential=check_differential, order=check_uca_order),
    "tamil-notices": tamil_notices.check,
    "telugu": partial(telugu_checks.check, differential=check_differential, order=check_uca_order),
    "telugu-notices": telugu_notices.check,
    "kannada": partial(
        kannada_checks.check, differential=check_differential, order=check_uca_order
    ),
    "kannada-notices": kannada_notices.check,
    "knowledge-epoch": epoch_checks.check,
    "malayalam": partial(
        malayalam_checks.check, differential=check_differential, order=check_uca_order
    ),
    "malayalam-notices": malayalam_notices.check,
    "query-program": query_checks.check,
    "query-batch": batch_checks.check,
    "equijoin": join_checks.check,
    "sinhala": partial(
        sinhala_checks.check, differential=check_differential, order=check_uca_order
    ),
    "sinhala-notices": sinhala_notices.check,
    "thai": partial(thai_checks.check, differential=check_differential, order=check_uca_order),
    "thai-notices": thai_notices.check,
    "lao": partial(lao_checks.check, differential=check_differential, order=check_uca_order),
    "lao-notices": lao_notices.check,
    "tibetan": partial(
        tibetan_checks.check, differential=check_differential, order=check_uca_order
    ),
    "tibetan-notices": tibetan_notices.check,
    "hangul-storage": hangul_storage_checks.check,
    "hangul": partial(hangul_checks.check, differential=check_differential, order=check_uca_order),
    "hangul-notices": hangul_notices.check,
    "documents": document_checks.check,
    "langref": check_langref,
}


def main():
    if not CHECKS:
        sys.exit("Unicode gate: FAILED\n  - groups: no checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", choices=CHECKS, help="isolate one witness for local fault injection"
    )
    args = parser.parse_args()
    selected = CHECKS if args.group is None else {args.group: CHECKS[args.group]}
    for group, check in selected.items():
        try:
            with tempfile.TemporaryDirectory() as tmp:
                check(Path(tmp))
        except Exception as error:
            sys.exit(f"Unicode gate: FAILED\n  - {group}: {error}")
    print(f"Unicode gate: PASSED ({', '.join(selected)})")


if __name__ == "__main__":
    main()
