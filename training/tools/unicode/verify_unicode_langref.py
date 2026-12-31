#!/usr/bin/env python3
"""Compare the normative source inventories, table declarations and gates both ways."""

from __future__ import annotations

import ast
import sys
from importlib import import_module

import blocks
import collate
import fetch
import generation
import idna
import normalize
import records
import schema_unicode
import security
import segment
import verify_langref


def check_arcs():
    """Reconcile top-level module objects and reserved projection identifiers."""
    root = fetch.TRAINING.parent
    arcs = {}
    prefix = (1, 3, 6, 1, 4, 1, 62596)
    for path in sorted((root / "bcir/asn1").glob("*.py")):
        body = ast.parse(path.read_bytes(), filename=str(path)).body
        names = {
            node.id
            for stmt in body
            if isinstance(stmt, (ast.Assign, ast.AnnAssign))
            for node in ast.walk(stmt)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id.endswith("_MODULE_OID")
        }
        modules = [
            s
            for s in body
            if isinstance(s, (ast.Assign, ast.AnnAssign))
            and isinstance(s.value, ast.Call)
            and getattr(s.value.func, "id", "") == "Module"
        ]
        if not names and not modules:
            continue
        module = import_module("bcir.asn1." + path.stem)
        ids = {getattr(module, n) for n in names}
        if modules and (len(modules) != 1 or ids != {module.MODULE.oid}):
            raise ValueError(f"{path.name}: inconsistent ASN.1 module OID")
        for oid in ids:
            if oid[:-1] != prefix or oid[-1] in arcs or len(ids) != len(names):
                raise ValueError(f"{path.name}: invalid or duplicate ASN.1 module arc")
            arcs[oid[-1]] = path.name
    text = (root / "docs/BCIR_ASN1_X690_ABI.md").read_text(encoding="utf-8")
    rows = verify_langref.table_rows(verify_langref.sections(text).get("2.3", ""))
    expected = [["Arc", "Declaration"], *[[str(i), arcs[i]] for i in sorted(arcs)]]
    if (
        rows != expected
        or arcs.get(5) != "unicode_record.py"
        or arcs.get(6) != "knowledge_epoch.py"
        or not all(i in arcs for i in range(1, 5))
    ):
        raise ValueError(f"ASN.1 module inventory differs from ABI section 2.3: {expected}")


def check(groups):
    check_arcs()
    text = (fetch.TRAINING / "UNICODE_LANGREF.md").read_text(encoding="utf-8")
    sections = verify_langref.sections(text)

    def table(section, header, expected):
        rows = verify_langref.table_rows(sections.get(section, ""))
        if (
            not expected
            or not rows
            or rows[0] != header
            or any(len(r) != len(header) for r in rows)
        ):
            raise ValueError(f"invalid or missing table in section {section}")
        width = len(expected[0])
        if [r[:width] for r in rows[1:]] != expected:
            raise ValueError(f"section {section} differs from implementation: expected {expected}")

    inventory = []
    for profile, root in fetch.ROOTS.items():
        files = fetch.pins(fetch.read(root / fetch.MANIFEST, fetch.MAX_BYTES), profile)
        for name in sorted(files):
            inventory.append(
                [
                    profile,
                    name,
                    fetch.LICENSE if name == "LICENSE" else fetch.VERSION,
                    str(files[name]["bytes"]),
                    str(fetch.PROFILES[profile][name].limit),
                ]
            )
    table(
        "1",
        ["Profile", "File", "Version or notice", "Bytes", "Limit"],
        inventory,
    )
    table(
        "2",
        ["Column", "Type", "Role", "Meaning"],
        [[c.name, c.type, c.role] for c in blocks.TABLE.columns],
    )
    table("4", ["Block", "Records"], [[name, str(n)] for name, n in records.LATIN_BLOCKS.items()])
    table(
        "5",
        ["Column", "Type", "Role", "Nullable", "Meaning"],
        [
            [c.name, c.type, c.role, "yes" if c.nullable else "no"]
            for c in schema_unicode.UNICODE_TABLE.columns
        ],
    )
    table(
        "6",
        ["Contract", "Value"],
        [
            ["Generation schema", generation.SCHEMA],
            ["Profile", generation.PROFILE],
            ["Source order", ", ".join(fetch.LATIN_PROFILES)],
            ["Generation ID hex digits", str(generation.history.ID_DIGITS)],
            ["Row order", schema_unicode.UNICODE_TABLE.order_by],
        ],
    )
    table(
        "7",
        ["NormalizationTest part", "Rows"],
        [[str(i), str(n)] for i, n in enumerate(normalize.PART_COUNTS)],
    )
    table(
        "8",
        ["SHORT suite", "Rows", "Adjacent pairs"],
        [[name, str(n), str(n - 1)] for name, n in collate.SUITES.items()],
    )
    table("9", ["Source", "Data rows"], [[name, str(n)] for name, n in security.ROWS.items()])
    table("10", ["Source", "Data rows"], [[name, str(n)] for name, n in idna.ROWS.items()])
    table(
        "12",
        ["Wire contract", "Value"],
        [
            ["File", generation.wire.FILE],
            ["Module OID", ".".join(map(str, generation.wire.der.MODULE.oid))],
            ["Root", generation.wire.der.ROOT],
            ["Record limit", str(generation.wire.der.MAX_RECORDS)],
            ["Byte limit", str(generation.wire.der.MAX_BYTES)],
        ],
    )
    table("13", ["Source", "Data rows"], [[name, str(n)] for name, n in segment.ROWS.items()])
    table(
        "14",
        ["Additional block", "Records"],
        [[name, str(n)] for name, n in records.GREEK_ADDITIONS.items()],
    )
    table(
        "14.1",
        ["Additional block", "Records"],
        [[name, str(n)] for name, n in records.CYRILLIC_ADDITIONS.items()],
    )
    for section, additions in (
        ("14.2", records.ARMENIAN_ADDITIONS),
        ("14.3", records.GEORGIAN_ADDITIONS),
        ("14.4", records.HEBREW_ADDITIONS),
        ("14.5", records.ARABIC_ADDITIONS),
        ("14.6", records.SYRIAC_ADDITIONS),
        ("14.7", records.THAANA_ADDITIONS),
        ("14.8", records.NKO_ADDITIONS),
        ("14.9", records.DEVANAGARI_ADDITIONS),
        ("14.10", records.BENGALI_ADDITIONS),
        ("14.11", records.GURMUKHI_ADDITIONS),
        ("14.12", records.GUJARATI_ADDITIONS),
        ("14.13", records.ODIA_ADDITIONS),
        ("14.14", records.TAMIL_ADDITIONS),
        ("14.15", records.TELUGU_ADDITIONS),
        ("14.16", records.KANNADA_ADDITIONS),
        ("14.17", records.MALAYALAM_ADDITIONS),
        ("14.18", records.SINHALA_ADDITIONS),
        ("14.19", records.THAI_ADDITIONS),
        ("14.22", records.HANGUL_STORAGE_ADDITIONS),
    ):
        table(
            section,
            ["Additional block", "Records"],
            [[name, str(n)] for name, n in additions.items()],
        )
    table("16", ["Group", "Witness"], [[name] for name in groups])


if __name__ == "__main__":
    from verify_unicode import CHECKS

    try:
        check(CHECKS)
    except (OSError, ValueError) as error:
        sys.exit(f"Unicode LangRef gate: FAILED\n  - langref: {error}")
    print("Unicode LangRef gate: PASSED")
