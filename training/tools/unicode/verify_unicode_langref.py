#!/usr/bin/env python3
"""Compare the normative source inventories, table declarations and gates both ways."""

from __future__ import annotations

import sys

import blocks
import collate
import fetch
import generation
import idna
import normalize
import records
import schema_unicode
import security
import verify_langref


def check(groups):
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
    table("16", ["Group", "Witness"], [[name] for name in groups])


if __name__ == "__main__":
    from verify_unicode import CHECKS

    try:
        check(CHECKS)
    except (OSError, ValueError) as error:
        sys.exit(f"Unicode LangRef gate: FAILED\n  - langref: {error}")
    print("Unicode LangRef gate: PASSED")
