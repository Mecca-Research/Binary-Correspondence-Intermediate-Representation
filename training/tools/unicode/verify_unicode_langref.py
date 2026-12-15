#!/usr/bin/env python3
"""Compare the normative block inventory, columns and gate groups in both directions."""

from __future__ import annotations

import sys

import blocks
import fetch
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

    files = fetch.pins(fetch.read(fetch.ROOT / fetch.MANIFEST, fetch.MAX_BYTES))
    table(
        "1",
        ["File", "Version or notice"],
        [[name, fetch.LICENSE if name == "LICENSE" else fetch.VERSION] for name in sorted(files)],
    )
    table(
        "2",
        ["Column", "Type", "Role", "Meaning"],
        [[c.name, c.type, c.role] for c in blocks.TABLE.columns],
    )
    table("16", ["Group", "Witness"], [[name] for name in groups])


if __name__ == "__main__":
    from verify_unicode import CHECKS

    try:
        check(CHECKS)
    except (OSError, ValueError) as error:
        sys.exit(f"Unicode LangRef gate: FAILED\n  - langref: {error}")
    print("Unicode LangRef gate: PASSED")
