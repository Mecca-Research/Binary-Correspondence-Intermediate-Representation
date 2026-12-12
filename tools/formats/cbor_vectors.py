#!/usr/bin/env python3
"""IF-15's CBOR vectors: RFC 8949 Appendix A's examples and Appendix F.1's not-well-formed items,
extracted from the pinned RFC into `bcir/formats/testdata/rfc8949-vectors.json`.

    python3 tools/formats/cbor_vectors.py --source DIR/rfc8949.txt --check    # re-extract, compare
    python3 tools/formats/cbor_vectors.py --source DIR/rfc8949.txt --update   # rewrite the file

RFC 8949 was published under the IETF Trust Legal Provisions; its tables are carried with the
Revised BSD License text the RFC names, and the file records the RFC's length and SHA-256, so
re-extracting from the pinned octets yields the vendored rows exactly. Exit status: 0 when the
file holds, 1 when it does not, 2 on a usage or source error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TARGET = os.path.join(ROOT, "bcir", "formats", "testdata", "rfc8949-vectors.json")
URL = "https://www.rfc-editor.org/rfc/rfc8949.txt"
BYTES = 185226
SHA256 = "f1164a5b31a39350ad46abe29b83575eb933ca6c45366989c118b6b1058a214a"
LICENSE = (
    "Extracted from RFC 8949 (https://www.rfc-editor.org/rfc/rfc8949.txt), pinned by length and "
    "SHA-256 below. Copyright (c) 2020 IETF Trust and the persons identified as authors of the "
    "code. All rights reserved. Redistribution and use in source and binary forms, with or "
    "without modification, is permitted pursuant to, and subject to the license terms contained "
    "in, the Revised BSD License set forth in Section 4.c of the IETF Trust's Legal Provisions "
    "Relating to IETF Documents (https://trustee.ietf.org/license-info). Provided without "
    "warranty, as described in the Revised BSD License."
)


def extract(text: str) -> dict:
    head = "Appendix A.  Examples of Encoded CBOR Data Items"
    start = text.index(head, text.index(head) + len(head))
    end = text.index("Table 6: Examples of Encoded CBOR Data Items", start)
    rows, d, h = [], [], []
    for line in text[start:end].split("\n"):
        m = re.match(r"^\s*\|(.*)\|(.*)\|\s*$", line)
        if m:
            if m.group(1).strip() == "Diagnostic":
                continue
            d.append(m.group(1).strip())
            h.append(m.group(2).strip())
        elif line.strip().startswith(("+--", "+==")) and d:
            rows.append({"diagnostic": " ".join(x for x in d if x), "hex": "".join(h)[2:]})
            d, h = [], []
    f_head = "F.1.  Examples of CBOR Data Items That Are Not Well-Formed"
    f_start = text.index(f_head, text.index(f_head) + len(f_head))
    f_end = text.index("Appendix G.", f_start)
    bad = []
    for chunk in re.findall(
        r":\s+((?:[0-9a-f]{2}(?:\s+[0-9a-f]{2})*\s*,?\s*)+)", text[f_start:f_end]
    ):
        for ex in chunk.split(","):
            ex = " ".join(ex.split())
            if ex and re.fullmatch(r"([0-9a-f]{2} ?)+", ex):
                bad.append(ex.replace(" ", ""))
    return {
        "schema": "bcir.formats.cbor-vectors/1",
        "license": LICENSE,
        "source": {"url": URL, "bytes": BYTES, "sha256": SHA256},
        "appendix_a": rows,
        "not_well_formed": bad,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, metavar="FILE")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--update", action="store_true")
    args = ap.parse_args(argv)
    try:
        with open(args.source, "rb") as fh:
            data = fh.read(BYTES + 1)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != BYTES or digest != SHA256:
        print(
            f"error: {args.source} is not the pinned RFC 8949 ({len(data)} octets, {digest})",
            file=sys.stderr,
        )
        return 2
    doc = extract(data.decode("utf-8"))
    if args.update:
        with open(TARGET, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
        print(
            f"wrote {TARGET}: {len(doc['appendix_a'])} examples, {len(doc['not_well_formed'])} not well-formed"
        )
        return 0
    with open(TARGET, encoding="utf-8") as fh:
        committed = json.load(fh)
    if committed != doc:
        print("the vendored vectors are not the RFC's", file=sys.stderr)
        return 1
    print(
        f"vectors hold: {len(doc['appendix_a'])} examples, {len(doc['not_well_formed'])} not well-formed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
