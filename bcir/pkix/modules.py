"""IF-20: the RFC 5912 modules X.509 is read with, compiled once.

RFC 5280's ASN.1, as RFC 5912 restates it with information object classes, is part of IF-1's
grammar corpus (`bcir/frontends/asn1/testdata/corpus/rfc5912/`, package data, IETF Trust code
components under the Simplified BSD License). These are the seven modules `PKIX1Explicit-2009`
and `PKIX1Implicit-2009` need, read under the corpus manifest's SHA-256 pins and compiled the
way the census compiles them: the certificates and CRLs of this package are decoded by the
compiled backend, not by a second, hand-written reader.
"""

from __future__ import annotations

import functools
import os

from bcir.frontends.asn1 import corpus

SOURCE = "rfc5912"
MODULES = (
    "PKIX-CommonTypes-2009",
    "AlgorithmInformation-2009",
    "PKIX-X400Address-2009",
    "PKIXAlgs-2009",
    "PKIX1-PSS-OAEP-Algorithms-2009",
    "PKIX1Explicit-2009",
    "PKIX1Implicit-2009",
)


@functools.lru_cache(maxsize=1)
def compiled() -> dict:
    """`{module name: Module}` (the lowered type model) for every module in `MODULES`."""
    manifest = corpus.load_manifest()
    source = next(s for s in manifest["sources"] if s["id"] == SOURCE)
    pinned = {m["name"]: m for m in source["modules"]}
    loaded = []
    for name in MODULES:
        entry = pinned[name]
        path = os.path.join(corpus.CORPUS_DIR, SOURCE, entry["file"])
        with open(path, "rb") as fh:
            data = fh.read()
        corpus.require_digest(data, entry["sha256"], f"{SOURCE}/{entry['file']}")
        loaded.append(corpus.Module(SOURCE, name, data.decode("utf-8")))
    lowered: dict = {}
    rows = corpus.census(loaded, [SOURCE], lowered)
    refused = {key: row for key, row in rows.items() if row["status"] != "compiled"}
    if refused:
        raise RuntimeError(f"the PKIX modules did not compile: {refused}")
    return {name: lowered[f"{SOURCE}/{name}"].module for name in MODULES}


def type_(module: str, name: str):
    return compiled()[module].types[name]
