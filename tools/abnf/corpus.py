#!/usr/bin/env python3
"""ABNF-0's corpus tool: pin, fetch, check and update the RFC grammar corpus.

    python3 tools/abnf/corpus.py --check                          # offline: the vendored census
    python3 tools/abnf/corpus.py --sources DIR --fetch --check    # every source, fetched by pin
    python3 tools/abnf/corpus.py --sources DIR --update           # rewrite CENSUS.json
    python3 tools/abnf/corpus.py --sources DIR --pin              # re-pin (maintainers; reviewed)

`DIR` holds each source's fetched text as `<id>.txt`. `--fetch` downloads the ones missing,
bounded by the pinned length and refused unless the octets are the pinned ones; nothing fetched
is executed, and the tool reads it only as text. `--check` re-derives the vendored census (offline,
as the test does) and, given `--sources`, every source's census and every vendored grammar's
extraction, octet for octet. `--pin` is the one step that trusts its input: it records what DIR
holds as the new pins, vendors the grammar of every source whose text carries the IETF Trust's
Code Component license (TLP 4.e), and leaves the review of that diff to the change that lands it.

Exit status: 0 when the census holds, 1 when it does not, 2 on a usage or corpus error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bcir.frontends.abnf import corpus as C  # noqa: E402

_TIMEOUT = 60
_TLP = re.compile(
    r"(Simplified|Revised) BSD License\s+text\s+as\s+described\s+in\s+Section\s+4\.e\s+of\s+the\s+Trust\s+Legal\s+Provisions"
)
_YEAR = re.compile(r"Copyright \(c\) (\d{4}) IETF Trust")


def _read_source(directory: str, source: dict) -> bytes:
    path = os.path.join(directory, f"{source['id']}.txt")
    if not os.path.isfile(path):
        raise C.CorpusError(f"{source['id']}: no {source['id']}.txt in {directory} (try --fetch)")
    with open(path, "rb") as fh:
        return fh.read(int(source.get("bytes", 1 << 24)) + 1)


def fetch(directory: str, manifest: dict) -> list[str]:
    """Download each source missing from `directory`, held to its pinned length and SHA-256."""
    os.makedirs(directory, exist_ok=True)
    fetched = []
    for source in manifest["sources"]:
        target = os.path.join(directory, f"{source['id']}.txt")
        if os.path.isfile(target):
            continue
        limit = int(source["bytes"])
        request = urllib.request.Request(
            source["url"], headers={"User-Agent": "BCIR-abnf-corpus/1"}
        )
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
            data = response.read(limit + 1)
        if len(data) != limit:
            raise C.CorpusError(
                f"{source['id']}: fetched {len(data)} octets, not the pinned {limit}"
            )
        C.require_digest(data, source["sha256"], source["id"])
        fd, part = tempfile.mkstemp(prefix=f".{source['id']}.", suffix=".part", dir=directory)
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.replace(part, target)
        fetched.append(source["id"])
    return fetched


def sourced_grammars(directory: str, manifest: dict, root: str) -> dict:
    """Every source's grammar out of `directory`, held to its pins; a vendored source's
    extraction must equal its vendored file octet for octet."""
    vendored = C.load_vendored(root)
    out = {}
    for source in manifest["sources"]:
        text = C.source_grammar(source, _read_source(directory, source))
        if source["vendored"] and text != vendored[source["id"]]:
            raise C.CorpusError(f"{source['id']}: the extraction is not the vendored file")
        out[source["id"]] = text
    return out


def pin(directory: str, root: str) -> dict:
    """Re-pin every source from `directory` and rewrite the vendored grammars."""
    manifest = C.load_manifest(root)
    for source in manifest["sources"]:
        with open(os.path.join(directory, f"{source['id']}.txt"), "rb") as fh:
            data = fh.read()
        text = data.decode("utf-8")
        source["bytes"] = len(data)
        source["sha256"] = hashlib.sha256(data).hexdigest()
        tlp = _TLP.search(" ".join(text.split()))
        if source["vendored"] and not tlp:
            raise C.CorpusError(f"{source['id']}: no TLP 4.e statement; not vendorable")
        if source["vendored"]:
            source["year"] = int(_YEAR.search(text).group(1))
            source["bsd"] = tlp.group(1)
        body = C.extract_rfc_grammar(text, source.get("extract", {}))
        out = (C.vendored_header(source) if source["vendored"] else "") + body
        raw = out.encode("ascii")
        source["grammar"] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        path = os.path.join(root, f"{source['id']}.abnf")
        if source["vendored"]:
            with open(path, "w", encoding="ascii", newline="\n") as fh:
                fh.write(out)
        elif os.path.exists(path):
            os.remove(path)
    _write_json(os.path.join(root, C.MANIFEST), manifest)
    return manifest


def _write_json(path: str, doc: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1)
        fh.write("\n")


def document(
    manifest: dict, vendored: dict, everything: dict | None, committed: dict | None
) -> dict:
    v_ids = [s["id"] for s in manifest["sources"] if s["vendored"]]
    sections = {"vendored": (vendored, v_ids)}
    if everything is not None:
        sections["all"] = (everything, [s["id"] for s in manifest["sources"]])
    doc = C.census_document(everything or vendored, manifest, sections)
    if everything is None and committed is not None and "all" in committed:
        doc["all"] = committed["all"]
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=C.CORPUS_DIR)
    ap.add_argument("--sources", metavar="DIR")
    ap.add_argument("--fetch", action="store_true")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--update", action="store_true")
    mode.add_argument("--pin", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.pin:
            if not args.sources:
                ap.error("--pin needs --sources DIR")
            pin(args.sources, args.root)
        manifest = C.load_manifest(args.root)
        if args.fetch:
            if not args.sources:
                ap.error("--fetch needs --sources DIR")
            fetched = fetch(args.sources, manifest)
            if fetched:
                print(f"fetched {len(fetched)}: {' '.join(fetched)}")
        vendored = C.load_vendored(args.root)
        everything = sourced_grammars(args.sources, manifest, args.root) if args.sources else None
        committed = (
            C.load_census(args.root) if os.path.exists(os.path.join(args.root, C.CENSUS)) else None
        )
        doc = document(manifest, vendored, everything, committed)
        if args.update or args.pin:
            _write_json(os.path.join(args.root, C.CENSUS), doc)
            print(
                f"wrote {C.CENSUS}: {len(doc['vendored'])} vendored, {len(doc.get('all', {}))} in all"
            )
            return 0
        if committed is None or doc != committed:
            moved = [
                f"{section}/{k}"
                for section in ("vendored", "all")
                for k in sorted(set(doc.get(section, {})) | set((committed or {}).get(section, {})))
                if doc.get(section, {}).get(k) != (committed or {}).get(section, {}).get(k)
            ]
            print("census moved: " + ", ".join(moved[:20]))
            return 1
        print(
            f"census holds: {len(doc['vendored'])} vendored"
            + (f", {len(doc['all'])} in all" if everything else "")
        )
        return 0
    except (C.CorpusError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
