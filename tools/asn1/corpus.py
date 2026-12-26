#!/usr/bin/env python3
"""IF-1's corpus tool: pin, fetch, check and update the real-world ASN.1 grammar corpus.

    python3 tools/asn1/corpus.py --check                          # offline: the vendored census
    python3 tools/asn1/corpus.py --sources DIR --fetch --check    # every source, fetched by pin
    python3 tools/asn1/corpus.py --sources DIR --update           # rewrite CENSUS.json
    python3 tools/asn1/corpus.py --sources DIR --pin              # re-pin (maintainers; reviewed)
    python3 tools/asn1/corpus.py --report                         # modules per refused construct

`DIR` holds each source's fetched text as `<id>.txt`. `--fetch` downloads the ones missing,
bounded by the pinned length and refused unless the octets are the pinned ones; nothing fetched
is executed, and the tool reads it only as text. `--check` re-checks the vendored census every run
(offline, as the test does) and, given `--sources`, the census of every module together. `--pin`
is the one step that trusts its input: it records what DIR holds as the new pins, vendors the
modules of every source whose text carries the IETF Trust's Code Component license (TLP 4.e),
and leaves the review of that diff to the change that lands it.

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
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bcir.frontends.asn1 import corpus as C  # noqa: E402

#: A source fetched over the network is read up to its pinned length plus one octet, never more.
_TIMEOUT = 60
_TLP = re.compile(
    r"Simplified BSD License\s+text\s+as\s+described\s+in\s+Section\s+4\.e\s+of\s+the\s+Trust\s+Legal\s+Provisions"
)
_YEAR = re.compile(r"Copyright \(c\) (\d{4}) IETF Trust")


def _sources_text(directory: str, source: dict) -> bytes | None:
    path = os.path.join(directory, f"{source['id']}.txt")
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as fh:
        return fh.read(int(source.get("bytes", 1 << 24)) + 1)


def fetch(directory: str, manifest: dict) -> list[str]:
    """Download each source missing from `directory`, held to its pinned length and SHA-256; a
    file already there is left as it is (the check that follows holds it to the pins)."""
    os.makedirs(directory, exist_ok=True)
    fetched = []
    for source in manifest["sources"]:
        target = os.path.join(directory, f"{source['id']}.txt")
        if os.path.isfile(target):
            continue
        limit = int(source["bytes"])
        request = urllib.request.Request(
            source["url"], headers={"User-Agent": "BCIR-asn1-corpus/1"}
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


def sourced_modules(directory: str, manifest: dict) -> tuple[list[C.Module], list[C.Module]]:
    """(vendored, fetched) modules out of the source texts in `directory`, each held to its pins.
    A vendored source's extraction must equal its vendored files, octet for octet."""
    vendored, fetched = [], []
    for source in manifest["sources"]:
        data = _sources_text(directory, source)
        if data is None:
            raise C.CorpusError(
                f"{source['id']}: no {source['id']}.txt in {directory} (try --fetch)"
            )
        modules = C.extract_source(source, data)
        (vendored if source.get("vendored") else fetched).extend(modules)
    return vendored, fetched


def pin(directory: str, root: str) -> dict:
    """Re-pin every source from the texts in `directory` and rewrite the vendored files. A source
    is vendored only when its text carries the TLP 4.e Code Component license statement."""
    manifest = C.load_manifest(root)
    for source in manifest["sources"]:
        path = os.path.join(directory, f"{source['id']}.txt")
        with open(path, "rb") as fh:
            data = fh.read()
        text = data.decode("utf-8")
        source["bytes"] = len(data)
        source["sha256"] = hashlib.sha256(data).hexdigest()
        if source.get("vendored"):
            if not _TLP.search(" ".join(text.split())):
                raise C.CorpusError(
                    f"{source['id']}: no TLP 4.e Code Component license statement; not vendorable"
                )
            source["year"] = int(_YEAR.search(text).group(1))
        header = C.vendored_header(source) if source.get("vendored") else ""
        errata = {m["name"]: m["errata"] for m in source["modules"] if "errata" in m}
        modules = []
        for name, body in C.extract_rfc_modules(text):
            body = header + body
            entry = {"name": name, "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest()}
            if source.get("vendored"):
                entry["file"] = f"{name}.asn1"
            if name in errata:
                entry["errata"] = errata[name]
            C.corrected(body, entry, f"{source['id']}/{name}")  # each still finds what it corrects
            modules.append(entry)
        source["modules"] = modules
        if source.get("vendored"):
            out_dir = os.path.join(root, source["id"])
            os.makedirs(out_dir, exist_ok=True)
            for stale in os.listdir(out_dir):
                os.remove(os.path.join(out_dir, stale))
            for name, body in C.extract_rfc_modules(text):
                with open(
                    os.path.join(out_dir, f"{name}.asn1"), "w", encoding="utf-8", newline="\n"
                ) as fh:
                    fh.write(header + body)
    _write_json(os.path.join(root, C.MANIFEST), manifest)
    return manifest


def _write_json(path: str, doc: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, sort_keys=False)
        fh.write("\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--root", default=C.CORPUS_DIR, help="the corpus directory (default: the package's)"
    )
    ap.add_argument("--sources", metavar="DIR", help="a directory of source texts, <id>.txt")
    ap.add_argument(
        "--fetch", action="store_true", help="download the sources missing from --sources"
    )
    ap.add_argument(
        "--check", action="store_true", help="the census computed now equals the committed one"
    )
    ap.add_argument("--update", action="store_true", help="rewrite CENSUS.json (needs --sources)")
    ap.add_argument(
        "--pin", action="store_true", help="re-pin every source from --sources (maintainers)"
    )
    ap.add_argument("--report", action="store_true", help="print modules per refused construct")
    args = ap.parse_args(argv)
    if (args.fetch or args.update or args.pin) and not args.sources:
        ap.error("--fetch, --update and --pin need --sources DIR")
    if not (args.check or args.update or args.pin or args.report):
        ap.error("nothing to do: give --check, --update, --pin or --report")
    try:
        if args.pin:
            pin(args.sources, args.root)
        manifest = C.load_manifest(args.root)
        order = [s["id"] for s in manifest["sources"]]
        if args.fetch:
            for sid in fetch(args.sources, manifest):
                print(f"fetched {sid}")
        vendored = C.load_vendored(args.root)
        fetched = None
        if args.sources:
            from_sources, fetched = sourced_modules(args.sources, manifest)
            if [(m.key, m.text) for m in from_sources] != [(m.key, m.text) for m in vendored]:
                raise C.CorpusError("the vendored files are not what the pinned sources extract to")
        doc = C.census_document(vendored, fetched, order)
        if args.update or args.pin:
            _write_json(os.path.join(args.root, C.CENSUS), doc)
            print(
                f"wrote {C.CENSUS}: {len(doc['vendored'])} vendored rows, {len(doc.get('all', {}))} rows in all"
            )
        if args.report:
            print(
                C.census_report(doc if (args.sources or args.update) else C.load_census(args.root))
            )
        if args.check:
            problems = C.census_problems(doc, C.load_census(args.root))
            for line in problems:
                print(f"FAIL {line}")
            if problems:
                return 1
            print(
                f"asn1 corpus: census holds ({len(doc['vendored'])} vendored modules"
                + (f", {len(doc['all'])} in all)" if "all" in doc else ")")
            )
    except (C.CorpusError, OSError, ValueError, KeyError, urllib.error.URLError) as exc:
        print(f"asn1 corpus: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
