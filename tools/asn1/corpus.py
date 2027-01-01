#!/usr/bin/env python3
"""IF-1's corpus tool: pin, fetch, check and update the real-world ASN.1 grammar corpus.

    python3 tools/asn1/corpus.py --check                          # offline: the vendored census
    python3 tools/asn1/corpus.py --sources DIR --fetch --check    # every source, fetched by pin
    python3 tools/asn1/corpus.py --sources DIR --update           # rewrite CENSUS.json
    python3 tools/asn1/corpus.py --sources DIR --pin              # re-pin (maintainers; reviewed)
    python3 tools/asn1/corpus.py --report                         # modules per refused construct
    python3 tools/asn1/corpus.py --exam DIR                       # asn1c's own compiler tests (EXAM.json)

`DIR` holds each source as it was fetched, an RFC's text as `<id>.txt`, a specification's archive as
`<id>.zip`, and the files of a source in parts (ITU-T's, those on ETSI's forge) as `<id>.<n>.asn`, each
held to its own pin. `--fetch` downloads the ones missing, bounded by the pinned length and refused
unless the octets are the pinned ones; a connection that fails is tried again, a few times. Nothing
fetched is executed, and the tool reads it only as text. `--check` re-checks the vendored census every run
(offline, as the test does) and, given `--sources`, the census of every module together. `--pin`
is the one step that trusts its input: it records what DIR holds as the new pins, vendors the
modules of every source whose text carries the IETF Trust's Code Component license (TLP 4.e) under
the name that its manifest entry gives it, and leaves the review of that diff to the change that lands it.

`--exam` is another question, asked alone: what the front end says of each module set in asn1c's
`tests/tests-asn1c-compiler`, `DIR`, is what `EXAM.json` has, with the clause for each verdict that is not
asn1c's (`bcir/frontends/asn1/exam.py`). With `--update` that record is made again.

Exit status: 0 when the census holds, 1 when it does not, 2 on a usage or corpus error.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bcir.frontends.asn1 import corpus as C  # noqa: E402
from bcir.frontends.asn1 import exam  # noqa: E402

#: How long a server may be silent, how often a source is asked for, and the pause after the first
#: failure, in seconds: the n-th failure waits n times as long.
_TIMEOUT, _ATTEMPTS, _PAUSE = 60, 4, 5
_TLP = re.compile(
    r"((?:Simplified|Revised) BSD License) text as described in Section 4\.e of the Trust Legal Provisions"
)
_YEAR = re.compile(r"Copyright \(c\) (\d{4}) IETF Trust")


def _source_octets(directory: str, source: dict):
    """`C.read_source`, which says of a file that is not there how to have it."""
    try:
        return C.read_source(directory, source)
    except C.CorpusError as exc:
        raise C.CorpusError(f"{exc} (try --fetch)") from None


def _get(what: str, source: dict) -> bytes:
    """The octets of a source or of one of its parts, which `what` names: read up to the pinned length plus
    one, never more. A connection that fails, a server's own error or an answer that is cut short is tried
    again, `_ATTEMPTS` times in all; what the server says otherwise, and octets that are not the pinned
    ones, are not."""
    limit = int(source["bytes"])
    request = urllib.request.Request(source["url"], headers={"User-Agent": "corpus-fetch/1"})
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
                data = response.read(limit + 1)
            if len(data) >= limit:
                break
            failure = f"fetched {len(data)} octets, not the pinned {limit}"
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise C.CorpusError(f"{what}: {source['url']}: {exc}") from exc
            failure = str(exc)
        except (OSError, http.client.HTTPException) as exc:
            failure = f"{type(exc).__name__}: {exc}"
        if attempt == _ATTEMPTS:
            raise C.CorpusError(f"{what}: {failure}, {_ATTEMPTS} times asked")
        time.sleep(_PAUSE * attempt)
    if len(data) != limit:
        raise C.CorpusError(f"{what}: fetched over the pinned {limit} octets")
    C.require_digest(data, source["sha256"], what)
    return data


def fetch(directory: str, manifest: dict) -> list[str]:
    """Download each source missing from `directory`, held to its pinned length and SHA-256; a
    file already there is left as it is (the check that follows holds it to the pins)."""
    os.makedirs(directory, exist_ok=True)
    fetched = []
    for source in manifest["sources"]:
        for k, part in enumerate(C.source_parts(source)):
            name = C.part_file(source, k)
            target = os.path.join(directory, name)
            if os.path.isfile(target):
                continue
            data = _get(source["id"] if "parts" not in source else f"{source['id']}: {name}", part)
            fd, partial = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=directory)
            with os.fdopen(fd, "wb") as out:
                out.write(data)
            os.replace(partial, target)
            if source["id"] not in fetched:
                fetched.append(source["id"])
    return fetched


def sourced_modules(directory: str, manifest: dict) -> tuple[list[C.Module], list[C.Module]]:
    """(vendored, fetched) modules out of the sources in `directory`, each held to its pins.
    A vendored source's extraction must equal its vendored files, octet for octet."""
    vendored, fetched = [], []
    for source in manifest["sources"]:
        modules = C.extract_source(source, _source_octets(directory, source))
        (vendored if source.get("vendored") else fetched).extend(modules)
    return vendored, fetched


def pin(directory: str, root: str) -> dict:
    """Re-pin every source from the ones in `directory` and rewrite the vendored files. A source
    is vendored only when its text carries the TLP 4.e Code Component license statement."""
    manifest = C.load_manifest(root)
    for source in manifest["sources"]:
        held = []
        for k, part in enumerate(C.source_parts(source)):
            with open(os.path.join(directory, C.part_file(source, k)), "rb") as fh:
                held.append(fh.read())
            part["bytes"] = len(held[-1])
            part["sha256"] = hashlib.sha256(held[-1]).hexdigest()
        data = held if "parts" in source else held[0]
        if source.get("vendored") and "parts" in source:
            raise C.CorpusError(f"{source['id']}: a source in parts is fetched, and never vendored")
        if source.get("vendored"):
            text = data.decode("utf-8")
            stated = _TLP.search(" ".join(text.split()))
            if not stated:
                raise C.CorpusError(
                    f"{source['id']}: no TLP 4.e Code Component license statement; not vendorable"
                )
            if stated.group(1) != C.source_license(source):
                raise C.CorpusError(
                    f"{source['id']}: its text names the {stated.group(1)}, and its entry the "
                    f"{C.source_license(source)}"
                )
            source["year"] = int(_YEAR.search(text).group(1))
        header = C.vendored_header(source) if source.get("vendored") else ""
        bodies = {name: header + body for name, body in C.source_modules(source, data)}
        errata = {m["name"]: m["errata"] for m in source.get("modules", ()) if "errata" in m}
        earlier = {m["name"]: m["earlier"] for m in source.get("modules", ()) if "earlier" in m}
        modules = []
        for name, body in bodies.items():
            entry = {"name": name, "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest()}
            if source.get("vendored"):
                entry["file"] = f"{name}.asn1"
            if name in errata:
                entry["errata"] = errata[name]
            if name in earlier:
                entry["earlier"] = earlier[name]
            C.corrected(body, entry, f"{source['id']}/{name}")  # each still finds what it corrects
            modules.append(entry)
        source["modules"] = modules
        if source.get("vendored"):
            out_dir = os.path.join(root, source["id"])
            os.makedirs(out_dir, exist_ok=True)
            for stale in os.listdir(out_dir):
                os.remove(os.path.join(out_dir, stale))
            for name, body in bodies.items():
                with open(
                    os.path.join(out_dir, f"{name}.asn1"), "w", encoding="utf-8", newline="\n"
                ) as fh:
                    fh.write(body)
    _write_json(os.path.join(root, C.MANIFEST), manifest)
    return manifest


def _write_json(path: str, doc: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, sort_keys=False)
        fh.write("\n")


def sit_exam(directory: str, root: str, update: bool) -> int:
    """asn1c's compiler tests, in `directory`, asked of the front end and held to the record, or with `update` recorded."""
    sat, record = exam.sit(directory), exam.load_exam(root)
    if update:
        record = exam.recorded(sat, record)
        _write_json(os.path.join(root, exam.EXAM), record)
        print(f"wrote {exam.EXAM}: {sat['files']} files, {len(sat['refused'])} of them refused")
    problems = exam.exam_problems(sat, record)
    for line in problems:
        print(f"FAIL {line}")
    if not problems:
        print(
            f"asn1c's exam: holds ({sat['files']} files, {len(sat['refused'])} refused; {len(sat['apart'])} verdicts "
            "are not asn1c's, each with its clause)"
        )
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--root", default=C.CORPUS_DIR, help="the corpus directory (default: the package's)"
    )
    ap.add_argument("--sources", metavar="DIR", help="a directory of the fetched sources")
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
    ap.add_argument(
        "--exam", metavar="DIR", help="asn1c's compiler tests, held to EXAM.json; alone"
    )
    args = ap.parse_args(argv)
    if args.exam and (args.sources or args.fetch or args.pin or args.report):
        ap.error("--exam is asked alone, or with --update")
    if (args.fetch or args.update or args.pin) and not (args.sources or args.exam):
        ap.error("--fetch, --update and --pin need --sources DIR")
    if not (args.check or args.update or args.pin or args.report or args.exam):
        ap.error("nothing to do: give --check, --update, --pin, --report or --exam")
    try:
        if args.exam:
            return sit_exam(args.exam, args.root, args.update)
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
