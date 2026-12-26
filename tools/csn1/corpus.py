#!/usr/bin/env python3
"""IF-13's corpus tool: fetch the pinned 3GPP specifications and the independent oracle's published
results, and check or rewrite the two censuses.

    python3 tools/csn1/corpus.py --check                          # offline: the vendored files
    python3 tools/csn1/corpus.py --sources DIR --fetch --check    # every source, fetched by pin
    python3 tools/csn1/corpus.py --sources DIR --update           # rewrite CENSUS.json, INDEPENDENT.json

`DIR` holds each specification's archive as `<id>.zip` (MANIFEST.json) and osmo-pcu's three test
files under `osmo-pcu/` (`bcir.frontends.csn1.independent.OSMO_PCU`). `--fetch` downloads what is
missing, bounded by the pinned length and refused unless the octets are the pinned ones; nothing
fetched is executed -- an archive's document is read as text, osmo-pcu's files as data. `--check`
holds the vendored files to their schemas offline (as the test does) and, given `--sources`,
re-derives both censuses and compares them with the vendored ones, field for field. A census that
moves is a finding to review, never a file to regenerate unread.

Exit status: 0 when the censuses hold, 1 when they do not, 2 on a usage or corpus error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bcir.frontends.csn1 import codec as C  # noqa: E402
from bcir.frontends.csn1 import corpus as K  # noqa: E402
from bcir.frontends.csn1 import independent as I  # noqa: E402

_TIMEOUT = 300
INDEPENDENT = "INDEPENDENT.json"
INDEPENDENT_SCHEMA = "bcir.csn1.independent/1"


def _get(url: str, limit: int, digest: str, what: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "BCIR-csn1-corpus/1"})
    with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:  # noqa: S310 -- a pinned https URL
        data = response.read(limit + 1)
    if len(data) != limit:
        raise K.CorpusError(f"{what}: fetched {len(data)} octets, not the pinned {limit}")
    if hashlib.sha256(data).hexdigest() != digest:
        raise K.CorpusError(f"{what}: not the pinned octets")
    return data


def _put(directory: str, name: str, data: bytes) -> None:
    os.makedirs(directory, exist_ok=True)
    fd, part = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=directory)
    with os.fdopen(fd, "wb") as out:
        out.write(data)
    os.replace(part, os.path.join(directory, name))


def fetch(directory: str, manifest: dict) -> list[str]:
    """Download every pinned file missing from `directory`."""
    got = []
    for s in manifest["sources"]:
        if not os.path.isfile(os.path.join(directory, f"{s['id']}.zip")):
            _put(directory, f"{s['id']}.zip", _get(s["url"], int(s["bytes"]), s["sha256"], s["id"]))
            got.append(s["id"])
    here = os.path.join(directory, "osmo-pcu")
    for name, pin in I.OSMO_PCU["files"].items():
        if not os.path.isfile(os.path.join(here, name)):
            _put(here, name, _get(pin["url"], pin["bytes"], pin["sha256"], name))
            got.append(f"osmo-pcu/{name}")
    return got


def oracle(directory: str) -> dict:
    """osmo-pcu's three files out of `directory`, held to their pins."""
    out = {}
    for name, pin in I.OSMO_PCU["files"].items():
        path = os.path.join(directory, "osmo-pcu", name)
        if not os.path.isfile(path):
            raise K.CorpusError(f"no osmo-pcu/{name} in {directory} (try --fetch)")
        with open(path, "rb") as fh:
            data = fh.read(pin["bytes"] + 1)
        if len(data) != pin["bytes"] or hashlib.sha256(data).hexdigest() != pin["sha256"]:
            raise K.CorpusError(f"osmo-pcu/{name}: not the pinned octets")
        out[name] = data.decode("utf-8")
    return out


def independent(grammar, files: dict) -> dict:
    rows = I.run(
        grammar, files["RLCMACTest.cpp"], files["RLCMACTest.ok"], files["RLCMACTest.err"], C.Codec
    )
    return {
        "schema": INDEPENDENT_SCHEMA,
        "oracle": {k: v for k, v in I.OSMO_PCU.items() if k != "files"},
        "vectors": len(rows),
        "verdicts_agree": sum(1 for r in rows if r["verdicts_agree"]),
        "fields_agree": sum(r["fields_agree"] for r in rows),
        "fields_differ": sum(len(r["fields_differ"]) for r in rows),
        "rows": rows,
    }


def check_vendored() -> list[str]:
    """The offline check: every vendored file parses and holds its schema."""
    problems = []
    try:
        m = K.manifest()
        K.errata()
        K.supplement()
    except (K.CorpusError, ValueError, OSError) as exc:
        return [str(exc)]
    for name, schema in ((K.CENSUS, K.CENSUS_SCHEMA), (INDEPENDENT, INDEPENDENT_SCHEMA)):
        try:
            with open(os.path.join(K.CORPUS_DIR, name), encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            problems.append(f"{name}: {exc}")
            continue
        if data.get("schema") != schema:
            problems.append(f"{name}: schema {data.get('schema')!r}, not {schema}")
    census = json.load(open(os.path.join(K.CORPUS_DIR, K.CENSUS), encoding="utf-8"))
    if set(census.get("sources", {})) != {s["id"] for s in m["sources"]}:
        problems.append(f"{K.CENSUS}: its sources are not the manifest's")
    return problems


def _diff(want, got, path="") -> list[str]:
    if isinstance(want, dict) and isinstance(got, dict):
        out = []
        for k in sorted(set(want) | set(got), key=str):
            if k not in want:
                out.append(f"{path}/{k}: new")
            elif k not in got:
                out.append(f"{path}/{k}: gone")
            else:
                out.extend(_diff(want[k], got[k], f"{path}/{k}"))
        return out
    if want != got:
        return [
            f"{path}: {json.dumps(want, ensure_ascii=False)[:160]} -> {json.dumps(got, ensure_ascii=False)[:160]}"
        ]
    return []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sources", help="the directory the pinned files are (fetched) in")
    ap.add_argument(
        "--fetch", action="store_true", help="download every pinned file missing from --sources"
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--update", action="store_true")
    args = ap.parse_args(argv)
    if (args.fetch or args.update) and not args.sources:
        ap.error("--fetch and --update need --sources")
    problems = check_vendored() if args.check else []
    if problems:
        for p in problems:
            print(f"csn1-corpus: {p}")
        return 1
    if not args.sources:
        print(
            "csn1-corpus: PASS vendored files hold their schemas (no --sources: the censuses are not re-derived)"
        )
        return 0
    try:
        m = K.manifest()
        if args.fetch:
            got = fetch(args.sources, m)
            print(f"csn1-corpus: fetched {len(got)}: {', '.join(got) or 'nothing (all present)'}")
        read = K.read_sources(args.sources, m)
        census = K.census(read)
        grammar = K.grammar(read)
        indep = independent(grammar, oracle(args.sources))
    except (K.CorpusError, OSError, ValueError) as exc:
        print(f"csn1-corpus: ERROR {exc}")
        return 2
    rendered = {K.CENSUS: K.dumps(census), INDEPENDENT: K.dumps(indep)}
    if args.update:
        for name, text in rendered.items():
            with open(os.path.join(K.CORPUS_DIR, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        print(f"csn1-corpus: wrote {', '.join(rendered)}")
        return 0
    moved = []
    for name, text in rendered.items():
        with open(os.path.join(K.CORPUS_DIR, name), encoding="utf-8") as fh:
            moved.extend(f"{name}{d}" for d in _diff(json.load(fh), json.loads(text)))
    for d in moved:
        print(f"csn1-corpus: moved {d}")
    s = census["sources"]
    print(
        f"csn1-corpus: {'FAIL' if moved else 'PASS'} "
        + " ".join(f"{k}={v['read']}/{v['definitions']}" for k, v in s.items())
        + " "
        + " ".join(
            f"{k.split()[0].lower()}={v['resolved']}/{v['messages']}"
            for k, v in census["dispatchers"].items()
        )
        + f" oracle-verdicts={indep['verdicts_agree']}/{indep['vectors']}"
        + f" oracle-fields={indep['fields_agree']} differ={indep['fields_differ']}"
    )
    return 1 if moved else 0


if __name__ == "__main__":
    sys.exit(main())
