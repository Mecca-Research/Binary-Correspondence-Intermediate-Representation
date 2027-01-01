"""ABNF-0: the pinned RFC grammar corpus, its extraction and its census.

Each source is an RFC pinned by URL, length and SHA-256 (`testdata/corpus/MANIFEST.json`), with an
extraction policy saying where its grammar is: the regions between two headings (the last
occurrence of the first, so a table of contents is never read), or the whole text. Inside a region
a grammar is the rule blocks the RFC indents: a line whose first word is a rule name followed by
`=` or `=/`, and the lines below it indented further, up to a blank line. Each block is dedented to
the margin its rule starts at, so a continuation line keeps the indentation that marks it
(RFC 5234 §3.1). An RFC's pagination is removed first, and the page joined to the next
(`join_rfc_pages`), so a rule continued across a page break is one block. RFC 2045 writes its grammar in RFC 822's notation
(`:=`, prose across lines); its policy says so, and the one rewrite that notation needs -- `:=` to
`=`, a prose value joined onto one line -- is the policy's, stated, and nothing else is changed.

The licence rule is IF-1's: a source published under the IETF Trust Legal Provisions (from
November 2008) states that code components extracted from it carry the Simplified BSD License
text, and its grammar is vendored with that text as ABNF comments; an older source's terms are
unclear, so it is pinned and fetched, never vendored. The census (`CENSUS.json`) records, per
source, what the reader, resolution and validation make of the grammar: the `vendored` section is
re-derived offline by every test run, the `all` section by `tools/abnf/corpus.py --sources DIR`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re

from . import grammar as G
from . import reader as R
from . import recognize as RC

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "testdata", "corpus")
MANIFEST = "MANIFEST.json"
CENSUS = "CENSUS.json"
QUALIFICATION = "QUALIFICATION.json"  # ABNF-9's record (tools/abnf/qualify.py)
MANIFEST_SCHEMA = "bcir.abnf.corpus.manifest/1"
CENSUS_SCHEMA = "bcir.abnf.corpus.census/1"

_HEX64 = re.compile(r"[0-9a-f]{64}")
_FOOTER = re.compile(r"^\S.*\[Page \d+\]\s*$")
_HEADER = re.compile(r"^RFC \d+\s{2,}.*\S\s*$")
_START = re.compile(r"^( +)([A-Za-z][A-Za-z0-9-]*)( *)(=/?|:=)( |$)")


class CorpusError(ValueError):
    """The corpus refused: a pin that does not hold, an unpinned file, a malformed manifest."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require_digest(data: bytes, digest: str, what: str) -> None:
    if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
        raise CorpusError(f"{what}: no pinned SHA-256 (64 lowercase hex digits)")
    if sha256(data) != digest:
        raise CorpusError(f"{what} is not the pinned octets (sha256 {sha256(data)} != {digest})")


# --- extraction ------------------------------------------------------------------------------


def join_rfc_pages(text: str) -> list[str]:
    """An RFC's lines with its pagination taken out and the page joined to the next: the blank
    lines that pad a page above its footer, the footer, the form feed, the next page's header and
    the blank lines below it. IF-1's `strip_rfc_pages` keeps the padding (an ASN.1 module does
    not care); a rule continued across a page break does, since a blank line ends a rule block
    here."""
    out: list[str] = []
    lines = text.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if _FOOTER.match(line):
            while out and not out[-1].strip():
                out.pop()
            i += 1
            while i < len(lines) and (
                "\f" in lines[i] or _HEADER.match(lines[i]) or not lines[i].strip()
            ):
                i += 1
            continue
        if "\f" in line or _HEADER.match(line):
            i += 1
            continue
        out.append(line)
        i += 1
    return out


def _region(lines: list[str], start: str, stop: str | None) -> list[str]:
    hits = [i for i, line in enumerate(lines) if line.rstrip() == start]
    if not hits:
        raise CorpusError(f"no heading {start!r}")
    first = hits[-1] + 1
    if stop is None:
        return lines[first:]
    for j in range(first, len(lines)):
        if lines[j].startswith(stop):
            return lines[first:j]
    raise CorpusError(f"no heading starting {stop!r} after {start!r}")


def _blocks(lines: list[str], notation: str) -> list[list[str]]:
    out = []
    i = 0
    while i < len(lines):
        m = _START.match(lines[i])
        if not m or (m.group(4) == ":=") != (notation == "rfc822"):
            i += 1
            continue
        indent = len(m.group(1))
        block = [lines[i][indent:].rstrip()]
        j = i + 1
        while j < len(lines):
            line = lines[j]
            if not line.strip():
                break
            if len(line) - len(line.lstrip(" ")) <= indent:
                break
            block.append(line[indent:].rstrip())
            j += 1
        out.append(block)
        i = j
    return out


def _rfc822_rewrite(block: list[str]) -> list[str]:
    """RFC 822's notation as RFC 5234's: `:=` to `=`, and a prose value spanning lines joined
    onto its first line with single spaces -- the policy's two stated rewrites."""
    first = re.sub(r"^([A-Za-z][A-Za-z0-9-]*)( *):=", r"\1\2=", block[0])
    lines = [first] + block[1:]
    out: list[str] = []
    carry = None
    for line in lines:
        if carry is not None:
            carry += " " + line.strip()
            if ">" in line:
                out.append(carry)
                carry = None
            continue
        if line.count("<") > line.count(">"):
            carry = line.rstrip()
            continue
        out.append(line)
    if carry is not None:
        out.append(carry)
    return out


def extract_rfc_grammar(text: str, policy: dict) -> str:
    """The grammar an RFC's text carries under `policy`, as ABNF text with LF line ends."""
    lines = join_rfc_pages(text)
    notation = policy.get("notation", "rfc5234")
    regions = policy.get("regions")
    chosen: list[str] = []
    if regions:
        for start, stop in regions:
            chosen.extend(_region(lines, start, stop))
            chosen.append("")
    else:
        chosen = lines
    blocks = _blocks(chosen, notation)
    if notation == "rfc822":
        blocks = [_rfc822_rewrite(b) for b in blocks]
    skip = set(policy.get("skip", ()))
    kept = [b for b in blocks if _START.match(" " + b[0]).group(2) not in skip]
    return "".join("\n".join(b) + "\n" for b in kept)


def vendored_header(source: dict) -> str:
    """The licence text a vendored grammar starts with, as ABNF comments: the RFC's own year and
    the BSD licence its TLP version names (Simplified before TLP 5.0, Revised from it)."""
    year, bsd = source["year"], source.get("bsd", "Simplified")
    return (
        f"; Extracted from RFC {source['id'][3:]} ({source['url']}), pinned by length and\n"
        f"; SHA-256 in MANIFEST.json; only the RFC's pagination and the prose around its rules\n"
        f"; are removed (bcir.frontends.abnf.corpus.extract_rfc_grammar).\n"
        f";\n"
        f"; Copyright (c) {year} IETF Trust and the persons identified as authors of the code.\n"
        f"; All rights reserved.\n"
        f";\n"
        f"; Redistribution and use in source and binary forms, with or without modification, is\n"
        f"; permitted pursuant to, and subject to the license terms contained in, the {bsd} BSD\n"
        f"; License set forth in Section 4.c of the IETF Trust's Legal Provisions Relating to IETF\n"
        f"; Documents (https://trustee.ietf.org/license-info). Provided without warranty, as\n"
        f"; described in the {bsd} BSD License.\n"
        f"\n"
    )


def source_grammar(source: dict, data: bytes) -> str:
    """The grammar file a pinned source yields: the extraction, under the licence header when
    vendored; held to the source's length, digest and grammar digest."""
    if len(data) != source["bytes"]:
        raise CorpusError(f"{source['id']}: {len(data)} octets, pinned {source['bytes']}")
    require_digest(data, source["sha256"], source["id"])
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        text = data.decode("utf-8")
    body = extract_rfc_grammar(text, source.get("extract", {}))
    out = (vendored_header(source) if source.get("vendored") else "") + body
    require_digest(out.encode("ascii"), source["grammar"]["sha256"], f"{source['id']}'s grammar")
    return out


# --- the manifest and the vendored grammars ------------------------------------------------


def load_manifest(root: str = CORPUS_DIR) -> dict:
    with open(os.path.join(root, MANIFEST), encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise CorpusError(f"{MANIFEST}: schema is not {MANIFEST_SCHEMA}")
    ids = [s["id"] for s in doc["sources"]]
    if len(set(ids)) != len(ids):
        raise CorpusError(f"{MANIFEST}: a source id appears twice")
    for s in doc["sources"]:
        for need in ("id", "url", "bytes", "sha256", "license", "vendored", "grammar"):
            if need not in s:
                raise CorpusError(f"{MANIFEST}: source {s.get('id')} has no {need}")
        for dep in s.get("imports", ()):
            if dep not in ids:
                raise CorpusError(f"{s['id']} imports {dep}, which the manifest does not pin")
    return doc


def load_census(root: str = CORPUS_DIR) -> dict:
    with open(os.path.join(root, CENSUS), encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("schema") != CENSUS_SCHEMA:
        raise CorpusError(f"{CENSUS}: schema is not {CENSUS_SCHEMA}")
    return doc


def load_vendored(root: str = CORPUS_DIR) -> dict:
    """Every vendored grammar, held to its pin; a file under the corpus that the manifest does
    not pin, or a pinned one missing, is refused."""
    manifest = load_manifest(root)
    out: dict = {}
    expected = {f"{s['id']}.abnf": s for s in manifest["sources"] if s["vendored"]}
    present = {
        n
        for n in os.listdir(root)
        if n not in (MANIFEST, CENSUS, QUALIFICATION) and not n.startswith("LICENSE")
    }
    for name in sorted(present - set(expected)):
        raise CorpusError(f"{name} is under the corpus but not pinned")
    for name, source in expected.items():
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            raise CorpusError(f"{name} is pinned but missing")
        with open(path, "rb") as fh:
            data = fh.read(source["grammar"].get("bytes", 1 << 22) + 1)
        require_digest(data, source["grammar"]["sha256"], name)
        text = data.decode("ascii")
        if not text.startswith(vendored_header(source)):
            raise CorpusError(f"{name} does not start with its licence header")
        out[source["id"]] = text
    return out


# --- grammars as the corpus composes them ---------------------------------------------------


def compose(texts: dict, manifest: dict, source_id: str, _active=()) -> G.Grammar:
    """The grammar of `source_id` with its imports, supplement and bindings, over `texts`
    (id -> grammar text). A binding `{"import": id}` (optionally with `"rule"`) is scoped to that
    one import through `grammar.alias`, so it means exactly the rule it names."""
    by_id = {s["id"]: s for s in manifest["sources"]}
    source = by_id[source_id]
    if source_id in _active:
        raise CorpusError(f"imports cycle through {source_id}")
    composed = {
        dep: compose(texts, manifest, dep, _active + (source_id,))
        for dep in source.get("imports", ())
        if dep in texts
    }
    bindings: dict = {}
    aliases = []
    for key, value in source.get("bindings", {}).items():
        if isinstance(value, dict):
            dep = value.get("import")
            if dep not in source.get("imports", ()):
                raise CorpusError(f"{source_id}: {key} is bound to {dep}, which it does not import")
            if dep not in composed:
                continue  # the import's text is not at hand (offline): the rule stays prose
            aliases.append(G.alias(key, composed[dep], value.get("rule")))
            bindings[key] = G.IMPORT
        else:
            bindings[key] = value
    text = texts[source_id] + source.get("supplement", "")
    g = G.resolve(text, imports=tuple(aliases) + tuple(composed.values()))
    return G.bind(g, bindings) if bindings else g


def census_row(texts: dict, manifest: dict, source_id: str) -> dict:
    """What the reader, resolution and validation make of one source's grammar."""
    source = {s["id"]: s for s in manifest["sources"]}[source_id]
    row: dict = {"grammar": sha256(texts[source_id].encode("ascii"))}
    try:
        rules = R.read_rules(texts[source_id])
    except R.AbnfSyntaxError as exc:
        row.update(status="unread", refusal=str(exc))
        return row
    row["rules"] = len(rules)
    row["incremental"] = sum(1 for r in rules if r.incremental)
    missing = [d for d in source.get("imports", ()) if d not in texts]
    if missing:
        row["imports_missing"] = missing
    try:
        g = compose(texts, manifest, source_id)
    except (G.AbnfGrammarError, R.AbnfSyntaxError) as exc:
        row.update(status="unresolved", refusal=str(exc))
        return row
    rep = G.report(g, source.get("roots"))
    row["prose"] = list(rep.prose)
    row["unreachable"] = len(rep.unreachable)
    row["core_redefined"] = list(rep.shadowed_core)
    roots = {}
    for root in source.get("roots", ()):
        try:
            RC.Compiled(g, root, source.get("encoding", "octet"))
            roots[root] = "valid"
        except G.AbnfGrammarError as exc:
            roots[root] = str(exc)
    row["roots"] = roots
    row["status"] = "valid" if roots and all(v == "valid" for v in roots.values()) else "partial"
    return row


def census_document(texts: dict, manifest: dict, sections: dict) -> dict:
    return {
        "schema": CENSUS_SCHEMA,
        "about": "ABNF-0's census: per source, the reader's, resolution's and validation's verdict "
        "(python3 tools/abnf/corpus.py --sources DIR --update rewrites it).",
        **{
            name: {i: census_row(texts if name == "all" else vendored, manifest, i) for i in ids}
            for name, (vendored, ids) in sections.items()
        },
    }


__all__ = [
    "CORPUS_DIR",
    "CorpusError",
    "census_document",
    "census_row",
    "compose",
    "extract_rfc_grammar",
    "load_census",
    "load_manifest",
    "load_vendored",
    "source_grammar",
    "vendored_header",
]
