"""IF-13: the pinned 3GPP corpus, its errata and supplement, and its census.

Each source is a 3GPP specification pinned by URL, length and SHA-256 (`testdata/corpus/MANIFEST.json`)
and fetched, never vendored: 3GPP reserves reproduction of its specifications, so the tree holds the
pins, the census and two files of BCIR's own:

* `ERRATA.json`: the corrections a printed description needs before it reads as CSN.1 -- an opening
  "<" printed as ">", a label printed without its brackets, a choice missing its "|". Each names its
  source and definition, quotes the few characters as printed and as corrected, and says why; each
  must apply exactly as often as it says (once, or `count` times where a definition repeats a typo), so an erratum the next version of the specification fixes is reported,
  not carried silently. A description no erratum touches is read as printed, and one the reader
  refuses stays refused, in the census, with its reason.
* `SUPPLEMENT.csn`: CSN.1 for the fields the specifications define in prose -- "TLLI / G-RNTI (32 bit
  field)" -- each with the clause that defines it. These are read after every specification, so a
  description a specification gives always wins.

The census (`CENSUS.json`) records, per source, how many definitions the reader reads and refuses
(by reason, with the refused names), how many errata apply, and per message of the RLC/MAC
dispatchers (`MESSAGES`) whether its description resolves to the end or what stops it: the work
list IF-13's codec answers to.
"""

from __future__ import annotations

import hashlib
import json
import os
import re

from . import codec as C
from . import notation as N
from . import spec as S

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "testdata", "corpus")
MANIFEST = "MANIFEST.json"
ERRATA = "ERRATA.json"
SUPPLEMENT = "SUPPLEMENT.csn"
CENSUS = "CENSUS.json"
MANIFEST_SCHEMA = "bcir.csn1.corpus.manifest/1"
ERRATA_SCHEMA = "bcir.csn1.corpus.errata/1"
CENSUS_SCHEMA = "bcir.csn1.corpus.census/1"
SUPPLEMENT_SOURCE = "bcir"

#: The dispatchers whose messages the census follows: (source, definition).
MESSAGES = (
    ("44060", "Uplink RLC/MAC control message"),
    ("44060", "Downlink RLC/MAC control message"),
)

_HEX64 = re.compile(r"[0-9a-f]{64}")


class CorpusError(ValueError):
    """The corpus refused: a pin that does not hold, an erratum that does not apply, a malformed file."""


def _load(name: str, directory: str = CORPUS_DIR):
    with open(os.path.join(directory, name), encoding="utf-8") as fh:
        return json.load(fh) if name.endswith(".json") else fh.read()


def manifest(directory: str = CORPUS_DIR) -> dict:
    m = _load(MANIFEST, directory)
    if m.get("schema") != MANIFEST_SCHEMA:
        raise CorpusError(f"{MANIFEST}: schema {m.get('schema')!r}, not {MANIFEST_SCHEMA}")
    ids = [s.get("id") for s in m.get("sources", ())]
    if not ids or len(set(ids)) != len(ids):
        raise CorpusError(f"{MANIFEST}: sources need distinct ids")
    for s in m["sources"]:
        for key in ("id", "title", "url", "bytes", "sha256", "license"):
            if key not in s:
                raise CorpusError(f"{MANIFEST}: source {s.get('id')!r} has no {key}")
        if not _HEX64.fullmatch(s["sha256"]):
            raise CorpusError(f"{MANIFEST}: source {s['id']} has no pinned SHA-256")
        if not s["url"].startswith("https://"):
            raise CorpusError(f"{MANIFEST}: source {s['id']} is not fetched over https")
    return m


def errata(directory: str = CORPUS_DIR) -> list[dict]:
    e = _load(ERRATA, directory)
    if e.get("schema") != ERRATA_SCHEMA:
        raise CorpusError(f"{ERRATA}: schema {e.get('schema')!r}, not {ERRATA_SCHEMA}")
    out = e.get("errata", [])
    for k, item in enumerate(out):
        for key in ("source", "definition", "printed", "reads", "why"):
            if not isinstance(item.get(key), str) or (key != "reads" and not item[key].strip()):
                raise CorpusError(f"{ERRATA}: erratum {k} has no {key}")
    return out


def archive(directory: str, source: dict) -> bytes:
    """A source's archive out of `directory`, held to its pinned length and SHA-256."""
    path = os.path.join(directory, f"{source['id']}.zip")
    if not os.path.isfile(path):
        raise CorpusError(f"{source['id']}: no {source['id']}.zip in {directory} (try --fetch)")
    with open(path, "rb") as fh:
        data = fh.read(int(source["bytes"]) + 1)
    if len(data) != int(source["bytes"]):
        raise CorpusError(f"{source['id']}: {len(data)} octets, not the pinned {source['bytes']}")
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise CorpusError(f"{source['id']}: not the pinned octets")
    return data


# --- errata ----------------------------------------------------------------------------------------


def _fragment(printed: str) -> re.Pattern:
    """The printed fragment as a pattern: its characters as they are, any run of white space
    (no-break spaces and line breaks included) matching any other."""
    parts = [re.escape(p) for p in printed.split()]
    return re.compile(r"\s+".join(parts))


def _span(text: str, name: str) -> tuple[int, int]:
    starts = list(N._START.finditer(N.strip_comments(text)))
    for k, m in enumerate(starts):
        if N.norm(m.group(1)) == N.norm(name):
            end = starts[k + 1].start() if k + 1 < len(starts) else len(text)
            return m.start(), end
    return -1, -1


def apply_errata(source: str, blocks: list, items: list[dict]) -> tuple[list[str], list[dict]]:
    """The blocks' texts with every erratum of `source` applied, and the errata applied. An erratum
    applies when its printed fragment occurs, within the definitions it names, exactly as many times
    as it says (`count`, once when it does not say); any other outcome is a `CorpusError`."""
    texts = [b.text for b in blocks]
    applied = []
    for item in items:
        if item["source"] != source:
            continue
        pattern = _fragment(item["printed"])
        hits = []
        for k, text in enumerate(texts):
            a, z = _span(text, item["definition"])
            if a < 0:
                continue
            found = list(pattern.finditer(text, a, z))
            hits.extend((k, m) for m in found)
        want = int(item.get("count", 1))
        if len(hits) != want:
            raise CorpusError(
                f"erratum to < {item['definition']} > ({source}): the printed text "
                f"{item['printed']!r} occurs {len(hits)} times, not {want}"
            )
        for k, m in sorted(hits, key=lambda h: (h[0], -h[1].start())):  # the last first
            texts[k] = texts[k][: m.start()] + item["reads"] + texts[k][m.end() :]
        applied.append(item)
    return texts, applied


# --- the grammar -----------------------------------------------------------------------------------


def _reason(why: str) -> str:
    """A refusal's reason without its position or the text it quotes, to count by."""
    why = re.sub(r"\s*\(at \d+\)", "", why)
    why = re.sub(r"'[^']*'", "'...'", why)
    why = re.sub(r"\b\w+\(\.\.\.\)", "f(...)", why)
    return why


def read_sources(directory: str, m: dict | None = None, items: list[dict] | None = None) -> dict:
    """Every source's blocks, read and corrected: {id: {"scopes": [defs], "refused": [...], ...}}."""
    m = m or manifest()
    items = errata() if items is None else items
    out = {}
    for source in m["sources"]:
        blocks = S.read(archive(directory, source), source["sha256"])
        texts, applied = apply_errata(source["id"], blocks, items)
        scopes, clauses, refused, total = [], [], [], 0
        for b, text in zip(blocks, texts):
            defs, ref = N.parse(text)
            total += len(defs) + len(ref)
            scopes.append(defs)
            clauses.append(b.clause)
            refused.extend((b.clause, name, why) for name, why in ref)
        out[source["id"]] = {
            "blocks": len(blocks),
            "definitions": total,
            "scopes": scopes,
            "clauses": clauses,
            "refused": refused,
            "errata": applied,
        }
    return out


def supplement(directory: str = CORPUS_DIR) -> list:
    defs, refused = N.parse(_load(SUPPLEMENT, directory))
    if refused:
        raise CorpusError(f"{SUPPLEMENT}: the reader refuses {refused}")
    return defs


def grammar(read: dict, directory: str = CORPUS_DIR) -> C.Grammar:
    """One grammar over every source, each block its own scope, and the supplement last."""
    scopes, sources, clauses = [], [], []
    for sid, r in read.items():
        scopes.extend(r["scopes"])
        sources.extend([sid] * len(r["scopes"]))
        clauses.extend(r["clauses"])
    scopes.append(supplement(directory))
    sources.append(SUPPLEMENT_SOURCE)
    clauses.append(None)
    return C.Grammar(scopes, sources, clauses)


def messages(g: C.Grammar, source: str, dispatcher: str) -> dict:
    """Per message of a dispatcher: "resolved", or the references that stop it."""
    scope = g.scope_of(dispatcher, source)
    body, home = g.definition(dispatcher, scope)
    alts = body.body.alts if type(body) is N.Errors else body.alts
    out = {}
    for alt in alts:
        items = alt.items if type(alt) is N.Concat else (alt,)
        refs = [i for i in items if type(i) is N.Ref]
        tags = [i for i in items if type(i) is N.Label]
        if len(refs) != 1 or not tags:
            continue
        name = refs[0].name
        try:
            gone = g.unresolved(name, home)
        except N.Csn1Error as exc:
            gone = {name: str(exc)}
        out[name] = "resolved" if not gone else {k: _reason(v) for k, v in sorted(gone.items())}
    return out


def census(read: dict, directory: str = CORPUS_DIR) -> dict:
    g = grammar(read, directory)
    sources = {}
    for sid, r in read.items():
        by: dict = {}
        for _clause, _name, why in r["refused"]:
            key = _reason(why)
            by[key] = by.get(key, 0) + 1
        sources[sid] = {
            "blocks": r["blocks"],
            "definitions": r["definitions"],
            "read": r["definitions"] - len(r["refused"]),
            "prose_after": sum(1 for defs in r["scopes"] for d in defs if d.tail),
            "refused": len(r["refused"]),
            "errata": len(r["errata"]),
            "reasons": dict(sorted(by.items(), key=lambda kv: (-kv[1], kv[0]))),
            "refused_definitions": sorted(
                {f"{clause}: {name}" for clause, name, _ in r["refused"]}
            ),
        }
    msgs = {}
    for source, dispatcher in MESSAGES:
        table = messages(g, source, dispatcher)
        msgs[dispatcher] = {
            "messages": len(table),
            "resolved": sum(1 for v in table.values() if v == "resolved"),
            "table": table,
        }
    return {
        "schema": CENSUS_SCHEMA,
        "sources": sources,
        "supplement": sorted(d.name for d in supplement(directory)),
        "dispatchers": msgs,
    }


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"
