#!/usr/bin/env python3
"""Write the 2026-12-24 follow-up fixtures as plain files, with a sha256 manifest. Deterministic: every file is
rebuilt byte for byte from the world seed, the eval seed and the Unicode seed.

    python export_followup_data.py --out DIR

Files:
  registry_catalog.jsonl         every catalog row the registry-bound store indexes (facts, then the frozen
                                 test set's fact changes as change-feed rows), with the source that owns it
  registry_events_{open,revoked}.json   the registry generation each fixture reads (stale = open, queried late)
  registry_fixture_checks.json   the refusal fixtures (stale admission, out-of-bounds row, cached admission
                                 after a revocation, ungranted purpose or user), with bytes read
  wrong_lookup_map.jsonl         the wrong-entity lookup control: each entity and the entity joined in its place
  unicode_names_items.jsonl      the certified Unicode name split (written names, mentions, UTS #39 / UCA flags)
  MANIFEST.sha256                sha256 of each file above
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from data import Env, build_eval
from evaluate import wrong_key
from kb import CITY0, CO0, CTRY0, FIRST0, LAST0, N_CITY, N_CO, N_CTRY, N_PEOPLE, build_world
from registry_bind import RegistryStore, fixture_checks


def dump_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = Env()
    items = build_eval(env)
    changes = [
        (i, rel, key, o)
        for i, it in enumerate(items)
        for (rel, key), o in (it["overlay"] or {}).items()
    ]
    store = RegistryStore(env.w, env.w.facts, changes)
    owner = {}
    for s in ("civil-records", "employment", "company-filings", "gazetteer", "change-feed"):
        try:
            desc = store.reg.describe(org="bcir-lab", source=s, object="table")
        except ValueError:
            continue
        for rid in desc["rows"]:
            owner[rid] = s
    dump_jsonl(
        out / "registry_catalog.jsonl", [dict(r, source=owner.get(r["id"])) for r in store.cat.rows]
    )

    def events(path):
        raw = (store.reg.root / store.reg.current() / "events.json").read_bytes()
        path.write_bytes(raw)

    store.set_fixture("open")
    events(out / "registry_events_open.json")
    store.set_fixture("revoked")
    events(out / "registry_events_revoked.json")
    w = build_world()
    with open(out / "registry_fixture_checks.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(fixture_checks(w, w.facts), f, indent=1, sort_keys=True)
        f.write("\n")
    keys = [("P", p) for p in range(N_PEOPLE)]
    keys += [("city", CITY0 + c) for c in range(N_CITY)]
    keys += [("co", CO0 + c) for c in range(N_CO)]
    keys += [("ctry", CTRY0 + c) for c in range(N_CTRY)]
    dump_jsonl(
        out / "wrong_lookup_map.jsonl", [dict(key=list(k), wrong=list(wrong_key(k))) for k in keys]
    )
    from unicode_names import NameIndex, build_items, load_unicode, score_join, written_names

    collator, security = load_unicode()
    first, last = written_names()
    names = {f"{first[f - FIRST0]} {last[l - LAST0]}": p for p, (f, l) in enumerate(w.people)}
    ix = NameIndex(names, collator, security)
    uitems = build_items(w, first, last, ix)
    score_join(uitems, ix)
    dump_jsonl(
        out / "unicode_names_items.jsonl",
        [
            {k: it[k] for k in ("split", "person", "mention", "canonical", "certified", "status")}
            for it in uitems
        ],
    )
    files = sorted(p.name for p in out.iterdir() if p.name != "MANIFEST.sha256")
    with open(out / "MANIFEST.sha256", "w", encoding="utf-8", newline="\n") as f:
        for name in files:
            f.write(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    print((out / "MANIFEST.sha256").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
