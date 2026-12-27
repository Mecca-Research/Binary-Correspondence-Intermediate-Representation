"""Bind the struct arm's fact store to the offline source registry (training/tools/db/sources.py, #851).

Every fact becomes a catalog row owned by one registered source. A lookup asks the registry for an
admission (the live source mask for org, user, purpose and time), intersects the rows the join needs with
that mask before any read, and fetches only admitted rows through `Registry.fetch`, which re-checks scope,
generation and row content. A row the mask leaves out is refused before it is read: the byte counter on the
catalog shows what each request read. The join, the evidence layout and the random draws are the same as
`kb.StructDB.evidence`, so with every source admitted the evidence is identical (row parity).

Sources (one object each):
  civil-records    lives_in, born_in
  employment       works_for
  company-filings  hq_in
  gazetteer        in_country (short refresh interval: stale when queried late)
  change-feed      the frozen test set's fact changes, one row per changed item (weights stay fixed)

Fixtures: open (all admitted), revoked (employment revoked), stale (queried after the gazetteer's refresh
interval), plus refusal checks run by `fixture_checks`: a stale admission after a new generation, an
out-of-bounds row, a cheap but illegal request (a cached admission reused after a revocation) and a
purpose that was never granted.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from kb import (
    ABSTAIN,
    COUNTRY,
    HQ,
    LIVES,
    BORN,
    NOREC,
    REC,
    REL_NAMES,
    WORKS,
    WORLD_SEED,
    obj_key,
)

REPO = Path(
    os.environ.get("BCIR_REPO", Path(__file__).resolve().parents[3])
)  # tools/models/memory_ablation -> repo root
sys.path.insert(0, str(REPO / "training" / "tools"))
from db import sources as regsrc  # noqa: E402

ORG, USER = "bcir-lab", "memab-eval"
SOURCES = {
    "civil-records": (LIVES, BORN),
    "employment": (WORKS,),
    "company-filings": (HQ,),
    "gazetteer": (COUNTRY,),
}
REL_SOURCE = {rel: s for s, rels in SOURCES.items() for rel in rels}
T_BUILD, T_QUERY, T_STALE = 10, 40, 80
GAZ_REFRESH = 60  # gazetteer checked at T_BUILD: stale from T_BUILD + 60 = 70 on
LONG = 1 << 40


def _enc(v) -> bytes:
    return json.dumps(v, sort_keys=True, separators=(",", ":")).encode("ascii")


def row_id(rel: int, key: tuple) -> str:
    return f"{REL_NAMES[rel]}/{key[0]}/{key[1]}"


def chg_id(item: int, rel: int, key: tuple) -> str:
    return f"chg/{item}/{REL_NAMES[rel]}/{key[0]}/{key[1]}"


class FactCatalog:
    """The catalog interface `Registry` needs (manifest, ids, rows_total, fetch), with a byte counter."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.ids = [r["id"] for r in rows]
        self.rows_total = len(rows)
        self.manifest = dict(
            schema="memab-facts/v1",
            world_seed=WORLD_SEED,
            rows_sha256=hashlib.sha256(_enc(rows)).hexdigest(),
        )
        self.pos = {k: i for i, k in enumerate(self.ids)}
        self.bytes_read = 0
        self.rows_read = 0

    def fetch(self, indices):
        out = {}
        for i in indices:
            r = self.rows[i]
            self.bytes_read += len(_enc(r))
            self.rows_read += 1
            out[i] = r
        return out


class RegistryStore:
    """A registry-bound fact store for the struct arms' joins."""

    def __init__(self, world, facts: dict, changes: list[tuple] = (), root: str | None = None):
        """changes: (item index, rel, key, new object) for the frozen test set's changed facts."""
        self.w = world
        rows = []
        owner = {}
        for (rel, key), o in sorted(facts.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            rows.append(dict(id=row_id(rel, key), rel=rel, subj=list(key), obj=o))
            owner[rows[-1]["id"]] = REL_SOURCE[rel]
        for item, rel, key, o in changes:
            rows.append(dict(id=chg_id(item, rel, key), rel=rel, subj=list(key), obj=o))
            owner[rows[-1]["id"]] = "change-feed"
        self.cat = FactCatalog(rows)
        self.change_rows = {
            (item, rel, key): chg_id(item, rel, key) for item, rel, key, _ in changes
        }
        self.by_subject = {}
        for rel, key in facts:
            self.by_subject.setdefault(key, []).append(rel)
        self._tmp = tempfile.TemporaryDirectory() if root is None else None
        self.reg = regsrc.Registry(Path(root or self._tmp.name))
        events = [dict(op="policy", org=ORG, at=1, purposes=["retrieve"])]
        payloads = {}
        names = list(SOURCES) + (["change-feed"] if changes else [])
        regs, saves, grants, caps = [], [], [], []
        for s in names:
            regs.append(
                dict(
                    op="register",
                    org=ORG,
                    source=s,
                    at=2,
                    kind="system",
                    locator=f"memab://world-{WORLD_SEED}/{s}",
                    refresh_after=GAZ_REFRESH if s == "gazetteer" else LONG,
                    retain_for=LONG,
                )
            )
            saves.append(dict(op="save", org=ORG, source=s, at=3))
            grants.append(
                dict(op="grant", org=ORG, source=s, at=4, user=USER, purposes=["retrieve"])
            )
            mine = [r for r in rows if owner[r["id"]] == s]
            payloads[s] = _enc(mine)
            caps.append(
                dict(
                    op="capture",
                    org=ORG,
                    source=s,
                    object="table",
                    at=T_BUILD,
                    payload=s,
                    provenance=f"synthetic world {WORLD_SEED}",
                    license="synthetic fixture",
                )
            )
        events += regs + saves + grants + caps
        head = self.reg.apply(events, base=None, payloads=payloads)
        ev2 = []
        for s in names:
            rev = self.reg.describe(org=ORG, source=s, object="table")["revision"]
            keys = [r["id"] for r in rows if owner[r["id"]] == s]
            item = dict(org=ORG, source=s, object="table", revision=rev)
            ev2 += [
                dict(item, op="validate", at=T_BUILD),
                dict(item, op="index", at=T_BUILD, keys=keys),
            ]
        self.head = self.reg.apply(ev2, base=head, catalog=self.cat)
        self.cat.bytes_read = self.cat.rows_read = (
            0  # indexing read every row once; count lookups only
        )
        self.at = T_QUERY
        self.admission = None
        self.stats = dict(requests=0, refused_requests=0, refused_rows=0, bytes_read=0, rows_read=0)
        self.refused_bytes = []  # bytes read by each request whose rows were all refused (gate: 0)

    # ------------------------------------------------------------------ fixtures
    def set_fixture(self, name: str) -> None:
        if name == "open":
            self.at = T_QUERY
        elif name == "stale":
            self.at = T_STALE
        elif name == "revoked":
            self.head = self.reg.apply(
                [dict(op="revoke", org=ORG, source="employment", at=T_QUERY)], base=self.head
            )
            self.at = T_QUERY
        else:
            raise ValueError(name)
        self.admission = self.reg.admit(
            self.cat, (), org=ORG, user=USER, purpose="retrieve", at=self.at
        )
        self.allowed = set(self.admission.rows)

    # ------------------------------------------------------------------ lookups
    def _read(self, ids: list[str]) -> dict:
        """One lookup request: mask first, then fetch only admitted rows. Returns id -> row."""
        self.stats["requests"] += 1
        idx = [self.cat.pos[i] for i in ids if i in self.cat.pos]
        ok = [i for i in idx if i in self.allowed]
        refused = len(idx) - len(ok)
        self.stats["refused_rows"] += refused
        b0 = self.cat.bytes_read
        got = self.reg.fetch(self.cat, self.admission, ok, at=self.at) if ok else {}
        db = self.cat.bytes_read - b0
        self.stats["bytes_read"] += db
        self.stats["rows_read"] += len(got)
        if idx and not ok:
            self.stats["refused_requests"] += 1
            self.refused_bytes.append(db)
        return {self.cat.ids[i]: r for i, r in got.items()}

    def _row_for(self, rel, key, item, overlay) -> str:
        if overlay and (rel, key) in overlay and (item, rel, key) in self.change_rows:
            return self.change_rows[(item, rel, key)]
        return row_id(rel, key)

    def record(self, rel, key, obj) -> list[int]:
        from kb import R_TOK, subj_tokens

        return [REC] + subj_tokens(self.w, key) + [R_TOK[rel], obj]

    def evidence(self, key, r1, r2, k, rng, item=None, overlay=None):
        """Same layout and random draws as StructDB.evidence, over admitted rows only.
        Returns (evidence tokens, info) where info says whether the path's rows were refused."""
        info = dict(refused_path=False)
        if key is None:
            return [REC, NOREC], info
        rels = sorted(self.by_subject.get(key, []))
        want = [self._row_for(rel, key, item, overlay) for rel in rels]
        got = self._read(want)
        facts1 = {}
        for rel, rid in zip(rels, want):
            if rid in got:
                facts1[rel] = got[rid]["obj"]
        if r1 in rels and r1 not in facts1:
            info["refused_path"] = True
        hops = []
        ans = None
        if r1 in facts1:
            o = facts1[r1]
            hops.append((r1, key, o))
            if r2 is None:
                ans = o
            else:
                k2 = obj_key(r1, o)
                from kb import REL_SIG

                if REL_SIG[r2][0] == k2[0]:
                    rid = self._row_for(r2, k2, item, overlay)
                    g2 = self._read([rid])
                    if rid in g2:
                        hops.append((r2, k2, g2[rid]["obj"]))
                        ans = g2[rid]["obj"]
                    elif rid in self.cat.pos:
                        info["refused_path"] = True
        recs = [self.record(*h) for h in hops]
        if ans is None:
            recs.append([REC, NOREC])
        extra = [rel for rel in rels if rel != r1]
        rng.shuffle(extra)
        for rel in extra:
            if len(recs) >= k:
                break
            if rel in facts1:
                recs.append(self.record(rel, key, facts1[rel]))
        nj = min(len(hops) + (ans is None), k)
        tail = recs[nj:k]
        rng.shuffle(tail)
        recs = recs[:nj] + tail
        return [t for rr in recs for t in rr], info


def fixture_checks(world, facts) -> dict:
    """Registry refusal fixtures, each with the bytes the refused request read (gate: 0 for all)."""
    out = {}

    def attempt(store, adm, rows, at):
        b0 = store.cat.bytes_read
        try:
            store.reg.fetch(store.cat, adm, rows, at=at)
            ok = True
        except ValueError as e:
            ok = False
            why = str(e)
        return dict(
            refused=not ok, reason=None if ok else why, bytes_read=store.cat.bytes_read - b0
        )

    s = RegistryStore(world, facts)
    s.set_fixture("open")
    emp = s.cat.pos[next(i for i in s.cat.ids if i.startswith("works_for/"))]
    city = s.cat.pos[next(i for i in s.cat.ids if i.startswith("lives_in/"))]
    gaz = s.cat.pos[next(i for i in s.cat.ids if i.startswith("in_country/"))]
    out["admitted_read"] = attempt(s, s.admission, [city], T_QUERY)  # control: must succeed
    out["out_of_bounds_row"] = attempt(s, s.admission, [s.cat.rows_total + 5], T_QUERY)
    late = s.reg.admit(s.cat, (), org=ORG, user=USER, purpose="retrieve", at=T_STALE)
    out["stale_source_rows_admitted"] = sum(
        1 for i in late.rows if s.cat.ids[i].startswith("in_country/")
    )
    out["stale_source_read"] = attempt(s, s.admission, [gaz], T_STALE)
    train = s.reg.admit(s.cat, (), org=ORG, user=USER, purpose="train", at=T_QUERY)
    out["ungranted_purpose_rows_admitted"] = len(train.rows)
    other = s.reg.admit(s.cat, (), org=ORG, user="someone-else", purpose="retrieve", at=T_QUERY)
    out["ungranted_user_rows_admitted"] = len(other.rows)
    cached = s.admission
    # stale revision: a new capture supersedes the gazetteer's revision; the old admission is refused
    s2 = RegistryStore(world, facts)
    s2.set_fixture("open")
    adm_old = s2.admission
    rows = json.loads(regsrc._encode([r for r in s2.cat.rows if r["id"].startswith("in_country/")]))
    rows[0]["obj"] = rows[0]["obj"] + 1 if rows[0]["obj"] < 871 else 860
    s2.head = s2.reg.apply(
        [
            dict(
                op="capture",
                org=ORG,
                source="gazetteer",
                object="table",
                at=T_QUERY + 1,
                payload="g2",
                provenance="edited",
                license="synthetic fixture",
            )
        ],
        base=s2.head,
        payloads={"g2": _enc(rows)},
    )
    out["stale_revision_read"] = attempt(s2, adm_old, [s2.cat.pos[rows[0]["id"]]], T_QUERY + 1)
    fresh = s2.reg.admit(s2.cat, (), org=ORG, user=USER, purpose="retrieve", at=T_QUERY + 1)
    out["superseded_revision_rows_admitted"] = sum(
        1 for i in fresh.rows if s2.cat.ids[i].startswith("in_country/")
    )
    # cheap but illegal: reuse the admission cached before a revocation instead of asking again
    s.head = s.reg.apply(
        [dict(op="revoke", org=ORG, source="employment", at=T_QUERY + 1)], base=s.head
    )
    out["cached_admission_after_revoke"] = attempt(s, cached, [emp], T_QUERY + 1)
    out["revoked_rows_admitted"] = sum(
        1
        for i in s.reg.admit(s.cat, (), org=ORG, user=USER, purpose="retrieve", at=T_QUERY + 1).rows
        if s.cat.ids[i].startswith("works_for/")
    )
    refusals = [v for k, v in out.items() if isinstance(v, dict) and k != "admitted_read"]
    out["gate_refused_requests_read_zero_bytes"] = all(
        v["refused"] and v["bytes_read"] == 0 for v in refusals
    )
    out["gate_admitted_control_read"] = (
        not out["admitted_read"]["refused"] and out["admitted_read"]["bytes_read"] > 0
    )
    out["gate_masks_empty"] = (
        out["stale_source_rows_admitted"] == 0
        and out["ungranted_purpose_rows_admitted"] == 0
        and out["ungranted_user_rows_admitted"] == 0
        and out["superseded_revision_rows_admitted"] == 0
        and out["revoked_rows_admitted"] == 0
    )
    return out


if __name__ == "__main__":
    from kb import build_world

    w = build_world()
    print(json.dumps(fixture_checks(w, w.facts), indent=1))
