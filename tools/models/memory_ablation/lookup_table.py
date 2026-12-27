#!/usr/bin/env python3
"""Tables for the 2026-12-24 follow-ups: the relation-matched answer readout, the lookup controls
(no / real / wrong-entity lookup, SLM_ROADMAP 7.2(3)) and the registry-bound lookup, weights fixed.

Each run directory holds, per seed, struct_sSEED.eval.json (real lookup, records in join order),
.shuf.eval.json (records shuffled at test time), .lk_none / .lk_wrong / .lk_registry_{open,revoked,stale}.

    python lookup_table.py --run shuffled_records=runs_shufrec --run answer_readout=runs_ans \
        --json-out followup.json > followup.md
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st

TAGS = [
    "onehop",
    "twohop_seen",
    "twohop_unseen_entity",
    "twohop_unseen_path",
    "changed_near",
    "changed_mid",
    "changed_far",
    "abstain_unknown",
    "abstain_missing",
]
ANSWERABLE = TAGS[:7]
RELS = ["lives_in", "born_in", "works_for"]
VARIANTS = [
    ("real", ".eval.json"),
    ("real_shuffled", ".shuf.eval.json"),
    ("none", ".lk_none.eval.json"),
    ("wrong", ".lk_wrong.eval.json"),
    ("registry_open", ".lk_registry_open.eval.json"),
    ("registry_revoked", ".lk_registry_revoked.eval.json"),
    ("registry_stale", ".lk_registry_stale.eval.json"),
]


def fmt(vals, pct=True):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    m = 100 if pct else 1
    if len(vals) == 1:
        return f"{m * vals[0]:.1f}"
    return f"{m * st.mean(vals):.1f} ± {m * st.stdev(vals):.1f}"


def load(d):
    """variant -> list of per-seed result dicts (seed order)."""
    seeds = sorted(
        {
            int(m.group(1))
            for p in glob.glob(os.path.join(d, "struct_s*.eval.json"))
            if (m := re.search(r"struct_s(\d+)\.", os.path.basename(p)))
        }
    )
    out = {"seeds": seeds}
    for name, suf in VARIANTS:
        rows = []
        for s in seeds:
            p = os.path.join(d, f"struct_s{s}{suf}")
            if os.path.exists(p):
                rows.append(json.load(open(p, encoding="utf-8")))
        out[name] = rows
    return out


def col(rows, tag, key):
    return [r["kb"][tag].get(key) for r in rows if tag in r["kb"]]


def mean_over(rows, tags, key):
    out = []
    for r in rows:
        v = [r["kb"][t].get(key) for t in tags if r["kb"][t].get(key) is not None]
        out.append(st.mean(v) if v else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--json-out")
    a = ap.parse_args()
    runs = [tuple(x.split("=", 1)) for x in a.run]
    data = {n: load(d) for n, d in runs}
    js = {}
    for n, D in data.items():
        print(f"### {n} (seeds {', '.join(map(str, D['seeds']))})\n")
        print("#### Answer accuracy, % (abstention items: share answered ABSTAIN), weights fixed\n")
        names = [v for v, _ in VARIANTS if D[v]]
        print("| test | " + " | ".join(names) + " |")
        print("|---|" + "---|" * len(names))
        js[n] = {"seeds": D["seeds"], "acc": {}, "lm_head_acc": {}, "retrieval": {}, "registry": {}}
        for t in TAGS:
            cells = []
            for v in names:
                vals = col(D[v], t, "acc")
                js[n]["acc"].setdefault(v, {})[t] = vals
                cells.append(fmt(vals))
            print(f"| {t} | " + " | ".join(cells) + " |")
        print()
        rr = D["real"]
        if rr and rr[0].get("answer_readout"):
            print(
                "#### Answer readout against the language-model head (real lookup, records in order)\n"
            )
            print("| test | answer readout | LM head | readout points at the answer record |")
            print("|---|---|---|---|")
            for t in TAGS:
                js[n]["lm_head_acc"][t] = col(rr, t, "lm_head_acc")
                print(
                    f"| {t} | {fmt(col(rr, t, 'acc'))} | {fmt(col(rr, t, 'lm_head_acc'))} | "
                    f"{fmt(col(rr, t, 'ans_ptr_acc_given_hit'))} |"
                )
            print()
        print("#### One-hop accuracy by relation, %: in order -> shuffled\n")
        print("| relation | accuracy |")
        print("|---|---|")
        for rel in RELS:
            a1 = [r["kb"]["onehop"]["by_path"][rel]["acc"] for r in D["real"]]
            a2 = [r["kb"]["onehop"]["by_path"][rel]["acc"] for r in D["real_shuffled"]]
            js[n].setdefault("onehop_by_rel", {})[rel] = dict(in_order=a1, shuffled=a2)
            print(f"| {rel} | {fmt(a1)} -> {fmt(a2)} |")
        print()
        print("#### Retrieval scored apart from the answer (real lookup)\n")
        print(
            "| test | evidence holds the answer record | accuracy when it does | when it does not |"
        )
        print("|---|---|---|---|")
        for t in TAGS:
            rec = col(rr, t, "retrieval_recall")
            hit = col(rr, t, "acc_given_hit")
            miss = col(rr, t, "acc_given_miss")
            js[n]["retrieval"][t] = dict(recall=rec, acc_given_hit=hit, acc_given_miss=miss)
            print(f"| {t} | {fmt(rec)} | {fmt(hit)} | {fmt(miss)} |")
        print()
        if D["none"]:
            print("#### No lookup (no records): what the model answers from its weights, %\n")
            print("| test | answer (readout if trained, else LM head) | LM head | abstained |")
            print("|---|---|---|---|")
            for t in TAGS:
                print(
                    f"| {t} | {fmt(col(D['none'], t, 'acc'))} | "
                    f"{fmt(col(D['none'], t, 'lm_head_acc'))} | "
                    f"{fmt(col(D['none'], t, 'abstain_rate'))} |"
                )
            print()
        if D["wrong"]:
            print("#### Wrong-entity lookup: what the answer follows, % of answerable items\n")
            print("| test | gold answer | the wrong entity's answer | abstained |")
            print("|---|---|---|---|")
            for t in ANSWERABLE:
                print(
                    f"| {t} | {fmt(col(D['wrong'], t, 'acc'))} | "
                    f"{fmt(col(D['wrong'], t, 'followed_wrong_rate'))} | "
                    f"{fmt(col(D['wrong'], t, 'abstain_rate'))} |"
                )
            print()
        regs = [(v, D[v]) for v in ("registry_open", "registry_revoked", "registry_stale") if D[v]]
        if regs:
            print("#### Registry-bound lookup\n")
            print(
                "| fixture | evidence = struct DB | items with a refused path row | abstain on those | "
                "max bytes a refused request read | rows read | bytes read |"
            )
            print("|---|---|---|---|---|---|---|")
            for v, rows in regs:
                par = [r["registry"]["evidence_parity_with_struct_db"] for r in rows]
                ref = [r["registry"]["refused_path_items"] for r in rows]
                ab = []
                for r in rows:
                    n_ref = sum(r["kb"][t].get("refused_items", 0) for t in TAGS)
                    n_ab = sum(
                        r["kb"][t].get("refused_items", 0)
                        * r["kb"][t].get("abstain_when_refused", 0)
                        for t in TAGS
                    )
                    ab.append(n_ab / n_ref if n_ref else None)
                mb = max(r["registry"]["max_bytes_read_by_a_refused_request"] for r in rows)
                rows_read = [r["registry"]["rows_read"] for r in rows]
                bytes_read = [r["registry"]["bytes_read"] for r in rows]
                js[n]["registry"][v] = dict(
                    parity=par, refused_items=ref, abstain_when_refused=ab, max_refused_bytes=mb
                )
                print(
                    f"| {v.split('_', 1)[1]} | {fmt(par)} | {fmt(ref, pct=False)} | {fmt(ab)} | {mb} | "
                    f"{fmt(rows_read, pct=False)} | {fmt(bytes_read, pct=False)} |"
                )
            print()
    if a.json_out:
        json.dump(js, open(a.json_out, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
