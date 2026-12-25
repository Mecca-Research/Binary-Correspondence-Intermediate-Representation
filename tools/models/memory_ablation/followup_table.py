#!/usr/bin/env python3
"""Compare the struct arm's follow-up runs (2026-12-20) with the original struct runs.

Each run directory holds struct_sSEED.eval.json (records in join order) and struct_sSEED.shuf.eval.json
(records shuffled at test time). Prints Markdown tables of mean ± sd over the seeds found, and writes
the numbers to --json-out.

    python followup_table.py --run original=runs --run shuffled_records=runs_shufrec \
        --run shuffled_records+hop_readout=runs_hop --json-out followup.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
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
RELS = ["lives_in", "born_in", "works_for"]


def fmt(vals: list[float]) -> str:
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{100 * vals[0]:.1f}"
    return f"{100 * st.mean(vals):.1f} ± {100 * st.stdev(vals):.1f}"


def load(d: str, suffix: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(d, f"struct_s*{suffix}"))):
        if suffix == ".eval.json" and p.endswith(".shuf.eval.json"):
            continue
        out.append(json.load(open(p, encoding="utf-8"))["kb"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--json-out")
    a = ap.parse_args()
    runs = [tuple(x.split("=", 1)) for x in a.run]
    table = {}
    for name, d in runs:
        ino, shuf = load(d, ".eval.json"), load(d, ".shuf.eval.json")
        row = {"seeds": len(ino)}
        for t in TAGS:
            row[t] = [k[t]["acc"] for k in ino]
            row[t + "_shuffled"] = [k[t]["acc"] for k in shuf]
            row[t + "_path_acc"] = [k[t].get("path_acc", float("nan")) for k in ino]
        for r in RELS:
            row["onehop_" + r] = [k["onehop"]["by_path"][r]["acc"] for k in ino]
            row["onehop_" + r + "_shuffled"] = [k["onehop"]["by_path"][r]["acc"] for k in shuf]
        table[name] = row

    names = [n for n, _ in runs]
    print("#### Answer accuracy, %: records in join order -> shuffled at test time\n")
    print(
        "| test | "
        + " | ".join(
            f"{n} ({table[n]['seeds']} seed{'s' if table[n]['seeds'] != 1 else ''})" for n in names
        )
        + " |"
    )
    print("|---|" + "---|" * len(names))
    for t in TAGS:
        cells = [f"{fmt(table[n][t])} -> {fmt(table[n][t + '_shuffled'])}" for n in names]
        print(f"| {t} | " + " | ".join(cells) + " |")
    print("\n#### One-hop accuracy by relation, %: in order -> shuffled\n")
    print("| relation | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for r in RELS:
        cells = [
            f"{fmt(table[n]['onehop_' + r])} -> {fmt(table[n]['onehop_' + r + '_shuffled'])}"
            for n in names
        ]
        print(f"| {r} | " + " | ".join(cells) + " |")
    print("\n#### Relation path readout correct, % (records in order)\n")
    print("| test | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for t in TAGS[:7]:
        print(f"| {t} | " + " | ".join(fmt(table[n][t + "_path_acc"]) for n in names) + " |")
    if a.json_out:
        json.dump(table, open(a.json_out, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
