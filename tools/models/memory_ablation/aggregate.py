#!/usr/bin/env python3
"""Collect every run's .train.json and .eval.json into results.json and results.md (mean ± sd over seeds)."""

import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict

ARMS = ["plain", "memory", "text", "struct", "both"]
KB_TAGS = [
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
CONT = [
    "passkey_T1024",
    "passkey_T2048",
    "passkey_T4096",
    "kv4_T512",
    "kv8_T1024",
    "value_swap_T1024",
]


def num(v):
    a = abs(v)
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:.2f}"
    return f"{v:.2g}"


def ms(xs, pct=True):
    k = 100.0 if pct else 1.0
    if not xs:
        return "–"
    m = st.mean(xs) * k
    if len(xs) == 1:
        return f"{m:.1f}" if pct else num(m)
    s = st.stdev(xs) * k
    return f"{m:.1f} ± {s:.1f}" if pct else f"{num(m)} ± {num(s)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    runs = defaultdict(dict)
    for p in sorted(glob.glob(f"{a.runs}/*.eval.json")):
        tag = os.path.basename(p)[: -len(".eval.json")]
        if "." in tag:  # probes such as ARM_sSEED.shuf.eval.json are reported separately
            continue
        arm, seed = tag.rsplit("_s", 1)
        ev = json.load(open(p, encoding="utf-8"))
        tr_p = f"{a.runs}/{tag}.train.json"
        tr = json.load(open(tr_p, encoding="utf-8")) if os.path.exists(tr_p) else {}
        tr.pop("log", None)
        runs[arm][int(seed)] = dict(eval=ev, train=tr)

    out = dict(runs=runs, summary={})
    lines = []
    arms = [x for x in ARMS if x in runs]
    seeds = {arm: sorted(runs[arm]) for arm in arms}
    lines.append("Seeds per arm: " + ", ".join(f"{arm} {seeds[arm]}" for arm in arms) + "\n")

    def table(title, metric_rows, pct=True):
        lines.append(f"\n#### {title}\n")
        lines.append("| test | " + " | ".join(arms) + " |")
        lines.append("|---|" + "---|" * len(arms))
        for label, get in metric_rows:
            cells = []
            for arm in arms:
                vals = [get(runs[arm][s]) for s in seeds[arm]]
                vals = [v for v in vals if v is not None]
                cells.append(ms(vals, pct))
                out["summary"].setdefault(label, {})[arm] = vals
            lines.append(f"| {label} | " + " | ".join(cells) + " |")

    g = lambda tag, key: lambda r: r["eval"]["kb"].get(tag, {}).get(key)
    table(
        "Answer accuracy, % (abstention items: share answered ABSTAIN)",
        [(t, g(t, "acc")) for t in KB_TAGS],
    )
    table("Abstained, % of items", [(t, g(t, "abstain_rate")) for t in KB_TAGS])
    table(
        "Stale answer after a fact change, % (weights fixed)",
        [(t, g(t, "stale_rate")) for t in ["changed_near", "changed_mid", "changed_far"]],
    )
    table(
        "Structured readouts: entity link / relation path correct, %",
        [
            (f"{t} link", g(t, "link_acc"))
            for t in ["onehop", "twohop_unseen_entity", "twohop_unseen_path"]
        ]
        + [
            (f"{t} path", g(t, "path_acc"))
            for t in ["onehop", "twohop_unseen_entity", "twohop_unseen_path"]
        ],
    )
    c = lambda name, key: lambda r: r["eval"]["continuity"].get(name, {}).get(key)
    table(
        "Long-context continuity, token accuracy % (no evidence for any arm)",
        [(n, c(n, "token_acc")) for n in CONT],
    )
    table("Long-context continuity, exact %", [(n, c(n, "exact")) for n in CONT])
    table(
        "Cost",
        [
            ("params", lambda r: r["train"].get("params")),
            ("train tokens", lambda r: r["train"].get("tokens")),
            ("train tok/s", lambda r: r["train"].get("tok_per_s_excl_first")),
            ("train CPU s", lambda r: r["train"].get("train_cpu_s")),
            ("train peak RSS MB", lambda r: r["train"].get("peak_rss_mb")),
            ("eval CPU ms / question (one-hop)", g("onehop", "cpu_ms_per_q")),
            ("eval CPU ms / question (changed_far)", g("changed_far", "cpu_ms_per_q")),
            ("retrieval CPU ms / question", g("twohop_unseen_entity", "retrieval_cpu_ms_per_q")),
            ("eval CPU ms / seq (passkey_T4096)", c("passkey_T4096", "cpu_ms_per_seq")),
            ("eval peak RSS MB", lambda r: r["eval"].get("eval_peak_rss_mb")),
        ],
        pct=False,
    )
    # test-time probe: struct records shuffled (ARM_sSEED.shuf.eval.json)
    shuf = defaultdict(dict)
    for p in sorted(glob.glob(f"{a.runs}/*.shuf.eval.json")):
        arm, seed = os.path.basename(p)[: -len(".shuf.eval.json")].rsplit("_s", 1)
        shuf[arm][int(seed)] = json.load(open(p, encoding="utf-8"))
    if shuf:
        lines.append(
            "\n#### Probe: struct records shuffled at test time, accuracy % (in order -> shuffled)\n"
        )
        sarms = [x for x in ARMS if x in shuf]
        lines.append("| test | " + " | ".join(sarms) + " |")
        lines.append("|---|" + "---|" * len(sarms))
        for t in [
            "onehop",
            "twohop_seen",
            "twohop_unseen_entity",
            "changed_near",
            "changed_mid",
            "changed_far",
        ]:
            cells = []
            for arm in sarms:
                ss = sorted(shuf[arm])
                base = [runs[arm][x]["eval"]["kb"][t]["acc"] for x in ss if x in runs.get(arm, {})]
                sh = [shuf[arm][x]["kb"][t]["acc"] for x in ss]
                cells.append(f"{ms(base)} -> {ms(sh)} (seeds {ss})")
                out["summary"].setdefault(f"shuffled {t}", {})[arm] = sh
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
    any_run = next(iter(next(iter(runs.values())).values()))["eval"]
    lines.append(
        f"\nStore build cost (CPU, size): struct DB {any_run['struct_db']['build_cpu_ms']:.2f} ms, "
        f"{any_run['struct_db']['bytes']:,} bytes; BM25 text store {any_run['text_store']['build_cpu_ms']:.2f} ms, "
        f"{any_run['text_store']['bytes']:,} bytes.\n"
    )
    json.dump(out, open(f"{a.runs}/results.json", "w", encoding="utf-8", newline="\n"), indent=1)
    open(f"{a.runs}/results.md", "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
