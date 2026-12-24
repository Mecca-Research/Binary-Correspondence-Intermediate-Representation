#!/usr/bin/env python3
"""Summarize R1-lite runs (r1_run.py JSON records): LR sweep, seeds, equal time and the UC-8b pair.

    python3 r1_aggregate.py RUNS_DIR [--out-md r1_results.md] [--out-json r1_summary.json]

Rules (fixed before the runs):
- Learning rate: per arm, the peak with the lowest pooled dev BPB on seed 101. B1uc and B1sh take
  B1's (BCIR #853: the feature arms reuse the plain arm's rate, no selection on the feature arms).
- Equal exposure: dev and locked-test BPB after the full 20M tokens.
- Equal time: run-to-run speed on this host moves by about 15%, so speed comes from a separate pass
  (`--speed`: each arm alone on 4 threads, rounds in rotating order, median tok/s). The budget is the
  time the fastest arm needs for the full 20M tokens; each arm's dev-slice BPB at the tokens it reaches
  in that time (budget x its tok/s) is interpolated linearly between its two nearest curve points.
  Without `--speed`, each run's own training time is used instead.
- UC-8b pair: per-seed differences B1uc - B1sh, B1uc - B1 and B1sh - B1 on test BPB, mean and a two-sided 95%
  paired t interval (t 4.303 at 3 seeds, 12.706 at 2).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
ORDER = ["B0", "A2", "B1", "B1uc", "B1sh", "B1rnd", "B1nwe"]


def ms(xs: list[float], nd: int = 4) -> str:
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{xs[0]:.{nd}f}"
    return f"{st.mean(xs):.{nd}f} ± {st.stdev(xs):.{nd}f}"


def at_time(curve: list[dict], t: float, key: str = "train_s") -> float | None:
    pts = [(c[key], c["pooled"]) for c in curve]
    if t > pts[-1][0] + 1e-9:
        return None
    for (t0, b0), (t1, b1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return b0 + (b1 - b0) * (t - t0) / (t1 - t0) if t1 > t0 else b1
    return pts[0][1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--speed", default=None, help="speed-pass JSON (arm -> median_tok_s)")
    a = ap.parse_args()
    recs = [json.loads(p.read_text()) for p in sorted(Path(a.runs).glob("*.json"))]
    by = defaultdict(dict)  # (arm) -> {(seed, lr): rec}
    for r in recs:
        by[r["arm"]][(r["seed"], r["lr"])] = r
    arms = [x for x in ORDER if x in by]

    lines = ["# R1-lite results", ""]
    lines += [
        "## Learning-rate sweep, seed 101 (pooled dev BPB, lower is better)",
        "",
        "| arm | layers | ff | non-embed | peak LR | dev BPB | dev BCIR docs | dev GPT Data | final loss | tok/s | non-finite |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    chosen = {}
    for arm in arms:
        sw = sorted((lr, r) for (s, lr), r in by[arm].items() if s == 101)
        for lr, r in sw:
            lines.append(
                f"| {arm} | {r['layers']} | {r['ff']} | {r['non_embed_params']:,} ({r['non_embed_delta_vs_b0_pct']:+.1f}%) | "
                f"{lr:g} | {r['dev']['pooled']:.4f} | {r['dev']['bcir_docs']:.4f} | {r['dev']['gpt_data']:.4f} | "
                f"{r['final_loss_last200']:.4f} | {r['train_tok_s']:,.0f} | {r['nonfinite_events']} |"
            )
        if sw and arm in ("B0", "A2", "B1"):
            chosen[arm] = min(sw, key=lambda x: x[1]["dev"]["pooled"])[0]
    if "B1" in chosen:
        for arm in ("B1uc", "B1sh", "B1rnd", "B1nwe"):
            if arm in by:
                chosen[arm] = chosen["B1"]
    lines += ["", "Chosen peak LR: " + ", ".join(f"{k} {v:g}" for k, v in chosen.items()), ""]

    # seeds at the chosen LR
    sel = {
        arm: {s: r for (s, lr), r in by[arm].items() if lr == chosen.get(arm)}
        for arm in arms
        if arm in chosen
    }
    lines += [
        "## At the chosen LR, every seed run (mean ± sd over seeds)",
        "",
        "| arm | seeds | dev BPB | test BPB | test BCIR docs | test GPT Data | tok/s | 4K state MiB | B=1 forward tok/s (T 512) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary = {"chosen_lr": chosen, "arms": {}}
    for arm, rs in sel.items():
        seeds = sorted(rs)
        g = lambda f, rs=rs, seeds=seeds: [f(rs[s]) for s in seeds]  # noqa: E731
        row = {
            "seeds": seeds,
            "dev": g(lambda r: r["dev"]["pooled"]),
            "test": g(lambda r: r["test"]["pooled"]),
            "test_bcir_docs": g(lambda r: r["test"]["bcir_docs"]),
            "test_gpt_data": g(lambda r: r["test"]["gpt_data"]),
            "tok_s": g(lambda r: r["train_tok_s"]),
            "train_s": g(lambda r: r["train_s"]),
            "state_4k_mib": rs[seeds[0]]["state_4k_mib"],
            "b1_forward_tok_s": g(lambda r: r["b1_forward_tok_s"]),
        }
        summary["arms"][arm] = row
        lines.append(
            f"| {arm} | {','.join(map(str, seeds))} | {ms(row['dev'])} | {ms(row['test'])} | {ms(row['test_bcir_docs'])} | "
            f"{ms(row['test_gpt_data'])} | {ms(row['tok_s'], 0)} | {row['state_4k_mib']:.1f} | {ms(row['b1_forward_tok_s'], 0)} |"
        )

    # equal time
    lines += [
        "",
        "## Equal time (dev-slice BPB at the fastest arm's full-run training time, per seed)",
        "",
    ]
    eq = {}
    speed = None
    if a.speed:
        sp_raw = json.loads(Path(a.speed).read_text())
        speed = {x: v["median_tok_s"] for x, v in sp_raw.items()}
        summary["speed_pass"] = sp_raw
        lines += [
            "Speed pass (each arm alone, 4 threads, rounds in rotating order, median):",
            "",
            "| arm | train tok/s | rounds | B=1 forward tok/s (T 512) | 4K state MiB |",
            "|---|---:|---|---:|---:|",
        ]
        for x, v in sp_raw.items():
            st4k = summary["arms"].get(x, {}).get("state_4k_mib", float("nan"))
            lines.append(
                f"| {x} | {v['median_tok_s']:,.0f} | {', '.join(f'{r:,.0f}' for r in v['rounds'])} | "
                f"{v.get('b1_forward_tok_s', float('nan')):,.0f} | {st4k:.1f} |"
            )
        lines.append("")
        if "B1uc" in speed:
            speed.setdefault("B1sh", speed["B1uc"])
        summary["speed_pass_tok_s"] = speed
    seeds_all = sorted({s for rs in sel.values() for s in rs})
    for s in seeds_all:
        here = {arm: rs[s] for arm, rs in sel.items() if s in rs}
        if len(here) < 2:
            continue
        if speed and all(x in speed for x in here):
            budget = min(r["tokens"] / speed[x] for x, r in here.items())
            at = {x: at_time(r["dev_curve"], budget * speed[x], "tokens") for x, r in here.items()}
        else:
            budget = min(r["train_s"] for r in here.values())
            at = {x: at_time(r["dev_curve"], budget) for x, r in here.items()}
        eq[s] = {
            "budget_s": budget,
            **at,
            **{arm + "_full": r["dev_curve"][-1]["pooled"] for arm, r in here.items()},
        }
    if eq:
        lines += [
            "| seed | budget (s) | " + " | ".join(f"{x} at budget / at 20M" for x in sel) + " |",
            "|---|---:|" + "---:|" * len(sel),
        ]
        for s, e in eq.items():
            cells = [
                f"{e[x]:.4f} / {e[x + '_full']:.4f}" if e.get(x) is not None else "—" for x in sel
            ]
            lines.append(f"| {s} | {e['budget_s']:.0f} | " + " | ".join(cells) + " |")
    summary["equal_time"] = eq

    # UC-8b pair
    pair = {}
    if "B1uc" in sel:
        lines += [
            "",
            "## UC-8b pair (test BPB difference per seed, negative = rows help)",
            "",
            "| comparison | seeds | pooled mean | 95% CI | BCIR docs mean | GPT Data mean |",
            "|---|---|---:|---|---:|---:|",
        ]
        for one, other in (
            ("B1uc", "B1sh"),
            ("B1uc", "B1"),
            ("B1sh", "B1"),
            ("B1rnd", "B1"),
            ("B1nwe", "B1"),
            ("B1rnd", "B1sh"),
        ):
            if one not in sel or other not in sel:
                continue
            seeds = sorted(set(sel[one]) & set(sel[other]))
            if not seeds:
                continue
            res = {}
            for key in ("pooled", "bcir_docs", "gpt_data"):
                d = [sel[one][s]["test"][key] - sel[other][s]["test"][key] for s in seeds]
                m = st.mean(d)
                ci = None
                if len(d) >= 2:
                    h = T95[len(d)] * st.stdev(d) / math.sqrt(len(d))
                    ci = (m - h, m + h)
                res[key] = {"per_seed": d, "mean": m, "ci95": ci}
            pair[f"{one}-{other}"] = res
            c = res["pooled"]["ci95"]
            lines.append(
                f"| {one} − {other} | {','.join(map(str, seeds))} | {res['pooled']['mean']:+.4f} | "
                f"{'—' if c is None else f'{c[0]:+.4f} to {c[1]:+.4f}'} | {res['bcir_docs']['mean']:+.4f} | {res['gpt_data']['mean']:+.4f} |"
            )
    summary["uc8b_pair"] = pair
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out_md:
        Path(a.out_md).write_text(text, encoding="utf-8", newline="\n")
    if a.out_json:
        Path(a.out_json).write_text(
            json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
