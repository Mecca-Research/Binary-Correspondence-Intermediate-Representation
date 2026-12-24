#!/usr/bin/env python3
"""Aggregate R0 runs (r0_run.py JSON) into mean ± sd per arm and apply the R0 keep rule.

Keep rule (adopted 2026-12-22, replacing the plan's fixed kv1 >= 99% bar): kv1 and MQAR-16 both
within 5 points of the best attention arm of the day, or 1.3x that arm's speed and within 15 points
on both.

    python3 r0_aggregate.py RUNS_DIR [--speed speed.json] > r0_results.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

ORDER = ["B0", "B1", "R1", "R2", "H1", "H2", "H3"]
ATTN = {"B0", "B1"}
COLS = [
    ("kv1_T256", "kv1"),
    ("kv2_T256", "kv2"),
    ("kv4_T256", "kv4"),
    ("kv8_T256", "kv8"),
    ("mqar8_T256", "MQAR-8"),
    ("mqar16_T256", "MQAR-16"),
    ("mqar32_T256", "MQAR-32"),
    ("value_swap_T256", "value swap"),
    ("query_change_T256", "query change"),
    ("ordered_T256", "ordered"),
    ("passkey_T256", "passkey"),
]
LONG = [
    ("kv1_T1024", "kv1 T1024"),
    ("mqar16_T512", "MQAR-16 T512"),
    ("passkey_T1024", "passkey T1024"),
    ("ordered_T1024", "ordered T1024"),
]


def ms(vals: list[float], pct: bool = True) -> str:
    k = 100.0 if pct else 1.0
    if len(vals) == 1:
        return f"{k * vals[0]:.1f}"
    return f"{k * statistics.mean(vals):.1f} ± {k * statistics.stdev(vals):.1f}"


def loss_str(vals: list[float]) -> str:
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--speed", help="JSON {arm: tok/s} measured alone on the day's host")
    ap.add_argument("--json-out")
    a = ap.parse_args()
    by = defaultdict(list)
    for p in sorted(Path(a.runs).glob("*_s*.json")):
        r = json.loads(p.read_text())
        by[r["arm"]].append(r)
    speed = json.loads(Path(a.speed).read_text()) if a.speed else {}
    arms = [x for x in ORDER if x in by]
    summ = {}
    for arm in arms:
        rs = by[arm]
        s = {
            "seeds": sorted(r["seed"] for r in rs),
            "lr": sorted({r["lr"] for r in rs}),
            "non_embed_params": rs[0]["non_embed_params"],
            "delta_vs_b0_pct": rs[0]["non_embed_delta_vs_b0_pct"],
            "ff": rs[0]["ff"],
            "nonfinite_events": sum(r["nonfinite_events"] for r in rs),
            "final_loss": [r["final_loss_last200"] for r in rs],
            "tok_s_in_sweep": statistics.mean(r["train_tok_s"] for r in rs),
        }
        for key, _ in COLS + LONG:
            s[key] = [r["eval"][key]["acc"] for r in rs if key in r["eval"]]
        summ[arm] = s
    attn = [x for x in arms if x in ATTN]
    best_kv1 = max(statistics.mean(summ[x]["kv1_T256"]) for x in attn) if attn else None
    best_m16 = max(statistics.mean(summ[x]["mqar16_T256"]) for x in attn) if attn else None
    best_attn_speed = max(speed.get(x, 0) for x in attn) if (attn and speed) else None
    for arm in arms:
        s = summ[arm]
        kv1 = statistics.mean(s["kv1_T256"])
        m16 = statistics.mean(s["mqar16_T256"])
        kv1_gap = None if best_kv1 is None else 100.0 * (best_kv1 - kv1)
        gap = None if best_m16 is None else 100.0 * (best_m16 - m16)
        fast = bool(best_attn_speed and speed.get(arm, 0) >= 1.3 * best_attn_speed)
        worst = None if gap is None or kv1_gap is None else max(gap, kv1_gap)
        keep = worst is not None and (worst <= 5.0 or (fast and worst <= 15.0))
        s.update(
            kv1_mean=kv1,
            mqar16_mean=m16,
            kv1_gap_pts=kv1_gap,
            mqar16_gap_pts=gap,
            fast_1p3x=fast,
            keep=keep,
        )

    print(
        "| Arm | seeds | lr | non-emb params (vs B0) | final loss | "
        + " | ".join(c for _, c in COLS)
        + " |"
    )
    print("|---|---|---|---|---|" + "---:|" * len(COLS))
    for arm in arms:
        s = summ[arm]
        lr = "/".join(f"{x:g}" for x in s["lr"])
        print(
            f"| {arm} | {len(s['seeds'])} | {lr} | {s['non_embed_params']:,} ({s['delta_vs_b0_pct']:+.1f}%) | "
            f"{loss_str(s['final_loss'])} | " + " | ".join(ms(s[k]) for k, _ in COLS) + " |"
        )
    print()
    print("| Arm | " + " | ".join(c for _, c in LONG) + " | tok/s | keep (R0 rule) |")
    print("|---|" + "---:|" * (len(LONG) + 1) + "---|")
    for arm in arms:
        s = summ[arm]
        sp = speed.get(arm, s["tok_s_in_sweep"])
        print(
            f"| {arm} | "
            + " | ".join(ms(s[k]) if s[k] else "—" for k, _ in LONG)
            + f" | {sp:,.0f} | {'keep' if s['keep'] else 'drop'} |"
        )
    if a.json_out:
        Path(a.json_out).write_text(
            json.dumps(summ, indent=1) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
