#!/usr/bin/env python3
"""Aggregate the R0b runs (attention-ratio sweep and B1 check) into mean ± sd per configuration.

A configuration is (arm, peak learning rate, gate bias start). Every full-length r0_run.py JSON under
the given folders is read for the arms listed below; a run whose (arm, seed, lr, gate start) repeats an
earlier one is counted once (the engine is deterministic, so a repeat has the same numbers).

Two rules are applied to each arm against the B0 reference at the same learning rate:

- the R0 keep rule adopted on 2026-12-22: kv1 and MQAR-16 both within 5 points of the best attention
  arm of the day (B0), or 1.3x its speed and within 15 points on both;
- the R0b gate from the 2026-12-20 proposal: kv1 at least 0.9x B0's and MQAR-16 within 5 points.

An MPK run's chain setting (`mpk_chain`, `learned` when absent) is part of its configuration, so the
`--mpk-chain uniform` ablation is aggregated and labelled apart from the learned chain.

    python3 r0b_aggregate.py RUN_DIR [RUN_DIR ...] [--speed speed.json] [--json out.json] > r0b_results.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

D, H, KV = 128, 4, 2
DH = D // H
LAYOUT = {
    "B0": "GQA x 4",
    "B1": "GQA x 4, gate + QK-norm",
    "B1q": "GQA x 4, QK-norm only",
    "B1g": "GQA x 4, gate only",
    "A2": "GQA x 2 (ff 832)",
    "H2": "3:1 GDN-2/GQA, gate",
    "H2r21": "2:1 GDN-2/GQA x 2 (6 layers), gate",
    "H2r11": "1:1 GDN-2/GQA x 2, gate",
    "H1r11": "1:1 GDN-2/NoPE MLA x 2, Canon-A, mHC 2",
    "H2n": "3:1 GDN-2/GQA",
    "H2nr21": "2:1 GDN-2/GQA x 2 (6 layers)",
    "H2nr11": "1:1 GDN-2/GQA x 2",
    "M4": "MPK x 4 (16 states)",
    "M4s32": "MPK x 4 (32 states)",
    "MH11": "1:1 MPK/GQA x 2",
    "MH11a": "1:1 GQA/MPK x 2 (attention first)",
}
ORDER = list(LAYOUT)
ATTN_LAYERS = {
    "B0": ("gqa", 4),
    "B1": ("gqa", 4),
    "B1q": ("gqa", 4),
    "B1g": ("gqa", 4),
    "A2": ("gqa", 2),
    "H2": ("gqa", 1),
    "H2r21": ("gqa", 2),
    "H2r11": ("gqa", 2),
    "H1r11": ("mla", 2),
    "H2n": ("gqa", 1),
    "H2nr21": ("gqa", 2),
    "H2nr11": ("gqa", 2),
    "M4": ("gqa", 0),
    "M4s32": ("gqa", 0),
    "MH11": ("gqa", 2),
    "MH11a": ("gqa", 2),
}
# MPK layers and states per head: each keeps H x S x (dh + 2) values (slot means, variances, belief).
MPK_LAYERS = {"M4": (4, 16), "M4s32": (4, 32), "MH11": (2, 16), "MH11a": (2, 16)}
DELTA_LAYERS = {"H2": 3, "H2r21": 4, "H2r11": 2, "H1r11": 2, "H2n": 3, "H2nr21": 4, "H2nr11": 2}
COLS = [
    ("kv1_T256", "kv1"),
    ("kv2_T256", "kv2"),
    ("kv4_T256", "kv4"),
    ("mqar8_T256", "MQAR-8"),
    ("mqar16_T256", "MQAR-16"),
    ("value_swap_T256", "value swap"),
    ("query_change_T256", "query change"),
    ("ordered_T256", "ordered"),
    ("passkey_T256", "passkey"),
    ("kv1_T1024", "kv1 T1024"),
]


def state_4k_kib(arm: str) -> float:
    """Decode state for one sequence at 4,096 tokens, FP32: KV cache plus delta-rule or MPK state."""
    kind, n = ATTN_LAYERS[arm]
    per_tok = 2 * KV * DH if kind == "gqa" else D // 2  # NoPE MLA caches its latent (dc = d/2)
    attn = n * per_tok * 4096 * 4
    delta = DELTA_LAYERS.get(arm, 0) * H * DH * DH * 4
    n_mpk, n_s = MPK_LAYERS.get(arm, (0, 0))
    return (attn + delta + n_mpk * H * n_s * (DH + 2) * 4) / 1024


def ms(xs: list[float]) -> str:
    m = statistics.mean(xs)
    s = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{100 * m:.1f} ± {100 * s:.1f}" if len(xs) > 1 else f"{100 * m:.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--speed", help="JSON {arm: tok/s} measured alone on 4 threads")
    ap.add_argument("--json", help="write the summary here too")
    args = ap.parse_args()
    speed = json.loads(Path(args.speed).read_text()) if args.speed else {}

    seen = set()
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for d in args.dirs:
        for p in sorted(Path(d).rglob("*_s*.json")):
            if p.name.endswith(".layout.json"):
                continue
            r = json.loads(p.read_text())
            if r.get("arm") not in LAYOUT or "eval" not in r or r.get("steps", 0) < 1000:
                continue
            gb = r.get("gate_bias_init")
            chain = r.get("mpk_chain", "learned")  # MPK chain ablation is its own configuration
            key = (r["arm"], r["seed"], r["lr"], gb, chain)
            if key in seen:
                continue
            seen.add(key)
            groups[(r["arm"], r["lr"], gb, chain)].append(r)

    def accs(runs: list[dict], col: str) -> list[float]:
        return [r["eval"][col]["acc"] for r in runs if col in r["eval"]]

    summary = []
    for (arm, lr, gb, chain), runs in sorted(
        groups.items(),
        key=lambda kv: (
            ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99,
            kv[0][1],
            kv[0][2] or 0,
            kv[0][3],
        ),
    ):
        runs.sort(key=lambda r: r["seed"])
        summary.append(
            {
                "arm": arm,
                "lr": lr,
                "gate_bias_init": gb,
                "mpk_chain": chain,
                "seeds": [r["seed"] for r in runs],
                "ff": runs[0]["ff"],
                "non_embed": runs[0]["non_embed_params"],
                "delta_pct": runs[0]["non_embed_delta_vs_b0_pct"],
                "final_loss": [r["final_loss_last200"] for r in runs],
                "acc": {c: accs(runs, c) for c, _ in COLS},
                "kv1_by_seed": {r["seed"]: r["eval"]["kv1_T256"]["acc"] for r in runs},
            }
        )

    ref = {
        s["lr"]: s
        for s in summary
        if s["arm"] == "B0" and s["gate_bias_init"] is None and s["mpk_chain"] == "learned"
    }
    b0_speed = speed.get("B0")
    for s in summary:
        b = ref.get(s["lr"])
        if not b or s["arm"] == "B0":
            s["keep_rule"] = s["r0b_gate"] = None
            continue
        kv1, m16 = statistics.mean(s["acc"]["kv1_T256"]), statistics.mean(s["acc"]["mqar16_T256"])
        bk, bm = statistics.mean(b["acc"]["kv1_T256"]), statistics.mean(b["acc"]["mqar16_T256"])
        worst = max(100 * (bk - kv1), 100 * (bm - m16))
        fast = bool(b0_speed and speed.get(s["arm"], 0) >= 1.3 * b0_speed)
        s["keep_rule"] = worst <= 5.0 or (fast and worst <= 15.0)
        s["r0b_gate"] = kv1 >= 0.9 * bk and 100 * (bm - m16) <= 5.0

    print(
        "| Arm | layers | lr | gate start | seeds | non-emb (vs B0) | final loss | "
        + " | ".join(c for _, c in COLS)
        + " | keep (2026-12-22 rule) | R0b gate |"
    )
    print("|---|---|---|---|---|---|---|" + "---:|" * len(COLS) + "---|---|")
    for s in summary:
        fl = s["final_loss"]
        fls = f"{statistics.mean(fl):.3f}" + (
            f" ± {statistics.stdev(fl):.3f}" if len(fl) > 1 else ""
        )
        gb = "0.5 (default)" if s["gate_bias_init"] is None else f"sigmoid({s['gate_bias_init']:g})"
        if "gate" not in LAYOUT.get(s["arm"], ""):
            gb = "no gate"
        yn = {None: "ref" if s["arm"] == "B0" else "n/a", True: "keep", False: "drop"}
        print(
            f"| {s['arm']}{' (chain uniform)' if s['mpk_chain'] == 'uniform' else ''} | "
            f"{LAYOUT.get(s['arm'], s['arm'])} | {s['lr']:g} | {gb} | "
            f"{','.join(map(str, s['seeds']))} | {s['non_embed']:,} ({s['delta_pct']:+.1f}%) | {fls} | "
            + " | ".join(ms(s["acc"][c]) if s["acc"][c] else "" for c, _ in COLS)
            + f" | {yn[s['keep_rule']]} | {yn[s['r0b_gate']].replace('keep', 'pass').replace('drop', 'fail')} |"
        )
    print()
    print("| Arm | tok/s alone, 4 threads | 4K decode state, FP32 (KiB) |")
    print("|---|---:|---:|")
    for arm in ORDER:
        if any(s["arm"] == arm for s in summary):
            sp = speed.get(arm)
            print(
                f"| {arm} | {sp:,.0f} | {state_4k_kib(arm):,.0f} |"
                if sp
                else f"| {arm} | | {state_4k_kib(arm):,.0f} |"
            )
    if args.json:
        Path(args.json).write_text(
            json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
