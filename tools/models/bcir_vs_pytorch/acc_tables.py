"""Accuracy tables for the report from rescore.json (MIXER-EXT FP32 scorer) and the R0 run records.

python3 acc_tables.py results/rescore.json runs/acc > results/accuracy_tables.md
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ORDER = [
    ("B0", "BCIR native GEM/StreamPack", "native"),
    ("B0", "PyTorch bf16", "native"),
    ("B0", "PyTorch fp32", "native"),
    ("B0", "BCIR MIXER-EXT", "MIXER-EXT"),
    ("MWMG", "BCIR MIXER-EXT", "MIXER-EXT"),
    ("MWMG", "PyTorch bf16", "MIXER-EXT"),
    ("MWMG", "PyTorch fp32", "MIXER-EXT"),
]


def ms(vals: list) -> str:
    if len(vals) == 1:
        return f"{vals[0]:.4f} (1 seed)"
    return f"{st.mean(vals):.4f} +- {st.stdev(vals):.4f}"


def main() -> None:
    d = json.loads(Path(sys.argv[1]).read_text())
    acc = Path(sys.argv[2])
    by = {}
    for r in d["l1"]:
        by.setdefault((r["arm"], r["stack"]), {})[r["seed"]] = r
    print(
        "| Model | Stack | Optimizer copied | Seeds | Test BPB (mean +- sd) | Dev BPB | Test BPB per seed (101, 202, 303) | Test BPB, scored with BF16 GEMMs |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for arm, stack, opt in ORDER:
        rs = by.get((arm, stack), {})
        if not rs:
            continue
        seeds = sorted(rs)
        t = [rs[s]["test"]["pooled"] for s in seeds]
        dv = [rs[s]["dev"]["pooled"] for s in seeds]
        amx = [rs[s]["amx_policy"]["test"]["pooled"] for s in seeds if "amx_policy" in rs[s]]
        per = ", ".join(f"{x:.4f}" for x in t)
        print(
            f"| {arm} | {stack} | {opt} | {len(seeds)} | {ms(t)} | {ms(dv)} | {per} | {ms(amx) if amx else ''} |"
        )
    print()
    print("Matched-seed differences in test BPB (first minus second):")
    print()
    pairs = [
        (("B0", "BCIR native GEM/StreamPack"), ("B0", "PyTorch bf16")),
        (("B0", "BCIR native GEM/StreamPack"), ("B0", "PyTorch fp32")),
        (("B0", "PyTorch bf16"), ("B0", "PyTorch fp32")),
        (("B0", "BCIR native GEM/StreamPack"), ("B0", "BCIR MIXER-EXT")),
        (("MWMG", "BCIR MIXER-EXT"), ("MWMG", "PyTorch bf16")),
        (("MWMG", "PyTorch bf16"), ("MWMG", "PyTorch fp32")),
        (("MWMG", "BCIR MIXER-EXT"), ("B0", "BCIR MIXER-EXT")),
    ]
    for a, b in pairs:
        A, B = by.get(a, {}), by.get(b, {})
        common = sorted(set(A) & set(B))
        if not common:
            continue
        diffs = [A[s]["test"]["pooled"] - B[s]["test"]["pooled"] for s in common]
        print(
            f"- {a[1]} {a[0]} minus {b[1]} {b[0]}: "
            + ", ".join(f"{x:+.4f}" for x in diffs)
            + f" (mean {st.mean(diffs):+.4f}, {len(common)} seeds)"
        )
    print()
    print(
        "| R0 recall (MWMG, R0 shape), AMX scoring | Stack | kv1 T256 | kv2 T256 | mqar16 T256 | ordered T256 | passkey T256 | final train loss |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for r in sorted(d.get("r0", []), key=lambda r: (r["stack"], r["seed"])):
        e = r["eval"]
        rec = (
            acc
            / ("r0ext" if r["stack"].startswith("BCIR") else "r0pt")
            / Path(r["file"]).name.replace(".weights", ".json")
        )
        fl = json.loads(rec.read_text()).get("final_loss_last200") if rec.exists() else None
        cells = " | ".join(
            f"{100 * e[k]['amx']:.1f}%"
            for k in ("kv1_T256", "kv2_T256", "mqar16_T256", "ordered_T256", "passkey_T256")
        )
        print(f"| seed {r['seed']} | {r['stack']} | {cells} | {fl} |")


if __name__ == "__main__":
    main()
