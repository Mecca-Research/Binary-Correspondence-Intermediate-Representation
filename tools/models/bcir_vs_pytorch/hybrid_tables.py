"""The 2026-12-27 native hybrid report's accuracy tables.

Reads this study's rescore (every model trained on this host) and, for the seeds this study did not retrain, the
2026-12-26 report's rescore (Modular-AI `BCIR Model Training/bcir-vs-pytorch-ceiling-2026-12-26/results/rescore.json`).
Both were scored by `rescore.py` with the same scorer (MIXER-EXT's evaluator, FP32 policy, batch 8, T 512).
A seed scored in both files is taken from this study's file; the other file's value is listed beside it.

  python3 hybrid_tables.py --new $BCIR_VS_PT_WORK/results/rescore.json --old .../rescore.json --out tables.md
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

#: two-sided 95% Student t quantiles by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}


def scores(path: Path) -> dict:
    """(stack, arm) -> {seed: (test, dev)} from a rescore file."""
    out: dict = {}
    for r in json.loads(path.read_text(encoding="utf-8"))["l1"]:
        out.setdefault((r["stack"], r["arm"]), {})[r["seed"]] = (
            r["test"]["pooled"],
            r["dev"]["pooled"],
        )
    return out


def ms(vals: list[float]) -> str:
    if len(vals) < 2:
        return f"{vals[0]:.4f}" if vals else "-"
    return f"{st.mean(vals):.4f} ± {st.stdev(vals):.4f}"


def paired(a: dict, b: dict) -> tuple[list[int], list[float]]:
    seeds = sorted(set(a) & set(b))
    return seeds, [a[s][0] - b[s][0] for s in seeds]


def diff_line(name: str, a: dict, b: dict) -> str:
    seeds, d = paired(a, b)
    if not d:
        return f"| {name} | - | - | - | - |"
    per = ", ".join(f"{x:+.4f}" for x in d)
    if len(d) < 2:
        return f"| {name} | {len(d)} | {per} | {d[0]:+.4f} | - |"
    m, sd = st.mean(d), st.stdev(d)
    h = T95[len(d) - 1] * sd / math.sqrt(len(d))
    return f"| {name} | {len(d)} | {per} | {m:+.4f} ± {sd:.4f} | {m - h:+.4f} to {m + h:+.4f} |"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    new, old = scores(a.new), scores(a.old)

    def merged(stack: str, arm: str) -> dict:
        m = dict(old.get((stack, arm), {}))
        m.update(new.get((stack, arm), {}))
        return m

    nat = merged("BCIR native, MIXER-EXT optimizer", "MWMG")
    ext = merged("BCIR MIXER-EXT", "MWMG")
    pt = merged("PyTorch bf16", "MWMG")
    natb0 = merged("BCIR native, MIXER-EXT optimizer", "B0")
    oldnatb0 = merged("BCIR native GEM/StreamPack", "B0")
    extb0 = merged("BCIR MIXER-EXT", "B0")
    ptb0 = merged("PyTorch bf16", "B0")

    seeds = sorted(set(nat) | set(ext) | set(pt))
    rows = [
        "## MWMG, test BPB per seed",
        "",
        "| Stack | " + " | ".join(f"s{s}" for s in seeds) + " | mean ± sd |",
    ]
    rows.append("|---" * (len(seeds) + 2) + "|")
    for name, d in (
        ("BCIR native (MPK, wedge, GQA on GEM/StreamPack)", nat),
        ("BCIR MIXER-EXT", ext),
        ("PyTorch BF16", pt),
    ):
        cells = [f"{d[s][0]:.4f}" if s in d else "-" for s in seeds]
        rows.append(
            f"| {name} | " + " | ".join(cells) + f" | {ms([d[s][0] for s in seeds if s in d])} |"
        )
    rows += ["", "## Paired differences (same seed, same data order and init)", ""]
    rows += [
        "| Difference | seeds | per seed | mean ± sd | 95% interval |",
        "|---|---|---|---|---|",
    ]
    rows.append(diff_line("native - PyTorch BF16, MWMG", nat, pt))
    rows.append(diff_line("native - MIXER-EXT, MWMG", nat, ext))
    rows.append(diff_line("MIXER-EXT - PyTorch BF16, MWMG", ext, pt))
    rows.append(diff_line("native B0 (MIXER-EXT optimizer) - MIXER-EXT B0", natb0, extb0))
    rows.append(
        diff_line("native B0 (MIXER-EXT optimizer) - native B0 (old optimizer)", natb0, oldnatb0)
    )
    rows.append(diff_line("native B0 (MIXER-EXT optimizer) - PyTorch BF16 B0", natb0, ptb0))
    rows += [
        "",
        "## B0, test BPB per seed",
        "",
        "| Stack | s101 | s202 | s303 | mean ± sd |",
        "|---|---|---|---|---|",
    ]
    for name, d in (
        ("BCIR native, MIXER-EXT optimizer (this study)", natb0),
        ("BCIR native, old optimizer (2026-12-26)", oldnatb0),
        ("BCIR MIXER-EXT (2026-12-26)", extb0),
        ("PyTorch BF16 (2026-12-26)", ptb0),
    ):
        cells = [f"{d[s][0]:.4f}" if s in d else "-" for s in (101, 202, 303)]
        rows.append(
            f"| {name} | "
            + " | ".join(cells)
            + f" | {ms([d[s][0] for s in (101, 202, 303) if s in d])} |"
        )
    both = sorted(
        set(new.get(("BCIR MIXER-EXT", "MWMG"), {})) & set(old.get(("BCIR MIXER-EXT", "MWMG"), {}))
    )
    if both:
        rows += ["", "## Host check: MIXER-EXT MWMG trained on both hosts", ""]
        for s in both:
            n, o = new[("BCIR MIXER-EXT", "MWMG")][s][0], old[("BCIR MIXER-EXT", "MWMG")][s][0]
            rows.append(f"- s{s}: this host {n:.5f}, 2026-12-26 host {o:.5f} ({n - o:+.5f})")
    a.out.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
