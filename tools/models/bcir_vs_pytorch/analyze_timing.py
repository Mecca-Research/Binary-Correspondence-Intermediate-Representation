"""Timing study summary: per stack, median step time over 3 rounds (spread), tok/s, achieved TFLOP/s and
share of the host's measured AMX BF16 and AVX-512 FP32 peaks, from flops.py's work model.

    python3 analyze_timing.py $BCIR_VS_PT_WORK/runs/timing > timing_summary.json
"""

from __future__ import annotations

import glob
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import flops  # noqa: E402

PEAK = {
    "amx_bf16": 12885.6,
    "avx512_fp32": 895.7,
    "avx512_fp64": 449.4,
    "scalar_fp64": 52.1,
}  # GFLOP/s, 4 vCPU, measured
TOK = 8 * 512


def step_ms(path: str) -> float | None:
    d = json.load(open(path))
    for k in ("median_ms", "step_ms_median"):
        if k in d:
            return float(d[k])
    return None


def main():
    root = Path(sys.argv[1])
    work = {
        o["model"]: o["train_flop_per_step"]
        for o in [
            flops.summary("B0", ["gqa"] * 6, 704, 0),
            flops.summary("MWMG", ["mpk", "wedge", "mpk", "gqa", "mpk", "wedge"], 624, 0),
        ]
    }
    pats = {
        "BCIR native B0 (GEM/StreamPack, AMX)": ("NATIVE_B0_s101_lr0.002.json", "B0"),
        "BCIR native B0, MIXER-EXT optimizer (AMX)": ("NATIVE_B0_s101_lr0.002_mixeropt.json", "B0"),
        "BCIR MIXER-EXT B0 (AMX)": ("ext_b0.json", "B0"),
        "PyTorch B0 fp32 (MKL)": ("PTfp32_B0_s101_lr0.002.json", "B0"),
        "PyTorch B0 bf16 autocast (oneDNN AMX)": ("PTbf16_B0_s101_lr0.002.json", "B0"),
        "BCIR native MWMG (GEM/StreamPack, AMX)": ("NATIVE_MWMG_s101_lr0.002.json", "MWMG"),
        "BCIR MIXER-EXT MWMG (AMX)": ("ext_mwmg.json", "MWMG"),
        "BCIR MIXER-EXT MWMG, -march=graniterapids": ("ext_mwmg_march.json", "MWMG"),
        "PyTorch MWMG fp32": ("PTfp32_MWMG_s101_lr0.002.json", "MWMG"),
        "PyTorch MWMG bf16 autocast": ("PTbf16_MWMG_s101_lr0.002.json", "MWMG"),
        "PyTorch MWMG bf16, FP32 recurrences": ("PTbf16_r32_MWMG_s101_lr0.002.json", "MWMG"),
    }
    out = {}
    for name, (fn, model) in pats.items():
        vals = [step_ms(p) for p in sorted(glob.glob(str(root / "r*" / fn)))]
        vals = [v for v in vals if v]
        if not vals:
            continue
        med = st.median(vals)
        fl = work[model]
        tflops = fl / (med / 1000) / 1e12
        out[name] = {
            "model": model,
            "rounds": len(vals),
            "step_ms_per_round": [round(v, 1) for v in vals],
            "step_ms_median": round(med, 1),
            "spread_pct": round(100 * (max(vals) - min(vals)) / med, 1),
            "tok_s": round(TOK / (med / 1000)),
            "achieved_tflops": round(tflops, 3),
            "pct_of_amx_bf16_peak": round(100 * tflops * 1000 / PEAK["amx_bf16"], 2),
            "pct_of_avx512_fp32_peak": round(100 * tflops * 1000 / PEAK["avx512_fp32"], 1),
            "lower_bound_ms_at_amx_peak": round(fl / (PEAK["amx_bf16"] * 1e9) * 1000, 2),
        }
    probe = [l for l in open(root / "probe.log").read().splitlines() if "probe_gflops" in l]
    pg = [float(l.split("=")[1]) for l in probe]
    out["_neighbour_probe_1thread_fma_gflops"] = {
        "min": min(pg),
        "median": st.median(pg),
        "max": max(pg),
        "n": len(pg),
    }
    out["_work_gflop_per_step"] = {k: round(v / 1e9, 1) for k, v in work.items()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
