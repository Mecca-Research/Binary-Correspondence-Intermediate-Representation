"""Per-kernel ceiling breakdown.

1. BCIR native B0 (job clock, exact per-job nanoseconds): time, FLOPs, achieved GFLOP/s, % of the
   peak of the unit the job runs on (AMX BF16 for GEMMs and attention products, AVX-512 FP32 otherwise).
2. Sampled stacks (sampler.so): CPU-time share per kernel family, scaled to the median step time.

    python3 analyze_kernels.py > kernels.json
"""

from __future__ import annotations

import json
import os
import re
import statistics as st
import sys
from pathlib import Path

WORK = os.environ.get("BCIR_VS_PT_WORK", "/tmp/bcir_vs_pytorch")  # data/, lib/, runs/, results/

R = Path(WORK + "/runs")
B, T, D, H, KH, V, FF = 8, 512, 256, 4, 2, 8192, 704
N = B * T
DH = D // H
TRI = T * (T + 1) // 2
PEAK = {"amx": 12885.6, "avx512": 895.7, "fp64_scalar": 52.1}

GF = {  # forward GFLOP per job of the kind (all layers summed by the caller)
    "qkv.fwd": 2 * N * D * (D + 2 * KH * DH),
    "o.fwd": 2 * N * D * D,
    "gateup.fwd": 2 * N * D * 2 * FF,
    "down.fwd": 2 * N * FF * D,
    "head.fwd": 2 * N * D * V,
    "qkv.vjp": 4 * N * D * (D + 2 * KH * DH),
    "o.vjp": 4 * N * D * D,
    "gateup.vjp": 4 * N * D * 2 * FF,
    "down.vjp": 4 * N * FF * D,
    "head.vjp": 4 * N * D * V,
    "attention": 4 * B * H * TRI * DH,
    "attention.vjp": 8 * B * H * TRI * DH,
    "loss": 4 * N * V,
    "silu_mul.panels": 4 * N * FF,
    "swiglu.vjp.panels": 8 * N * FF,
}
UNIT = {k: "amx" for k in GF if k.endswith((".fwd", ".vjp")) or k.startswith("attention")}
UNIT["loss"] = "avx512"


def native():
    d = json.load(open(R / "native_profile/NATIVE_B0_s101_lr0.002.jobclock.json"))
    runs = d["runs"][2:]
    acc: dict = {}
    for j in d["jobs"]:
        k = str(j["dispatch_kind"] or "CHECK")
        acc.setdefault(k, []).append(st.median(r["ns"][j["first_record"]] for r in runs))
    total = sum(sum(v) for v in acc.values())
    rows = []
    for k, v in sorted(acc.items(), key=lambda kv: -sum(kv[1])):
        ns = sum(v)
        row = {"kind": k, "jobs": len(v), "ms": round(ns / 1e6, 2), "share": round(ns / total, 4)}
        if k in GF:
            jobs = 1 if k.startswith(("head", "loss")) else 6
            f = GF[k] * jobs
            g = f / ns
            row |= {
                "gflop": round(f / 1e9, 2),
                "gflops": round(g, 1),
                "unit": UNIT.get(k, "avx512"),
                "pct_of_unit_peak": round(100 * g / PEAK[UNIT.get(k, "avx512")], 2),
            }
        rows.append(row)
    gemm = [
        r
        for r in rows
        if r["kind"].endswith((".fwd", ".vjp"))
        and "gflop" in r
        and not r["kind"].startswith("attention")
    ]
    gf = sum(r["gflop"] for r in gemm)
    gms = sum(r["ms"] for r in gemm)
    return {
        "step_ms_sum_of_jobs": round(total / 1e6, 1),
        "wall_ms_median": round(st.median(r["wall_ms"] for r in runs), 1),
        "rows": rows,
        "gemm_total": {
            "gflop": round(gf, 1),
            "ms": round(gms, 1),
            "gflops": round(gf / gms * 1000 / 1000, 1) if gms else None,
        },
    }


FAMILIES = [
    ("onednn_jit_kernels_amx", r"\[jit|\[unmapped\]"),
    ("amx_gemm_tiles", r"bf16_amx_blocks|bf16_amx\b|brg_matmul|gemm_bf16bf16f32_kernel.*amx"),
    ("fp32_to_bf16_packing", r"bfne_pack|reduced_float_copy|direct_copy|copy_kernel|to_bf16|cvt"),
    ("fp32_gemm_avx512", r"sgemm|xdgemv|dgemm|gemm_kernel"),
    ("attention", r"att16|att512|flash_attention|attention"),
    ("softmax_loss_exp", r"ce_worker|log_softmax|expf64|Sleef_exp|exp_reduce|\(libm|softmax"),
    ("mpk_recurrence", r"mpk_"),
    ("wedge", r"wedge_"),
    (
        "elementwise_norm",
        r"rms|silu|swiglu|mul_kernel|add_kernel|pow_tensor|VectorizedLoop|vectorized_loop|ew_task|scan_range|add_worker|sum_kernel|div_",
    ),
    ("optimizer", r"opt_|adam"),
    (
        "threading_runtime",
        r"libgomp|sched_yield|pool_tasks|pool_dispatch|munmap|libc\.so|python3|invoke_parallel|parallel_for|serial_for_each|Indexer",
    ),
]


def fam_of(name: str) -> str:
    for f, rx in FAMILIES:
        if re.search(rx, name):
            return f
    return "other"


def sampled(prefix: str, step_ms: float | None):
    d = json.load(open(prefix + ".sym.json"))
    acc: dict = {}
    for f in d["functions"]:
        acc[fam_of(f["name"])] = acc.get(fam_of(f["name"]), 0) + f["share"]
    rest = 1 - sum(acc.values())
    acc["other"] = acc.get("other", 0) + max(0.0, rest)
    out = {k: round(v, 4) for k, v in sorted(acc.items(), key=lambda kv: -kv[1])}
    return {
        "cpu_share": out,
        "samples": d["samples"],
        "ms_per_step_by_family": {k: round(v * step_ms, 1) for k, v in out.items()}
        if step_ms
        else None,
    }


def main():
    res = {"native_B0_jobclock": native()}
    tim = json.load(open(R / "timing_summary.json")) if (R / "timing_summary.json").exists() else {}

    def ms(name):
        return tim.get(name, {}).get("step_ms_median")

    for tag, pre, nm in (
        ("ext_MWMG", "ext_mwmg_base.17773", "BCIR MIXER-EXT MWMG (AMX)"),
        ("ext_B0", "ext_b0_base.18113", "BCIR MIXER-EXT B0 (AMX)"),
        ("pt_B0_bf16", "pt_B0_bf16.18123", "PyTorch B0 bf16 autocast (oneDNN AMX)"),
        ("pt_B0_fp32", "pt_B0_fp32.18141", "PyTorch B0 fp32 (MKL)"),
        ("pt_MWMG_bf16", "pt_MWMG_bf16.18158", "PyTorch MWMG bf16 autocast"),
    ):
        res[tag] = sampled(str(R / "prof" / pre), ms(nm))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
