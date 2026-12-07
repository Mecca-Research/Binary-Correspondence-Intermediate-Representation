"""Verification & C-twin parity tests for bcir.kbcir.arch_ops and runtime/c/bcir_arch_ops.c."""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from bcir.kbcir.arch_ops import (
    HIGGS4_GRID,
    HiggsLayerOption,
    StarGenome,
    allocate_higgs_bitwidths_dp,
    aoe_select_topk,
    evaluate_star_genome,
    fwht,
    higgs4_matvec,
    higgs4_quantize,
    laurel_fwd,
    linoss_im_scan,
    linoss_im_step,
    linoss_imex_step,
    lm2_step,
    lower_arch_genome,
    mta_head_mix,
    mta_score_conv_causal,
    mtp_verify_greedy,
    namm_evict_scores,
    sgg_group_scale,
    soup_blend,
    ssmax_scale_q,
    svdquant_higgs4_matvec,
    synthesize_star_pareto,
)
from bcir.toolchain import host_link_args

_ROOT = Path(__file__).resolve().parents[2]
_RUNTIME = _ROOT / "runtime" / "c"


def _compiler() -> str | None:
    for cand in ("cc", "clang", "gcc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def test_python_arch_ops_reference_identities():
    q = (1.0, -2.0, 0.5, 4.0)
    scaled = ssmax_scale_q(q, 1024, 0.43)
    assert abs(scaled[0] - 0.43 * math.log(1024.0)) < 1e-12
    assert abs(ssmax_scale_q(q, 1, 0.5)[0] - 0.5 * math.log(2.0)) < 1e-12

    # FWHT involution
    v = [math.sin((i + 1) * 0.9) for i in range(32)]
    rt = fwht(fwht(v))
    assert max(abs(a - b) for a, b in zip(v, rt)) < 1e-12

    # HIGGS-4 + SVDQuant outlier error reduction
    x_raw = [math.cos((c + 1) * 0.37) for c in range(32)]
    x_rot = fwht(x_raw)
    l1 = [8.0, -8.0, 8.0, -8.0]
    l2 = [1.0 if c == 3 else 0.05 * math.sin(c) for c in range(32)]
    w_res = [0.25 * math.sin((r * 32 + c + 1) * 0.61) for r in range(4) for c in range(32)]
    w_full = [w_res[r * 32 + c] + l1[r] * l2[c] for r in range(4) for c in range(32)]
    y_ref = [sum(w_full[r * 32 + c] * x_raw[c] for c in range(32)) for r in range(4)]

    pw, sw = higgs4_quantize(w_full, 4, 32, 32)
    y_h4 = higgs4_matvec(pw, sw, x_rot, 4, 32, 32)
    pr, sr = higgs4_quantize(w_res, 4, 32, 32)
    y_svd = svdquant_higgs4_matvec(pr, sr, l1, l2, x_raw, x_rot, 4, 32, 1, 32)

    err_h4 = sum((a - b) ** 2 for a, b in zip(y_h4, y_ref))
    err_svd = sum((a - b) ** 2 for a, b in zip(y_svd, y_ref))
    assert err_svd < err_h4 * 0.25

    # MTP greedy verification
    assert mtp_verify_greedy((10, 20, 30), (10, 99, 30, 40)) == (10, 99)
    assert mtp_verify_greedy((10, 20, 30), (10, 20, 30, 40)) == (10, 20, 30, 40)

    # Soup blend
    blended = soup_blend((1.0, 2.0), ((0.5, -0.5), (-1.0, 2.0)), (0.4, 0.6))
    assert abs(blended[0] - (1.0 + 0.2 - 0.6)) < 1e-12
    assert abs(blended[1] - (2.0 - 0.2 + 1.2)) < 1e-12


def test_higgs_linearity_theorem_dp_allocator():
    # Two layers: layer 0 has high Hessian sensitivity (alpha=10), layer 1 low (alpha=1)
    l0 = (
        HiggsLayerOption("L0_q4", bits_x10=45, param_units=10, weighted_mse=10.0 * 0.010),
        HiggsLayerOption("L0_mxfp6", bits_x10=62, param_units=10, weighted_mse=10.0 * 0.002),
        HiggsLayerOption("L0_q8", bits_x10=85, param_units=10, weighted_mse=10.0 * 0.0002),
    )
    l1 = (
        HiggsLayerOption("L1_q4", bits_x10=45, param_units=10, weighted_mse=1.0 * 0.010),
        HiggsLayerOption("L1_mxfp6", bits_x10=62, param_units=10, weighted_mse=1.0 * 0.002),
        HiggsLayerOption("L1_q8", bits_x10=85, param_units=10, weighted_mse=1.0 * 0.0002),
    )
    # Budget 6.5 bpw average -> DP must give L0 q8 (8.5) and L1 q4 (4.5) rather than uniform 6.2!
    alloc = allocate_higgs_bitwidths_dp((l0, l1), budget_avg_bits=6.5)
    assert [c.name for c in alloc.choices] == ["L0_q8", "L1_q4"]
    assert alloc.avg_bits <= 6.5 + 1e-9
    uniform_mse = l0[1].weighted_mse + l1[1].weighted_mse
    assert alloc.total_weighted_mse < uniform_mse


def test_star_evolutionary_synthesis_and_streampack_lowering():
    seeds = (
        StarGenome(
            n_layers=24,
            d_model=1024,
            n_experts=16,
            top_k=2,
            vocab_size=8192,
            mixer="gdn2",
            attention="mla_softmax",
            residual="standard",
            ffn="moe_coer",
            memory="none",
            head="single",
            quant="uper_q4",
            kv="fp16",
            optimizer="adabf16_sparse",
        ),
        StarGenome(
            n_layers=24,
            d_model=1024,
            n_experts=16,
            top_k=2,
            vocab_size=8192,
            mixer="hybrid_gdn2_linoss",
            attention="mla_ssmax_mta",
            residual="laurel_rw_lr",
            ffn="aoe",
            memory="lm2",
            head="mtp4",
            quant="svdquant_higgs4",
            kv="l3_cold_q4_namm",
            optimizer="adabf16_sparse_sgg",
        ),
    )
    front_a = synthesize_star_pareto(seeds, generations=6, population_size=12, seed=42)
    front_b = synthesize_star_pareto(seeds, generations=6, population_size=12, seed=42)
    assert front_a == front_b  # deterministic
    assert len(front_a) >= 2
    base_eval = evaluate_star_genome(seeds[0])
    assert front_a[0].proxy_quality_score > base_eval.proxy_quality_score

    # Lower top Pareto winner to canonical verified StreamPack
    plan = lower_arch_genome(front_a[0].genome)
    assert len(plan.encoded_bytes) > 64
    assert plan.digest == lower_arch_genome(front_a[0].genome).digest

    # Regression 1: exact HIGGS DP feasibility when cost_quantum > 1 does not divide option costs
    tight_opts = [[HiggsLayerOption("h45", 45, 1, 1.0)], [HiggsLayerOption("h45", 45, 1, 1.0)]]
    tight_alloc = allocate_higgs_bitwidths_dp(tight_opts, budget_avg_bits=4.5, cost_quantum=10)
    assert tight_alloc.total_bit_cost == 90
    assert abs(tight_alloc.avg_bits - 4.5) < 1e-9

    # Regression 2: STAR crossover with heterogeneous (n_experts, top_k) preserves top_k <= n_experts
    mixed_seeds = (StarGenome(4, 16, 1, 1, 32), StarGenome(4, 16, 16, 16, 32))
    mixed_front = synthesize_star_pareto(mixed_seeds, generations=1, population_size=12, seed=42)
    assert len(mixed_front) >= 1
    assert all(ev.genome.top_k <= ev.genome.n_experts for ev in mixed_front)

    # Regression 3: lower_arch_genome scales lowered work & realization score with model depth
    plan_shallow = lower_arch_genome(StarGenome(4, 64, 4, 2, 128))
    plan_deep = lower_arch_genome(StarGenome(24, 64, 4, 2, 128))
    assert plan_deep.module_hash != plan_shallow.module_hash
    assert plan_deep.realization.score > plan_shallow.realization.score


def test_c_twin_differential_parity():
    compiler = _compiler()
    if compiler is None:
        return
    with tempfile.TemporaryDirectory() as td:
        ext = ".dll" if os.name == "nt" else ".so"
        lib_path = Path(td) / f"libbcir_arch_ops{ext}"
        cmd = [
            compiler,
            "-std=c11",
            "-O2",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-shared",
            *([] if os.name == "nt" else ["-fPIC"]),
            "-I",
            str(_RUNTIME),
            str(_RUNTIME / "bcir_arch_ops.c"),
            "-lm",
            "-o",
            str(lib_path),
        ]
        build = subprocess.run(host_link_args(cmd), capture_output=True, text=True)
        assert build.returncode == 0, build.stderr
        lib = ctypes.CDLL(str(lib_path))

        # 1. Verify HIGGS4_GRID symbol parity
        c_grid = (ctypes.c_float * 16).in_dll(lib, "bcir_arch_higgs4_grid")
        for idx in range(16):
            assert abs(c_grid[idx] - HIGGS4_GRID[idx]) < 1e-6

        # 2. SSMax parity
        q_py = [1.0, -2.5, 0.75, 3.25]
        q_c = (ctypes.c_float * 4)(*q_py)
        out_c = (ctypes.c_float * 4)()
        lib.bcir_arch_ssmax_scale_q.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        assert lib.bcir_arch_ssmax_scale_q(q_c, 4, 2048, ctypes.c_float(0.43), out_c) == 0
        ref_ss = ssmax_scale_q(q_py, 2048, 0.43)
        assert max(abs(out_c[i] - ref_ss[i]) for i in range(4)) < 1e-5

        # 3. LAuReL forward parity
        x_py = [0.4, -0.7, 1.2, -0.3]
        fx_py = [-0.2, 0.5, -0.9, 0.6]
        a_py = [0.1, -0.2, 0.3, -0.1, -0.25, 0.15, -0.05, 0.35]
        b_py = [0.2, -0.1, -0.3, 0.4, 0.1, 0.2, -0.2, 0.3]
        tmp_c = (ctypes.c_float * 2)()
        y_c = (ctypes.c_float * 4)()
        lib.bcir_arch_laurel_fwd.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_laurel_fwd(
                (ctypes.c_float * 4)(*x_py),
                (ctypes.c_float * 4)(*fx_py),
                (ctypes.c_float * 8)(*a_py),
                (ctypes.c_float * 8)(*b_py),
                4,
                2,
                ctypes.c_float(0.9),
                ctypes.c_float(1.1),
                tmp_c,
                y_c,
            )
            == 0
        )
        ref_l = laurel_fwd(x_py, fx_py, a_py, b_py, 2, 0.9, 1.1)
        assert max(abs(y_c[i] - ref_l[i]) for i in range(4)) < 1e-5

        # 4. LinOSS-IM scan & IMEX step parity
        a_raw = [0.3, 0.9, -0.4, 1.2]
        bu_seq = [[math.sin((t * 4 + k + 1) * 0.5) for k in range(4)] for t in range(4)]
        bu_flat = [v for row in bu_seq for v in row]
        z_c = (ctypes.c_float * 16)()
        y_sc = (ctypes.c_float * 16)()
        lib.bcir_arch_linoss_im_scan.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_linoss_im_scan(
                (ctypes.c_float * 4)(*a_raw),
                (ctypes.c_float * 16)(*bu_flat),
                ctypes.c_float(0.5),
                4,
                4,
                z_c,
                y_sc,
            )
            == 0
        )
        zs_ref, ys_ref = linoss_im_scan(a_raw, bu_seq, 0.5)
        for t in range(4):
            for k in range(4):
                assert abs(z_c[t * 4 + k] - zs_ref[t][k]) < 1e-5
                assert abs(y_sc[t * 4 + k] - ys_ref[t][k]) < 1e-5

        z_ex = (ctypes.c_float * 4)(0.1, -0.2, 0.3, -0.4)
        y_ex = (ctypes.c_float * 4)(0.5, 0.6, -0.7, 0.8)
        lib.bcir_arch_linoss_imex_step.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_linoss_imex_step(
                (ctypes.c_float * 4)(*a_raw),
                (ctypes.c_float * 4)(*bu_seq[0]),
                ctypes.c_float(0.25),
                4,
                z_ex,
                y_ex,
            )
            == 0
        )
        z_ex_ref, y_ex_ref = linoss_imex_step(
            a_raw, bu_seq[0], 0.25, (0.1, -0.2, 0.3, -0.4), (0.5, 0.6, -0.7, 0.8)
        )
        assert max(abs(z_ex[k] - z_ex_ref[k]) for k in range(4)) < 1e-5
        assert max(abs(y_ex[k] - y_ex_ref[k]) for k in range(4)) < 1e-5

        # 5. MTA causal conv + head mix + AoE + LM2 + HIGGS4 + NAMM + SGG parity
        sc_in = [(i + 1) * 0.1 for i in range(16)]
        ker = [0.2, 0.5, 0.3, 0.1, 0.4, 0.1]
        sc_out_c = (ctypes.c_float * 16)()
        lib.bcir_arch_mta_score_conv_causal.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_mta_score_conv_causal(
                (ctypes.c_float * 16)(*sc_in), 4, 4, (ctypes.c_float * 6)(*ker), 2, 3, sc_out_c
            )
            == 0
        )
        ref_mta = mta_score_conv_causal(sc_in, 4, 4, ker, 2, 3)
        assert max(abs(sc_out_c[i] - ref_mta[i]) for i in range(16)) < 1e-5

        p_in = [0.2, 0.8, 0.5, 0.5, 0.1, 0.9, 0.3, 0.7]
        mw = [0.7, 0.3, 0.4, 0.6, 0.8, 0.2, 0.1, 0.9]
        p_out_c = (ctypes.c_float * 8)()
        lib.bcir_arch_mta_head_mix.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_mta_head_mix(
                (ctypes.c_float * 8)(*p_in), 4, 2, (ctypes.c_float * 8)(*mw), 2, p_out_c
            )
            == 0
        )
        ref_hm = mta_head_mix(p_in, 4, 2, mw, 2)
        assert max(abs(p_out_c[i] - ref_hm[i]) for i in range(8)) < 1e-5

        # AoE parity
        w_down = [math.sin((i + 1) * 0.41) for i in range(3 * 2 * 4)]
        cache_c = (ctypes.c_float * 6)()
        idx_c = (ctypes.c_uint32 * 2)()
        wt_c = (ctypes.c_float * 2)()
        norms_c = (ctypes.c_float * 3)()
        lib.bcir_arch_aoe_select_topk.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_aoe_select_topk(
                (ctypes.c_float * 4)(*x_py),
                (ctypes.c_float * 24)(*w_down),
                4,
                3,
                2,
                2,
                cache_c,
                idx_c,
                wt_c,
                norms_c,
            )
            == 0
        )
        idx_r, wt_r, norms_r, _ = aoe_select_topk(x_py, w_down, 3, 2, 2)
        assert (idx_c[0], idx_c[1]) == idx_r
        assert max(abs(wt_c[i] - wt_r[i]) for i in range(2)) < 1e-5
        assert max(abs(norms_c[i] - norms_r[i]) for i in range(3)) < 1e-5

        # LM2 parity
        mem_init = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        mem_c = (ctypes.c_float * 8)(*mem_init)
        wo = [0.5] * 4
        wi = [0.9] * 4
        wf = [0.7] * 4
        sc_lm2 = (ctypes.c_float * 2)()
        en_c = (ctypes.c_float * 4)()
        lib.bcir_arch_lm2_step.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_lm2_step(
                (ctypes.c_float * 4)(*x_py),
                mem_c,
                (ctypes.c_float * 4)(*wo),
                (ctypes.c_float * 4)(*wi),
                (ctypes.c_float * 4)(*wf),
                2,
                4,
                sc_lm2,
                en_c,
            )
            == 0
        )
        en_r, mem_r = lm2_step(x_py, mem_init, wo, wi, wf, 2)
        assert max(abs(en_c[i] - en_r[i]) for i in range(4)) < 1e-5
        assert max(abs(mem_c[i] - mem_r[i]) for i in range(8)) < 1e-5

        # HIGGS-4 quantize + matvec parity
        w_py = [math.sin((i + 1) * 0.73) for i in range(2 * 32)]
        xr_py = list(fwht([math.cos((i + 1) * 0.29) for i in range(32)]))
        pk_c = (ctypes.c_uint8 * 32)()
        sc_c = (ctypes.c_float * 2)()
        scr_c = (ctypes.c_float * 32)()
        y_h_c = (ctypes.c_float * 2)()
        lib.bcir_arch_higgs4_quantize.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.bcir_arch_higgs4_matvec.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_higgs4_quantize(
                (ctypes.c_float * 64)(*w_py), 2, 32, 32, pk_c, sc_c, scr_c
            )
            == 0
        )
        assert (
            lib.bcir_arch_higgs4_matvec(pk_c, sc_c, (ctypes.c_float * 32)(*xr_py), 2, 32, 32, y_h_c)
            == 0
        )
        pk_r, sc_r = higgs4_quantize(w_py, 2, 32, 32)
        y_h_r = higgs4_matvec(pk_r, sc_r, xr_py, 2, 32, 32)
        assert bytes(pk_c) == pk_r
        assert max(abs(y_h_c[i] - y_h_r[i]) for i in range(2)) < 1e-5

        # NAMM + SGG parity
        hist = [0.02] * 8 + [0.55] * 8
        mw1 = [1.0, 0.5, 0.2, 0.1, 0.5, 1.0, 0.2, 0.1]
        mb1 = [-0.2, -0.2]
        mw2 = [1.0, 1.0]
        feat_c = (ctypes.c_float * 4)()
        hid_c = (ctypes.c_float * 2)()
        namm_c = (ctypes.c_float * 2)()
        lib.bcir_arch_namm_evict_scores.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_namm_evict_scores(
                (ctypes.c_float * 16)(*hist),
                2,
                8,
                3,
                ctypes.c_float(0.9),
                (ctypes.c_float * 8)(*mw1),
                (ctypes.c_float * 2)(*mb1),
                (ctypes.c_float * 2)(*mw2),
                ctypes.c_float(-0.1),
                2,
                feat_c,
                hid_c,
                namm_c,
            )
            == 0
        )
        namm_r = namm_evict_scores(hist, 2, 8, 3, 0.9, mw1, mb1, mw2, -0.1, 2)
        assert max(abs(namm_c[i] - namm_r[i]) for i in range(2)) < 1e-5

        mom = [-5.0, -4.8, -5.2, 0.01, -0.02, 0.02, 5.1, 4.9, 5.2]
        cidx_c = (ctypes.c_uint8 * 9)()
        cent_c = (ctypes.c_float * 3)()
        sgg_sc_c = (ctypes.c_float * 3)(1.0, 1.0, 1.0)
        lib.bcir_arch_sgg_group_scale.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        assert (
            lib.bcir_arch_sgg_group_scale(
                (ctypes.c_float * 9)(*mom),
                9,
                3,
                ctypes.c_float(1.0),
                ctypes.c_float(0.5),
                cidx_c,
                cent_c,
                sgg_sc_c,
            )
            == 0
        )
        cidx_r, cent_r, sgg_sc_r = sgg_group_scale(mom, 3, 1.0, 0.5, (1.0, 1.0, 1.0))
        assert tuple(cidx_c) == cidx_r
        assert max(abs(cent_c[i] - cent_r[i]) for i in range(3)) < 1e-5
        assert max(abs(sgg_sc_c[i] - sgg_sc_r[i]) for i in range(3)) < 1e-5

        # Also verify LinOSS-IM single step matches scan directly
        z1, y1 = linoss_im_step(a_raw, bu_seq[0], 0.5, (0.0,) * 4, (0.0,) * 4)
        assert max(abs(z1[k] - zs_ref[0][k]) for k in range(4)) < 1e-12
        assert max(abs(y1[k] - ys_ref[0][k]) for k in range(4)) < 1e-12
