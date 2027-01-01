# BCIR Haswell-EP v4 Microarchitectural, Tropical Semiring & NDT-MEM Optimization Report: `KERN_20` v4 (96.6% Peak), Port-5-Free Estrin `exp2`, Exact 0-Bit Tropical `KERN_16` v4, `KERN_21` `Q8_0` KV Decode & `KERN_22` NDT-MEM Strip LMH+CE

- **Date:** 2027-01-01
- **Host Hardware:** 2-core Intel Xeon Haswell-EP @ `2.30 GHz` (`AVX2`, `FMA3`, `F16C`, `POPCNT`, `PCLMULQDQ`; no `AVX-512`, no `AMX`; `32 KiB` L1d / `256 KiB` L2 per core, `45 MiB` shared L3; `147.2 GFLOP/s` FP32 FMA 2T peak / `73.6 GFLOP/s` 1T peak; `32`-entry 2 MiB L1 DTLB = `64 MiB` reach), `7.8 GiB` RAM, Ubuntu 24.04 Linux x86-64 KVM VM.
- **External Intel-Optimized Baselines (ONNX Runtime & OpenVINO Dropped after v3 `4.22×–8.68×` Margins — Same-Session Controls):**
  - **Track 3 (Direct C/C++ Microkernel Roofline):** Standalone **Intel oneMKL `2026.0.3`** (`cblas_sgemm`, `cblas_sgemv`, VML `vmsExp`) and **oneDNN `3.15.0`** (`dnnl::matmul`, `dnnl::softmax_forward`/`backward`, `dnnl::graph` fused SDPA).
  - **Track 2 (Zero-Python Pure C/C++ Cached 4K Decode):** Pure C/C++ binaries running the exact v4-trained `B0_GQA` L1 checkpoint (`6,450,432` untied params): **`llama.cpp` / `ggml v1.2.0`** (`AVX2+FMA+F16C`, `FP32` & `F16C`) alongside BCIR custom mixers (`MWMG_Hybrid`, `Triad_GW_UniSLM` with UC-8b 156-D features, `WG11_gNorm_t1`).
  - **Track 1 (Training & Recurrence):** **JAX `0.12.2`** (`jax.jit` + `jax.lax.scan` OpenXLA CPU, `jax_enable_x64=True` for exact FP64 Markov MPK parity).
- **Production BCIR Runtime Changes in This PR:**
  - [`runtime/c/bcir_tensor.c`](../../runtime/c/bcir_tensor.c):
    - Separated `p->pending` and `p->next` onto distinct `128 B` cache lines (`BCIR_POOL_LINE`) to eliminate cross-core atomic false sharing on Haswell-EP's adjacent-line prefetcher, and guarded `p->next` `lock xadd` with `if (head)` and `blocks[]` with `if (head < p->tasks)` while preserving all 11 `tools/testing/faults/pool-affinity.json` (`PA1..PA11`) anchors verbatim (`372.5 ns` 2T lock-free barrier, down from `485.2 ns` in PR #886 v3).
  - [`runtime/c/bcir_asm_avx2.h`](../../runtime/c/bcir_asm_avx2.h) and [`runtime/c/bcir_asm_avx2.c`](../../runtime/c/bcir_asm_avx2.c):
    - Normative Haswell-EP kernel registry extended append-only to **`23` kernels (`KERN_0 .. KERN_22`)**: `BCIR_ASM_KERN_GQA_HM_Q8_DECODE = 21` and `BCIR_ASM_KERN_LMH_CE_STRIP = 22`.
    - Zero-heap `bcir_asm_thp_nohuge()` (`madvise(MADV_NOHUGEPAGE)` on Linux) paired with `bcir_asm_thp_advise()` so training arenas restrict 2 MiB THP strictly to Haswell's `<= 64 MiB` hot L1-DTLB band and prevent `khugepaged` compaction stalls on cold saved-activation tapes.
    - **`KERN_0` & `KERN_20` v4 (`asm_micro_6x16_*`, `asm_pack_a_block`, `prepack_mm_dispatch`):** `2×` K-unrolled disp8-biased (`ap+128`, `bp+128`) LSD-resident (`45` uops) `6×16` inline-ASM microkernel, 8-column AVX2 `asm_pack_a_block`, and N-split dispatch when `m < n` with M-split cap `ceil(m/96)` so short NDT-MEM strips never re-stream weights (`142.24 GFLOP/s` = `96.6%` hardware peak on `L1_FFN_NT`, `0-ULP` vs `KERN_0`, `0` `1T!=2T` diffs).
    - **Port-5-Free Magic-Bias Estrin `bcir_exp2_256_neg`:** Replaces `vroundps`/`vcvttps2dq` Port-5 transitions with `+12582912.0f` rounding bias and a balanced Estrin degree-5 minimax tree (`1.60 ULP`, `-86.5f` subnormal flush; superseded `bcir_exp256_neg` removed).
    - **`KERN_13` v4 (`bcir_asm_avx2_ce_loss_sum_scaled_pool`):** In-place safe (`target_val` captured before overwrite), `2×8` interleaved Estrin `exp2`, `(row - mx) * LOG2E` large-offset cancellation (`1.71×–1.84×` vs oneDNN, `6.55×–7.32×` vs MKL VML, `0.00e+00` error at `+1e20` logit offset).
    - **`KERN_14` v4 (`mpk_scan_fwd/bwd_pool`):** Exact FP64 Tropical `(max,+)` `log(za)` bypass (`gap >= 42.0` -> `za == 1.0` to 0 ULP for `S <= 64`) while preserving representable posterior tails down to FP64 underflow (`-750.0`) across Markov transitions, plus zero-gain/weight slot skips.
    - **`KERN_16` v4 (`flash_gqa_{fwd,bwd}_avx2`):** Per-KV-head single-pass pre-packed `K`-slab (`128 KiB`), descending diagonal-first `j0`, Higham rounding-certified FP64 4-corner Tropical `(max,+)` exact 0-bit block pruning (`(u_blk - ref) + 2e-7*(|u_blk| + |ref|) <= -86.6`, NaN/Inf safe), L2-resident `24 KiB` Q/dO backward slabs (`BCIR_FLASH_QSLAB_FLOATS = 6144u`, `96` rows at `dh=64`), lazy K/V packing, pre-`dO@V^T` all-zero `P` tile skip, and atomic pruning telemetry (`bcir_asm_avx2_flash_gqa_prune_stats`).
    - **`KERN_17` v4 (`q15_topk`):** Exact `0-bit` monotonic partial-sum early-exit every 64 elements (`1.56×` vs MKL FP32 at `dim=256`, exact `int64`).
    - **`KERN_8` v4, `KERN_18` v4 & `KERN_19` v4:** Fused memory-source `vcvtph2ps` in `KERN_8`, zero-weight `V` skips, and pre-computed `abs(x_q)` outside row loops (`q8_fill_abs`) + `2×` block unroll + prefetch in `KERN_19`.
    - **`KERN_21` (`bcir_asm_avx2_q8_kv_pack_row`, `bcir_asm_avx2_gqa_headmajor_q8_decode_pool`):** Head-major symmetric block-32 `Q8_0` KV-cache (`vpmaddubsw+vpmaddwd` `Q·K` + Port-1 `vpmovsxbd+vcvtdq2ps` `P·V` + portable C11 fallback; `177.1 µs` vs `201.3 µs` F16C at `1.125 MiB` vs `2.00 MiB`/layer).
    - **`KERN_22` (`bcir_asm_avx2_lmh_ce_strip_pool`):** NDT-MEM L3-pinned chunked `LM_Head + in-place CE + dH + dW + ||dW||_2^2` (`6.0 MiB` vs `64–256 MiB` monolithic, `0/0/0/0` `1T==2T`).
  - [`runtime/c/test_asm_avx2.c`](../../runtime/c/test_asm_avx2.c) and [`tools/c/sections/asm_avx2.sh`](../../tools/c/sections/asm_avx2.sh): Full verification of `KERN_0 .. KERN_22`, `thp_nohuge`, `KERN_13` v4 in-place/scaled/`+1e6f` cancellation, `KERN_14` v4 sharp-Tropical FD gradcheck + 2-step `exp(-43)` posterior-tail preservation regression, `KERN_16` v4 Tropical pruning trigger + FP64 parity + ragged `T=300` + `dh=16` catastrophic-cancellation pruning-refusal regression, `KERN_17` v4 `DIM=257` early-exit, `KERN_21` Q8 KV decode, and `KERN_22` strip LMH+CE (`0-bit 1T == 2T`).
- **Companion Study Archive & Checkpoints:**
  - Modular-AI PR #298 (`https://github.com/Mecca-Research/Modular-AI/pull/298`, commit `806c92227f1fe4529fc05f1da5cb5bd87373c9c5`)
  - Study folder: `BCIR Model Training/bcir-haswell-v4-vs-intel-stacks-study/` (`26` files + `MANIFEST.json` SHA-256 `47cfbb20dc04e62e913d9067f2321f0a7e9f535b53a11b4e7b340c5dcd1e5223`, self-verify `bad = 0`)
  - Binary checkpoints: `BCIR Model Training/checkpoints-2027-01/haswell-v4-2027-01-01/` (`8` v4 `.amixckpt` files + `CHECKPOINTS_MANIFEST.json` SHA-256 `98a8d1965820f0534a5eabb9dc4001f356ec5bf3d2a61b619ccb8dd8dcfd0707`, self-verify `bad = 0`)

---

## 1. Executive Summary

Building on PR #886 (Haswell-EP v3), the v4 sprint targeted the four tightest remaining battles against **oneDNN 3.15.0**, **oneMKL 2026.0.3**, **`llama.cpp` / `ggml v1.2.0`**, and **JAX 0.12.2 (OpenXLA CPU)**: (1) closing `KERN_20` SGEMM toward Haswell's `147.2 GFLOP/s` FMA ceiling, (2) eliminating Port-5 stalls in `exp2` (`KERN_13` / `KERN_16` / `KERN_8` / `KERN_18`) and backward L2 thrashing in `KERN_16` while adding exact 0-bit Tropical `(max,+)` block pruning, (3) introducing block-32 `Q8_0` KV-cache decode (`KERN_21`) for further L3 bandwidth compression, and (4) fixing PR #886's `PR869` memory-hierarchy leaks (`+94 MiB` full prepack, `64–256 MiB` monolithic logit buffers, and `5–6 s` whole-arena THP compaction) via `KERN_22` NDT-MEM strip execution, a 1-layer L3 prepack ring, and selective `<= 64 MiB` hot-band THP.

| Optimization Target | PR #886 (v3) Standing | **Measured Haswell-EP v4 Result `[measured]`** | Verification / Caveat |
|---|---|---|---|
| **Track 3 `KERN_20` v4 SGEMM** | `121.7 GF` (`82.7%` peak, `1.071×` oneDNN) | **`142.24 GF` (`96.6%` peak!) on `L1_FFN_NT` (`1.094×` oneDNN, `1.51×` MKL); `134.85 GF` (`91.6%`) on `PR869_FFN_NT` (`1.054×` oneDNN)** | `0-ULP` vs `KERN_0`, `0` `1T!=2T` diffs (MKL `29,828` on `L1_LMH_NT`) |
| **Track 3 `KERN_13` v4 Softmax CE** | `1.31×–1.35×` oneDNN (`3.15×–3.33×` MKL) | **`1.71×` (`L1`, `5.626 ms`) and `1.84×` (`PR869`, `23.062 ms`) vs oneDNN; `6.55×–7.32×` vs MKL VML** | Port-5-free magic-bias Estrin `exp2`, `0/0` `1T==2T`, `offset_1e20=0.0` |
| **Track 3 `KERN_16` v4 Flash GQA** | `1.32×–1.55×` Graph Fwd (`1.94×–2.04×` Prim Tot) | **Dense: `1.65×` (`L1`) / `1.70×` (`PR869`) vs oneDNN Graph Fwd; `2.04×–2.38×` vs Prim Tot; Clustered (`67.56%` Tropical pruned): `3.46×` Graph / `4.74×` Prim / `193.5×` MKL** | `0 B` heap vs `256 MiB`, `0/0/0/0` `1T==2T`; real `R0` live training prunes `0.23%–1.06%` Fwd / `1.26%–3.42%` Bwd |
| **Track 3 `KERN_21` `Q8_0` 4K KV Decode** | — (new in v4) | **`177.1 µs` (`1.14×` faster than `KERN_8` F16C `201.3 µs`, `12.49×` vs scalar) at `1.125 MiB`/L vs `2.00 MiB` F16C / `4.00 MiB` FP32** | `vpmaddubsw+vpmaddwd` `Q·K` + Port-1 `P·V`, `0` `1T!=2T` diffs |
| **Track 3 `KERN_22` NDT-MEM `Strip384`** | — (new in v4) | **`L1`: `116.97 ms` (`1.03×` vs BCIR Mono, `1.04×` vs oneDNN, `1.25×` vs MKL) with `6.0` vs `64–128 MiB` buffer (`10.7×–21.3×` smaller)** | `0/0/0/0` `1T==2T` on `dH`, `dW`, `||dW||^2`, `loss` |
| **Track 2 Pure C/C++ 4K Decode (`B0_GQA`)** | `968.1 tok/s` (`q8_kv32`), `595.6` @ 4K (`q8_kv16`) | **`q8_kv8` (`KERN_21`): `1,214.4 tok/s` 4K mean (`772.4` @ `ctx=4096`), `6.8 MiB` KV, `31.4 MiB` RSS — `2.20×` vs same-session `ggml` F16C (`552.3`, `39.0 MiB`), `2.83×` vs `ggml` FP32 (`429.3`, `63.3 MiB`)** | `0` `1T==2T`, real `dev` `ΔPPL = +0.01%`; `f16 = 1,045.2 tok/s` (`1.89×` `ggml` F16C, both L3-resident, `100%` top-1) |
| **Track 2 Custom Mixers (`q8_kv8`)** | `1,643.0` (`MWMG`), `1,399.4` (`Triad`) | **`Triad_GW_UniSLM`: `2,133.4 tok/s` (`1,590.1` @ 4K, `2.3 MiB` KV); `MWMG_Hybrid`: `2,024.6 tok/s`; `WG11_gNorm_t1`: `1,799.2 tok/s`** | All `31.4 MiB` RSS (100% L3), `0` `1T==2T`, `ΔPPL = -0.02%..+0.00%` |
| **Track 1A Training vs JAX `0.12.2`** | `L1 B0`: `2,490` tok/s; `PR869 B0`: `1,107` tok/s, `1,251 MiB`, `6.57 s` init | **`1.62×–2.85×` steady vs same-session JAX across all 9 configs at `2.63×–4.29×` lower RSS; `L1 B0`: `2,884 tok/s` (`+15.8%`); `PR869 B0`: `1,280 tok/s` (`+15.6%`), `932 MiB` (`-319 MiB`), `0.56 s` init (`10.9×` faster)** | `5/5` parity (`BT=512`, `strip=384`) `<= 9.51e-7`, `0/0/0` `1T==2T` |

---

## 2. Track 3: Direct C/C++ Microkernel Roofline (`KERN_0 .. KERN_22`) `[measured]`

All Track 3 benchmarks ran inside a single zero-Python C/C++ harness (`bench_track3_v4`) linking `runtime/c/{bcir_tensor.c, bcir_decoder_train.c, bcir_asm_avx2.c}` directly against standalone Intel oneMKL `2026.0.3` and oneDNN `3.15.0`.

### 2.1 `KERN_20` v4 Prepacked SGEMM (`2×` K-Unrolled Disp8 LSD Microkernel + 8-Col AVX2 A-Pack)

| Shape (`ta, tb, M, N, K`) | PR #886 v3 Prepack (GF) | **`KERN_20` v4 Prepack (ms / GF / %Peak)** | oneDNN `3.15.0` (ms / GF) | oneMKL `2026.0.3` (ms / GF) | **v4 vs oneDNN** | `1T!=2T` (BCIR / MKL) |
|---|---:|---:|---:|---:|---:|---|
| `L1_QKV_NT` (`2048×256×256`) | `120.26` | **`2.031` / `132.15` (`89.8%`)** | `1.881` / `142.68` | `1.950` / `137.68` | `0.926×` | `0` / `0` |
| `L1_FFN_NT` (`2048×704×256`) | `121.75` | **`5.190` / `142.24` (`96.6%`)** | `5.678` / `130.01` | `7.824` / `94.35` | **`1.094×`** | `0` / `0` |
| `L1_LMH_NT` (`2048×4096×256`) | `116.51` | **`32.637` / `131.60` (`89.4%`)** | `33.246` / `129.19` | `31.363` / `136.94` | **`1.019×`** | `0` / **`29,828`** |
| `L1_dFFN_TN` (`704×256×2048`) | `100.59` | **`5.752` / `128.34` (`87.2%`)** | `5.896` / `125.20` | `5.668` / `130.24` | **`1.025×`** | `0` / `0` |
| `PR869_FFN_NT` (`4096×1024×384`) | `120.83` | **`23.888` / `134.85` (`91.6%`)** | `25.188` / `127.89` | `22.655` / `142.19` | **`1.054×`** | `0` / `0` |

### 2.2 `KERN_16` v4 Flash GQA (L2 `24 KiB` Q/dO Slabs + Per-KV-Head `K`-Slab + Exact 0-Bit Tropical Pruning)

Shrinking the backward query slab from `72 KiB` (`48` tiles) to `24 KiB` (`BCIR_FLASH_QSLAB_FLOATS = 6144u`, `16` tiles = `96` rows at `dh=64`) eliminated L2 eviction against `dqb`/`dob`/`qb`, while per-KV-head single-pass `K`-slab prepacking and Higham rounding-certified FP64 4-corner Tropical `(max,+)` upper-bound certificates (`(U_4corner(Q_i, B) - ref) + 2e-7*(|U| + |ref|) <= -86.6`, IEEE-754 exact zero-flush identity) skip provably zero `6×16` blocks with `0` bit drift:

| Shape (`B, T, H, HKV, dh`) | PR #886 v3 Tot (ms) | **BCIR v4 Fwd / Bwd / Tot (ms)** | oneDNN Graph Fwd (ms) | oneDNN Prim Tot (ms) | oneMKL Tot (ms) | **v4 Speedup (Graph Fwd / Prim Tot / MKL Tot)** | Tropical Pruned (Fwd/Bwd) | `1T==2T` / `rel_L2(O/dQ)` |
|---|---:|---:|---:|---:|---:|---|---|---|
| `L1_B8_T256_H4_KV2` (dense) | `16.16` | **`3.85 / 9.11 / 12.96`** | `6.33` | `26.50` | `38.03` | **`1.65×` / `2.04×` / `2.93×`** | `0.00% / 0.00%` | `0/0/0/0` (`1.81e-7 / 2.74e-7`) |
| `L1_SHARP_T256_SUBNORM` (`6×`) | `16.68` | **`4.13 / 9.67 / 13.81`** | `6.15` | `26.46` | `38.78` | **`1.49×` / `1.92×` / `2.81×`** | `0.00% / 0.00%` | `0/0/0/0` (`1.27e-6 / 3.25e-6`) |
| `L1_TROP_CLUSTER_T256` (clustered) | — | **`1.79 / 4.12 / 5.91`** | `6.20` | `28.00` | `1143.91` | **`3.46×` / `4.74×` / `193.47×`** | **`67.56% / 67.56%`** | `0/0/0/0` (`1.08e-5 / 1.35e-5`) |
| `PR869_B8_T512_H8_KV2` (dense) | `122.96` | **`30.61 / 70.44 / 101.05`** | `51.92` | `240.91` | `273.59` | **`1.70×` / `2.38×` / `2.71×`** | `0.00% / 0.00%` | `0/0/0/0` (`2.36e-7 / 3.20e-7`) |

### 2.3 `KERN_13` v4, `KERN_22` Strip LMH+CE, `KERN_21` `Q8_0` KV Decode, `KERN_19` v4 & `KERN_17` v4

- **`KERN_13` v4 Softmax CE (2T):** `L1 2048×4096` **`5.626 ms`** (**`1.71×`** vs oneDNN `9.648 ms`, **`7.32×`** vs MKL VML `41.170 ms`); `PR869 4096×8192` **`23.062 ms`** (**`1.84×`** vs oneDNN `42.346 ms`, **`6.55×`** vs MKL VML `151.126 ms`); `0/0` `1T==2T`, `offset_1e20_err = 0.00e+00`.
- **`KERN_22` NDT-MEM `Strip384` (2T):**
  - `L1_M2048_D256_V4096`: **`116.97 ms`** (**`1.03×`** vs BCIR Mono `119.98 ms`, **`1.04×`** vs oneDNN `121.13 ms`, **`1.25×`** vs MKL `145.80 ms`), shrinking logit scratch **`10.7×`** (`64.0 → 6.0 MiB`, `0/0/0/0` `1T==2T`, `rel_L2(dH) = 0.00e+00`, `rel_L2(dW) = 2.90e-7`).
  - `PR869_M4096_D512_V4096`: **`479.19 ms`** (`0.99×` vs MKL `473.75 ms`, `0.89×` vs oneDNN `428.65 ms` standalone, while eliminating **`250 MiB`** of live arena traffic inside full training where it runs faster than monolithic!), shrinking scratch **`21.3×`** (`128.0 → 6.0 MiB`, `0/0/0/0` `1T==2T`).
- **`KERN_21` `Q8_0` 4K KV Decode (`H=4, HKV=2, dh=64, ctx=4096`, 2T):** **`177.1 µs`** (**`12.49×`** vs scalar `2,212.5 µs`, **`1.14×`** faster than `KERN_8` F16C `201.3 µs`, matching `KERN_18` FP32 `176.3 µs`) at **`1.125 MiB`/layer** (`3.56×` smaller than `4.00 MiB` FP32, `1.78×` smaller than `2.00 MiB` F16C), `0` `1T!=2T` diffs, `rel_L2 = 3.68e-3`.
- **`KERN_19` v4 `Q8_0` GEMV (2T):** `L1_LMH_4096x256` **`30.40 µs`** (**`3.03×`** vs `KERN_6` FP32 `92.19 µs`, **`2.92×`** vs MKL `88.62 µs`, **`1.93×`** vs `KERN_7` F16C `58.77 µs`, `0` diffs); Fused SwiGLU `Q8_0` (`688×256`): **`15.35 µs`** (`1.26×` vs unfused FP32).
- **`KERN_17` v4 Q15 Early-Exit Top-K (`16,384 × 256`, `top_k=8`):** **`518.1 µs`** (**`1.56×`** vs MKL FP32 `806.6 µs`, exact `int64`, `2.0` vs `4.0 MiB` table).
- **Lock-Free 2T Pool Barrier (`128 B` separated `pending`/`next`):** **`372.5 ns`** median per dispatch (down from `485.2 ns` in v3, zero TSan races).

---

## 3. Track 2: Zero-Python Pure C/C++ 4K Cached Decode (`KERN_21` `Q8_0` KV vs. `ggml v1.2.0`) `[measured]`

ONNX Runtime (`7.35×–8.68×` behind in v3) and OpenVINO (`4.22×–4.98×` behind in v3) were retired from Track 2. All engines ran in isolated pure C/C++ processes on the exact v4-trained L1 checkpoints (`L1_BCIR_v4_*_st120_s101.amixckpt`), verifying 64-step autoregressive logit parity (`rel_L2` & Top-1) and real held-out text next-token CE/Perplexity over `1,024` tokens of `dev.bin`:

| Engine (2T, Zero Python) | Arch | Precision / KV | `TTFT64` (`ms`) | **4K Mean (`tok/s`)** | **`at4096` (`tok/s`)** | KV / Peak RSS (`MiB`) | `1T==2T` | 64-Step Parity / Real `dev` `ΔPPL` |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`bcir_c11_v4` `B0_GQA` `q8_kv8` (`KERN_21`)** | `B0_GQA` | `Q8_0` W + `Q8_0` KV | `17.98` | **`1,214.4`** | **`772.4`** | **`6.8` / `31.4`** | `0` | `rel=2.24e-3`, `top1=98.4%`; `ΔPPL=+0.01%` |
| **`bcir_c11_v4` `B0_GQA` `q8_kv16`** | `B0_GQA` | `Q8_0` W + `F16C` KV | `17.56` | **`1,142.8`** | **`692.8`** | `12.0` / `31.4` | `0` | `rel=2.48e-3`, **`top1=100.0%`**; `ΔPPL=+0.01%` |
| **`bcir_c11_v4` `B0_GQA` `q8_kv32`** | `B0_GQA` | `Q8_0` W + `FP32` KV | `24.18` | **`1,123.0`** | `668.0` | `24.0` / `41.2` | `0` | `rel=2.44e-3`, `top1=98.4%`; `ΔPPL=+0.01%` |
| **`bcir_c11_v4` `B0_GQA` `f16`** | `B0_GQA` | `F16C` W + `F16C` KV | `21.92` | **`1,045.2`** | `638.9` | `12.0` / `33.2` | `0` | `rel=6.19e-5`, **`top1=100.0%`**; `ΔPPL=-0.00%` |
| **`bcir_c11_v4` `B0_GQA` `f16_kv32`** | `B0_GQA` | `F16C` W + `FP32` KV | `23.63` | **`974.5`** | `553.7` | `24.0` / `44.9` | `0` | `rel=5.98e-5`, **`top1=100.0%`**; `ΔPPL=-0.00%` |
| **`bcir_c11_v4` `B0_GQA` `f32`** | `B0_GQA` | `FP32` W + `FP32` KV | `40.59` | **`701.1`** | `437.4` | `24.0` / `54.9` | `0` | `rel=0.00e+0`, **`top1=100.0%`**; `ΔPPL=+0.00%` |
| `ggml v1.2.0` `F16C` | `B0_GQA` | `F16C` W + `F16C` KV | `22.62` | `552.3` | `358.0` | `12.0` / `39.0` | `0` | `rel=6.93e-5`, `top1=100.0%` (`10.63 MiB` used scratch) |
| `ggml v1.2.0` `FP32` | `B0_GQA` | `FP32` W + `FP32` KV | `30.37` | `429.3` | `280.0` | `24.0` / `63.3` | `0` | `rel=9.55e-8`, `top1=100.0%` (`10.63 MiB` used scratch) |
| **`bcir_c11_v4` `Triad_GW_UniSLM` `q8_kv8`** | `Triad_GW_UniSLM` | `Q8_0` + `Q8_0` KV + UC-8b | `19.70` | **`2,133.4`** | **`1,590.1`** | **`2.3` / `31.4`** | `0` | `ΔPPL=+0.00%` (**`3.86×`** vs `ggml` `B0` F16C) |
| **`bcir_c11_v4` `MWMG_Hybrid` `q8_kv8`** | `MWMG_Hybrid` | `Q8_0` + `Q8_0` KV | `20.11` | **`2,024.6`** | **`1,491.6`** | **`2.3` / `31.4`** | `0` | `ΔPPL=-0.02%` (**`3.67×`** vs `ggml` `B0` F16C) |
| **`bcir_c11_v4` `WG11_gNorm_t1` `q8_kv8`** | `WG11_gNorm_t1` | `Q8_0` + `Q8_0` KV | `20.52` | **`1,799.2`** | **`1,234.9`** | **`3.4` / `31.4`** | `0` | `ΔPPL=-0.00%` (**`3.26×`** vs `ggml` `B0` F16C) |

With non-prefaulted aligned scratch sizing, `ggml v1.2.0` `F16C` (`39.0 MiB` Peak RSS) fits inside the `45 MiB` shared L3 alongside BCIR `f16` (`33.2 MiB`), yet BCIR v4 still leads by **`1.89×` (`f16`) / `2.20×` (`q8_kv8`) / `3.86×` (`Triad_GW_UniSLM`)** (and **`1.63×`** in `FP32` where both cross the L3 cliff at `54.9` vs `63.3 MiB`) via zero per-token graph rebuild, single-pass fused QKV/SwiGLU GEMVs over a `372.5 ns` lock-free 2T barrier, Port-5-free Estrin `exp2`, and **`KERN_21` `q8_kv8`**, which dominates every other `B0_GQA` mode across BOTH 4K mean (`1,214.4` vs `1,142.8` / `1,123.0`) AND full `ctx=4096` (`772.4` vs `692.8` / `668.0`, `+15.6%` over `q8_kv32`) while slashing 4K KV footprint `3.56×` (`24.0 → 6.8 MiB`) at `+0.01%` real held-out `ΔPPL`.

---

## 4. Track 1: NDT-MEM Training vs. Same-Session JAX `0.12.2`, v4 Ablations & Live Tropical Pruning `[measured]`

### 4.1 Stage 0A Parity (`BT=512`, `KERN_22` `strip=384` Active)

All `5/5` architectures (`B0_GQA`, `WG11_WedgeGQA`, `WG11_gNorm_t1`, `MWMG_Hybrid`, `Triad_GW_UniSLM`) pass full forward + backward (`KERN_22` `strip=384`, `KERN_16` v4, `KERN_14` v4) + `mup_v1` AdamW parity against JAX `0.12.2` (`fwd rel_L2 = 3.68e-7–5.34e-7`, `grad rel_L2 = 5.25e-7–6.86e-7`, `step1 w rel_L2 = 4.76e-7–9.51e-7`, `|Δloss| <= 3.39e-7`) with **`0/0/0` `1T == 2T` bit diffs** and `0.0` `1T == 2T` strip-eval CE diff.

### 4.2 Track 1A Same-Session Isolated Subprocess Speed & Peak RSS (`L1` & `PR869`, `mm_mode=0`)

| Suite | Architecture | BCIR v4 (`ms` / `tok/s` / `init` / `RSS` / `pp` / `strip`) | JAX `0.12.2` (`ms` / `tok/s` / `comp` / `RSS`) | **Steady Speedup** | **RSS Reduction** |
|---|---|---|---|---:|---:|
| `L1 B8×T256` | `B0_GQA` | `710.1ms` / **`2,884`** / `0.47s` / `368.1 MiB` / `pp=2` / `s=384` | `1149.5ms` / `1,782` / `3.81s` / `1123.6 MiB` | **`1.62×`** | **`3.05×`** |
| `L1 B8×T256` | `WG11_WedgeGQA` | `699.6ms` / **`2,928`** / `0.24s` / `374.3 MiB` / `pp=2` / `s=384` | `1293.9ms` / `1,583` / `5.80s` / `1276.7 MiB` | **`1.85×`** | **`3.41×`** |
| `L1 B8×T256` | `WG11_gNorm_t1` | `697.8ms` / **`2,935`** / `0.25s` / `382.5 MiB` / `pp=2` / `s=384` | `1240.8ms` / `1,651` / `6.12s` / `1241.2 MiB` | **`1.78×`** | **`3.25×`** |
| `L1 B8×T256` | `MWMG_Hybrid` | `799.2ms` / **`2,563`** / `0.24s` / `399.0 MiB` / `pp=2` / `s=384` | `2277.5ms` / `899` / `9.92s` / `1711.5 MiB` | **`2.85×`** | **`4.29×`** |
| `L1 B8×T256` | `Triad_GW_UniSLM` | `800.7ms` / **`2,558`** / `0.26s` / `411.0 MiB` / `pp=2` / `s=384` | `1894.9ms` / `1,081` / `9.56s` / `1694.3 MiB` | **`2.37×`** | **`4.12×`** |
| `PR869 B8×T512` | `B0_GQA` | `3199.8ms` / **`1,280`** / `0.56s` / `932.0 MiB` / `pp=2` / `s=192` | `5199.3ms` / `788` / `7.15s` / `2454.1 MiB` | **`1.62×`** | **`2.63×`** |
| `PR869 B8×T512` | `WG11_gNorm_t1` | `3014.3ms` / **`1,359`** / `0.56s` / `970.7 MiB` / `pp=2` / `s=192` | `5153.0ms` / `795` / `10.39s` / `2644.3 MiB` | **`1.71×`** | **`2.72×`** |
| `PR869 B8×T512` | `MWMG_Hybrid` | `3324.0ms` / **`1,232`** / `0.57s` / `1017.1 MiB` / `pp=2` / `s=192` | `6998.0ms` / `585` / `16.77s` / `3898.5 MiB` | **`2.11×`** | **`3.83×`** |
| `PR869 B8×T512` | `Triad_GW_UniSLM` | `3151.0ms` / **`1,300`** / `0.64s` / `1043.9 MiB` / `pp=2` / `s=192` | `6817.0ms` / `601` / `17.50s` / `3566.3 MiB` | **`2.16×`** | **`3.42×`** |

### 4.3 Targeted v4 Systems Ablations (`B0_GQA`) & Real-Checkpoint Tropical Pruning

- **Selective `<= 64 MiB` Hot-Band THP (`full_v4`) vs. v3 Whole-Arena THP (`thp_all_v3`) on `PR869 B0_GQA`:** Restricting `MADV_HUGEPAGE` strictly to Haswell's `64 MiB` L1-DTLB band and marking the cold activation tape `MADV_NOHUGEPAGE` cuts `PR869` init **`10.9×`** (`6.080 s → 0.558 s`, `AnonHugePages: 908 → 64 MiB`) while **improving** steady throughput (`1,265.5 → 1,280.1 tok/s`) and lowering RSS (`944.5 → 932.0 MiB`).
- **1-Layer L3 Prepack Ring (`pp=2`) vs. Full Prepack (`pp=1`) vs. Off (`pp=0`):** On `PR869 B0_GQA`, `pp=2` (`1,280.1 tok/s`, `932.0 MiB`) beats BOTH `pp=1` (`1,245.5 tok/s`, `990.9 MiB`: **`+2.8%` faster and `-58.9 MiB` RSS**) and `pp=0` (`1,244.0 tok/s`, `1,146.2 MiB`: **`+2.9%` faster and `-214.2 MiB` RSS**). On `L1 B0_GQA`, `pp=2` (`2,884.1 tok/s`, `368.1 MiB`) beats `pp=1` (`2,873.0 tok/s`, `394.9 MiB`) and `pp=0` (`2,777.7 tok/s`, `412.0 MiB`).
- **`KERN_22` NDT-MEM Strip vs. Monolithic `[BT, V]` (`no_lmh_strip`):** Saves **`250.0 MiB`** RSS on `PR869` (`1,182.0 → 932.0 MiB`) while improving step speed (`1,274.2 → 1,280.1 tok/s`), and saves **`57.9 MiB`** RSS + **`+5.1%`** full-step throughput on `L1` (`2,745.4 → 2,884.1 tok/s`, `745.97 → 710.09 ms`).
- **Track 1B (`L1` 120-Step Real Text) & Track 1C (`R0` Recall) + Live Tropical Pruning Telemetry:**
  - **Track 1B (`L1`, `s101`):** `B0_GQA` **`86.0 s`** (`2,859 tok/s`, `dev = 3.0905 bpb`, `370.8 MiB`), `WG11_gNorm_t1` **`87.5 s`** (`2,807 tok/s`, **`dev = 2.8777 bpb`**), `MWMG_Hybrid` **`94.2 s`** (`2,608 tok/s`, `dev = 3.1136 bpb`), `Triad_GW_UniSLM` **`91.7 s`** (`2,680 tok/s`, `dev = 3.1172 bpb`) — **`1.84×–2.38×`** faster E2E than PR #883's JAX `0.12.2` reference (`158.4–224.3 s`). Early 120-step real-text heads stay diffuse (`0.00%` pruned) with zero dense overhead.
  - **Track 1C (`R0` Recall):** `WG11_gNorm_t1` WSD 2,600 steps hits **`100.0%` ordered copy across all `3/3` seeds (`s101/s202/s303`)** in **`164.9–167.7 s`** (`15,880–16,144 tok/s`, **`2.78×`** vs PR #883 JAX `465.7 s`, `160.7 MiB` RSS). Crucially, exact 0-bit Tropical pruning activates naturally during live training once attention sharpens: **`s101`** prunes `24,072` Fwd (`0.25%`) / **`160,250` Bwd (`1.66%`)**; **`s202`** prunes `22,211` Fwd (`0.23%`) / **`121,982` Bwd (`1.26%`)**; **`s303`** prunes `101,922` Fwd (`1.06%`) / **`330,323` Bwd (`3.42%`)** (`1,144` blocks = `0.96%` on held-out `T=64` eval). Backward pruning triggers `3.2×–6.7×` earlier than forward because backward uses the exact final `lse` plus pre-`dO@V^T` all-zero `P` tile skips. `MWMG_Hybrid` cos 900 steps finishes in **`74.8 s`** (`12,315 tok/s`, `3.06×` vs PR #883 JAX `229.3 s`).

---

## 5. Verification Gates Executed

1. **GCC 13 `-std=c11 -Wall -Wextra -Wpedantic -Werror`:** Native AVX2+FMA+F16C, portable fallback (`-DBCIR_ASM_AVX2_PORTABLE_ONLY`) via `tools/c/sections/asm_avx2.sh`, TSan (`test_asm_avx2`), and GCC `-fanalyzer` on `bcir_asm_avx2.c` and `bcir_tensor.c` — **ALL PASS (0 warnings)**.
2. **Clang 23.1.6 `-std=c11` / `-std=c23` `-Wall -Wextra -Wpedantic -Werror`:** Native AVX2+FMA+F16C, portable fallback via `tools/c/sections/asm_avx2.sh`, `-std=c23`, and ASan+UBSan — **ALL PASS (0 warnings)**.
3. **BCIR Core Laws & Latest Toolchain:** `tools/build/manifest.py --check`, `tools/c/check_memory_discipline.sh`, `bcir.tests.test_red_sweep` on Python 3.12 & 3.15 (all 11 `pool-affinity.json` anchors verified), `tools/docs/check_{links,claims,law_range,retired_paths}.py`, and `tools/local/check_latest.sh --allow-outdated --legs confirm,analyze` (`analyze-hosted`: `38` units, `0` diagnostics on Clang `23.1.6`; full cross-OS/Python/C/MLIR matrix runs on GitHub Actions CI) — **ALL PASS**.
4. **Companion Archive Integrity:** Modular-AI PR #298 (`806c9222`), `26` study files + `8` v4 checkpoints, SHA-256 `bad = 0`.
