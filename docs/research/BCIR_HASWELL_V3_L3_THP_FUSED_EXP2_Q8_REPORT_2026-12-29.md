# BCIR Haswell-EP v3 Microarchitectural Optimization Report: Crossing the 45 MiB L3 Cliff, `exp2`/Zero-Pack `KERN_16` v3, `KERN_19` `Q8_0` GEMV, `KERN_20` Prepacked GEMM & Lock-Free Spin-Barrier

- **Date:** 2026-12-29
- **Host Hardware:** 2-core Intel Xeon Haswell-EP @ `2.30 GHz` (`AVX2`, `FMA3`, `F16C`, `POPCNT`, `PCLMULQDQ`; no `AVX-512`, no `AMX`; `32 KiB` L1d / `256 KiB` L2 per core, `45 MiB` shared L3; `147.2 GFLOP/s` FP32 FMA 2T peak / `73.6 GFLOP/s` 1T peak; `32`-entry 2 MiB L1 DTLB = `64 MiB` reach), `7.8 GiB` RAM, Ubuntu 24.04 Linux x86-64 KVM VM.
- **External Intel-Optimized Baselines (PyTorch Retired — Same-Session Controls):**
  - **Track 3 (Direct C/C++ Microkernel Roofline):** Standalone **Intel oneMKL `2026.0.3`** (`cblas_sgemm`, `cblas_sgemv`, VML `vmsExp`) and **oneDNN `3.15.0`** (`dnnl::matmul`, `dnnl::softmax_forward`/`backward`, `dnnl::graph` fused SDPA).
  - **Track 2 (Zero-Python Pure C/C++ Cached 4K Decode):** Pure C/C++ binaries running the exact trained `B0_GQA` L1 checkpoint (`6,450,432` untied params): **`llama.cpp` / `ggml v1.2.0`** (`AVX2+FMA+F16C`, `FP32` & `F16C`), **OpenVINO `2026.5.1` C++ Runtime** (`StatefulSDPA`, `f32` & `f16` KV), and **ONNX Runtime `1.32.0` C API** (`CPUExecutionProvider` MLAS).
  - **Track 1 (Training & Recurrence):** **JAX `0.12.2`** (`jax.jit` + `jax.lax.scan` OpenXLA CPU, `jax_enable_x64=True` for exact FP64 Markov MPK parity).
- **Production BCIR Runtime Changes in This PR (carries PR #883 onto `main` + Haswell-EP v3):**
  - [`runtime/c/bcir_tensor.h`](../../runtime/c/bcir_tensor.h) and [`runtime/c/bcir_tensor.c`](../../runtime/c/bcir_tensor.c):
    - 128-byte double-cache-line padding (`BCIR_POOL_LINE = 128`) on `pool_block` and `bcir_tensor_pool` counters to defeat Haswell L2 adjacent-line prefetch false sharing while preserving `max_align_t` alignment.
    - Lock-free `SEQ_CST` Dekker `waiters`/`main_waiting` spin-barrier (`BCIR_POOL_SPINS = 8192` normal, `256` under TSan) eliminating futex syscalls on hot decode and GEMM paths (`485.2 ns` per 2T barrier dispatch, zero TSan warnings).
    - `bcir_tensor_pool_pin()` pinning the caller to CPU 0 and workers across available online CPUs, saving `orig_affinity` in `bcir_tensor_pool` and automatically restoring it on `bcir_tensor_pool_stop()`.
  - [`runtime/c/bcir_asm_avx2.h`](../../runtime/c/bcir_asm_avx2.h) and [`runtime/c/bcir_asm_avx2.c`](../../runtime/c/bcir_asm_avx2.c):
    - Normative Haswell-EP kernel registry extended append-only to **`21` kernels (`KERN_0 .. KERN_20`)**: `BCIR_ASM_KERN_Q8_GEMV_4ROW = 19` and `BCIR_ASM_KERN_GEMM_PREPACK_EPILOGUE = 20`.
    - Zero-heap `bcir_asm_thp_advise()` (`madvise(MADV_HUGEPAGE)` on Linux) for 2 MiB Transparent Huge Page arenas.
    - **`KERN_16` v3 (`flash_gqa_{fwd,bwd}_avx2`):** Degree-5 minimax base-2 `exp2` (`bcir_exp2_256_neg`, `c0 = 1.0f` exact, `1.60 ULP` max rel err on `[-86.5, 0]`, `-86.5f` subnormal flush), pre-scaled `Q * scale * LOG2E`, lazy `O_i` max-change rescaling, and zero-pack strided inline-ASM `asm_pv_6x16_strided` / `asm_ptv_6x16_strided` eliminating Port 5 shuffles and `v_pack`/`p_t_pack`/`ds_t_pack` scratch copies.
    - **`KERN_8` v3 & `KERN_18` v3:** Base-2 `exp2`, pre-scaled `q_sc`, 4-head batched dot products (`kv_dot4_f32_avx2`), and software prefetching.
    - **`KERN_19` (`Q8_0` & Fused Decode GEMVs):** Symmetric block-32 `int8_t [-127, 127]` `Q8_0` weights + dynamic block-32 activation quantization via AVX2 `abs(x)` + `sign(w, x)` + `vpmaddubsw` + `vpmaddwd` (zero saturation, `0-bit 1T == 2T`), plus residual-accumulating GEMVs (`fp32/f16c/q8_gemv_add_pool`) and fused 8-wide AVX2 SwiGLU decode GEMVs (`fp32/f16c/q8_swiglu_gemv_pool`).
    - **`KERN_20` (Prepacked KBLOCK & Epilogue Training GEMMs):** `pack_b_kblock_pool`, `mm_kblock_prepacked_pool` (`0-ULP` bit-exact to `KERN_0`), `mm_kblock_prepacked_res_add_pool`, `fused_swiglu_proj_prepacked_fwd_pool`, `qkv_prepacked_fwd_pool`, and `mm_kblock_dw_gnorm_pool` (`0-bit 1T == 2T` on both `C` and FP64 `||dW||_2^2`), with POOL-AFFINITY multi-chunk work-stealing on `KERN_0` and `KERN_20`.
  - [`runtime/c/test_asm_avx2.c`](../../runtime/c/test_asm_avx2.c) and [`tools/c/sections/asm_avx2.sh`](../../tools/c/sections/asm_avx2.sh): Full verification of `KERN_0 .. KERN_20`, `thp_advise`, two-cycle `pool_pin`/`pool_stop` affinity restoration, `0-ULP` prepack identity, `0-bit 1T == 2T` determinism, and portable C11 fallback.
- **Companion Study Archive & Checkpoints:**
  - Modular-AI PR #281 (`https://github.com/Mecca-Research/Modular-AI/pull/281`, commit `6f73ac3cd4c5f635a0df92e63ef28592b861d5e0`)
  - Study folder: `BCIR Model Training/bcir-haswell-v3-vs-intel-stacks-study/` (`23` files, `MANIFEST.json` SHA-256 `7edbd2442ca94377ba4a9da982f86c1bd8d7aae10966475cb7e9a7df89a3782e`, self-verify `bad = 0`)
  - Binary checkpoints: `BCIR Model Training/checkpoints-2026-12/haswell-v3-2026-12-29/` (`8` step-budget-qualified `.amixckpt` files, `111 MiB`, `CHECKPOINTS_MANIFEST.json` SHA-256 `e2b4c88627daffd25ce5bcc67f7945cbb25a125d24ae77a43f6fac220b2c11a5`, self-verify `bad = 0`)

---

## 1. Executive Summary

Building on PR #883 (v2), the Haswell-EP v3 optimization phase targeted the four non-FMA bottlenecks remaining on a 2-core Haswell-EP VM: (1) crossing below the `45 MiB` shared L3 capacity cliff during zero-Python 4K decode, (2) eliminating `O(T)` pack/shuffle overhead and natural-exp overhead inside `KERN_16` Flash GQA, (3) eliminating `22×–43×` repeated weight-panel repacking and non-GEMM glue ops during training, and (4) eliminating Linux 4 KiB nested-EPT page-walk stalls and mutex/futex barrier overhead via 2 MiB THP, lock-free Dekker spin-barriers, and vCPU pinning.

| Optimization Target | PR #883 (v2) Ratio | Target Playbook Ratio | **Measured Haswell-EP v3 Result `[measured]`** | Verification / Caveat |
|---|---|---|---|---|
| **Track 2 `B0_GQA` 4K Decode (`F16C`)** | `1.46×` vs `ggml` (`3.32×` vs OV `f16KV`) | `1.8×–2.4×` vs `ggml` (`4.0×–6.0×` vs OV/ORT) | **`820.0 tok/s` (`33.4 MiB` RSS — 100% L3): `2.17×` vs `ggml` F16C, `4.22×` vs OV `f16KV`, `7.35×` vs ORT** | `100.0%` Top-1, `rel_L2 = 5.21e-5`, real `dev` `ΔPPL = -0.003 (-0.00%)`, `0` `1T==2T` diffs |
| **Track 2 `B0_GQA` 4K Decode (`KERN_19` `Q8_0`)** | — (new in v3) | Sub-FP16 L3-resident decode | **`968.1 tok/s` (`q8_kv32`, `41.4 MiB` RSS) / `892.5 tok/s` (`q8_kv16`, `at4096=595.6`, `31.4 MiB` RSS): `2.37×–2.57×` vs `ggml` F16C, `4.59×–4.98×` vs OV `f16KV`, `8.00×–8.68×` vs ORT** | `100.0%` Top-1, real `dev` `ΔPPL = +0.100..+0.135 (+0.01%)`, `0` `1T==2T` diffs |
| **Track 2 Custom Mixers (`MWMG_Hybrid` `Q8_0`)** | `1,430.5 tok/s` (`F16C`, `47.0 MiB` RSS) | Cross `< 45 MiB` L3 | **`1,643.0 tok/s` 4K mean (`1,471.9 tok/s` at `ctx=4096`), `1.1 MiB` state, `31.4 MiB` RSS: `4.35×` vs `ggml` `B0_GQA` F16C** | Real `dev` `ΔPPL = +0.028 (+0.00%)`, `0` `1T==2T` diffs |
| **Track 3 `KERN_16` v3 Flash GQA (`L1` / `PR869`)** | `1.14×–1.20×` Graph Fwd (`1.54×–1.68×` Prim Tot) | `1.35×–1.55×` Fwd (`1.85×–2.20×` Fwd+Bwd) | **`1.32×` (`L1`) / `1.55×` (`PR869`) vs oneDNN Graph Fwd; `1.94×–2.04×` vs oneDNN Prim Tot; `1.85×–2.15×` vs MKL Tot** | `0 B` heap vs `32–256 MiB`, `0/0/0/0` `1T==2T`, `relO = 1.80e-7–2.34e-7` |
| **Track 1A Training vs JAX `0.12.2` (`mm_mode=0`)** | `1.30×–2.13×` steady | `1.75×–2.80×` steady | **`1.61×–2.49×` steady across all 9 same-session configs** (`L1 MWMG = 2.49×`, `PR869 MWMG = 2.23×`, `PR869 WG11 = 1.93×`, `PR869 B0 = 1.82×`, `L1 B0 = 1.61×`; `1.91×–3.73×` lower RSS) | `5/5` parity `<= 8.38e-7`, `0/0/0` `1T==2T`; `KERN_20` prepack + fused `dW+gnorm` active |
| **Track 1B/1C E2E Training (`L1` & `R0`, `mm_mode=0`)** | `1.40×–2.32×` E2E | `2.0×–3.2×` E2E | **`1.59×–2.08×` (`L1` 120st: `99.5–107.8 s`) and `2.26×–2.67×` (`R0` 2600st/900st: `187.4–205.7 s` / `85.8 s`)** | `L1` matches JAX to `0.0001–0.0005 BPB`; `R0` `WG11_gNorm_t1` `s303` confirms Plücker pole |
| **OS / Systems (THP + Pinning + Spin-Barrier)** | Futex barrier, 4 KiB pages | `+8%–18%` across tracks | **`485.2 ns` lock-free 2T barrier; `+50.2%` (`560→842 tok/s`) on `40 MiB` `f16_kv32` decode; `+15.3%` THP gain on `q8_kv16`; `+6.1%` L1 `KERN_20` prepack; `+6.4%` PR869 THP steady** | `1.25 GiB` `PR869` eager THP adds `~5.0 s` `khugepaged` init compaction (amortized in ~22 steps) |

---

## 2. Track 3: Direct C/C++ Microkernel Roofline (`KERN_0`, `KERN_8/18` v3, `KERN_13..20`) `[measured]`

All Track 3 benchmarks executed inside a single pure C/C++ binary (`bench_track3_v3`, zero Python) linking BCIR `runtime/c/{bcir_tensor.c, bcir_decoder_train.c, bcir_asm_avx2.c}` against standalone Intel oneMKL `2026.0.3` and oneDNN `3.15.0`.

### 2.1 `KERN_16` v3 Causal Flash GQA (`bcir_exp2_256_neg` + Lazy `O` + Zero-Pack Strided Inline-ASM `P@V`)

`KERN_16` v3 replaces natural `bcir_exp256_neg` with exact-anchor degree-5 minimax base-2 `bcir_exp2_256_neg` (`c0 = 1.0f`, `1.60 ULP` max relative error on `[-86.5, 0.0]`, `-86.5f` subnormal flush), folds `LOG2E` into pre-scaled `Q`, skips `O_i` vector rescaling whenever tile row-maxima do not increase, and eliminates `v_pack`, `p_t_pack`, `ds_t_pack`, and `flash_pack_6x16_to_16x6` via direct strided inline-ASM `asm_pv_6x16_strided` and `asm_ptv_6x16_strided` (`vbroadcastss` on Ports 2/3, zero Port 5 shuffles).

| Shape (`B, T, H, HKV, dh`) | PR #872 Tot (ms) | PR #883 v2 Tot (ms) | **BCIR v3 Fwd / Bwd / Tot (ms)** | oneDNN Graph Fwd (ms) | oneDNN Prim Tot (ms) | oneMKL Tot (ms) | **BCIR v3 Speedup (Graph Fwd / Prim Tot / MKL Tot)** | `O(T^2)` Heap | `1T==2T` Diffs | `rel_L2(O / dQ)` |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `L1_B8_T256_H4_KV2` | `28.51` | `19.42` | **`5.17 / 10.99 / 16.16`** | `6.83` | `31.30` | `34.73` | **`1.32×` / `1.94×` / `2.15×`** | `0 B` vs `32 MiB` | `0/0/0/0` | `1.80e-7 / 2.74e-7` |
| `L1_SHARP_T256_SUBNORM` (`6×`) | `29.10` | `19.56` | **`5.53 / 11.14 / 16.68`** | `7.00` | `34.49` | `34.89` | **`1.27×` / `2.07×` / `2.09×`** | `0 B` vs `32 MiB` | `0/0/0/0` | `1.27e-6 / 3.24e-6` |
| `PR869_B8_T512_H8_KV2` | `215.97` | `143.37` | **`38.49 / 84.47 / 122.96`** | `59.71` | `251.17` | `227.15` | **`1.55×` / `2.04×` / `1.85×`** | `0 B` vs `256 MiB` | `0/0/0/0` | `2.34e-7 / 3.19e-7` |

### 2.2 `KERN_20` Prepacked SGEMM & `dW + ||dW||_2^2` vs. Intel oneMKL `2026.0.3` & oneDNN `3.15.0`

In PR #883 v2, `asm_mm_task_kblock` repacked weight panels inside `for (i0)` (`MC = 96`), repacking every weight matrix `22×` on `L1 (M=2048)` and `43×` on `PR869 (M=4096)`. `KERN_20` pre-packs `W` once per AdamW step (`0.007–0.184 ms`), adds POOL-AFFINITY multi-chunk work-stealing to absorb KVM preemption jitter, and stays **`0-ULP` bit-identical** to `KERN_0` (`0` diffs across all shapes and `1T == 2T`):

| Shape (`ta, tb, M, N, K`) | `KERN_0` Select (ms / GF) | **`KERN_20` Prepack (ms / GF / %Peak / pack)** | oneMKL `2026.0.3` (ms / GF) | oneDNN `3.15.0` (ms / GF) | `0-ULP` & `1T==2T` (BCIR / MKL) |
|---|---:|---:|---:|---:|---|
| `L1_QKV_NT` (`2048×256×256`) | `2.496` / `107.6` | **`2.232` / `120.3` (`81.7%`, `0.007ms`)** | `2.114` / `127.0` | `2.142` / `125.3` | `0` / `0` |
| `L1_FFN_NT` (`2048×704×256`) | `8.891` / `83.0` | **`6.063` / `121.7` (`82.7%`, `0.021ms`)** | `6.855` / `107.7` | `6.497` / `113.6` | `0` / `0` |
| `L1_LMH_NT` (`2048×4096×256`) | `38.669` / `111.1` | **`36.864` / `116.5` (`79.1%`, `0.184ms`)** | `32.303` / `133.0` | `35.359` / `121.5` | `0` / **`29,828`** |
| `L1_dFFN_TN` (`704×256×2048`) | `8.482` / `87.0` | **`7.339` / `100.6` (`68.3%`, `0.088ms`)** | `6.406` / `115.2` | `6.666` / `110.7` | `0` / `0` |
| `PR869_FFN_NT` (`4096×1024×384`) | `27.469` / `117.3` | **`26.660` / `120.8` (`82.1%`, `0.057ms`)** | `25.339` / `127.1` | `29.098` / `110.7` | `0` / `0` |

### 2.3 `KERN_19` `Q8_0` (`vpmaddubsw+vpmaddwd`) Decode GEMV, Fused SwiGLU GEMV & Other Microkernels

| Shape | `KERN_6` FP32 (µs) | `KERN_7` F16C (µs) | **`KERN_19` `Q8_0` (µs)** | oneMKL `sgemv` (µs) | **`Q8` vs FP32 / MKL** | Weight KiB (F32/F16/Q8) | `rel_L2(Q8)` | `1T==2T` |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `L1_WO_256x256` | `3.76` | `3.35` | **`3.79`** | `4.97` | `0.99×` / **`1.31×`** | `256 / 128 / 72` | `5.54e-3` | `0` |
| `L1_QKV_512x256` | `6.83` | `5.97` | **`5.63`** | `7.04` | **`1.21×` / `1.25×`** | `512 / 256 / 144` | `5.26e-3` | `0` |
| `L1_FFN_688x256` | `9.81` | `8.56` | **`7.34`** | `8.45` | **`1.34×` / `1.15×`** | `688 / 344 / 194` | `5.33e-3` | `0` |
| `L1_GU_1376x256` | `17.71` | `16.78` | **`13.35`** | `15.08` | **`1.33×` / `1.13×`** | `1376 / 688 / 387` | `5.45e-3` | `0` |
| `L1_LMH_4096x256` | `93.37` | `49.26` | **`33.75`** | `89.80` | **`2.77×` / `2.66×`** | `4096 / 2048 / 1152` | `5.39e-3` | `0` |

- **Fused SwiGLU Decode GEMV (`688×256`, 2T):** Unfused FP32 `23.93 µs` → Fused FP32 `20.68 µs` (`1.16×`, `rel = 3.31e-8`), Fused F16C `18.00 µs` (`1.33×`), **Fused `Q8_0` `16.32 µs` (`1.47×`)**.
- **`KERN_13` Softmax CE (2T):** `L1 2048×4096` **`6.96 ms`** (`1.31×` vs oneDNN `9.10 ms`, `3.33×` vs MKL VML `23.21 ms`); `PR869 4096×8192` **`28.03 ms`** (`1.35×` vs oneDNN `37.82 ms`, `3.15×` vs MKL VML `88.40 ms`), `0/0` `1T==2T`, `1e20` offset error `0.00e+00`.
- **`KERN_18` v3 / `KERN_8` v3 4K GQA Decode (2T):** `KERN_18` FP32 **`146.2 µs`** (**`16.02×`** vs scalar `2,341.9 µs`, down from `153.5 µs` in v2, `0` diffs, `rel = 9.45e-7`); `KERN_8` F16C `199.4 µs` (`0` diffs).
- **`KERN_14` MPK FP64 / `KERN_15` Wedge / `KERN_17` Q15 Top-K:** `KERN_14` dropped from `43.18 ms` (v2) to **`38.50 ms`** (`+12.2%`); `KERN_15 = 4.05 ms` (`0/0` diffs); `KERN_17 = 264.1 µs` (`2.00 MiB`, exact `int64`) vs MKL FP32 `223.8 µs` (`4.00 MiB`).
- **Lock-Free Dekker 2T Spin-Barrier:** **`485.2 ns`** (`0.49 µs`) median per 2T dispatch.

---

## 3. Track 2: Zero-Python Pure C/C++ 4K Cached Decode — Crossing Haswell's 45 MiB Shared L3 Cliff `[measured]`

In PR #883 v2, `amix_decode_create(m, ...)` retained the uncompressed FP32 `amix_model` alongside packed `w16` weights, inflating `B0_GQA` `F16C` Peak RSS to `57.3 MiB` — spilling `12.3 MiB` past Haswell-EP's `45 MiB` shared L3 on every generated token. In v3, `amix_serve_open_ckpt()` streams weights directly from `.amixckpt` into a single 2 MiB THP-aligned bump arena (`AnonHugePages = 100%` of arena), fuses `[W_Q; W_K; W_V]`, fuses SwiGLU `[W_gate; W_up]` + 8-wide AVX2 `SiLU*Up`, fuses residual-add into `W_o`/`W_down`, vectorizes 1-row RMSNorm & RoPE, and drops `B0_GQA` synchronization barriers from `49 → 31` on the `485 ns` lock-free Dekker spin-barrier.

All `B0_GQA` engines were evaluated in the **same session** on the exact trained `L1_BCIR_B0_GQA_s101.amixckpt` (`6,450,432` untied params), measuring 64-step autoregressive logit parity AND **real held-out next-token CE & Perplexity (`exp(CE)`)** over `1,024` real `dev.bin` tokens (`4 × 256`-token windows):

| Engine (2T, Zero Python) | Arch | Precision / KV | 4K Mean (`tok/s`) | `at64` | `at4096` | KV / Arena / Peak RSS (`MiB`) | Inside `45 MiB` L3 | `1T==2T` | 64-Step Parity (`rel_L2` / Top-1) | Real `dev` `ΔPPL` vs FP32 |
|---|---|---|---:|---:|---:|---:|---|---:|---|---|
| **`bcir_c11_v3` `B0_GQA` `q8_kv32`** | `B0_GQA` | `Q8_0` W + `FP32` KV | **`968.1`** | `2771.5` | `538.8` | `24.0 / 36.0 / 41.4` | **YES** | `0` | `2.02e-3` / **`100.0%`** | `+0.135` (`+0.01%`) |
| **`bcir_c11_v3` `B0_GQA` `q8_kv16`** | `B0_GQA` | `Q8_0` W + `F16C` KV | **`892.5`** | `2636.5` | **`595.6`** | `12.0 / 24.0 / 31.4` | **YES** | `0` | `2.04e-3` / **`100.0%`** | `+0.100` (`+0.01%`) |
| **`bcir_c11_v3` `B0_GQA` `f16_kv32`** | `B0_GQA` | `F16C` W + `FP32` KV | **`841.5`** | `2598.6` | `469.9` | `24.0 / 40.0 / 45.4` | cliff | `0` | `5.03e-5` / **`100.0%`** | `-0.003` (`-0.00%`) |
| **`bcir_c11_v3` `B0_GQA` `f16`** | `B0_GQA` | `F16C` W + `F16C` KV | **`820.0`** | `2463.0` | `507.6` | `12.0 / 28.0 / 33.4` | **YES** | `0` | `5.21e-5` / **`100.0%`** | `-0.003` (`-0.00%`) |
| **`bcir_c11_v3` `B0_GQA` `f32`** | `B0_GQA` | `FP32` W + `FP32` KV | **`563.9`** | `1172.2` | `323.6` | `24.0 / 50.0 / 55.5` | no | `0` | `0.00e+0` / **`100.0%`** | `+0.000` (`+0.00%`) |
| `ggml v1.2.0` `F16C` | `B0_GQA` | `F16C` W + `F16C` KV | `377.3` | `785.0` | `294.3` | `12.0 / — / 93.0` | no | `0` | `6.21e-5` / `100.0%` | — |
| `ggml v1.2.0` `FP32` | `B0_GQA` | `FP32` W + `FP32` KV | `338.2` | `738.3` | `211.3` | `24.0 / — / 117.2` | no | `0` | `7.40e-8` / `100.0%` | — |
| OpenVINO `2026.5.1` `StatefulSDPA` `f16KV` | `B0_GQA` | `FP32` W + `F16` KV | `194.5` | `358.2` | `135.9` | `12.0 / — / 114.2` | no | `0` | `1.78e-5` / `100.0%` | — |
| OpenVINO `2026.5.1` `StatefulSDPA` `f32` | `B0_GQA` | `FP32` W + `FP32` KV | `184.0` | `322.0` | `101.6` | `24.0 / — / 126.6` | no | `0` | `2.28e-7` / `100.0%` | — |
| ONNX Runtime `1.32.0` C API (`MLAS`) | `B0_GQA` | `FP32` W + `FP32` KV | `111.5` | `637.7` | `64.4` | `24.0 / — / 175.1` | no | `0` | `2.24e-7` / `100.0%` | — |
| **`bcir_c11_v3` `MWMG_Hybrid` `q8_kv16`** | `MWMG_Hybrid` | `Q8_0` W + `F16C` KV | **`1643.0`** | `1896.8` | **`1471.9`** | `1.1 / 14.0 / 31.4` | **YES** | `0` | — | `+0.028` (`+0.00%`) |
| **`bcir_c11_v3` `MWMG_Hybrid` `f16`** | `MWMG_Hybrid` | `F16C` W + `F16C` KV | **`1544.1`** | `1763.3` | `1382.5` | `1.1 / 18.0 / 31.4` | **YES** | `0` | — | `+0.009` (`+0.00%`) |
| **`bcir_c11_v3` `Triad_GW_UniSLM` `f16`** | `Triad_GW_UniSLM` | `F16C` + UC-8b `F=156` | **`1399.4`** | `1640.3` | `1043.3` | `2.1 / 22.0 / 31.4` | **YES** | `0` | — | `-0.000` (`-0.00%`) |
| **`bcir_c11_v3` `WG11_gNorm_t1` `q8_kv16`** | `WG11_gNorm_t1` | `Q8_0` W + `F16C` KV | **`983.7`** | `1216.1` | `697.8` | `6.0 / 18.0 / 31.4` | **YES** | `0` | — | `-0.227` (`-0.04%`) |

### 3.1 L3-Residency Crossover & OS/Systems Ablations (`2 MiB` THP + vCPU Pinning)

1. **FP32 KV vs. F16C KV Crossover Inside L3:** Because `q8_kv32` (`36 MiB` arena) and `f16_kv32` (`40 MiB` arena) fit inside Haswell's 45 MiB L3, `KERN_18` FP32 KV (`146.2 µs` vs. `KERN_8` F16C `199.4 µs`) avoids `vcvtph2ps` instruction latency across `ctx = 1..2048` and wins 4K mean (`968.1` vs `892.5 tok/s`). Once `ctx → 4096` (`KV = 24 MiB`), halving L3 bandwidth lets `q8_kv16` (`595.6` vs `538.8 tok/s`) and `f16` (`507.6` vs `469.9 tok/s`) cleanly overtake `kv32`.
2. **2 MiB THP + vCPU Pinning Ablation (`B0_GQA`, same binary via `BCIR_NO_THP=1` / `BCIR_NO_PIN=1`):**
   - On **`f16_kv32` (`40 MiB` arena — straddling L3 & 4 KiB L2 STLB's `4 MiB` ceiling)**: `no_thp_no_pin = 560.4 tok/s` → `THP only = 759.5 tok/s (+35.5%)` → `Pin only = 774.1 tok/s (+38.1%)` → **`full_v3 (THP+Pin) = 841.5 tok/s (+50.2%)`**, with `AnonHugePages` verified at `0 MiB → 40 MiB` (`100%` of arena).
   - On **`q8_kv16` (`24 MiB` arena)**: `no_thp = 773.9 tok/s (at4096 = 496.0)` → **`full_v3 = 892.5 tok/s (at4096 = 595.6)`**, proving **`+15.3%` overall (`+20.1%` at 4K)** from 2 MiB THP alone and `+8.1%` from vCPU pinning (`no_pin = 826.0 tok/s`).

---

## 4. Track 1: Training vs. Same-Session JAX `0.12.2` OpenXLA CPU & Ablations (`mm_mode=0`) `[measured]`

### 4.1 Stage 0A Parity & `1T == 2T` Gate

All `5/5` architectures (`B0_GQA`, `WG11_WedgeGQA`, `WG11_gNorm_t1`, `MWMG_Hybrid`, `Triad_GW_UniSLM`) with `mm_mode=0` (`KERN_20` prepacked B-panel cache + fused `dW + ||dW||_2^2` epilogue active) pass full forward + backward + `mup_v1` AdamW parity against JAX `0.12.2` (`fwd rel_L2 = 3.91e-7–4.95e-7`, `grad rel_L2 = 4.14e-7–5.38e-7`, `step1 w rel_L2 = 3.94e-7–8.38e-7`, `|Δloss| <= 4.62e-7`) with **`0/0/0` `1T == 2T` bit diffs**.

### 4.2 Track 1A Same-Session Isolated Subprocess Speed & Peak RSS (`L1` & `PR869`, `mm_mode=0`)

| Suite | Architecture | BCIR v3 (`ms` / `tok/s` / RSS / THP) | JAX `0.12.2` (`ms` / `tok/s` / comp / RSS) | **Steady Speedup** | **RSS Reduction** |
|---|---|---|---|---:|---:|
| `L1 B8×T256` | `B0_GQA` | `822.5ms` / **`2,490`** / `474.1 MiB` / `420 MiB` | `1325.8ms` / `1,545` / `3.88s` / `1114.6 MiB` | **`1.61×`** | **`2.35×`** |
| `L1 B8×T256` | `WG11_WedgeGQA` | `817.0ms` / **`2,507`** / `474.1 MiB` / `424 MiB` | `1472.4ms` / `1,391` / `5.72s` / `1287.5 MiB` | **`1.80×`** | **`2.72×`** |
| `L1 B8×T256` | `WG11_gNorm_t1` | `846.6ms` / **`2,419`** / `474.1 MiB` / `432 MiB` | `1425.2ms` / `1,437` / `5.88s` / `1244.5 MiB` | **`1.68×`** | **`2.62×`** |
| `L1 B8×T256` | `MWMG_Hybrid` | `903.1ms` / **`2,268`** / `484.9 MiB` / `448 MiB` | `2244.8ms` / `912` / `13.38s` / `1808.5 MiB` | **`2.49×`** | **`3.73×`** |
| `L1 B8×T256` | `Triad_GW_UniSLM` | `914.4ms` / **`2,240`** / `495.4 MiB` / `456 MiB` | `1794.1ms` / `1,142` / `9.69s` / `1625.8 MiB` | **`1.96×`** | **`3.28×`** |
| `PR869 B8×T512` | `B0_GQA` | `3700.4ms` / **`1,107`** / `1250.5 MiB` / `1214 MiB` | `6741.3ms` / `608` / `7.38s` / `2402.0 MiB` | **`1.82×`** | **`1.92×`** |
| `PR869 B8×T512` | `WG11_gNorm_t1` | `3639.0ms` / **`1,126`** / `1288.3 MiB` / `1252 MiB` | `7011.8ms` / `584` / `9.49s` / `2463.6 MiB` | **`1.93×`** | **`1.91×`** |
| `PR869 B8×T512` | `MWMG_Hybrid` | `3605.2ms` / **`1,136`** / `1322.6 MiB` / `1286 MiB` | `8057.2ms` / `508` / `16.13s` / `3929.9 MiB` | **`2.23×`** | **`2.97×`** |
| `PR869 B8×T512` | `Triad_GW_UniSLM` | `3601.2ms` / **`1,137`** / `1350.1 MiB` / `1312 MiB` | `6896.3ms` / `594` / `15.99s` / `3429.0 MiB` | **`1.92×`** | **`2.54×`** |

### 4.3 Track 1B (`L1` 120-Step Real Text), Track 1C (`R0` Recall) & Honest Engineering Findings

- **Track 1B (`L1` 120 steps, `s101`, `mm_mode=0`):** `B0_GQA` **`99.5s`** (`2,469 tok/s`, `dev = 3.0901` vs JAX `158.4s / 3.0898`, **`1.59×` E2E**), `WG11_gNorm_t1` **`102.1s`** (`2,407 tok/s`, `dev = 2.8815` vs JAX `173.5s / 2.8820`, **`1.70×` E2E**), `MWMG_Hybrid` **`107.7s`** (`2,282 tok/s`, `dev = 3.1136` vs JAX `224.3s / 3.1135`, **`2.08×` E2E**), `Triad_GW_UniSLM` **`107.8s`** (`2,279 tok/s`, `dev = 3.1150` vs JAX `209.5s / 3.1146`, **`1.94×` E2E**).
- **Track 1C (`R0` recall, `mm_mode=0`):** `WG11_gNorm_t1` 2,600-step WSD completes in **`187.4–205.7s`** (`12,942–14,207 tok/s`, **`2.26×–2.49×` E2E** vs JAX `465.7s`), hitting `100.0%` `ordered_T64` on `s101` (`kv1 = 19.5%`, `kv1@256 = 16.4%`) and `s202` (`kv1 = 18.8%`, `pk = 23.3%`, `kv1@256 = 20.3%`), while `s303` (`5.6%`) honestly re-confirms the Plücker collinearity pole sensitivity of pre-gate `WG11_gNorm_t1` compared to pole-free post-gate `WG11_oNorm`. `MWMG_Hybrid` 900-step cosine finishes in **`85.8s`** (`10,747 tok/s`) vs JAX `229.3s` (**`2.67×` E2E**, identical `max_gn = 6.26`).
- **Honest Training Systems Tradeoff (`B0_GQA` `mm_mode=0` Ablation):** On `L1`, `KERN_20` prepacking alone delivers **`+6.1%` steady-state speedup** (`872.65 ms` `no_prepack` → `822.49 ms` `full_v3`), while `no_thp` (`815.71 ms`, `init = 0.565s`) edges out `full_v3` (`822.49 ms`, `init = 0.856s`) within noise on `474 MiB` arenas. On `PR869` (`1.25 GiB` arena), `KERN_20` prepacking adds **`+1.2%`** (`3745.50 → 3700.40 ms` at `+94.3 MiB` RSS), vCPU pinning adds **`+2.8%`** (`3803.96 → 3700.40 ms`), and **2 MiB THP adds `+6.4%` steady** (`3936.73 → 3700.40 ms`, saving `236.3 ms/step`), trading `~5.0 s` of Linux `khugepaged` init compaction (`1.563s` `no_thp` → `6.572s` `full_v3`) that amortizes in **~22 training steps**. Recommendation: enable 2 MiB THP unconditionally for serving arenas (`<= 64 MiB`) and multi-step training runs (`>= 25` steps), and disable eager THP (`BCIR_NO_THP=1`) only for very short diagnostic probes on tight-RAM VMs.
- **Affinity Lifecycle Fix Caught in Microbenchmarking:** During initial Track 3 runs, `bcir_tensor_pool_pin()` narrowed the main thread's CPU affinity to CPU 0 without restoring it on `bcir_tensor_pool_stop()`, causing subsequent pools and OpenMP/MKL runs to serialize on CPU 0. Storing `orig_affinity` inside `struct bcir_tensor_pool` and restoring it in `bcir_tensor_pool_stop()` resolved the bug completely (verified by a two-cycle regression test in `runtime/c/test_asm_avx2.c`).

---

## 5. Verification Gates Executed

1. **GCC 13 `-std=c11 -Wall -Wextra -Wpedantic -Werror`:** Native AVX2+FMA+F16C, portable fallback (`-DBCIR_ASM_AVX2_PORTABLE_ONLY`), ASan+UBSan, TSan (`test_asm_avx2`), and GCC `-fanalyzer` on `bcir_tensor.c` + `bcir_asm_avx2.c` — **ALL PASS (0 warnings)**.
2. **Clang 23.1.6 `-std=c11` / `-std=c23` `-Wall -Wextra -Wpedantic -Werror`:** Native AVX2+FMA+F16C, portable fallback (`-DBCIR_ASM_AVX2_PORTABLE_ONLY`), and ASan+UBSan (`test_asm_avx2` + `tools/c/sections/asm_avx2.sh`) — **ALL PASS (0 warnings)**.
3. **BCIR Core Runtime Laws:** `tools/build/manifest.py --check`, `tools/c/check_memory_discipline.sh` (zero heap in `bcir_tensor.c` & `bcir_asm_avx2.c`), `test_decoder_train` C11, `tools/c/sections/decoder_train_tsan.sh` (both race-free lock-free spin-barrier verification and injected-race fault detection), and `bcir.tests.test_red_sweep` (`pool-affinity.json` single-anchor check) — **ALL PASS**.
4. **Companion Archive Integrity:** Modular-AI PR #281 (`6f73ac3`), `23` study files + `8` `mm_mode=0` checkpoints, SHA-256 `bad = 0`.
