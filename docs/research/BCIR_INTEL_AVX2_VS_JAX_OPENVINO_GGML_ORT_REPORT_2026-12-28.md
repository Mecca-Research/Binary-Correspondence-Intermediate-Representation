# BCIR AVX2 v2 vs. Intel-Optimized Frameworks (JAX OpenXLA, OpenVINO 2026.5.1, llama.cpp/ggml v1.2.0, ONNX Runtime 1.32.0 C API, oneMKL 2026.0.3 & oneDNN 3.15.0)

- **Date:** 2026-12-28
- **Host Hardware:** 2-core Intel Xeon Haswell-EP @ 2.30 GHz (`AVX2`, `FMA3`, `F16C`, `POPCNT`, `PCLMULQDQ`; no `AVX-512`, no `AMX`; `32 KiB` L1d / `256 KiB` L2 per core, `45 MiB` shared L3; `147.2 GFLOP/s` FP32 FMA 2T peak / `73.6 GFLOP/s` 1T peak), `7.8 GiB` RAM, Ubuntu 24.04 Linux x86-64.
- **External Baselines Evaluated (PyTorch Retired — Zero PyTorch Imports or Runtime Dependencies):**
  - **Track 3 (Direct C/C++ Microkernel Roofline):** Standalone **Intel oneMKL `2026.0.3`** (`cblas_sgemm`, VML `vmsExp`, `cblas_sgemv`) and standalone **oneDNN `3.15.0`** (compiled from source for `AVX2` with `ONEDNN_BUILD_GRAPH=ON`: `dnnl::matmul`, `dnnl::softmax_forward`, `dnnl::softmax_backward`, and `dnnl::graph` fused SDPA).
  - **Track 1 (Training & Recurrence):** **JAX `0.12.2`** (`jaxlib 0.12.2`, `optax 0.2.9`, `XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"`, `jax.jit` + `jax.lax.scan` on OpenXLA CPU, evaluated under both `jax_enable_x64=True` for exact FP64 Markov MPK parity and `jax_enable_x64=False` FP32 ablation). ONNX Runtime Training (`orttraining`) is intentionally excluded from Track 1 because custom FP64 Markov scans and reverse-prefix Plücker Wedge backward passes decompose into un-fused ops calling the same oneDNN primitives already measured directly in Track 3.
  - **Track 2 (Zero-Python Pure C/C++ Cached 4K Decode):** Pure C/C++ binaries (isolated OS processes, zero Python interpreter dispatch or RSS) running the exact trained `B0_GQA` L1 checkpoint (`6,450,432` untied params): **OpenVINO `2026.5.1` C++ Runtime** (`ov::Core`, `ov::pass::MakeStateful`, `ov::hint::inference_precision(ov::element::f32)`, evaluated under both raw ONNX export and native `ov::opset13::scaled_dot_product_attention` + `beam_idx` fused `StatefulSDPA` with `f32` and `f16` KV), **`llama.cpp` / `ggml v1.2.0` C++** (`AVX2 + FMA + F16C`, `ggml_flash_attn_ext`, `GGML_ROPE_TYPE_NEOX`, both `FP32` and `F16C`), and **ONNX Runtime `1.32.0` C API** (`OrtApi`, `CPUExecutionProvider` MLAS AVX2/FMA).
- **Production BCIR Code in This PR (stacked on PR #872):**
  - [`runtime/c/bcir_asm_avx2.h`](../../runtime/c/bcir_asm_avx2.h) and [`runtime/c/bcir_asm_avx2.c`](../../runtime/c/bcir_asm_avx2.c):
    - **`KERN_16` v2 (`BCIR_ASM_KERN_FLASH_GQA_AVX2 = 16`):** Rewrote AVX2 causal Flash GQA Forward & Backward onto the `Br=6 × Bc=16` inline-ASM `6×16` micro-kernel (`asm_micro_6x16_acc`, `12` YMM accumulators, `45`-uop LSD, `2×` K-unrolled) with `j0`-outer L1d-pinned `dK/dV` tile accumulation, zero heap allocation, `x <= -60.0f` subnormal flush, and `0`-bit `1T == NT` determinism.
    - **`KERN_18` (`BCIR_ASM_KERN_GQA_HM_FP32_DECODE = 18`):** New head-major `Bc=16` blocked FP32 GQA decode kernel (`bcir_asm_avx2_gqa_headmajor_fp32_decode_pool`) using vectorized `bcir_exp256_neg` (eliminating `196,608` scalar `libm expf()` calls/token at `T=4096`), 4-row `V` AVX2+FMA accumulation, and disjoint KV-group 2T pool dispatch (expanding the normative Haswell-EP kernel registry to `19` kernels, `KERN_0 .. KERN_18`).
    - **Upgraded `KERN_8` (`BCIR_ASM_KERN_GQA_HM_F16C_DECODE = 8`):** Upgraded `bcir_asm_avx2_gqa_headmajor_f16c_decode_pool` to the same `Bc=16` vectorized `bcir_exp256_neg` + 4-row F16C decode pipeline.
  - [`runtime/c/test_asm_avx2.c`](../../runtime/c/test_asm_avx2.c) and [`tools/c/sections/asm_avx2.sh`](../../tools/c/sections/asm_avx2.sh): Full contract verification covering `KERN_0 .. KERN_18` (`0`-bit `1T == 2T` parity, scalar-reference parity, sharp-attention subnormal stability, and portable fallback) verified across all 6 compiler/sanitizer gates (`GCC 13 -O3` native/portable/ASan+UBSan and `Clang 23 -O3` native/ASan+UBSan/portable).
- **Companion Study Archive & All 14 Newly Trained Checkpoints:**
  - Modular-AI PR #278 (`https://github.com/Mecca-Research/Modular-AI/pull/278`, commit `fd0f7e77db0963d3bbd2c0b11324e9750189d848`)
  - Study folder: `BCIR Model Training/bcir-intel-avx2-vs-jax-openvino-ggml-ort-study/` (`29` files, `MANIFEST.json` SHA-256 `691f82e79681974d79431dcad7b78a3fd4ae88bba4f9a2a49db9f6bccf7b5fcf`, self-verify `bad = 0`)
  - Binary checkpoints: `BCIR Model Training/checkpoints-2026-12/intel-avx2-vs-jax-2026-12-28/` (`14` `.amixckpt` files, `215.3 MiB`, `CHECKPOINTS_MANIFEST.json` SHA-256 `d059fc4387c71a69a5fba266b25066a0cf160c85e12cb583752041200ed541db`, self-verify `bad = 0`)

---

## 1. Executive Summary

Following the retirement of PyTorch after PR #872, this study evaluates BCIR against the fastest native Intel-optimized stacks on Haswell-EP across three workload-separated tracks with zero Python overhead in Tracks 2 and 3, plus three new production AVX2 kernel optimizations (`KERN_16` v2, `KERN_18`, and upgraded `KERN_8`):

1. **Track 3 — Direct C/C++ Microkernel Roofline vs. standalone Intel oneMKL `2026.0.3` & oneDNN `3.15.0` `[measured]`:**
   - **`KERN_16` v2 (`Br=6 × Bc=16` inline-ASM Flash GQA):** Cuts `L1 B8×T256` total time from `28.51 ms` (PR #872) to **`19.42 ms`** (`1.47×` faster) and `PR869 B8×T512` from `215.97 ms` to **`143.37 ms`** (`1.51×` faster) — **beating standalone oneDNN `3.15.0` Graph SDPA Forward (`1.14×` on `L1`, `1.20×` on `PR869`), oneDNN Primitives Fwd+Bwd (`1.54×` on `L1`, `1.68×` on `PR869`), and Intel oneMKL `2026.0.3` (`1.84×` on `L1`, `1.58×` on `PR869`)**, while using **`0 B` heap** (vs. `32–256 MiB` `O(T^2)` workspace), **`0/0/0/0` `1T == 2T` bit diffs**, and zero subnormal degradation on sharp-attention stress (`qk_scale = 6.0`).
   - **`KERN_18` (FP32 head-major 4K decode) & upgraded `KERN_8` (`Bc=16` F16C 4K decode):** `KERN_18` runs `T=4096, H=4, HKV=2, dh=64` single-token decode attention in **`153.5 µs`** at `2T` (**`15.17×` faster** than PR #872's scalar FP32 path at `2,329.1 µs`, `1.999×` thread scaling, `0` `1T == 2T` diffs, `rel_L2 = 9.27e-7`). Upgraded `Bc=16 KERN_8` drops from `435.4 µs` to **`190.6 µs`** (**`2.28×` faster**, `0` diffs).
   - **`KERN_13` Softmax Cross-Entropy:** Beats standalone oneDNN `3.15.0` by **`1.23×`** (`7.78` vs. `9.59 ms` on `2048×4096`; `31.40` vs. `38.66 ms` on `4096×8192`) and Intel oneMKL VML `vmsExp` by **`2.70×–2.90×`**, with `0` `1T == 2T` bit diffs on both gradient and scalar loss, and `0.00e+00` error on uniform `1e20f` logit offset.
   - **Honest Microkernel Gaps:** On raw dense `KERN_0` SGEMM, BCIR reaches `121.6 GFLOP/s` (`82.6%` of Haswell-EP's `147.2 GFLOP/s` 2T FMA peak, `0.84×–0.93×` of oneMKL `2026.0.3` and `0.90×–0.98×` of oneDNN `3.15.0`), **while proving oneMKL's non-determinism (`29,828` `1T != 2T` bit diffs on `L1_LMH_NT` vs. BCIR's `0`)**. On `KERN_17` Q15 Top-K (`16,384 × 64`), BCIR runs at `284.3 µs` vs. oneMKL `cblas_sgemv` FP32 `219.8 µs` (`0.77×`), trading `23%` latency for **`2×` lower table RAM (`2.00` vs. `4.00 MiB`) and exact `int64` distance tie-breaking**.

2. **Track 1 — Training & Recurrence vs. JAX `0.12.2` (`jax.jit` + `jax.lax.scan` OpenXLA CPU) `[measured]`:**
   - **Stage 0A Numerical Parity:** All `5/5` architectures (`B0_GQA`, `WG11_WedgeGQA`, `WG11_gNorm_t1`, `MWMG_Hybrid`, `Triad_GW_UniSLM`) pass `5.64e-7–1.66e-6` full forward/backward/AdamW relative L2 parity against JAX `0.12.2` OpenXLA CPU and `0/0/0` `1T == 2T` bit-exactness in BCIR.
   - **Track 1A (21 Isolated Subprocess Runs across `L1 B8×T256` & `PR869 B8×T512`):** BCIR AVX2 v2 beats JAX on **every architecture** — **`1.30×–1.91×` steady-state** on non-recurrent `B0_GQA` and `WG11_*`, **`1.84×–2.13×`** on recurrent `MWMG_Hybrid` and `Triad_GW_UniSLM` vs. JAX FP64 `lax.scan` (and still **`1.56×–1.69×` faster** than JAX FP32 `lax.scan` without FP64 MPK stability!), with **`0.21–0.55 s` init vs. `3.63–15.49 s` XLA cold-compile** and **`2.27×–4.08×` lower isolated Peak RSS** (`PR869 MWMG_Hybrid`: `1,234.5 MiB` vs. JAX `4,004.6 MiB`).
   - **Track 1B & 1C (Matched Real-Text `L1` & `R0` Recall/WSD Training):** On 120-step `L1` real text (`4` architectures), BCIR matches JAX to **`0.00004–0.0015 BPB`** while running **`1.40×–1.96×` faster end-to-end** (`113.0–114.7 s` vs. `158.4–224.3 s`) at **`2.92×–4.21×` lower RSS**. On `R0` (`V=512, tied=1`), BCIR finishes `WG11_gNorm_t1` 2,600-step WSD in `224.6–231.5 s` vs. JAX `465.7 s` (**`2.01×` faster, `4.46×` lower RSS**) and `MWMG_Hybrid` 900-step cosine in `98.8 s` vs. JAX `229.3 s` (**`2.32×` faster, `6.11×` lower RSS**, identical `max_gn = 6.26`).
   - **Diagnostic Finding on `WG11_gNorm_t1`:** Masking pre-gate `RMSNorm(g)` at `t = 0` beats `B0_GQA` by **`-0.210 BPB`** on L1 (`dev = 2.8817` vs. `3.0914`, JAX `2.8820`) and achieves `97.8%–100.0%` `ordered_T64` across `3/3` R0 seeds, **yet still spikes (`max_gn = 680.17` on L1, `59.5–113.1` on R0; JAX `412.94` / `33.21`)** because any repeated consecutive token (`tok[1] == tok[0]`) makes `z[1] ∧ v[1] = 0` identically (Plücker collinearity), driving a zero vector into pre-gate `RMSNorm(g, eps=1e-5)`. Post-gate `WG11_oNorm` (PR #872: `96.1% kv1`, `100% passkey`, `max_gn <= 8.7`) remains the provably pole-free normalization because `a·n1 + (1-a)·g` stays strictly bounded away from zero.

3. **Track 2 — Zero-Python Pure C/C++ Cached 4K Decode (`B0_GQA`, `100.0%` Top-1 64-Step Logit Parity) `[measured]`:**
   - **FP32 Weights + KV (`24.00 MiB` KV):** BCIR C11 v2 (`KERN_18`) hits **`505.2 tok/s` mean (`332.6 tok/s` at `ctx=4096`, `120.6 MiB RSS`)** — **`4.64×` faster** than PR #872 scalar FP32 (`108.8 tok/s`), **`1.40×` faster** than `llama.cpp` / `ggml v1.2.0` FP32 (`361.3 tok/s`), **`2.80×` faster** than fused OpenVINO `2026.5.1` C++ `StatefulSDPA` (`180.4 tok/s`), and **`4.26×` faster** than ONNX Runtime `1.32.0` C API (`118.5 tok/s`).
   - **F16C Weights + KV (`12.00 MiB` KV):** BCIR C11 v2 (`Bc=16 KERN_8`) hits **`774.3 tok/s` mean (`466.1 tok/s` at `ctx=4096`, `138.2 MiB RSS`)** — **`1.51×` faster** than PR #872 (`512.6 tok/s`), **`1.64×` faster** than `ggml v1.2.0` F16C (`471.2 tok/s`, though `ggml` edges Peak RSS at **`93.0 MiB`**!), and **`4.07×` faster** than OpenVINO `2026.5.1` `StatefulSDPA` `f16 KV` (`190.1 tok/s`).
   - **OpenVINO `2026.5.1` Fusion Discovery:** Naive ONNX `MakeStateful` export fails to trigger OpenVINO's `ScaledDotProductAttention` fusion on GQA, decomposing into `Concat + MatMul + Softmax + MatMul` and leaking dynamic-shape JIT descriptors across `4,096` sequence lengths (`37.0 tok/s`, `5,388.4 MiB RSS`). Emitting OpenVINO's exact `Gather(beam_idx) -> Concat -> Broadcast -> ov::opset13::scaled_dot_product_attention` IR fuses all 6 layers into `('ScaledDotProductAttention', 6)`, lifting OpenVINO **`4.88×–5.14×`** to `180.4–190.1 tok/s` and cutting RSS **`23.9×`** to `212.8–225.2 MiB` — giving Intel OpenVINO its strongest possible C++ baseline.
   - **BCIR Custom Mixers (`B=1` 4K Decode):** Pure C11 `MWMG_Hybrid` F16C reaches **`1,293.9 tok/s` mean (`1,099.2 tok/s` at `ctx=4096`)** in **`1.10 MiB` KV+Markov state** (`2.75×` faster and `10.9×` smaller KV state than `ggml v1.2.0` `B0_GQA` F16C); `Triad_GW_UniSLM` F16C reaches **`1,147.7 tok/s`** (`2.06 MiB`); `WG11_gNorm_t1` F16C reaches **`1,105.7 tok/s`** (`6.00 MiB`).

---

## 2. Production Haswell-EP AVX2 Kernel Upgrades (`KERN_16` v2, `KERN_18`, `KERN_8` v2)

### 2.1 `KERN_16` v2 (`Br=6 × Bc=16` Inline-ASM Flash GQA)

PR #872's initial `KERN_16` tiled `Br=4 × Bc=16` with `flash_dot4_avx2` (`4`-YMM horizontal dot-product loops requiring `128` horizontal reductions per tile) and `i`-outer backward loops that streamed strided `dK`/`dV` writes through DRAM on every query row. `KERN_16` v2 eliminates both bottlenecks inside `runtime/c/bcir_asm_avx2.c`:

- **Forward (`flash_gqa_fwd_avx2_head`):** Packs `6` query rows via `asm_pack_a_block` and `16` key/value columns via `asm_pack_b16` (`8×8` AVX2 register transpose) and executes both `S = Q @ K^T` (`6×16`) and `O += P @ V` (`6×16` chunks across `dh`) through the existing `asm_micro_6x16_acc` inline-assembly micro-kernel (`12` live YMM accumulators, `45` uops vs. Haswell's `56`-uop LSD, `2×` K-unrolled, zero horizontal sums). Online softmax uses vectorized `bcir_exp256_neg` with exact `x <= -60.0f` flush-to-zero.
- **Backward (`flash_gqa_bwd_avx2_kvhead`):** Switches to **`j0`-outer tiling** per `(b, kvh)` task so `dk_tiles[n_cb][3][96]` and `dv_tiles[n_cb][3][96]` (`12 KiB` total for `dh = 64`) stay **permanently pinned in L1d** across all query blocks `i >= j0` and all GQA query heads `g = 0 .. group-1`, flushed once to DRAM per `Bc=16` column tile. All five backward contractions (`Q@K^T`, `dO@V^T`, `dS@K`, `P^T@dO`, `dS^T@Q`) execute via `asm_micro_6x16_acc` with zero heap allocation and `0`-bit `1T == NT` determinism.

### 2.2 `KERN_18` (`GQA_HM_FP32_DECODE`) & Upgraded `KERN_8` (`GQA_HM_F16C_DECODE`)

PR #872's FP32 decode path looped single-threaded scalar C over `t = 0 .. n_ctx-1`, calling scalar `libm expf()` twice per token (`196,608` calls/token across `6` layers × `4` heads at `T=4096`), and `KERN_8` also evaluated scalar `expf()` per token. Both `KERN_18` (`bcir_asm_avx2_gqa_headmajor_fp32_decode_pool`, normative ID `18`) and upgraded `KERN_8` now share:

- **Group-shared `Bc=16` blocked online softmax:** Processes `16` cached keys/values per block for all `group = H / HKV` query heads sharing a KV head (halving KV DRAM/L3 traffic on `H=4, HKV=2`), computing `16` probabilities in `2` calls to vectorized `bcir_exp256_neg` (reducing exp evaluations by `16×` and removing all `libm expf()` calls from the inner loop).
- **4-row-at-a-time `V` AVX2+FMA accumulation & disjoint 2T KV-group dispatch:** Accumulates `4` value rows simultaneously into `8` YMM registers (`dh = 64`) across disjoint `kvh` tasks (`0`-bit `1T == 2T` determinism).

### 2.3 Normative Registry Update & 6-Gate Verification

| ID | Kernel Name | Caps | YMM | LSD uops | Align | L1d Budget | Verification |
|---:|---|---|---:|---:|---:|---:|---|
| `8` | `GQA_HM_F16C_DECODE` (v2 `Bc=16`) | `AVX2+FMA+F16C` | `14` | `0` | `32 B` | `24 KiB` | `0`-bit `1T==2T`, `2.28×` faster vs PR #872 |
| `16` | `FLASH_GQA_AVX2` (v2 `6×16` ASM) | `AVX2+FMA` | `15` | `45` | `64 B` | `28 KiB` | `0`-bit `1T==2T`, `0 B` heap, `1.47×–1.51×` faster vs PR #872 |
| `18` | `GQA_HM_FP32_DECODE` (NEW) | `AVX2+FMA` | `14` | `0` | `32 B` | `24 KiB` | `0`-bit `1T==2T`, `rel_L2=9.27e-7`, `15.17×` faster vs scalar |

All `KERN_0 .. KERN_18` contracts in `runtime/c/test_asm_avx2.c` passed under `-std=c11 -Wall -Wextra -Werror -ffp-contract=off -fno-math-errno` across all 6 local compiler/sanitizer gates (`GCC 13 -O3` native, `GCC 13 -O3` portable, `GCC 13` ASan+UBSan, `Clang 23 -O3` native, `Clang 23` ASan+UBSan, `Clang 23 -O3` portable).

---

## 3. Track 3: Direct C/C++ Microkernel Roofline (vs. Standalone oneMKL `2026.0.3` & oneDNN `3.15.0`)

All Track 3 benchmarks run in pure C/C++ (`bench_track3_baseline` vs. `bench_track3_v2`, zero Python, uncontested on 2 cores, median of 9 iterations after 3 warmups). For `KERN_16`, Intel libraries receive pre-transposed `[B, H, T, dh]` buffers (excluding layout copy time in Intel's favor).

### 3.1 `KERN_0` SGEMM (`2T`, Peak = `147.2 GFLOP/s`) `[measured]`

| Shape | BCIR `KERN_0` (`ms` / `GF` / `%Peak`) | oneMKL `2026.0.3` (`ms` / `GF` / `%Peak`) | oneDNN `3.15.0` (`ms` / `GF` / `%Peak`) | `1T==2T` Bit Diffs (BCIR / MKL / oneDNN) |
|---|---:|---:|---:|---|
| `L1_QKV_NT` (`2048×256×256`) | `2.207 ms` / `121.6` (`82.6%`) | `2.061 ms` / `130.3` (`88.5%`) | `2.160 ms` / `124.3` (`84.4%`) | `0` / `0` / `0` |
| `L1_FFN_NT` (`2048×704×256`) | `6.398 ms` / `115.4` (`78.4%`) | `5.569 ms` / `132.6` (`90.1%`) | `5.884 ms` / `125.5` (`85.2%`) | `0` / `0` / `0` |
| `L1_LMH_NT` (`2048×4096×256`) | `38.930 ms` / `110.3` (`74.9%`) | `32.845 ms` / `130.8` (`88.8%`) | `36.858 ms` / `116.5` (`79.2%`) | **`0`** / **`29,828`** / `0` |
| `L1_dFFN_TN` (`704×256×2048`) | `7.071 ms` / `104.4` (`70.9%`) | `6.278 ms` / `117.6` (`79.9%`) | `6.572 ms` / `112.3` (`76.3%`) | `0` / `0` / `0` |
| `PR869_FFN_NT` (`4096×1024×384`) | `29.194 ms` / `110.3` (`75.0%`) | `27.346 ms` / `117.8` (`80.0%`) | `26.505 ms` / `121.5` (`82.6%`) | `0` / `0` / `0` |

### 3.2 `KERN_16` Flash GQA: PR #872 vs. BCIR v2 `6×16` ASM vs. oneDNN `3.15.0` & oneMKL `2026.0.3` `[measured]`

| Shape | PR #872 Fwd/Bwd/Tot (`ms`) | **BCIR v2 Fwd/Bwd/Tot (`ms`)** | oneDNN Graph SDPA Fwd (`ms`) | oneDNN Prim Fwd/Bwd/Tot (`ms`) | oneMKL Fwd/Bwd/Tot (`ms`) | BCIR v2 Speedup (Graph / Prim / MKL) | `O(T^2)` Heap (BCIR / Intel) | `1T==2T` Diffs |
|---|---:|---:|---:|---:|---:|---|---|---|
| `L1_B8_T256_H4_KV2` | `10.71 / 17.80 / 28.51` | **`6.38 / 13.04 / 19.42`** | `7.25` | `7.69 / 22.18 / 29.88` | `21.18 / 14.55 / 35.73` | **`1.14×` / `1.54×` / `1.84×`** | `0 B` / `32 MiB` | `0/0/0/0` |
| `L1_SHARP_T256_SUBNORM` | `9.26 / 15.69 / 24.94` | **`6.89 / 12.68 / 19.56`** | `7.81` | `7.77 / 21.78 / 29.55` | `21.81 / 14.46 / 36.27` | **`1.13×` / `1.51×` / `1.85×`** | `0 B` / `32 MiB` | `0/0/0/0` |
| `PR869_B8_T512_H8_KV2` | `76.10 / 139.87 / 215.97` | **`45.61 / 97.76 / 143.37`** | `54.59` | `64.34 / 176.79 / 241.13` | `117.85 / 108.91 / 226.77` | **`1.20×` / `1.68×` / `1.58×`** | `0 B` / `256 MiB` | `0/0/0/0` |

### 3.3 `KERN_13`, `KERN_14`, `KERN_15`, `KERN_17`, `KERN_8`, `KERN_18` Summary `[measured]`

| Kernel | Shape (`2T` unless noted) | BCIR v2 | Baseline / Intel Reference | Speedup | Contract & Parity |
|---|---|---:|---:|---:|---|
| `KERN_13` CE Loss | `2048 × 4096` / `4096 × 8192` | `7.78 ms` / `31.40 ms` | oneDNN `9.59 / 38.66 ms`; MKL VML `22.59 / 84.74 ms` | **`1.23×` / `2.70×–2.90×`** | `0`-bit `1T==2T`, `1e20_err = 0.00e+00`, `rel_d = 2.09e-9` |
| `KERN_14` MPK FP64 | `B=8, T=256, H=4, S=16` | `10.28 / 32.90 ms` (`43.18 ms`) | `1T`: `88.87 ms` (`2.06×` thread scaling) | — | `0/0` `1T==2T`, `0` heap |
| `KERN_15` Wedge | `B=8, T=256, R=22` | `1.27 / 2.77 ms` (`4.05 ms`) | `1T`: `8.00 ms` (`1.98×` thread scaling) | — | `0/0` `1T==2T`, `0` heap |
| `KERN_17` Q15 Top-K | `16,384 × 64, K=8` (`1T`) | `284.3 µs` (`2.00 MiB`) | MKL `cblas_sgemv` FP32 `219.8 µs` (`4.00 MiB`) | `0.77×` (honest gap) | `exact_int64 = 1`, `2×` lower RAM |
| `KERN_18` FP32 4K Decode | `T=4096, H=4, HKV=2, dh=64` | **`153.5 µs`** (`1T: 306.8 µs`) | PR #872 scalar FP32 `2,329.1 µs` | **`15.17×`** | `0` `1T==2T`, `rel_L2 = 9.27e-7` |
| `KERN_8` v2 F16C 4K Decode | `T=4096, H=4, HKV=2, dh=64` | **`190.6 µs`** (`1T: 385.5 µs`) | PR #872 `KERN_8` `435.4 µs` | **`2.28×`** | `0` `1T==2T`, `rel_L2 = 2.16e-4` |

---

## 4. Track 1: Training & Recurrence vs. JAX `0.12.2` (`jax.jit` + `jax.lax.scan` OpenXLA CPU)

### 4.1 Stage 0A Numerical Parity & `1T == 2T` Gate `[measured]`

| Architecture | Params (`B=2, T=32, D=128`) | BCIR `1T==2T` (Fwd/Grad/Step) | `fwd rel_L2` | `grad rel_L2` | `step1 w rel_L2` | `|Δloss|` | Verdict |
|---|---:|---|---:|---:|---:|---:|---|
| `B0_GQA` | `723,328` | `0 / 0 / 0` | `9.72e-07` | `6.81e-07` | `1.66e-06` | `9.29e-08` | **PASS** |
| `WG11_WedgeGQA` | `736,064` | `0 / 0 / 0` | `1.03e-06` | `6.86e-07` | `1.04e-06` | `1.44e-07` | **PASS** |
| `WG11_gNorm_t1` | `736,320` | `0 / 0 / 0` | `1.05e-06` | `8.41e-07` | `1.06e-06` | `1.84e-07` | **PASS** |
| `MWMG_Hybrid` | `734,480` | `0 / 0 / 0` | `9.64e-07` | `5.64e-07` | `8.05e-07` | `2.12e-07` | **PASS** |
| `Triad_GW_UniSLM` | `742,048` | `0 / 0 / 0` | `9.49e-07` | `6.12e-07` | `7.33e-07` | `4.59e-07` | **PASS** |

### 4.2 Track 1A: Cold-Compile, Steady-State Speed & Isolated Peak RSS (`21` Subprocess Runs) `[measured]`

| Suite | Architecture | BCIR AVX2 v2 (`ms` / `tok/s` / `init` / `RSS`) | JAX `0.12.2` XLA FP64 (`ms` / `tok/s` / `comp` / `RSS`) | JAX `0.12.2` XLA FP32 | BCIR Steady Speedup | BCIR RSS Savings |
|---|---|---|---:|---:|---:|---:|
| `L1 B8×T256` | `B0_GQA` | **`970.1 ms` / `2,111` / `0.21s` / `416.5 MiB`** | `1,258.3 ms` / `1,628` / `3.63s` / `1,065.2 MiB` | — | **`1.30×`** | **`2.56×`** |
| `L1 B8×T256` | `WG11_WedgeGQA` | **`957.4 ms` / `2,139` / `0.21s` / `423.0 MiB`** | `1,410.1 ms` / `1,452` / `5.64s` / `1,302.7 MiB` | — | **`1.47×`** | **`3.08×`** |
| `L1 B8×T256` | `WG11_gNorm_t1` | **`899.4 ms` / `2,277` / `0.21s` / `430.9 MiB`** | `1,502.5 ms` / `1,363` / `5.47s` / `1,334.8 MiB` | — | **`1.67×`** | **`3.10×`** |
| `L1 B8×T256` | `MWMG_Hybrid` | **`932.7 ms` / `2,196` / `0.21s` / `448.2 MiB`** | `1,983.0 ms` / `1,033` / `10.68s` / `1,829.3 MiB` | `1,456.8 ms` / `1,406` / `1,531 MiB` | **`2.13×` (`1.56×` FP32)** | **`4.08×`** |
| `L1 B8×T256` | `Triad_GW_UniSLM` | **`950.8 ms` / `2,154` / `0.22s` / `458.1 MiB`** | `2,029.7 ms` / `1,009` / `10.00s` / `1,690.2 MiB` | `1,479.9 ms` / `1,384` / `1,506 MiB` | **`2.13×` (`1.56×` FP32)** | **`3.69×`** |
| `PR869 B8×T512` | `B0_GQA` | **`4,143.2 ms` / `989` / `0.49s` / `1,150.6 MiB`** | `6,477.5 ms` / `632` / `8.09s` / `2,614.7 MiB` | — | **`1.56×`** | **`2.27×`** |
| `PR869 B8×T512` | `WG11_gNorm_t1` | **`4,068.4 ms` / `1,007` / `0.55s` / `1,186.8 MiB`** | `7,759.3 ms` / `528` / `8.81s` / `2,736.8 MiB` | — | **`1.91×`** | **`2.31×`** |
| `PR869 B8×T512` | `MWMG_Hybrid` | **`4,215.4 ms` / `972` / `0.49s` / `1,234.5 MiB`** | `8,216.2 ms` / `499` / `15.49s` / `4,004.6 MiB` | `7,105.8 ms` / `576` / `3,223 MiB` | **`1.95×` (`1.69×` FP32)** | **`3.24×`** |
| `PR869 B8×T512` | `Triad_GW_UniSLM` | **`4,264.5 ms` / `960` / `0.49s` / `1,259.0 MiB`** | `7,857.0 ms` / `521` / `14.26s` / `3,553.2 MiB` | — | **`1.84×`** | **`2.82×`** |

### 4.3 Track 1B (L1 Real Text, 120 Steps) & Track 1C (R0 Recall & WSD) `[measured]`

| Track | Architecture | Engine | Wall (s) | e2e `tok/s` | Primary Quality Metric | `max_gn` | Peak RSS (MiB) |
|---|---|---|---:|---:|---|---:|---:|
| `L1` (`120st s101`) | `B0_GQA` | BCIR AVX2 v2 / JAX `0.12.2` | **`113.1`** / `158.4` (`1.40×`) | **`2,173`** / `1,551` | `dev BPB`: `3.0914` vs. `3.0898` (`|Δ|=0.0015`) | `3.95` / `3.95` | **`420.6`** / `1,228.5` |
| `L1` (`120st s101`) | `WG11_gNorm_t1` | BCIR AVX2 v2 / JAX `0.12.2` | **`113.0`** / `173.5` (`1.54×`) | **`2,175`** / `1,416` | `dev BPB`: **`2.8817`** vs. `2.8820` (`|Δ|=0.0003`) | `680.17` / `412.94` | **`433.4`** / `1,401.4` |
| `L1` (`120st s101`) | `MWMG_Hybrid` | BCIR AVX2 v2 / JAX `0.12.2` | **`114.7`** / `224.3` (`1.96×`) | **`2,142`** / `1,096` | `dev BPB`: `3.1135` vs. `3.1135` (`|Δ|=0.00004`) | `2.88` / `2.88` | **`450.6`** / `1,898.6` |
| `L1` (`120st s101`) | `Triad_GW_UniSLM` | BCIR AVX2 v2 / JAX `0.12.2` | **`114.3`** / `209.5` (`1.83×`) | **`2,151`** / `1,173` | `dev BPB`: `3.1148` vs. `3.1146` (`|Δ|=0.0002`) | `5.27` / `5.27` | **`458.4`** / `1,760.1` |
| `R0` (`2600 WSD`) | `WG11_gNorm_t1` (`s101/202/303`) | BCIR AVX2 v2 (`3` seeds) | **`227.2 / 231.5 / 224.6`** | **`11,498–11,853`** | `ord64`: `100.0 / 97.8 / 100.0%`; `kv1`: `17.2 / 14.8 / 8.6%` | `102.5 / 113.1 / 59.5` | **`150.2–151.8`** |
| `R0` (`2600 WSD`) | `WG11_gNorm_t1` (`s202`) | JAX `0.12.2` XLA CPU | `465.7` (BCIR **`2.01×`**) | `5,717` (`5,777` steady) | `ord64`: `100.0%`; `kv1`: `5.5%`; `pk`: `8.9%` | `33.21` | `669.9` (BCIR **`4.46×`**) |
| `R0` (`900 cos`) | `MWMG_Hybrid` (`s202`) | BCIR AVX2 v2 / JAX `0.12.2` | **`98.8`** / `229.3` (**`2.32×`**) | **`9,329`** / `4,019` | `ord64`: `5.9%` vs. `5.8%`; `pk`: `10.5%` vs. `10.5%` | `6.26` / `6.26` | **`137.1`** / `838.1` (**`6.11×`**) |

**Plücker Collinearity Pole Analysis (`WG11_gNorm_t1`):** Even after masking `t = 0`, any repeated consecutive token (`tok[t] == tok[t-1]`, e.g. `t = 1` where `v[1] = z[0] = z[1]`) forces `raw[t] = z[t] ∧ v[t] = 0 ⇒ p = c = g = 0` into `RMSNorm(g, eps=1e-5)`, triggering the `1/sqrt(1e-5) = 316.2×` backward Jacobian pole on both BCIR and JAX. Post-gate `WG11_oNorm` (PR #872) remains the recommended wedge normalization until an adaptive denominator floor (`eps_g >= 1e-2` or norm-gated blend) is evaluated in follow-up work.

---

## 5. Track 2: Zero-Python Pure C/C++ Cached 4K Decode (`B=1, 2T, ctx=0 → 4,096`)

Every Track 2 engine runs as a standalone compiled C/C++ executable in its own OS process on the exact trained `L1_BCIR_B0_GQA_s101.amixckpt` checkpoint (`6,450,432` untied params), verified across 64 autoregressive steps against BCIR C11 FP32 (`100.0%` Top-1 match across all 10 `B0_GQA` rows):

| Pure C/C++ Engine (`2T`) | Architecture | Precision / KV | TTFT `T=64` | **4K Mean `tok/s`** | `ctx=64` | `ctx=1024` | `ctx=4096` | KV State | Peak RSS | `1T==2T` | 64-Step Parity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **BCIR C11 v2 (`KERN_7` + `KERN_8` v2)** | `B0_GQA` | F16C weights+KV | `9.29 ms` | **`774.3`** | `1,904.2` | `1,045.5` | **`466.1`** | `12.00 MiB` | `138.2 MiB` | `0` | `5.21e-5`, `100%` |
| **BCIR C11 v2 (`KERN_6` + `KERN_18`)** | `B0_GQA` | FP32 weights+KV | `10.30 ms` | **`505.2`** | `1,009.4` | `783.7` | **`332.6`** | `24.00 MiB` | `120.6 MiB` | `0` | `0.00e+00`, `100%` |
| BCIR C11 PR #872 (`old KERN_8`) | `B0_GQA` | F16C weights+KV | `9.07 ms` | `512.6` | `1,996.2` | `776.4` | `306.7` | `12.00 MiB` | `138.5 MiB` | `0` | `5.21e-5`, `100%` |
| `llama.cpp` / `ggml v1.2.0` C++ | `B0_GQA` | F16C weights+KV | `24.20 ms` | `471.2` | `1,138.0` | `688.9` | `293.3` | `12.00 MiB` | **`93.0 MiB`** | `0` | `6.21e-5`, `100%` |
| `llama.cpp` / `ggml v1.2.0` C++ | `B0_GQA` | FP32 weights+KV | `28.14 ms` | `361.3` | `539.4` | `517.3` | `248.9` | `24.00 MiB` | `117.4 MiB` | `0` | `7.41e-8`, `100%` |
| **OpenVINO `2026.5.1` C++ (`StatefulSDPA`)** | `B0_GQA` | FP32 + F16 KV | `16.16 ms` | `190.1` | `335.1` | `242.2` | `128.8` | `12.00 MiB` | `212.8 MiB` | `0` | `1.78e-5`, `100%` |
| **OpenVINO `2026.5.1` C++ (`StatefulSDPA`)** | `B0_GQA` | FP32 + F32 KV | `16.68 ms` | `180.4` | `386.3` | `235.3` | `98.0` | `24.00 MiB` | `225.2 MiB` | `0` | `2.25e-7`, `100%` |
| ONNX Runtime `1.32.0` C API (`CPU_EP`) | `B0_GQA` | FP32 weights+KV | **`8.40 ms`** | `118.5` | `750.9` | `211.5` | `66.4` | `24.00 MiB` | `253.5 MiB` | `0` | `2.23e-7`, `100%` |
| BCIR C11 PR #872 (scalar FP32) | `B0_GQA` | FP32 weights+KV | `8.99 ms` | `108.8` | `1,001.5` | `207.6` | `63.3` | `24.00 MiB` | `120.5 MiB` | `0` | `4.24e-8`, `100%` |
| OpenVINO `2026.5.1` C++ (raw ONNX) | `B0_GQA` | FP32 + F32 KV | `15.54 ms` | `37.0` | `270.3` | `61.9` | `29.4` | `24.00 MiB` | `5,388.4 MiB` | `0` | `2.25e-7`, `100%` |
| **BCIR C11 v2 (`MWMG_Hybrid`)** | `MWMG_Hybrid` | F16C / FP32 | `9.86 / 10.07 ms` | **`1,293.9` / `861.3`** | `1,901 / 940` | `1,588 / 1,113` | **`1,099.2` / `752.7`** | **`1.10 / 2.10 MiB`** | `124.6 / 94.4 MiB` | `0` | — |
| **BCIR C11 v2 (`Triad_GW_UniSLM`)** | `Triad_GW_UniSLM` | F16C / FP32 | `14.10 / 14.93 ms` | **`1,147.7` / `781.7`** | `1,852 / 1,097` | `1,468 / 973` | **`843.9` / `587.1`** | `2.06 / 4.07 MiB` | `152.5 / 125.7 MiB` | `0` | — |
| **BCIR C11 v2 (`WG11_gNorm_t1`)** | `WG11_gNorm_t1` | F16C / FP32 | `9.70 / 10.56 ms` | **`1,105.7` / `650.5`** | `1,983 / 1,224` | `1,410 / 1,033` | **`793.8` / `471.9`** | `6.00 / 12.00 MiB` | `129.0 / 103.5 MiB` | `0` | — |

**Honest Trade-Offs Observed in Track 2:**
- **Peak RSS:** `ggml v1.2.0` F16C achieves the lowest pure-serving RSS (`93.0 MiB` vs. BCIR `B0_GQA` F16C `138.2 MiB` and `MWMG_Hybrid` FP32 `94.4 MiB`) because BCIR's `amix_create` allocates both training and decode buffers on the `amix_model` handle; splitting a decode-only loader in BCIR will bring `B0_GQA` F16C RSS under `70 MiB`.
- **Short-Prompt TTFT (`T=64`):** ONNX Runtime `1.32.0` C API (`8.40 ms`) slightly edges BCIR (`9.29–10.30 ms`) on single-batch `T=64` prefill via MLAS `SGEMM`, before falling behind by `4.26×` across 4K decode because ORT copies the growing KV cache externally at every step.

---

## 6. Reproducibility & Verification Checklist

1. **BCIR Production C11 Gates:** `tools/c/sections/asm_avx2.sh` (`test_asm_avx2` + `test_asm_avx2_portable`) plus GCC 13 & Clang 23 ASan+UBSan and `tools/build/manifest.py --check`.
2. **External Harness & Checkpoint Provenance:** Every C/C++/Python benchmark script, raw JSON output, figure (`fig1`–`fig5`), and all `14` trained `.amixckpt` binaries are archived in Modular-AI PR #278 (`fd0f7e77db0963d3bbd2c0b11324e9750189d848`, `MANIFEST.json` SHA-256 `691f82e79681974d79431dcad7b78a3fd4ae88bba4f9a2a49db9f6bccf7b5fcf`, `CHECKPOINTS_MANIFEST.json` SHA-256 `d059fc4387c71a69a5fba266b25066a0cf160c85e12cb583752041200ed541db`, both verified `bad = 0`).
3. **Next Architectural & Systems Steps:**
   - Add a lightweight decode-only checkpoint loader (`amix_serve_open`) to drop BCIR 4K serving RSS below `ggml v1.2.0`'s `93.0 MiB` (`~55–65 MiB` target).
   - Evaluate smooth-floor pre-gate wedge normalization (`eps_g = 1e-2` vs. post-gate `WG11_oNorm`) on both L1 real text and R0 associative recall to capture `WG11_gNorm_t1`'s `-0.210 BPB` L1 advantage without the Plücker collinearity pole.
   - Extend the Track 2 pure-C11 suite to `Q4_0` / `Q8_0` HAM-sharded 600M–1.5B weights against `ggml` quantized decode on the 7.8 GiB VM.
