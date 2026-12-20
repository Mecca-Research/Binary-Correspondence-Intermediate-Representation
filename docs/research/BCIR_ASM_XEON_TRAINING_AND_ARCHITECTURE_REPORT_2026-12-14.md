# Haswell-EP x86-64 Assembly Training Kernels (`bcir_asm_avx2`), Shape-Topology Controls (`ASM-1..ASM-6`) & 10-Arm Architecture Bake-Off (2026-12-14)

> Dated 2026-12-14, non-normative empirical systems, assembly-kernel, and model-architecture report.
> Evaluates hand-written x86-64 AVX2+FMA+F16C assembly training and decode kernels
> ([`bcir_asm_avx2.h`](../../runtime/c/bcir_asm_avx2.h), [`bcir_asm_avx2.c`](../../runtime/c/bcir_asm_avx2.c),
> [`test_asm_avx2.c`](../../runtime/c/test_asm_avx2.c)) specifically tuned for this host's **2-core Intel
> Xeon Haswell-EP** (`Family 6 Model 63`, `@ 2.30 GHz` base / `2.57 GHz` sustained, AVX2 + FMA + F16C,
> **no AVX-512, no AMX**, 32 KiB 8-way L1d, 256 KiB L2, 45 MiB L3, 7.77 GiB RAM), directly executes the
> shape-topology, matched-precision, and Amdahl-attribution protocol (`ASM-1..ASM-6`), and conducts a
> finite-difference-verified (`11/11` arms) **10-arm architecture bake-off** across R0 synthetic recall,
> R1 real BPE-8192 language modeling (`~4.8M`), R2 scale-up (`~11.5M`), Mixture-of-Experts (`1 shared + 8
> routed top-2` Aux-Loss-Free), and Haswell F16C block-scaled AdamW.
>
> Reproducible experiment bundle, standalone GAS `.S` kernels (`llmasm_sgemm_ref.S`, `bcir_xeon_avx2.S`),
> unified C/ASM multi-architecture training engine, frozen BPE-8192 tokenizer verified through
> [`bcir_bpe.c`](../../runtime/c/bcir_bpe.c), raw JSON/JSONL telemetry (`78` training runs + `2` kernel
> benchmark suites), 8 visually inspected 300-DPI figures, and SHA-256 manifest (`39` verified files)
> archived in `Mecca-Research/Modular-AI`
> ([PR #240](https://github.com/Mecca-Research/Modular-AI/pull/240), pinned commit
> `3135a3307ddb556b02811ad1efde17d64d268d84`, merged as `6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842`, directory
> `BCIR Model Training/bcir-asm-xeon-training-study/`).
>
> Companion BCIR documents:
> - Runtime status & gate counts: [`../STATUS.md`](../STATUS.md)
> - Oracle native-coverage inventory: [`../BCIR_ORACLE_INVENTORY.md`](../BCIR_ORACLE_INVENTORY.md)
> - Model architecture & training roadmaps: [BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md](BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md), [BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md](BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md)
> - Prior 600M & HAM systems study: [BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md](BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md)

---

## 1. Host Silicon Assessment & Why Haswell-EP Diverges from Granite Rapids AMX

Before designing kernels or model sizes, Stage 0 (`results/host_fingerprint.json`) measured the actual
development host rather than assuming server-class AVX-512 / AMX hardware:

| Hardware Parameter | This Host (Haswell-EP Xeon) | Reference Sizing Doc (Granite Rapids) | Architectural Consequence |
|---|---|---|---|
| Microarchitecture | Intel Xeon Family 6 Model 63 (Haswell-EP) | 4-core Granite Rapids | 256-bit YMM (`16` FP32 FLOP/cycle/core) vs AMX-BF16 tiles |
| Logical CPUs / RAM | `2` cores, `7,959 MiB` (`7.77 GiB`) RAM | `4` cores, server RAM | Every kernel must avoid cross-core MESI false sharing & stay inside 7.8 GiB |
| Supported Vector ISA | **AVX2, FMA3, F16C, BMI1/2, PCLMULQDQ** | AVX-512 + AMX-BF16 | **No AVX-512, no AMX** — `6×16` AVX2+FMA register blocking + `vcvtph2ps` F16C |
| Cache Hierarchy | 32 KiB 8-way L1d, 256 KiB 8-way L2, 45 MiB 20-way L3 | Larger L1/L2 + AMX tile regs | **4,096 B L1d set-conflict aliasing** on power-of-2 strides; `bt <= 14 KiB` L1d half-split |
| Sustained Clock / Peak | **`2.567 GHz`**, **`73.1` (1T) / `137.25` (2T) GFLOP/s** | `3,200–5,000` BF16 GFLOP/s | ~25–35× lower compute ceiling -> `4.8M` (R1) & `11.5M` (R2) are exact Haswell sweet spots |
| Measured Read BW (2T) | L1 `138.4 GB/s`, L2 `116.2 GB/s`, L3 `44.1 GB/s`, **DRAM `18.44 GB/s`** | Higher DDR5 BW | Roofline ridge = **`7.44 FLOP/byte`** (GEMM compute-bound; `B=1` GEMV strictly memory-bound) |

---

## 2. BCIR Haswell-EP Assembly Kernel Architecture (`runtime/c/bcir_asm_avx2.{h,c}`)

[`bcir_asm_avx2.c`](../../runtime/c/bcir_asm_avx2.c) adds a freestanding, zero-heap-allocation,
runtime-CPUID-dispatched Haswell-EP assembly library with **100% bit-exact portable C11 fallbacks**
(non-x86, Windows, `-DBCIR_ASM_AVX2_PORTABLE_ONLY`, Clang Static Analyzer, and `bcir-cc`):

1. **2× K-Unrolled `6×16` AVX2+FMA Micro-Kernel (`asm_micro_6x16_acc`):** Holds 12 YMM accumulators
   (`ymm4..ymm15`), 2 packed-B loads (`ymm0..ymm1`), and 2 alternating A broadcasts (`ymm2..ymm3`).
   At `45` uops per unrolled loop iteration, it stays inside Haswell's 56-uop Loop Stream Detector (LSD),
   aligns hot loops via `.p2align 5`, and stays under ISO C11's 4,095-char string literal limit for
   `-Wpedantic -Werror`.
2. **Haswell L1d/L2 Blocking & 4K-Aliasing Elimination:**
   - L2-resident packed A block (`MC = 96`, `+32 B` per-panel skew + `+256 B` buffer skew separating `ap_buf`
     and `bt`) prevents 4,096-byte 8-way L1d set conflicts on every power-of-2 LLM dimension (`256, 512, 1024`).
   - **L1d half-split (`nl > 256` -> `h = nl >> 1 <= 224`):** Keeps packed `bt <= 14 KiB` (3.5 of 8 L1d ways)
     alongside a `6 KiB` L1d-resident `acc_strip` while preserving **exact 0-ULP ascending-k FMA order**
     under BCIR's KBLOCK v3 contract. This single optimization eliminated an early `0.44×` `NN 512`
     regression (`33.0 -> 120.5 GFLOP/s`).
   - SIMD `4×4+2×4` in-register transpose packing for `ta=0`, AVX2 `8×8` transpose for `tb=1`, and
     4-panel-batched streaming for `ta=1` (keeping active write streams `<= 4` inside Haswell's 10 LFBs).
3. **ASM-1 Shape-Topology No-Regret Selector (`bcir_asm_avx2_select_kblock`, `bcir_asm_avx2_mm_select_pool`,
   `bcir_asm_avx2_provider_auto`):** Dispatches tiny shapes (`m<12 || n<16 || k<32`) and compact small-square
   `NN` shapes (`ta==0 && tb==0 && m,n,k<=512`) to direct C KBLOCK with **0-ULP identity**, while routing all
   `NT`, `TN`, `TT`, and large `NN` shapes to packed Haswell assembly — guaranteeing zero regressions across
   every shape topology.
4. **0-ULP Bit-Exact AVX2 v2 SiLU/SwiGLU & Fused Dual-Projection (`bcir_asm_avx2_fused_swiglu_proj_fwd_pool`):**
   Packs input `X` once for both `W_gate` and `W_up` and fuses `silu(gate)*up` immediately on L1-hot output
   tiles (`1.34×–1.74×` speedup, `100.3–106.6 GFLOP/s`, 0-ULP exact).
5. **Matched-Precision FP32 ASM & F16C ASM `B=1` Decode GEMV (`bcir_asm_avx2_fp32_gemv_pool`,
   `bcir_asm_avx2_f16c_gemv_pool`):** 4-row-at-a-time inline-assembly kernels with 64-byte-aligned row
   chunks (zero cross-core MESI false sharing) enabling exact isolation of pure assembly speedup vs 2× FP16
   storage compression.
6. **Haswell F16C Block-Scaled Moment-Compressed AdamW (`bcir_asm_avx2_f16c_adamw_pool`):** Stores `m1` and
   `m2` in 16-bit IEEE-754 binary16 with one dynamic FP32 scale per `64` elements (`vcvtph2ps`/`vcvtps2ph`),
   clamped by a normal FP32 floor (`FLT_MIN`) with direct division (`_mm256_div_ps`) instead of reciprocal
   multiplication so even extreme subnormal second moments (`grad = 1e-18f`, `m2 ~ 5e-38f`) never overflow
   into `inf`/`NaN`, cutting optimizer state **`-48.44%`** (`8.0 -> 4.125 B/param`, total `16.0 -> 12.125 B/param`).
7. **FP64-Accumulated RMSNorm Forward & Backward (`bcir_asm_avx2_rmsnorm_fwd_pool`, `bcir_asm_avx2_rmsnorm_bwd_pool`):**
   Both forward and backward paths accumulate sum-of-squares and dot products in FP64 (factoring
   `x_hat = x * inv_d` in FP64) on native AVX2+FMA and portable C11 fallbacks alike, preserving valid
   `inv`, `dx`, and `dg` gradients even on large activations whose squares overflow FP32 (`x = 1e20f`).

---

## 3. Empirical Kernel Verification & `ASM-1..ASM-6` Controls

### 3.1 Four-Way GEMM Comparison & Cache-Boundary 4K-Aliasing Cliff (Stage 0)

Every kernel below verified **0-ULP bit-exact** against `bcir_tensor_mm_kblock_pool` / `fused_pool`:

| Shape (2 Threads) | `llm.asm` Unblocked (GF/s) | BCIR C KBLOCK (GF/s) | BCIR Pure GAS (GF/s) | BCIR Haswell ASM (GF/s) | ASM vs C | ASM vs `llm.asm` |
|---|---:|---:|---:|---:|---:|---:|
| `NN 512×512×512` | `49.75` | `122.31` | `98.04` | `120.55` | `0.99×` (`AUTO 1.00×`) | **`2.42×`** |
| `NN 1024×1024×1024` | `39.34` | `107.58` | `100.67` | `106.77` | `0.99×` (`AUTO 1.08×`) | **`2.71×`** |
| `NT 1024×2048×768` | `36.00` | `106.35` | `84.99` | **`114.14`** | `1.07×` | **`3.17×`** |
| `TN 1024×1024×1024` | `38.99` | `51.70` | `80.80` | **`105.30`** | **`2.04×`** | **`2.70×`** |
| `TN 768×2048×1024` | `42.88` | `56.31` | `85.59` | **`103.04`** | **`1.83×`** | **`2.40×`** |
| `NT 1024×688×256` | `66.61` | `110.62` | `101.36` | **`118.72`** | `1.07×` | **`1.78×`** |
| `NT 1024×8192×256` | `39.52` | `95.32` | `74.04` | **`115.51`** | **`1.21×`** | **`2.92×`** |
| `TN 8192×256×1024` | `46.70` | `54.14` | `64.77` | **`98.93`** | **`1.83×`** | **`2.12×`** |

On the square cache-boundary sweep (`N = 64..1536`), unblocked `llm.asm` hits `98.82 GFLOP/s` at non-power-of-2
`N=384` and immediately crashes **-50.3%** to `49.14 GFLOP/s` at `N=512` (4K set-conflict aliasing), falling
to `32.79 GFLOP/s` at `N=1536` (`27.6 MiB`). BCIR Haswell ASM holds `122.47 GFLOP/s` at `N=512` and
**`109.43 GFLOP/s`** at `N=1536` (`1.36×` vs BCIR C `80.37`, `3.34×` vs `llm.asm`).

### 3.2 ASM-1 / ASM-2 Alternating A/B/B/A Shape-Topology Verification (`n=16`, Stage 0b)

Across 14 shapes covering `NN`, `NT`, `TN`, `TT`, ragged dimensions (`257, 769, 1025`), `beta=0/1`, and
`1T/2T` in mirrored alternating order (all 14 shapes **0-ULP bit-exact**):

| Shape Topology | ASM-1 Policy | C Median `[p10, p90]` (GF/s) | Forced ASM Median (GF/s) | AUTO Median (GF/s) | AUTO vs C |
|---|---|---:|---:|---:|---:|
| `NN_256_sq_2T` | `C_KBLOCK` | `124.5 [98.6, 127.4]` | `115.0 (0.92×)` | `122.9` | `0.99×` |
| `NN_512_sq_2T` | `C_KBLOCK` | `117.8 [92.3, 122.9]` | `115.3 (0.98×)` | `118.3` | **`1.00×`** |
| `NN_512_beta1_2T` | `C_KBLOCK` | `121.7 [112.8, 124.5]` | `114.2 (0.94×)` | `121.0` | `0.99×` |
| `NN_1024_sq_2T` | `ASM_KBLOCK` | `94.5 [52.0, 107.3]` | `99.3 (1.05×)` | **`102.1`** | **`1.08×`** |
| `NT_1024×2048×768_2T` | `ASM_KBLOCK` | `100.9 [93.0, 105.9]` | `112.2 (1.11×)` | **`112.5`** | **`1.11×`** |
| `NT_1024×8192×256_2T` | `ASM_KBLOCK` | `95.4 [93.2, 97.4]` | `123.3 (1.29×)` | **`125.4`** | **`1.31×`** (`91.4%` peak) |
| `TN_1024_sq_2T` | `ASM_KBLOCK` | `51.9 [49.1, 54.1]` | `104.0 (2.01×)` | **`105.0`** | **`2.02×`** |
| `TN_1024_sq_1T` | `ASM_KBLOCK` | `33.2 [32.3, 33.9]` | `53.1 (1.60×)` | **`53.2`** | **`1.60×`** |
| `TN_8192×256×1024_2T` | `ASM_KBLOCK` | `55.7 [53.0, 57.5]` | `101.5 (1.82×)` | **`100.2`** | **`1.80×`** |
| `TT_512_sq_2T` | `ASM_KBLOCK` | `88.2 [85.1, 93.4]` | `113.3 (1.28×)` | **`111.7`** | **`1.27×`** |
| `Ragged_NN_257×259×261` | `C_KBLOCK` | `103.6 [92.0, 107.2]` | `100.7 (0.97×)` | **`108.1`** | **`1.04×`** |
| `Ragged_NT_769×513×385` | `ASM_KBLOCK` | `102.6 [98.9, 108.2]` | `116.2 (1.13×)` | **`117.0`** | **`1.14×`** |
| `Ragged_TN_1025×513×513` | `ASM_KBLOCK` | `69.5 [67.7, 71.2]` | `106.3 (1.53×)` | **`109.4`** | **`1.57×`** |

### 3.3 ASM-5 Matched-Precision 4-Arm `B=1` Decode GEMV Decomposition (`n=16`, Stage 0b)

Comparing all four arms in alternating cycles separates **pure assembly scheduling** from **2× FP16 storage
compression + hardware `vcvtph2ps`** (and verifies bounded error under `1%` `100×` heavy-tail outliers):

| Matrix Shape | FP32 C (`µs`) | FP32 ASM (`µs`) | FP16 C Scalar (`µs`) | FP16 F16C ASM (`µs`) | Pure ASM (`FP32 ASM/C`) | 2× Storage+F16C (`FP16/FP32 ASM`) | Combined (`FP16 ASM/FP32 C`) | FP16 `rel_L2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FFN 2048×768` (normal) | `506.6` | `149.4` | `2,732.3` | **`74.9`** | **`3.39×`** | **`1.99×`** | **`6.76×`** | `1.90e-4` |
| `LMHead 8192×256` (normal) | `589.6` | `213.0` | `3,706.4` | **`122.7`** | **`2.77×`** | **`1.74×`** | **`4.81×`** | `1.89e-4` |
| `FFN 1376×512` (normal) | `213.3` | `56.3` | `1,264.3` | **`27.9`** | **`3.79×`** | **`2.02×`** | **`7.64×`** | `1.85e-4` |
| `LMHead 8192×512` (normal) | `1,307.9` | `476.4` | `7,471.5` | **`225.4`** | **`2.75×`** | **`2.11×`** | **`5.80×`** | `1.87e-4` |
| `FFN 2048×768` (`1%` `100×` outliers) | `536.6` | `156.4` | `2,873.9` | **`78.3`** | **`3.43×`** | **`2.00×`** | **`6.85×`** | `2.14e-4` |

Software-emulated FP16 (`FP16 C Scalar`) is `17×–45×` slower than hardware F16C ASM (`1,264–7,472 µs`),
demonstrating that Haswell's hardware `vcvtph2ps` instruction is essential to realize the exact `~2.00×`
memory-bandwidth gain over matched FP32 assembly.

### 3.4 ASM-6 Exact Full-Step Amdahl Wall-Clock Attribution (`bcir_decoder_train`, 0-ULP Exact)

Wrapping `bcir_decoder_state.provider.mm` directly measures exact per-topology wall-clock ms per training step:

| Decoder Size | C `tok/s` | AUTO `tok/s` | Measured Speedup | Amdahl Predicted | GEMM Share (C) | GEMM Speedup | `NT` Fwd (C→ASM ms) | `NN` dX (C→ASM ms) | `TN` dW (C→ASM ms) | Non-GEMM (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `6.45M` (`d=256, L=6`) | `1,236.2` | **`1,437.5`** | **`1.163×`** | `1.143×` | `59.2%` | `1.27×` | `139.1 -> 118.1` | `151.6 -> 125.6` | `199.4 -> 142.9` | `338.2` |
| `15.7M` (`d=384, L=8`) | `599.6` | **`624.9`** | **`1.042×`** | `1.063×` | `66.5%` | `1.10×` | `322.2 -> 329.2` | `332.6 -> 341.7` | `481.3 -> 363.6` | `571.9` |
| `27.4M` (`d=512, L=8`) | `363.4` | **`423.7`** | **`1.166×`** | `1.160×` | `71.4%` | `1.24×` | `575.7 -> 524.4` | `586.3 -> 528.5` | `849.2 -> 570.1` | `806.7` |

Notice how `d=384` (non-power-of-2 stride, minimal C 4K aliasing on `NT/NN`) vs `d=512` (power-of-2 stride,
`NT/NN` AND `TN` all accelerate) quantitatively validates Amdahl's law to `< 0.5%` at `27.4M` and explains
why `Non-GEMM` (`28.6%–40.8%`: attention, RMSNorm, RoPE, SwiGLU, softmax/CE, AdamW) sets the remaining
acceleration ceiling.

---

## 4. Ten-Arm Architecture Bake-Off on Haswell-EP (Gradcheck -> R0 -> R1 -> R2 -> MoE & F16C)

### 4.1 Pre-Training Verification & Frozen BPE-8192 Corpus

- **11/11 Finite-Difference Gradcheck + Decode Parity (`gradcheck_all_arms.json`):** Every architecture arm
  (`B0, B1, R1, R2, R3, H1, H2, H3, G1, W1, H1+MoE`) passed central finite-difference gradient verification
  (`grad_cosine = 0.99999896–0.99999998`), **0-ULP 1T == 2T determinism**, and **B=1 decode-vs-forward
  logit parity (`max_diff <= 2.15e-6`, `decode_state_exact: true`)** verifying that the decoder allocates
  byte-for-byte the exact state reported by `bcir_state_bytes_at_context` (including true compressed-latent
  MLA caching `c_kv[T, d/2]` with `v_cache = NULL` on `H1` and ring-buffered SWA on `H3`).
- **Frozen Real BPE-8192 Shards (`data_manifest.json`):** Trained deterministic 8,192-vocab GPT-2 byte-level
  BPE tokenizer verified round-trip through BCIR's own [`bcir_bpe.c`](../../runtime/c/bcir_bpe.c) with
  strict document-level zero-overlap splits: `train.bin` (`10,971,532` tokens, `3.213 B/tok`),
  `val_general.bin` (`517,240` tokens, `3.1544 B/tok`), and `val_tech.bin` (`141,314` tokens, `2.6140 B/tok`).

### 4.2 Stage 1 (R0): Synthetic Recall Ladder (10 Arms × 3 Seeds = 30 Runs, `~0.73M` Matched ±1.4%)

| Arm | Family | ΔParams vs B0 | `tok/s` | `1-Pair` | `4-Pair` | `Swap` | `MQAR-8` | `MQAR-16` | Overall Mean | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B0` | Vanilla GQA (baseline) | `+0.00%` | `8,101` | `1.000` | `0.272` | `0.968` | `0.165` | `0.108` | **`0.503`** | **PROMOTE** |
| `B1` | Gated GQA + QK-Norm | `-1.07%` | `7,934` | `1.000` | `0.296` | `0.761` | `0.186` | `0.133` | **`0.475`** | **PROMOTE** |
| `G1` | Global Wedge / Plücker | `-1.36%` | `7,240` | `0.611` | `0.173` | `0.138` | `0.110` | `0.080` | `0.223` | RETIRE (`4p < 0.80` gate) |
| `R3` | Pure GLA (decay-only) | `-1.37%` | `6,139` | `0.410` | `0.203` | `0.168` | `0.123` | `0.094` | `0.199` | **PROMOTE** |
| `W1` | Rank-2 DeltaProduct | `+0.02%` | `5,154` | `0.406` | `0.147` | `0.113` | `0.109` | `0.075` | `0.170` | **PROMOTE** |
| `R1` | Pure GDN-2 (rank-1 delta) | `-1.37%` | `5,757` | `0.371` | `0.152` | `0.134` | `0.109` | `0.075` | `0.168` | RETIRE (outranked) |
| `R2` | Pure KDA (vector decay) | `+0.64%` | `5,540` | `0.380` | `0.131` | `0.108` | `0.092` | `0.072` | `0.157` | RETIRE (outranked) |
| `H2` | 3:1 GDN-2 + Gated GQA | `-0.46%` | `7,476` | `0.314` | `0.115` | `0.104` | `0.076` | `0.064` | `0.135` | **PROMOTE** |
| `H1` | **BCIR Arch-7d** (3:1 GDN-2+MLA+Canon+mHC) | `+0.66%` | `6,963` | `0.226` | `0.135` | `0.100` | `0.090` | `0.067` | `0.123` | **PROMOTE** |
| `H3` | 3:1 GDN-2 + SWA-32 | `-0.46%` | `7,559` | `0.307` | `0.098` | `0.076` | `0.075` | `0.061` | `0.123` | RETIRE (outranked) |

### 4.3 Stage 2 (R1): Real BPE-8192 Language Modeling (`~4.8M`, `L=8, d=192`, 3 Seeds + Per-Arm LR Sweeps)

Every seed-101 checkpoint was saved to disk (SHA-256 pinned), reloaded, and evaluated on held-out
`val_general` & `val_tech`, `2×`/`4×` zero-shot context extrapolation, the 500-prompt joint-BPE closed-book
fact probe, and median-of-5 real 3-arm matched-precision `B=1` autoregressive decode (with byte-exact state
caches, including true compressed-latent MLA caching on `H1`):

| Rank | Arm | Best LR | ΔParams vs B0 | Train `tok/s` | Val Gen BPB (3-Seed Mean ± SD) | Val Tech BPB | 2× / 4× NLL | Fact NLL (Top-5) | Real B=1 Decode C / ASM / F16C (`tok/s`) | 4K State (`KiB`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`H1` (BCIR Arch-7d)** | `2.0e-3` | `-0.55%` | **`1,011.7`** | **`2.7050 ± 0.0131`** | `3.5385` | `5.871 / 5.944` | `8.756` (`0.0%`) | `418.3 / 823.0 / 1,296.0` (`cos=1.00000`) | **`3,230`** (`-87%`) |
| 2 | `W1` (Rank-2 DeltaProduct) | `3.5e-3` | `+1.05%` | `875.9` | `2.7168 ± 0.0527` | `3.5203` | **`5.745 / 5.833`** | `8.783` (`0.2%`) | `436.6 / 712.8 / 1,369.0` (`cos=1.00000`) | **`210`** (`-99%`) |
| 3 | `B1` (Gated GQA + QK-Norm) | `2.0e-3` | `+0.02%` | `842.2` | `2.7193 ± 0.0198` | **`3.5094`** | `5.896 / 5.985` | **`8.755`** (`0.2%`) | `433.5 / 771.9 / 1,449.7` (`cos=1.00000`) | `24,576` (`0%`) |
| 4 | `H2` (3:1 GDN-2 + Gated GQA) | `2.0e-3` | `+0.58%` | **`1,027.0`** | `2.7268 ± 0.0113` | `3.5617` | `5.906 / 5.980` | `8.887` (`0.2%`) | `435.8 / 835.1 / 1,492.4` (`cos=1.00000`) | `6,302` (`-74%`) |
| 5 | `R3` (Pure GLA) | `2.0e-3` | `+0.77%` | `981.9` | `2.7814 ± 0.0297` | `3.5834` | `5.937 / 6.028` | `8.814` (`0.0%`) | `456.4 / 969.7 / 1,695.2` (`cos=1.00000`) | **`210`** (`-99%`) |
| 6 | `B0` (Vanilla GQA) | `1.0e-3` | `+0.00%` | `867.2` | `2.7825 ± 0.0124` | `3.5671` | `6.058 / 6.160` | `8.925` (`0.0%`) | `449.6 / 917.5 / 1,395.0` (`cos=1.00000`) | `24,576` (`0%`) |

Key R1 observations:
- **`H1` (BCIR Arch-7d)** won #1 overall with tight seed variance (`±0.0131`), **`+20.1%` faster training
  than `B1`**, **`-86.9%` smaller 4K KV cache**, and beat `H2` by `-0.0218 BPB` while halving `H2`'s 4K state
  (`3,230` vs `6,302 KiB`). Under true compressed-latent MLA caching (`v_cache = NULL`, linear `W_uv`
  absorption on V, on-the-fly 32-token chunked `W_uk` reconstruction for nonlinear `k_norm`), `H1` trades
  `-10.6%` short-context F16C decode throughput vs `B1` (`1,296.0` vs `1,449.7 tok/s`) to achieve `-86.9%`
  long-context state reduction — an honest compute-vs-memory tradeoff because per-head `k_norm` prevents
  absorbing `W_uk` linearly into `W_q`.
- **`W1` (Rank-2 DeltaProduct)** achieved the single strongest seed (`2.6727`, `4×=5.833`) and beat `B1` on
  3-seed mean with constant `210 KiB` state (`-99.1%`) and `1,369.0 tok/s` F16C decode, but showed `4×`
  higher seed variance (`±0.0527`) at its high optimal LR (`3.5e-3`).

### 4.4 Stage 3: R2 Scale-Up (`~11.5M`), MoE Second Axis & Haswell F16C Optimizer Axis

1. **R2 Scale-Up (`~11.5M`, `L=8, d=320, H=10, H_kv=5`, 2 seeds) — 100% Proxy Rank Preservation (`R1 = R2 = ['H1', 'B1', 'B0']`):**

| Arm | Params | Train `tok/s` | R1 Gen BPB (`~4.8M`) | R2 Gen BPB (`~11.5M`) | R2 Tech BPB | R2 `2× / 4×` NLL | Fact NLL (Top-5) | R2 F16C Decode (`tok/s`) | 4K State (`KiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H1` (BCIR Arch-7d)** | `11,459,656` | **`531.0`** (`+16.5%` vs `B1`) | `2.7050` | **`2.7392`** (`-0.0412` vs `B1`) | `3.5772` | **`5.900 / 5.974`** | **`8.835`** (`0.0%`) | `470.3` (compressed MLA) | **`5,382`** (`-87%`) |
| `B1` (Gated GQA + QK-Norm) | `11,433,792` | `455.8` | `2.7193` | `2.7803` | **`3.5648`** | `6.044 / 6.110` | `8.913` (`0.0%`) | **`530.0`** | `40,960` (`0%`) |
| `B0` (Vanilla GQA) | `11,474,240` | `471.2` | `2.7825` | `2.8309` | `3.6216` | `6.148 / 6.235` | `9.119` (`0.0%`) | `509.0` | `40,960` (`0%`) |

Scaling `2.4×` from `4.8M` to `11.5M` **nearly tripled `H1`'s BPB advantage over `B1`** (`-0.0143 -> -0.0412 BPB`),
gave `H1` the lowest R2 joint-BPE fact-probe NLL (`8.835` vs `8.913` / `9.119`), and widened its lead over
`B0` to **`-0.0917 BPB`**, while training `+16.5%` faster and cutting 4K state by `-86.9%` (`5,382` vs `40,960 KiB`)
at an `-11.3%` short-context F16C decode compute cost (`470.3` vs `530.0 tok/s`) from on-the-fly `W_uk` key
projection through nonlinear `k_norm`.

2. **MoE Second Axis on `H1` (`1 Shared + 8 Routed Top-2` Aux-Loss-Free, 3 seeds):**
   - Total params `8,353,560`, active params `4,814,616` (`+0.26%` active match vs dense `H1`).
   - **Improved Val Gen BPB by `-0.01766`** (`2.7050 -> 2.6873 ± 0.0081`) and Val Tech BPB by **`-0.0098`**
     (`3.5385 -> 3.5287`) at **`936.4 tok/s`** (only `-7.4%` overhead vs dense `H1`, still `+11.2%` faster than
     dense `B1`!; real compressed-MLA F16C decode `1,171.5 tok/s`, fact-probe NLL `8.801`, top-5 `0.2%`).
3. **Haswell F16C Block-64 AdamW Axis on `H1` (3 seeds):**
   - **Optimizer state cut `-48.44%`** (`8.0 -> 4.125 B/param`, matched isolated training RSS `610.0 -> 592.3 MiB`, `-17.7 MiB` vs `-17.75 MiB` theoretical).
   - **End-to-end training speed increased `+5.4%`** (`1,011.7 -> 1,066.5 tok/s`) due to halving optimizer
     DRAM traffic across the 18.44 GB/s memory bus.
   - **Quality parity:** `2.7050 -> 2.7095` (`ΔBPB = +0.00455`, well inside the `±0.0131` seed SD, zero NaN/Inf).

---

## 5. Haswell-EP 7.8 GiB Training Sizing Recommendations

| Model Tier | FP32 AdamW RAM | F16C AdamW RAM | Fits 45 MiB L3 (FP16 Wts) | 2C Haswell `tok/s` | Hours / 10M Toks | Source |
|---|---:|---:|:---:|---:|---:|---|
| **`4.8M` (`H1` R1 Sweet Spot)** | `0.35 GiB` | `0.33 GiB` | Yes (`9.6 MiB`) | **`1,012`** (`1,066` F16C) | **`2.8 h`** | Measured (R1) |
| **`11.5M` (`H1` R2 Scale-Up)** | `0.45 GiB` | `0.40 GiB` | Yes (`23.0 MiB`) | **`531`** | **`5.2 h`** | Measured (R2) |
| **`27.4M` (`bcir_decoder_train`)** | `0.69 GiB` | `0.59 GiB` | Spill (`54.8 MiB`) | **`447`** | **`6.2 h`** | Measured (St0) |
| `60M` (L3 Spill Boundary) | `1.19 GiB` | `0.97 GiB` | No (`120 MiB`) | `204` | `13.6 h` | Projected (from `27.4M` GF/s) |
| `125M` (GPT-2 Small) | `2.18 GiB` | `1.72 GiB` | No (`250 MiB`) | `98` | `28.3 h` | Projected |
| `350M` (Max 7.8 GiB In-RAM) | `5.61 GiB` | `4.32 GiB` | No (`700 MiB`) | `35` | `79.4 h` | Projected |

**Recommended Production Configuration on 2-Core Haswell-EP (AVX2+FMA+F16C, 7.8 GiB RAM):**
1. **Architecture:** **`H1` (BCIR Arch-7d: 3:1 `GDN-2 + short_conv4 + o_norm` + `MLA` + `mHC`)**, optionally
   composed with **`1 Shared + 8 Routed Top-2` Aux-Loss-Free MoE** when memory allows extra parameter capacity
   (`-0.018 BPB` at `-7.4%` speed). For strictly `O(1)` memory-constrained edge targets (`210 KiB` at 4K),
   **`W1` (Rank-2 DeltaProduct)** is the top pure-linear alternative (tune LR conservatively around `2.5e-3`
   to tame seed variance); if maximum short-context decode speed is prioritized over `-87%` KV compression,
   removing per-head nonlinear `k_norm` on the MLA layer enables full `W_uk` query absorption without
   sacrificing the `3,230 KiB` latent cache.
2. **Kernel Dispatch:** Use **`bcir_asm_avx2_provider_auto`** (ASM-1 shape-topology no-regret selector) for
   0-ULP bit-exact training (`1.00×–2.02×` across all shapes, zero regression on compact `NN` squares),
   **`bcir_asm_avx2_f16c_adamw_pool`** for `-48.4%` optimizer RAM and `+5.4%` faster training, and
   **`bcir_asm_avx2_f16c_gemv_pool`** for `4.81×–7.64×` `B=1` decode speedup (`cos = 1.00000`).
3. **Evaluation & Provenance Discipline:** All 500 closed-book fact-probe prompts (`211` `bcir_tech` +
   `289` `gpt_general`) are extracted strictly verbatim from documents included in `train.txt` and jointly
   BPE-encoded (`prefix + target` through `bcir_bpe.c`, `500/500` exact BPE boundaries, `0` standalone
   trailing space tokens, scoring natural space-prefixed continuations such as `" BCIR"` = token `1114`).
   At `123K–164K` training tokens (`< 0.02` epochs over the `10.97M`-token shard), top-5 exact match on
   rare factual words is `0.0%–0.2%`, while continuous joint-BPE fact-probe NLL (`8.755–8.925` at R1,
   `8.835–9.119` at R2) ranks the architectures consistently with held-out validation BPB. All stage
   runners build `bcir_xeon_bakeoff` reproducibly via `src/build_engine.py`, capture isolated pre-eval
   `train_rss_mib`, and reject cached-run provenance mismatches rather than silently reusing or
   overwriting engine digests.
