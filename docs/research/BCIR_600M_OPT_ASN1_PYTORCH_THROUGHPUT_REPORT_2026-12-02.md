# 600M Tokens/Second Comparative Study: Native C/C++23 (`PR #827–#829`), ASN.1 (`PR #814`) & PyTorch Baseline (2026-12-02)

> Dated 2026-12-02, non-normative empirical performance and architecture report.
> Analyzes BCIR's native C/C++23/MLIR expansion merged in PR #827–#829 (`93/317` oracle modules =
> `29.3% ≈ 30%`) and the ASN.1 / ECN / StreamPack stack through PR #814, then benchmarks three
> 600M-parameter models (`BCIR-Opt-600M`, `BCIR-ASN1-600M`, and `PyTorch-600M`, plus parameter-
> matched `BCIR-Dense-600M` and `PyTorch-MoE-600M` controls) with **`tokens/second`** as the
> primary optimization objective.
>
> Reproducible experiment bundle, schemas, C/C++23/PyTorch sources, raw JSON/CSV telemetry,
> 6 figures, and SHA-256 manifest archived in `Mecca-Research/Modular-AI`
> ([PR #235](https://github.com/Mecca-Research/Modular-AI/pull/235), pinned commit
> `3494701fad53b6065d8a342631feda174aaf6c1c`, directory
> `BCIR Model Training/bcir-600m-opt-asn1-pytorch-study/`).
>
> Companion BCIR documents:
> - Oracle native-coverage inventory (CXX0): [`../BCIR_ORACLE_INVENTORY.md`](../BCIR_ORACLE_INVENTORY.md)
> - Native C/C++ port audit (`PORT-0..8`, `N1..N14`): [BCIR_NATIVE_PORT_AUDIT_2026-11-09.md](BCIR_NATIVE_PORT_AUDIT_2026-11-09.md)
> - PR #814 GEMplus, ASN.1, and C ML assessment: [BCIR_GEMPLUS_ASN1_ML_PERFORMANCE_2026-10-10.md](BCIR_GEMPLUS_ASN1_ML_PERFORMANCE_2026-10-10.md)
> - Interface phase roadmap and §4.3 claim rule: [`../BCIR_INTERFACE_PHASE_ROADMAP.md`](../BCIR_INTERFACE_PHASE_ROADMAP.md)
> - Prior 400M floating-point & Pareto precision report: [BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md](BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md)
> - Architecture & training roadmaps: [BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md](BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md), [BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md](BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md)

---

## 0. Executive Summary & Hardware Scope

**Host and measurement discipline.** All numbers below were measured on one isolated **2-core
x86-64 Intel Xeon @ 2.30 GHz** (`AVX2`, `FMA`, `F16C`, `PCLMULQDQ` live; `bcir_digest_probe() == 0x4`;
no AVX-512, AMX, SHA-NI, native ARM, or GPU), **`7.8 GiB` physical RAM**, GCC `13.3`
(`-O3 -mavx2 -mfma -mf16c -mpclmul -Wall -Wextra -Wpedantic -Werror`), Clang `23.1.6`
(`-fsanitize=address,leak,undefined`), and `PyTorch 2.15.0+cpu` (`oneDNN`/`MKL` AVX2, `SDPA`,
`torch.utils.checkpoint`, `Adafactor`). Every BCIR timing links **19 production C11/C++23 units
from `main` (`>= 46ade582`)** and verbatim `bcir.asn1.cgen` C codecs (`m600codec.{h,c}`). No claim
extrapolates beyond this measured host and workload.

| Metric (`V = 4,096` native `bcir_bpe.c`, `2.554` UTF-8 B/tok) | `PyTorch-600M` (Dense GQA, FP32 MKL) | `PyTorch-MoE-600M` (Control, FP32 MKL) | `BCIR-Dense-600M` (Control, C11 AVX2) | `BCIR-Opt-600M` (Arch7d-MoE, C11) | `BCIR-ASN1-600M` (Arch7d-MoE + ASN.1) | Best vs `PyTorch-600M` |
|---|---:|---:|---:|---:|---:|---:|
| Total / Active params | `608.4M / 608.4M` | `571.9M / 175.6M` | `608.4M / 608.4M` | `604.9M / 204.3M` | `604.9M / 184.9M` *(dyn-K)* | `3.29×` less active |
| Deploy weights (MiB) | `2,320.8 MiB` | `2,181.7 MiB` | `475.1 MiB` *(het)* | `384.9 MiB` | **`364.7 MiB`** | **`6.36×` smaller** |
| Active DRAM read / tok | `2,332.8 MiB` | `681.7 MiB` | `475.1 MiB` | `164.4 MiB` | **`134.3 MiB`** | **`17.37×` less** |
| **Decode (`T = 64–256`)** | `7.26 tok/s` *(QINT8: `13.42`)* | `15.53 tok/s` | `16.53 tok/s` *(FP32: `9.12`)* | `38.13 tok/s` *(trained: `37.69`)* | **`38.89 tok/s`** *(trained P4: **`40.86`**)* | **`5.36×`** (`5.63×` trained; `2.90×` vs QINT8) |
| **Decode @ `T = 4,096`** | `1.29 tok/s` | `5.43 tok/s` | — | `17.33 tok/s` | **`19.62 tok/s`** | **`15.21×`** |
| **Decode @ `T = 16,384`** | `0.32 tok/s` (`3,089 MiB`) | — | — | `7.45 tok/s` (`444 MiB`) | **`7.88 tok/s` (`424 MiB`)** | **`24.6×`** (`7.3×` less RAM) |
| **Decode @ `T = 131,072` (128K)** | *Exceeds `7.8 GiB`* (`8,465 MiB`) | *Exceeds `7.8 GiB`* (`8,326 MiB`) | — | `1.17 tok/s` (`821.8 MiB`) | **`1.19 tok/s` (`801.5 MiB`)** | **`10.56×` smaller** |
| **Prefill (`T = 256 / 512`)** | `79.3 / 83.2 tok/s` | **`209.1 / 220.2 tok/s`** | `46.3 / 34.8 tok/s` | `126.8 / 98.3 tok/s` | `128.7 / 101.4 tok/s` | `1.62× / 1.22×` vs Dense |
| **Train fwd+bwd (`T = 256`)** | `13.1 tok/s` (`T=512: 17.3`) | — | — | `22.9 tok/s` | **`24.1 tok/s`** | **`1.84×`** (`T=256`) |
| **Live 180s Train Step** | `12.8 tok/s` (`8` st, `2,048` tok) | `12.9 tok/s` *(st 3: `22.3`)* | — | `15.8 tok/s` (`11` st, `2,816` tok) | **`16.3 tok/s` (`11` st, `2,816` tok)** | **`1.28×`** |
| **Held-Out Val CE (`Init → 180s`)** | `8.3276 → 8.3154` *(Adafactor rel-step)* | — | — | **`8.3304 → 6.8192`** (`-1.511`) | `8.3252 → 6.8382` (`-1.487`) | Full `AdaBF16` in `7.8 GiB` |
| **Live Generation (`3 × 48` tok)** | `7.91 tok/s` (`2/3` valid UTF-8) | — | — | `37.70 tok/s` (`0/3` strict UTF-8) | **`38.35 tok/s` (`3/3` / `100%` TokenDFA)** | **`4.85×`** + `100%` valid |

---

## 1. Analysis of PR #827–#829 Native C / C++23 / MLIR Expansion (~30% Native)

Per [`docs/BCIR_ORACLE_INVENTORY.md`](../BCIR_ORACLE_INVENTORY.md) at `main` (`46ade582`),
PR #827 (`e9addbb7`), PR #828 (`878d2371`), and PR #829 (`0b3e451a`) raised native coverage to
**`93 / 317` oracle modules (`29.3% ≈ 30%`)** across **`62` C**, **`13` C++23**, and **`21` MLIR**
twins (`13` timed hot-path modules), while advancing `bcir-cc` through `CSUB-1..6d` (`_Float16`,
`__bf16`, `<stdatomic.h>`, `<stdbit.h>`, `#pragma STDC`, `unreachable()`/`__builtin_assume`,
`R18` non-recursion ratchet). Six concrete model-architecture and throughput capabilities became
natively executable for the first time in this wave:

| Native Unit(s) (PR #827–#829) | Rail | Capability Unlocked for 600M Models | Measured Evidence in This Study |
|---|---|---|---|
| [`bcir_bpe.c`](../../runtime/c/bcir_bpe.c), [`bcir_spm.c`](../../runtime/c/bcir_spm.c), [`bcir_tokload.c`](../../runtime/c/bcir_tokload.c) | C11 (`N2`) | Native C byte-level BPE (`V=4,096`) and `BTKS` v0 shard windowing — removes Python from the text-to-tensor boundary and gives **`2.554×` effective byte throughput per forward step** vs raw-byte models. | Encoded `25.60 MiB` (`1,957` files) → **`10,509,764` BPE tokens** in `4.04 s` (`2.60 Mtok/s`, lossless round-trip); loaded `41,053` `BTKS` windows (`T=256`, SHA-256 verified). |
| [`bcir_serve.c`](../../runtime/c/bcir_serve.c), [`bcir_dma.c`](../../runtime/c/bcir_dma.c), [`bcir_devman.c`](../../runtime/c/bcir_devman.c) | C11 (`N10–N12`) | Freestanding `PagedKV` control plane (`bcir_kv_init`/`append`, DMA-admitted pages, `data_gen`/`map_gen`) and `TokenDFA` constrained decoding (`bcir_dfa_check`/`step`, deadlock refusal). | Admitted up to `2,048` 64-token pages (`131,072` context) with zero hot-loop allocations; `TokenDFA` enforced **`3/3` (`100.0%`)** printable UTF-8/ASCII generation at **`38.35 tok/s`** where unconstrained `BCIR-Opt` emitted `0/3` strict UTF-8 strings and `PyTorch-600M` emitted `2/3`. |
| [`bcir_digest_hw.c`](../../runtime/c/bcir_digest_hw.c), [`bcir_crc32.h`](../../runtime/c/bcir_crc32.h) | C11 | Runtime-probed `PCLMULQDQ` IEEE CRC-32 (`bcir_digest_probe() == 0x4`) over `CRC-SLICE` slicing-by-8, directly closing PR #814 §1's open hardware-CRC recommendation. | **`15,588.8 MB/s`** vs `1,558.8 MB/s` portable slicing-by-8 (**`10.00×` speedup**, bit-exact parity). |
| [`bcir_tensor.c`](../../runtime/c/bcir_tensor.c) (`NDT-KBLOCK`, `mm_group_pool`, `bcir_tensor_pool`) | C11 | Persistent worker pool + `6×16` AVX2 register-blocked GEMM matching PyTorch MKL (`91–103 GF/s` at `M=64..128`, zero BLAS dependency) with `0`-bit `1T == 2T` determinism. | Drove all `604.9M` `BCIR-Opt` and `BCIR-ASN1` training GEMMs and 2-thread Flash-MLA/packed-GEMV dispatch (`0` bit diffs between `1T` and `2T`). |
| [`bcir_static_memory.cpp`](../../runtime/cpp/bcir_static_memory.cpp), [`bcir_io_bounds.cpp`](../../runtime/cpp/bcir_io_bounds.cpp), [`bcir_dispatch.cpp`](../../runtime/cpp/bcir_dispatch.cpp) (+ 10 more `N5` solvers) | C++23 (`N5`, `PORT-6`) | Complete offline `GEM+` C++23 solver portfolio behind a `noexcept` C ABI façade: exact branch-and-bound static memory (`G26` lower bound), pebble I/O + DRAM/compute roofline, and `dispatch` rail selection. | Solved 600M activation scratch to **exact `G26` optimum** in `0.03–0.09 ms` (`6.625 MiB` `BCIR-Opt/ASN1` vs `16.031 MiB` `Dense/PyTorch`, `0` BnB expansions); roofline ceilings **`156.2 tok/s`** (`ASN1`), **`127.6 tok/s`** (`Opt`), **`9.0 tok/s`** (`Dense FP32`). |
| [`bcir_kplan.c`](../../runtime/c/bcir_kplan.c) (`N14`), [`bcir_prom.c`](../../runtime/c/bcir_prom.c) (`N13`), [`bcir_rng.c`](../../runtime/c/bcir_rng.c) | C11 | Freestanding budgeted `RCSP` planning, Prometheus exposition, and deterministic `Philox4x32-10` PRNG (`4` independent streams). | Linked directly into the 600M engine; verified zero leaks / zero UB under Clang `23.1.6` ASan+LSan+UBSan. |

---

## 2. Analysis of ASN.1 Encoding Stack Through PR #814 & Architectural Exploitation

The ASN.1 subsystem ([`bcir/asn1/`](../../bcir/asn1/), [`bcir/frontends/asn1/`](../../bcir/frontends/asn1/),
and C twins [`bcir_asn1.c`](../../runtime/c/bcir_asn1.c), [`bcir_asn1_streampack.c`](../../runtime/c/bcir_asn1_streampack.c),
[`bcir_oer.c`](../../runtime/c/bcir_oer.c), [`bcir_per.c`](../../runtime/c/bcir_per.c)) provides full
DER/BER, APER/UPER, OER/COER, XER/CXER, JER, X.692 ECN parsing/compilation, straight-line C codegen
(`cgen.py`), and Law A3 (`bcir_asn1_to_streampack`). In PR #814
([BCIR_GEMPLUS_ASN1_ML_PERFORMANCE_2026-10-10.md](BCIR_GEMPLUS_ASN1_ML_PERFORMANCE_2026-10-10.md) §2),
benchmarking fixed-size token arrays and ITS envelopes established two actionable rules:
(a) **grouped fixed-width UPER decoders** eliminate per-token bit-cursor overhead and uint16
intermediates while keeping UPER's wire savings, and (b) **COER `OPTIONAL` presence bitmaps** win
on sparse control envelopes, whereas raw fixed binary remains faster on trivial un-branching structs.

`BCIR-ASN1-600M` turns four specific ASN.1 / ECN mechanisms into measurable model-level wins:

1. **X.692 ECN Bit-Plane Weight Encodings + ASN.1 `CHOICE` (`TensorBlockDesc`):**
   Compiled schema `BCIR-Model600M.asn1` + `BCIR-Model600M-WeightBlock.ecn` (`6` classes, `10`
   objects, `biasQ4 = increment:7`) assigns each tensor role its optimal `CHOICE` alternative:
   `FP16` (`Emb/Head`), `BCIRQ8` (`6L MLA`), **X.692 ECN bit-plane `MXFP6_E2M3`** (`18L GDN-2`:
   `1 B E8M0 + 16 B lo4 nibbles + 4 B hi_exp + 4 B sign = 25 B / 32 weights = 6.25 bpw`, decoded
   into exact `int8 ∈ [-60..+60]` in 11 branchless AVX2 instructions per 32 weights with zero scalar
   loops or store-forwarding stalls), and **`UPER-Q4`** (`18 B / 32 weights = 4.50 bpw`, `biasQ4`
   on `1S+16R` MoE). Upgrading `MXFP6_E2M3` from scalar 4-in-3B unpacking (`16.04 tok/s`) to
   4-row unrolled AVX2 bit-plane unpacking lifted `BCIR-ASN1-600M` **`2.42×` (`38.89 tok/s` init /
   `40.86 tok/s` trained)**. Direct bitwise parity against an independent scalar bit-plane
   reference is verified by `bcir_600m_verify_mxfp6_simd_vs_scalar` in Stage 0: **`64/64` OCP
   `MXFP6_E2M3` codepoints exact (`0` mismatches)** and **`0` IEEE-754 bit diffs (`0.00e+00` max
   abs diff)** across a `67 × 128` (16 four-row AVX2 + 3 remainder-tail) matvec. Separately from
   that exact SIMD-vs-scalar kernel identity, end-to-end quantized-vs-FP32 logit drift on the
   full `ASN1_HETERO` mini-model is `max_logit_abs_diff = 0.262905` (`KL_f64 = 5.88e-3`).
2. **COER `OPTIONAL` Presence-Bitmap Dynamic-K MoE Routing (`MoETokenRoute`):**
   In `BCIR-Model600M.asn1`, `MoETokenRoute` declares `secondExpert` and `secondWeightQ15` as
   `OPTIONAL`. When the router's top-1 minus top-2 probability margin reaches `>= 0.03`, COER sets
   the presence bitmap to `0` (`5 B` instead of `8 B` = **`-37.5%` wire**, average `137.1–145.3 B/tok`
   across 24 layers vs `192.0 B/tok` static `k=2`), AND the C11 MoE executor skips the entire second
   routed expert (`64.8%` init / `76.3%` trained skips), lifting decode **`+5.5%` init / `+11.5%`
   trained** (`36.86 → 38.89 tok/s` init; `36.66 → 40.86 tok/s` trained) and training fwd+bwd
   **`+5.2%`** (`22.9 → 24.1 tok/s` at `T=256`).
3. **Grouped `UPER-12` Token Shards (`TokenChunk256`):**
   Consumes the exact `384 B` bytes emitted by `m600uper_encode_TokenChunk256` (`-25.0%` vs `512 B`
   `BTKS raw16`, cutting the `10.51M`-token corpus from `21.02 MB → 15.76 MB`) via a grouped
   2-token-per-3-byte `uint32` decoder at **`2,371.3 Mtok/s`** (`4.44×` faster than generated
   `cgen.py` UPER at `534.5 Mtok/s`, and `1.37×` faster than range-checked `BTKS raw16` at
   `1,726.5 Mtok/s`; `100%` byte-identical to the Python ASN.1 oracle).
4. **Law A3 (`bcir_asn1_to_streampack`):**
   A 24-layer 600M execution plan encoded in DER (`4,003 B`, `-46.2%` vs native `7,435 B`) lowers
   natively via `bcir_asn1_to_streampack` into a **byte-identical `7,435 B` StreamPack v4** in
   **`187.9 µs`**.

**Workload-scoped honesty note (`BCIR_INTERFACE_PHASE_ROADMAP.md` §4.3):** These codec rankings are
strictly single-host x86-64 codec-call observations and do **not** constitute a cross-architecture
§4.3 superiority claim (which requires resolved paired `x86-64` and `aarch64` whole-process
measurements). On single fixed-layout routing records (`MoETokenRoute`), a packed 12-byte C binary
struct encodes+decodes faster (**`2.14 ns`**) than `cgen.py` COER (**`16.89 ns`** for `k=1` /
**`20.26 ns`** for `k=2`), even though COER is `58%` / `33%` smaller (`5 B` / `8 B` vs `12 B`);
COER's end-to-end `tok/s` win comes from the semantic `OPTIONAL`-driven skipping of `~1.18M` expert
MACs per skipped layer-token, not from the `17 ns` codec call. Similarly, `cgen.py` COER
(`353.0 Mtok/s`) and ungrouped `cgen.py` UPER (`534.5 Mtok/s`) are slower than `raw16`
(`1,726.5 Mtok/s`) — only the **grouped `UPER-12` reader** (`2,371.3 Mtok/s`) outperformed `raw16`
on this single x86-64 microbenchmark.

---

## 3. Three-Model 600M Comparative Analysis & Speedup Decomposition

### 3.1 Model Formulations

1. **`BCIR-Opt-600M` (`604.888M` total / `204.332M` active `k=2`):** `24L` (`3:1` hybrid: `18`
   `GDN-2` + `6` Decoupled `RoPE-MLA`, `d = 1024`, `h = 16`, `d_h = 64`, `d_c = 256`, `d_r = 32`,
   `gate_rank = 64`, `Canon-AC k=4`, `G1` headwise gate, `QK-Norm`, `KV-RMSNorm` enabling exact
   algebraic MLA weight absorption, `1` shared `ff=640` + `16` routed `ff=384, k=2` SwiGLU MoE,
   `V = 4,096`). Trains with `NDT-KBLOCK` + `AdaBF16` (`3,473 MiB` persistent) + `Kahan-CGD` +
   layer checkpointing; decodes with bitwise-deterministic 2-thread 8-head-tiled single-pass
   **Flash-MLA** + `FP16` latent `PagedKV` (`3,456 B/tok`) + `FP16`/`BCIRQ8`/`Q4` 4-row AVX2.
2. **`BCIR-ASN1-600M` (`604.888M` total / `184.853M` mean active):** Same `Arch7d-MoE-600M`
   backbone enhanced with X.692 ECN bit-plane `MXFP6_E2M3` on `18L GDN-2`, `UPER-Q4` on MoE,
   COER `OPTIONAL` dynamic-K routing (`margin = 0.03`), grouped `UPER-12` shards, Law A3 DER→StreamPack,
   and PR #829 `TokenDFA` grammar enforcement.
3. **`PyTorch-600M` (`608.380M` Dense GQA Llama-3, `100%` active):** `24L`, `d = 1536`, `h = 24`,
   `kv_h = 4`, `ff = 4192`, `V = 4,096`, FP32 oneDNN/MKL AVX2 + `SDPA` (with explicit position-offset
   causal mask for cached prefixes at `pos > 0`) + static KV cache + `torch.utils.checkpoint` +
   `torch.optim.Adafactor` (FP32 chosen deliberately because PyTorch BF16/FP16 falls back to
   `0.60 GF/s` scalar on AVX2 hosts without AVX-512-BF16/AMX). Plus two controls isolating
   architecture vs runtime: **`BCIR-Dense-600M`** (`608.380M` Dense GQA in BCIR C11) and
   **`PyTorch-MoE-600M`** (`571.917M / 175.556M` active in PyTorch 2.15).

### 3.2 Autoregressive Decode & Long-Context (`256 → 131,072`) Scaling

- **Clean Factor Decomposition (`T = 64–256`, true autoregressive first token from prefill logits):**
  1. *Same dense 608.4M architecture, BCIR C11 vs PyTorch MKL:* `7.26` (`PyTorch FP32`) → `9.12`
     (`BCIR-Dense FP32`, **`1.26×`**) → `16.53 tok/s` (`BCIR-Dense Hetero Q8/Q4`, **`2.28×`**;
     vs `PyTorch Dyn QINT8` `13.42 tok/s` = **`1.23×`**).
  2. *Architecture (`3:1 GDN-2 + Absorbed MLA + 1S/16R MoE`):* `PyTorch-600M (7.26)` →
     `PyTorch-MoE-600M (15.53, 2.14×)` → `BCIR-Opt FP32 (21.17, 2.92×)` →
     `BCIR-Opt Hetero (38.13, 5.25×)`.
  3. *ASN.1 bit-plane `MXFP6_E2M3` + COER `OPTIONAL` Dyn-K:* `BCIR-ASN1 Static k=2 (36.86)` →
     **`BCIR-ASN1 Dyn-K (38.89 tok/s init / 40.86 tok/s trained = 5.36×–5.63× over PyTorch-600M,
     2.90×–3.04× over PyTorch Dyn QINT8, 2.50×–2.63× over PyTorch-MoE-600M)`**.
- **2-Thread Flash-MLA Single-Pass Long-Context Scaling:**
  Replacing 32-pass per-head KV reads with a bitwise-deterministic (`1T == 2T = 0` bit diffs)
  2-thread 8-head-tiled online-softmax pass enabled live **`128K` context (`131,072` BPE tokens
  ≈ `327 KiB` UTF-8)** on 600M in **`801.5 MiB` total** (`364.7 MiB` weights + `432.0 MiB` FP16
  MLA KV + `4.8 MiB` GDN-2 state) at **`1.19 tok/s`** (`BCIR-Opt`: `1.17 tok/s` in `821.8 MiB`).
  By contrast, `PyTorch-600M` drops to `1.29 tok/s` at `4K` (**`15.21×` slower** than `BCIR-ASN1`
  `19.62 tok/s`) and `0.32 tok/s` at `16K` (**`24.6×` slower** than `BCIR-ASN1` `7.88 tok/s`,
  `3,089 MiB` vs `424 MiB`), and analytically requires **`8,464.8 MiB`** at `128K` (`> 7.8 GiB`
  host physical RAM).

### 3.3 Live 180s Training, Full 4-Way Co-Gated `P4`, Coherence & 24-Layer Pareto DAG

- **Optimal Context Window & Equal-Wall-Time Training (`<= 180.0 s` strict budget):**
  Context sweeps across `T ∈ {128, 256, 512, 1024}` show **`T = 256` maximizes BCIR training
  throughput** (`22.9 tok/s` `BCIR-Opt`, **`24.1 tok/s`** `BCIR-ASN1` fwd+bwd vs `13.1 tok/s`
  `PyTorch-600M`, **`1.84×`**). In the live `180 s` race (`T = 256`, identical shuffled `10.51M`-
  token corpus windows, identical 14-step cosine `lr = 3e-4 → 5e-5`), `BCIR-Opt-600M` (`11` steps /
  `178.4 s`, `15.8 tok/s`) dropped held-out Val CE **`-1.5112` nats** (`8.3304 → 6.8192`, PPL
  `4,148 → 915`, Top-5 `17.38%`) and `BCIR-ASN1-600M` (`11` steps / `173.2 s`, `16.3 tok/s`,
  `66%–70%` COER skips) dropped **`-1.4870` nats** (`8.3252 → 6.8382`, PPL `4,127 → 933`, Top-5
  `16.73%`).
- **Honest Training Diagnostics & Two Actionable Next Targets:**
  1. *Why `PyTorch-600M` moved only `-0.0122` nats (`8.3276 → 8.3154`):* PyTorch `AdamW` on
     `608.4M` params requires `9,283 MiB` persistent state (`> 7.8 GiB` host RAM), forcing
     `torch.optim.Adafactor`. PyTorch's `Adafactor` applies relative RMS weight scaling
     (`~0.025 × lr`), reducing effective step size `~40×` at matched `lr = 3e-4` relative to BCIR's
     full-moment `AdaBF16 + Kahan-CGD` (`3,473 MiB` persistent, `4,405 MiB` peak RSS on `ASN1` vs
     `5,523 MiB` on `PyTorch` / `6,773 MiB` across the PyTorch runner).
  2. *Two BCIR training/prefill bottlenecks exposed:* (a) full-parameter `AdaBF16` scanning all
     `604.9M` parameters (including inactive MoE experts) adds `~4.6 s/step` (`22.9 → 15.8 tok/s`),
     motivating **sparse active-expert `AdaBF16` updates** (explicitly treated as an algorithmic
     optimizer change requiring a multi-seed `P5` witness or closed-form lazy-Adam momentum
     catch-up); and (b) serial token-wise `GDN-2` recurrence caps BCIR prefill at `128.7 tok/s`
     (`52.6 GF/s`) vs `PyTorch-MoE-600M`'s `209.1–220.2 tok/s` (`73.4–77.3 GF/s`), motivating
     **chunkwise WY blocked `GDN-2` GEMM** on `bcir_tensor_mm_kblock_pool`.
- **Trained-Checkpoint Full 4-Way Co-Gated `P4` Fidelity (32-token held-out slice: `|ΔCE| ≤ 0.04`,
  `KL_f64 ≤ 0.01`, `top1_agree ≥ 90%`, `0` nonfinites):**
  On the live trained 600M checkpoints, **both** `BCIR-ASN1-600M` formats cleared every single `P4`
  condition with `100.0%` top-1 agreement:
  - **`ASN1_CHOICE_DynK_m003`** (`364.7 MiB`, `k1 = 76.3%`, `COER = 137.1 B/tok`): **`40.86 tok/s`**,
    `ΔCE = -0.0054`, `KL_f64 = 6.45e-4`, `top1 = 100.0%` -> **`P4 PASS`**.
  - **`ASN1_CHOICE_StaticK2`** (`364.7 MiB`): **`36.66 tok/s`**, `ΔCE = +0.0062`, `KL_f64 = 2.27e-4`,
    `top1 = 100.0%` -> **`P4 PASS`**.
  - `BCIR-Opt FP32` (`23.55 tok/s`, `ΔCE = +0.0000`, `KL = 7.23e-14`, `100%`) and `FP16_F16C`
    (`32.75 tok/s`, `ΔCE = -0.0004`, `KL = 1.59e-5`, `100%`) also passed `P4`.
  - Crucially, restoring `|ΔCE| ≤ 0.04` caught **`BCIR-Opt BCIRQ8_I8`** (`35.83 tok/s`,
    `ΔCE = +0.0600 > 0.04` despite `KL = 3.39e-3` and `93.8%` top-1) and **`BCIR_Opt_Hetero`**
    (`37.69 tok/s`, `ΔCE = -0.1225`, `KL = 2.49e-2`) after `BCIR-Opt`'s step-10 gradient spike
    (`gnorm = 196.74`), validating why all four co-gated `P4` terms are mandatory.
- **24-Layer Exact Pareto DAG (`bcir.kbcir.precision_contracts.optimize_precision_pareto`):**
  Probing all 24 layers of `BCIR-Opt-600M` (`mean_lip_gain = 2.87`, peaking at `L00 = 10.75`,
  `L19 = 9.68`, `L12 = 8.00`, `L06 = 7.73`), `optimize_precision_pareto` cut 24-layer storage
  **`-19.7%` to `-33.4%`** below conservative `propagate_precision` (`400.5` vs `601.1 MiB` at
  `Tight_Q8_Anchor`; `345.0` vs `479.7 MiB` at `Mid_MX6_Anchor`; `331.5` vs `412.9 MiB` at
  `Relaxed_Hybrid`) and **`-22.6%` to `-33.9%`** below uniform formats in `569–640 ms`.
- **500M+ Coherence & Long-Range Needle Scope:**
  `BCIR-ASN1-600M` achieved **`3/3` (`100.0%`) valid printable UTF-8/ASCII generation** via
  `TokenDFA` at `38.35 tok/s` (`distinct-2 = 0.915`, `rep-4 = 0.000`, vs `0/3` strict UTF-8 on
  unconstrained `BCIR-Opt` and `2/3` on `PyTorch-600M`) and the lowest absolute MQAR needle tail CE
  (`8.32–8.34` vs `8.40–8.42` `BCIR-Opt` and `8.43–8.51` `PyTorch-600M`, while full-attention
  `PyTorch-600M` recorded positive relative needle gain `+0.031/+0.094/+0.048` across all three
  distances). However, `11` CPU updates (`2,816` tokens = `4.6×10⁻⁶` tok/param) validate live
  throughput, stability, and early unigram/bigram acquisition (`4.5×` PPL drop), **not**
  Chinchilla-scale fluent prose emergence (`>= 6B–12B` tokens on GPU/multi-node hardware).

---

## 4. Verification & Reproducibility Gate

All 31 study artifacts are SHA-256 verified in `Modular-AI` PR #235 (`results/MANIFEST.json`):
- **Clang `23.1.6` ASan+LSan+UBSan:** `CLANG23_ASAN_LSAN_UBSAN_PASS` (`0` errors, `0` leaks, `0` UB across all 19 BCIR C/C++23 units + `m600codec.c` + `MXFP6` parity + `P4` eval).
- **GCC `13.3` Strict Build:** `-Wall -Wextra -Wpedantic -Werror` clean across 19 BCIR C/C++23 units.
- **Direct Scalar-vs-AVX2 `MXFP6_E2M3` Witness:** `64/64` codepoints exact (`0` mismatches), `67 × 128` 4-row+tail matvec **`0` bit diffs / `0.00e+00` max abs diff**.
- **PyTorch Cached Prefix Causal-Mask Witness (`pos = 8, chunk = 6`):** `PyTorchDense600M_Mini` `max_diff = 5.01e-07`, `PyTorchMoE600M_Mini` `max_diff = 3.35e-07`.
- **Exact AD & Determinism:** `Arch7d_MoE_Mini cos = 0.9999972`, `GQA_Mini cos = 0.9999994`,
  `train == eval = 0.0`, **`1T == 2T = 0` bit diffs** (train + all 5 decode modes), Flash-MLA
  FP32 absorbed decode vs batched eval max logit diff = **`4.77e-07`**.
