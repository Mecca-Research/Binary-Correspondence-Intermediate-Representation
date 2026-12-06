# 600M Tokens/Second Comparative Study, Kernel Targets (1)–(3) & Stage 4 HAM Systems Deep-Dive: Native C/C++23 (`PR #827–#829`, `#836`), ASN.1 (`PR #814`), WY `GDN-2`, `P5` Sparse `AdaBF16` & 3-Tier `BCIR-HAM` / `TMSAO` Basis (2026-12-02)

> Dated 2026-12-02 (updated 2026-12-05 with Stage 4 systems deep-dive and 5-level roofline footprint
> revision), non-normative empirical performance and architecture report.
> Analyzes BCIR's native C/C++23/MLIR expansion merged in PR #827–#829 (`93/317` oracle modules =
> `29.3% ≈ 30%`) and PR #836 (`bcir_context_shard`), plus the ASN.1 / ECN / StreamPack stack through
> PR #814; benchmarks three 600M-parameter models (`BCIR-Opt-600M`, `BCIR-ASN1-600M`, and
> `PyTorch-600M`, plus parameter-matched `BCIR-Dense-600M` and `PyTorch-MoE-600M` controls) with
> **`tokens/second`** as the primary optimization objective; delivers **Kernel Targets (1)–(3)**
> (Chunkwise WY blocked `GDN-2` prefill, `P5`-witnessed sparse active-expert `AdaBF16` + closed-form
> lazy-AdamW momentum catch-up, and 3-tier **BCIR Hierarchical Access Memory (`HAM`)** + `BSHM` v0 +
> 5-level roofline basis for small-model `TMSAO`); and empirically evaluates six **Stage 4**
> hardware/systems hypotheses (NVMe bandwidth wall + live `1.67B`/`3.18B` OOC MoE, 2-core cache
> coherency/false sharing, Haswell AVX2 dequant vs pre-unpack crossover, tiered L3+Cold Q8/Q4 MLA
> KV-cache to `128K`, small-batch training collapse + live OOC `AdaBF16`, and roofline gap breakdown).
>
> Reproducible experiment bundle, schemas, C/C++23/PyTorch sources, raw JSON/CSV telemetry,
> 8 figures, and SHA-256 manifest (`49` verified files, `5,774,562 B`) archived in
> `Mecca-Research/Modular-AI` ([PR #235](https://github.com/Mecca-Research/Modular-AI/pull/235),
> pinned commit `db1951452ca41800b62b3b5799852fb01db67cdf`, directory
> `BCIR Model Training/bcir-600m-opt-asn1-pytorch-study/`).
>
> Companion BCIR documents:
> - Oracle native-coverage inventory (CXX0): [`../BCIR_ORACLE_INVENTORY.md`](../BCIR_ORACLE_INVENTORY.md)
> - Native C/C++ port audit (`PORT-0..8`, `N1..N14`): [BCIR_NATIVE_PORT_AUDIT_2026-11-09.md](BCIR_NATIVE_PORT_AUDIT_2026-11-09.md)
> - PR #814 GEMplus, ASN.1, and C ML assessment: [BCIR_GEMPLUS_ASN1_ML_PERFORMANCE_2026-10-10.md](BCIR_GEMPLUS_ASN1_ML_PERFORMANCE_2026-10-10.md)
> - Interface phase roadmap and §4.3 claim rule: [`../BCIR_INTERFACE_PHASE_ROADMAP.md`](../BCIR_INTERFACE_PHASE_ROADMAP.md)
> - GEM+ / TMSAO staged plan and `TMSAO-1..4` certificate ladder: [BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md](BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md)
> - Prior 400M floating-point & Pareto precision report: [BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md](BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md)
> - Architecture & training roadmaps: [BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md](BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md), [BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md](BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md)

---

## 0. Executive Summary & Confirmed Host Hardware Scope

**Confirmed host hardware & ISA envelope (direct probe in `stage3_600m_wy_sparse_ham_tmsao.json`).**
All measurements ran on one isolated **2-vCPU x86-64 Intel Xeon Haswell-EP @ `2.30 GHz` (`KVM`)**
with **`7.77 GiB` physical RAM**, **`L1d = 32 KiB`**, **`L1i = 32 KiB`**, **`L2 = 256 KiB`**,
**`L3 = 45.0 MiB` (`46080K`)**, and virtio block storage (`661.2 MB/s` cold sequential via
`POSIX_FADV_DONTNEED`, `1.55 ms` median random `675 KiB` expert shard read). Direct CPUID /
`lscpu` probing confirmed:

- **Available ISA:** **`AVX2 = True`**, **`FMA = True`**, **`F16C = True`**, **`PCLMULQDQ = True`** (`bcir_digest_probe() == 0x4`).
- **Absent ISA (confirmed):** **`AVX-512 = False`**, **`AMX = False`**, **`SHA-NI = False`**, no native ARM, no GPU, and no bare-metal PMU counters.

All BCIR kernels strictly operate within `AVX2 + FMA + F16C + PCLMULQDQ` and deterministic 2-thread
parallelism (`1T == 2T = 0` bit diffs), linking **22 production C11/C++23 units from `main`
(`>= 65945118`)** (including `bcir_shard_manifest.c`, `bcir_control_plane.c`, and `bcir_kplan.c`)
and verbatim `bcir.asn1.cgen` C codecs (`m600codec.{h,c}`), built under GCC `13.3`
(`-O3 -mavx2 -mfma -mf16c -mpclmul -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`) and verified
leak-/UB-free under Clang `23.1.6` (`-fsanitize=address,leak,undefined`), compared against
`PyTorch 2.15.0+cpu` (`oneDNN`/`MKL` AVX2, `SDPA`, `torch.utils.checkpoint`, `Adafactor`). No claim
extrapolates beyond this measured host and workload.

| Metric (`V = 4,096` native `bcir_bpe.c`, `2.554` UTF-8 B/tok) | `PyTorch-600M` (Dense GQA, FP32 MKL) | `PyTorch-MoE-600M` (Control, FP32 MKL) | `BCIR-Dense-600M` (Control, C11 AVX2) | `BCIR-Opt-600M` (Arch7d-MoE, C11) | `BCIR-ASN1-600M` (Arch7d-MoE + ASN.1) | Best vs `PyTorch-600M` |
|---|---:|---:|---:|---:|---:|---:|
| Total / Active params | `608.4M / 608.4M` | `571.9M / 175.6M` | `608.4M / 608.4M` | `604.9M / 204.3M` | `604.9M / 184.8M` *(dyn-K)* | `3.29×` less active |
| Deploy weights (MiB) | `2,320.8 MiB` | `2,181.7 MiB` | `475.1 MiB` *(het)* | `384.9 MiB` | **`364.7 MiB`** *(HAM 64-slot proj. packed: `162.2 MiB`)* | **`6.36×` smaller** (`14.3×` w/ HAM) |
| Active DRAM read / tok | `2,332.8 MiB` | `681.7 MiB` | `475.1 MiB` | `164.3 MiB` | **`136.9 MiB`** *(L3 `B=8` exact distinct-exp: `33.4 MiB`)* | **`17.04×` less** |
| **Decode (`B = 1`, `T = 64–256`)** | `7.26 tok/s` *(QINT8: `13.42`)* | `15.53 tok/s` | `15.81 tok/s` *(FP32: `9.41`)* | `38.86 tok/s` *(trained `Q8`: `34.51`)* | **`41.46 tok/s`** *(trained P4: **`40.81`**)* | **`5.71×`** (`3.09×` vs QINT8) |
| **Tier 1 `L3–L1` Batch Decode (`B = 4 / 8`)** | — | — | — | **`55.71 tok/s`** *(`B=8`, `0` bit diffs)* | **`55.46` (`B=4`) / `54.71` (`B=8`)** *(`0` bit diffs)* | **`7.67×`** (`Opt B=8`) / **`7.64×`** (`ASN1 B=4`) |
| **Decode @ `T = 4,096`** | `1.29 tok/s` | `5.43 tok/s` | — | `18.57 tok/s` | **`21.08 tok/s`** | **`16.34×`** |
| **Decode @ `T = 16,384`** | `0.32 tok/s` (`3,089 MiB`) | — | — | `8.42 tok/s` (`444 MiB`) | **`8.53 tok/s` (`424 MiB`)** | **`26.66×`** (`7.3×` less RAM) |
| **Decode @ `T = 131,072` (128K)** | *Exceeds `7.8 GiB`* (`8,465 MiB`) | *Exceeds `7.8 GiB`* (`8,326 MiB`) | — | `1.26 tok/s` (`821.8 MiB`) | **`1.27 tok/s` (`801.5 MiB`)** | **`10.56×` smaller** |
| **Prefill (`T = 256 / 512 / 1024`)** | `79.3 / 83.2 / 78.5 tok/s` | `209.1 / 220.2 / —` (`77.3 GF/s`) | `72.8 / 72.2 / —` (`87.7 GF/s`) | `153.1 / 183.7 / 170.4` (`75.1 GF/s`) | **`164.0 / 196.4 / 195.0`** (`80.3 GF/s`) | **`2.36×` @ `512`, `2.48×` @ `1024`** |
| **Train Ctx Sweep (`T = 256 / 512 / 1024`)** | `13.1 / 17.3 / — tok/s` | — | — | `32.3 / 35.9 / 33.1 tok/s` | **`34.5 / 36.6 / 35.0 tok/s`** | **`2.63×` @ `256`, `2.12×` @ `512`** |
| **Live 180s Train Race (`T = 256`)** | `12.8 tok/s` (`8` st, `2,048` tok) | `12.9 tok/s` *(st 3: `22.3`)* | — | `33.9 tok/s` (`23` st, `5,888` tok) | **`35.6 tok/s` (`24` st, `6,144` tok)** | **`2.79×`** (`3.0×` steps) |
| **Held-Out Val CE (`Init → 180s`)** | `8.3276 → 8.3154` *(Adafactor rel-step)* | — | — | **`8.3493 → 6.9796`** (`-1.370`) | `8.3432 → 6.9828` (`-1.360`) | Full `AdaBF16` in `7.8 GiB` |
| **Live Generation (`3 × 48` tok)** | `7.91 tok/s` (`2/3` ASCII) | — | — | `36.67 tok/s` (`3/3` ASCII) | **`40.78 tok/s` (`100%` TokenDFA)** | **`5.16×`** + `100%` grammar |

---

## 1. Analysis of PR #827–#829 Native C / C++23 / MLIR Expansion (~30% Native)

Per [`docs/BCIR_ORACLE_INVENTORY.md`](../BCIR_ORACLE_INVENTORY.md) at `main` (`46ade582`),
PR #827 (`e9addbb7`), PR #828 (`878d2371`), and PR #829 (`0b3e451a`) raised native coverage to
**`93 / 317` oracle modules (`29.3% ≈ 30%`)** across **`62` C**, **`13` C++23**, and **`21` MLIR**
twins (`13` timed hot-path modules), while advancing `bcir-cc` through `CSUB-1..6d` (`_Float16`,
`__bf16`, `<stdatomic.h>`, `<stdbit.h>`, `#pragma STDC`, `unreachable()`/`__builtin_assume`,
`R18` non-recursion ratchet). Seven concrete model-architecture, sharding, and throughput
capabilities are directly linked and executed in this study:

| Native Unit(s) (PR #827–#829) | Rail | Capability Unlocked for 600M Models | Measured Evidence in This Study |
|---|---|---|---|
| [`bcir_bpe.c`](../../runtime/c/bcir_bpe.c), [`bcir_spm.c`](../../runtime/c/bcir_spm.c), [`bcir_tokload.c`](../../runtime/c/bcir_tokload.c) | C11 (`N2`) | Native C byte-level BPE (`V=4,096`) and `BTKS` v0 shard windowing — removes Python from the text-to-tensor boundary and gives **`2.554×` effective byte throughput per forward step** vs raw-byte models. | Encoded `25.60 MiB` → **`10,512,967` BPE tokens** in `3.98 s` (`2.64 Mtok/s`, lossless round-trip); loaded `41,066` `BTKS` windows (`T=256`, SHA-256 verified). |
| [`bcir_serve.c`](../../runtime/c/bcir_serve.c), [`bcir_dma.c`](../../runtime/c/bcir_dma.c), [`bcir_devman.c`](../../runtime/c/bcir_devman.c) | C11 (`N10–N12`) | Freestanding `PagedKV` control plane (`bcir_kv_init`/`append`, DMA-admitted pages, `data_gen`/`map_gen`) and `TokenDFA` constrained decoding (`bcir_dfa_check`/`step`, deadlock refusal). | Admitted up to `2,048` 64-token pages (`131,072` context) with zero hot-loop allocations; `TokenDFA` enforced **`100.0%`** grammar-valid generation at **`40.78 tok/s`**. |
| [`bcir_shard_manifest.c`](../../runtime/c/bcir_shard_manifest.c), [`bcir_control_plane.c`](../../runtime/c/bcir_control_plane.c) | C11 (`BSHM` v0) | Freestanding `BSHM` v0 StreamPack v4 shard cutting, content-addressed SHA-256 reassembly, and fail-closed tamper refusal (`BCIR_ERR_SHARD`). | Cut a verified 24-layer 600M HAM `StreamPack v4` (`75,401 B`, `359` actions) into `4` shards (`4.95 ms`), reassembled **byte-identically** (`3.22 ms`), and refused 1-bit tamper. |
| [`bcir_digest_hw.c`](../../runtime/c/bcir_digest_hw.c), [`bcir_crc32.h`](../../runtime/c/bcir_crc32.h) | C11 | Runtime-probed `PCLMULQDQ` IEEE CRC-32 (`bcir_digest_probe() == 0x4`) over `CRC-SLICE` slicing-by-8, directly closing PR #814 §1's open hardware-CRC recommendation. | **`15,999 MB/s`** vs `1,606 MB/s` portable slicing-by-8 (**`9.96×` speedup**, bit-exact parity); verifies every Tier 3 HAM expert shard read on the fly. |
| [`bcir_tensor.c`](../../runtime/c/bcir_tensor.c) (`NDT-KBLOCK`, `mm_group_pool`, `bcir_tensor_pool`) | C11 | Persistent worker pool + `6×16` AVX2 register-blocked GEMM (`0` BLAS dependency) with `0`-bit `1T == 2T` determinism. | Drove Chunkwise WY `GDN-2` (`196.4 tok/s`, `80.3 GF/s` prefill), tiled GEMM attention, single-barrier parallel MoE, and 2-thread row-major AVX2 `AdaBF16` (`35.6 tok/s` live training). |
| [`bcir_static_memory.cpp`](../../runtime/cpp/bcir_static_memory.cpp), [`bcir_io_bounds.cpp`](../../runtime/cpp/bcir_io_bounds.cpp), [`bcir_dispatch.cpp`](../../runtime/cpp/bcir_dispatch.cpp) | C++23 (`N5`, `PORT-6`) | Complete offline `GEM+` C++23 solver portfolio behind a `noexcept` C ABI façade: exact branch-and-bound static memory (`G26` lower bound), pebble I/O + 5-level roofline (`L1..Disk`), and `dispatch` rail selection. | Solved 600M activation scratch to **exact `G26` optimum** (`6.625 MiB` `BCIR-Opt/ASN1` vs `16.031 MiB` `Dense/PyTorch`, `0` expansions); 5-level roofline explains DRAM→Compute (`B=2..8`) and DRAM→Disk (`<=75%` HAM hit) transitions. |
| [`bcir_kplan.c`](../../runtime/c/bcir_kplan.c) (`N14`), [`bcir_prom.c`](../../runtime/c/bcir_prom.c) (`N13`), [`bcir_rng.c`](../../runtime/c/bcir_rng.c) | C11 | Freestanding budgeted `RCSP` planning, Prometheus exposition, and deterministic `Philox4x32-10` PRNG (`4` independent streams). | Linked directly into the 600M engine; verified zero leaks / zero UB under Clang `23.1.6` ASan+LSan+UBSan. |

---

## 2. Analysis of ASN.1 Encoding Stack Through PR #814 & Architectural Exploitation

The ASN.1 subsystem ([`bcir/asn1/`](../../bcir/asn1/), [`bcir/frontends/asn1/`](../../bcir/frontends/asn1/),
and C twins [`bcir_asn1.c`](../../runtime/c/bcir_asn1.c), [`bcir_asn1_streampack.c`](../../runtime/c/bcir_asn1_streampack.c),
[`bcir_oer.c`](../../runtime/c/bcir_oer.c), [`bcir_per.c`](../../runtime/c/bcir_per.c)) provides full
DER/BER, APER/UPER, OER/COER, XER/CXER, JER, X.692 ECN parsing/compilation, straight-line C codegen
(`cgen.py`), and Law A3 (`bcir_asn1_to_streampack`). `BCIR-ASN1-600M` turns four specific ASN.1 / ECN
mechanisms into measurable model-level wins:

1. **X.692 ECN Bit-Plane Weight Encodings + ASN.1 `CHOICE` (`TensorBlockDesc`):**
   Compiled schema `BCIR-Model600M.asn1` + `BCIR-Model600M-WeightBlock.ecn` (`6` classes, `10`
   objects, `biasQ4 = increment:7`) assigns each tensor role its optimal `CHOICE` alternative:
   `FP16` (`Emb/Head`), `BCIRQ8` (`6L MLA`), **X.692 ECN bit-plane `MXFP6_E2M3`** (`18L GDN-2`:
   `25 B / 32 weights = 6.25 bpw`, decoded into exact `int8 ∈ [-60..+60]` in 11 branchless AVX2
   instructions per 32 weights; directly verified by `bcir_600m_verify_mxfp6_simd_vs_scalar` in
   Stage 0: **`64/64` OCP codepoints exact** and **`0` bit diffs / `0.00e+00` max abs diff** across
   a `67 × 128` 4-row+tail matvec), and **`UPER-Q4`** (`18 B / 32 weights = 4.50 bpw`, `biasQ4` on
   `1S+16R` MoE = `675 KiB` per routed expert shard).
2. **COER `OPTIONAL` Presence-Bitmap Dynamic-K MoE Routing (`MoETokenRoute`):**
   Omits `secondExpert` and `secondWeightQ15` when router margin `p1 - p2 >= 0.03`, shrinking route
   records **`-37.5%`** (`8 B → 5 B`, avg `139.1–145.7 B/tok` vs `192.0 B/tok`), skipping `64.3%`
   (init) / `73.4%` (trained) of second-expert GEMVs, and driving decode to **`41.46 tok/s` init /
   `40.81 tok/s` trained `P4`-passing** (and **`55.46 tok/s`** at `B = 4` / **`54.71 tok/s`** at
   `B = 8` on the `L3–L1` hotpath).
3. **Grouped `UPER-12` Token Shards (`TokenChunk256`):**
   Consumes the exact `384 B` bytes emitted by `m600uper_encode_TokenChunk256` (`-25.0%` vs `512 B`
   `BTKS raw16`) via a grouped 2-token-per-3-byte `uint32` decoder at **`2,441.2 Mtok/s`**
   (`5.46×` faster than generated `cgen.py` UPER at `447 Mtok/s`, and `1.96×` faster than
   range-checked `BTKS raw16` at `1,245 Mtok/s`; `100%` byte-identical to the Python ASN.1 oracle).
4. **Law A3 (`bcir_asn1_to_streampack`):**
   A 24-layer 600M execution plan encoded in DER (`4,003 B`, `-46.2%` vs native `7,435 B`) lowers
   natively via `bcir_asn1_to_streampack` into a **byte-identical `7,435 B` StreamPack v4** in
   **`184.5 µs`**.

**Workload-scoped honesty note (`BCIR_INTERFACE_PHASE_ROADMAP.md` §4.3):** These codec rankings are
strictly single-host x86-64 codec-call observations and do **not** constitute a cross-architecture
§4.3 superiority claim (which requires paired `x86-64` and `aarch64` whole-process measurements).
On single fixed-layout routing records (`MoETokenRoute`), a packed 12-byte C binary struct
encodes+decodes faster (**`2.2 ns`**) than `cgen.py` COER (**`15.3 ns`** for `k=1` / **`18.2 ns`**
for `k=2`), even though COER is `58%` / `33%` smaller (`5 B` / `8 B` vs `12 B`); COER's end-to-end
`tok/s` win comes from the semantic `OPTIONAL`-driven skipping of `~1.18M` expert MACs per skipped
layer-token.

---

## 3. Three-Model 600M Comparative Analysis & Speedup Decomposition

### 3.1 Autoregressive Decode & Long-Context (`256 → 131,072`) Scaling

- **Clean Factor Decomposition (`B = 1`, `T = 64–256`):**
  1. *Same dense 608.4M architecture, BCIR C11 vs PyTorch MKL:* `7.26` (`PyTorch FP32`) → `9.41`
     (`BCIR-Dense FP32`, **`1.30×`**) → `15.81 tok/s` (`BCIR-Dense Hetero Q8/Q4`, **`2.18×`**;
     vs `PyTorch Dyn QINT8` `13.42 tok/s` = **`1.18×`**).
  2. *Architecture (`3:1 GDN-2 + Absorbed MLA + 1S/16R MoE`):* `PyTorch-600M (7.26)` →
     `PyTorch-MoE-600M (15.53, 2.14×)` → `BCIR-Opt FP32 (20.93, 2.88×)` →
     `BCIR-Opt Hetero (38.86, 5.35×)`.
  3. *ASN.1 bit-plane `MXFP6_E2M3` + COER `OPTIONAL` Dyn-K:* `BCIR-ASN1 Static k=2 (37.19)` →
     **`BCIR-ASN1 Dyn-K (41.46 tok/s init / 40.81 tok/s trained = 5.71× / 5.62× over PyTorch-600M,
     3.09× over PyTorch Dyn QINT8, 2.67× over PyTorch-MoE-600M)`**.
- **2-Thread Flash-MLA Single-Pass Long-Context Scaling:**
  Bitwise-deterministic (`1T == 2T = 0` bit diffs) 2-thread 8-head-tiled online-softmax Flash-MLA
  yields **`21.08 tok/s` @ `4K`** (**`16.34×`** vs `PyTorch-600M` `1.29 tok/s`), **`8.53 tok/s` @
  `16K`** (**`26.66×`** vs `PyTorch-600M` `0.32 tok/s`, `424 MiB` vs `3,089 MiB`), and live
  **`1.27 tok/s` @ `131,072` (`128K`)** in **`801.5 MiB` total** (`BCIR-Opt`: `1.26 tok/s` in
  `821.8 MiB`) where `PyTorch-600M` analytically requires `8,464.8 MiB` (`> 7.8 GiB` host RAM).

### 3.2 Live 180s Equal-Wall-Time Training, Full 4-Way Co-Gated `P4` & 24-Layer Pareto DAG

- **Live 180s Training Race (`T = 256`, `<= 180.0 s` strict wall budget, upgraded engine):**
  - **`BCIR-ASN1-600M`:** **`24` steps / `6,144` tokens in `173.3 s` (`35.58 tok/s` mean, peaking at `37.7 tok/s`)** — **`2.79×` faster** and **`3.0×` more steps** than `PyTorch-600M` (`8` steps / `2,048` tokens / `160.8 s`, `12.76 tok/s`), dropping held-out Val CE `-1.360` nats (`8.3432 → 6.9828`, PPL `4,202 → 1,078`, Top-5 `11.72%`, peak RSS `4,422 MiB`).
  - **`BCIR-Opt-600M`:** **`23` steps / `5,888` tokens in `174.0 s` (`33.89 tok/s` mean)** — **`2.66×` faster** than `PyTorch-600M`, dropping held-out Val CE `-1.370` nats (`8.3493 → 6.9796`, PPL `4,227 → 1,074`, Top-5 `11.46%`, clean smooth gradient norms `18.9 → 3.7–5.4`).
  - **Context-Window Training Sweep (`T = 128..1024`):** With Chunkwise WY + Tiled Attn + 1-Barrier MoE + 2T Row-Major AVX2 `AdaBF16`, optimal training context shifts up to **`T = 512`**: `BCIR-ASN1-600M` achieves **`36.6 tok/s` @ `T = 512`** (`2.12×` `PyTorch-600M` `17.3 tok/s`) and **`35.0 tok/s` @ `T = 1024`** (`BCIR-Opt`: `35.9 tok/s` @ `T = 512`, `33.1 tok/s` @ `T = 1024`).
  - *Honest PyTorch `Adafactor` disclosure:* Because `PyTorch AdamW` on `608.4M` params requires `9,283 MiB` (`> 7.8 GiB` RAM), `PyTorch-600M` used `torch.optim.Adafactor`, whose relative RMS scaling (`~0.025 × lr`) shrank effective step size `~40×` at matched `lr = 3e-4` (`8.3276 → 8.3154`).
- **Trained-Checkpoint Full 4-Way Co-Gated `P4` Fidelity (`|ΔCE| ≤ 0.04`, `KL_f64 ≤ 0.01`, `top1 ≥ 90%`, `0` nonfinites):**
  - **`BCIR-ASN1 ASN1_CHOICE_DynK_m003`** (`364.7 MiB`, `k1 = 73.4%`, `COER = 139.1 B/tok`): **`40.81 tok/s`**, `ΔCE = +0.0281`, `KL_f64 = 1.40e-3`, `top1 = 100.0%` → **`P4 PASS`**.
  - **`BCIR-ASN1 ASN1_CHOICE_StaticK2`** (`364.7 MiB`): **`38.39 tok/s`**, `ΔCE = +0.0112`, `KL_f64 = 5.67e-4`, `top1 = 100.0%` → **`P4 PASS`**.
  - **`BCIR-Opt BCIRQ8_I8`**: **`34.51 tok/s`**, `ΔCE = -0.0001`, `KL_f64 = 4.61e-4`, `top1 = 93.8%` → **`P4 PASS`** (plus `FP16_F16C` `33.30 tok/s` and `FP32` `23.83 tok/s` PASS; `BCIR_Opt_Hetero` `30.69 tok/s` caught at `ΔCE = +0.6976` → `P4 FAIL`).
- **24-Layer Exact Pareto DAG (`optimize_precision_pareto`):** Cuts 24L storage **`-22.8%` to `-27.3%`** below `propagate_precision` (`412.3` vs `566.7 MiB` `Tight_Q8_Anchor`; `343.5` vs `445.0 MiB` `Mid_MX6_Anchor`; `331.5` vs `433.3 MiB` `Relaxed_Hybrid`) and **`-22.9%` to `-32.0%`** below uniform formats in `347–503 ms`.
- **Coherence & MQAR Scope:** `BCIR-ASN1-600M` generates `100%` `TokenDFA`-compliant printable ASCII at **`40.78 tok/s`** (`distinct-2 = 0.879`, `rep-4 = 0.015`; `BCIR-Opt` also reached `3/3` printable ASCII at `36.67 tok/s` after `23` steps vs `2/3` on `PyTorch-600M`). However, `23–24` CPU steps (`6,144` tokens = `1.0×10⁻⁵` tok/param) validate live throughput, numerical stability, and unigram/bigram acquisition (`3.9×` PPL drop), not Chinchilla-scale prose emergence (`>= 6B–12B` tokens). On the lightly trained MQAR probe, full-attention `PyTorch-600M` retains lower tail CE (`8.43–8.51`) and positive recall gain (`+0.031/+0.094/+0.048`) vs `BCIR-Opt`/`BCIR-ASN1` (`8.58–8.66`).

---

## 4. Kernel Targets (1) & (2): Chunkwise WY `GDN-2` Prefill & `P5`-Witnessed Sparse `AdaBF16` / Lazy-AdamW

### 4.1 Target (1) — Chunkwise WY Blocked `GDN-2` (`C = 32`) + Tiled GEMM Attention + 1-Barrier Parallel MoE

Replacing serial token-wise `GDN-2` recurrence with a **Chunkwise WY Blocked `GDN-2` (`C = 32`)**
kernel (`gdn2_chunkwise_wy_fwd`) on `bcir_tensor_mm_kblock` across 16 head tasks via
`bcir_tensor_pool_run` (with exact FP64 unit lower-triangular $T_{\text{wy}} = A^{-1}$), paired with
2-thread tiled GEMM causal attention (`BQ = 64`) and single-barrier 2-thread parallel routed MoE
with deterministic `e = 0..E-1` scatter (`48 → 1` barrier/layer):

- **Exactness & Determinism Witnesses:** Micro-witness `wy_max = 2.68e-7`, `attn_max = 1.19e-7`,
  `moe_max = 1.79e-6`, **`1T == 2T = 0` bit diffs** across all three; real 600M `T = 128` full-model
  logit parity vs legacy serial: `max_abs = 6.42e-6`, `rel_l2 = 3.87e-6`, `ce_diff = 6.23e-8`.
- **Controlled 600M Prefill Ablation (`stage3_wy_prefill_ablation.csv`):**

| Model | `T` | BEFORE Serial (`tok/s`) | AFTER WY+Tiled+ParMoE (`tok/s`) | Speedup | `PyTorch-MoE` / `Dense` Ref | Ratio vs PyTorch |
|---|---:|---:|---:|---:|---:|---:|
| `BCIR-Opt-600M` | `128` | `133.6` | **`155.3`** | `1.16×` | — | — |
| `BCIR-Opt-600M` | `256` | `135.8` | **`163.4`** | `1.20×` | `209.1` *(MoE)* | `0.78×` |
| `BCIR-Opt-600M` | `512` | `113.5` | **`176.0`** *(Stage 1: `183.7`, `75.1 GF/s`)* | **`1.55×`** | `220.2` *(MoE, `77.3 GF/s`)* | `0.80×` (`0.83×` S1) |
| `BCIR-ASN1-600M` | `128` | `141.1` | **`163.8`** | `1.16×` | — | — |
| `BCIR-ASN1-600M` | `256` | `136.4` | **`180.5`** | **`1.32×`** | `209.1` *(MoE)* | **`0.86×`** |
| `BCIR-ASN1-600M` | `512` | `116.5` | **`187.1`** *(Stage 1: **`196.4`**, **`80.3 GF/s`**)* | **`1.61×`** | `220.2` *(MoE, `77.3 GF/s`)* | **`0.85×`** (**`0.89×`** S1; **`1.04×` GF/s!**) |
| `BCIR-Dense-600M` | `256` | `51.5` | **`75.5`** *(Stage 1: `72.8`, `87.7 GF/s`)* | **`1.47×`** | `79.3` *(Dense MKL)* | **`0.95×`** |

In raw compute rate (`GF/s`), `BCIR-ASN1-600M` @ `T = 512` (**`80.3 GF/s`**, `196.4 tok/s`, and
`195.0 tok/s` sustained @ `T = 1024`) **exceeds `PyTorch-MoE-600M` MKL (`77.3 GF/s`) with zero BLAS
dependency**; the remaining `10.8%` raw `tok/s` gap reflects active parameter count (`184.8M` vs
`175.6M` in `PyTorch-MoE`).

### 4.2 Target (2) — `P5`-Witnessed Sparse Active-Expert `AdaBF16` & Closed-Form Lazy-AdamW Momentum Catch-Up

- **`P5-A` Witness (12-step Sparse vs Dense `AdaBF16` on 16-expert Arch7d-MoE, `45.8%` expert skip):**
  On-demand waking-expert catch-up in `layer_forward` (register-only step-exact FP32 replay for
  sleep windows `delta <= 8` at zero extra DRAM traffic + $O(1)$ closed-form `lazy_adabf16_coeffs`
  for `delta > 8`) achieves **`p5a_max_weight_abs_diff = 5.96e-8` (1 FP32 ULP)**,
  `p5a_rel_weight_l2_diff = 9.94e-9`, **`p5a_max_loss_abs_diff = 0.00e+00`**, and
  **`1T == 2T = 0` bit diffs**.
- **`P5-B` Witness (20-step Full `AdamW` `(m_t, v_t)` Closed-Form Geometric-Series Momentum Catch-Up):**
  Over a 10-step sleep window with nonzero accumulated momentum `m_t != 0`, closed-form geometric
  catch-up matches dense `AdamW` to **`1.19e-7`** (`rel_l2 = 5.79e-7`), whereas naive skipping
  diverges by **`3.55e-3` (`30,000×` worse)**.
- **Controlled 600M Live Training Ablation (`stage3_sparse_opt_ablation.csv`):**
  Fused 2-thread row-major AVX2+FMA `AdaBF16` + precomputed `inv_sqrt_vc` (eliminating legacy
  column-major cache thrashing and 605M `sqrt()` calls) + sparse active-expert lazy tracking cut
  optimizer wall time **`11.8×–12.7×` (`6,660–6,759 ms → 527–570 ms`)**:

| Model & Context | Config | `wall_ms` | `fwd_bwd_ms` | `opt_ms` (`%` of step) | `tok/s` | Recovery vs Legacy |
|---|---|---:|---:|---:|---:|---:|
| `BCIR-Opt-600M` (`T=64`) | Legacy Serial + Scalar Dense | `9,908.9` | `3,192.1` | `6,716.8` (`67.8%`) | `6.46` | `—` |
| `BCIR-Opt-600M` (`T=64`) | WY + 2T AVX2 Dense / Sparse | `3,342.2 / 3,851.4` | `2,779.4 / 3,293.3` | **`562.8 / 558.1`** (`14.5%`) | **`19.15 / 16.62`** | **`+196.5% / +157.3%`** |
| `BCIR-Opt-600M` (`T=256`) | Legacy Serial + Scalar Dense | `14,804.0` | `8,143.8` | `6,660.2` (`45.0%`) | `17.29` | `—` |
| `BCIR-Opt-600M` (`T=256`) | WY + 2T AVX2 Dense / Sparse | `7,657.0 / 7,710.4` | `7,087.0 / 7,146.9` | **`570.0 / 563.5`** (`7.3%`) | **`33.43 / 33.20`** | **`+93.3% / +92.0%`** |
| `BCIR-ASN1-600M` (`T=64`) | Legacy Serial + Scalar Dense | `9,421.7` | `2,746.8` | `6,674.8` (`70.8%`) | `6.79` | `—` |
| `BCIR-ASN1-600M` (`T=64`) | WY + 2T AVX2 Sparse `AdaBF16` | **`3,094.3`** | `2,566.9` | **`527.3`** (`17.0%`) | **`20.68`** | **`+204.5%`** (`12.7×` opt) |
| `BCIR-ASN1-600M` (`T=256`) | Legacy Serial + Scalar Dense | `14,767.4` | `8,008.2` | `6,759.2` (`45.8%`) | `17.34` | `—` |
| `BCIR-ASN1-600M` (`T=256`) | WY + 2T AVX2 Sparse `AdaBF16` | **`7,174.5`** | `6,624.6` | **`549.9`** (`7.7%`) | **`35.68`** | **`+105.8%`** (`12.3×` opt) |

*Scope note on expert sparsity:* At `T = 256` with `E = 16` uniformly initialized experts (`512`
draws/layer), nearly all 16 experts receive >= 1 token (`skip ≈ 0%`), so the `+93%–+106%` live
recovery comes from the `12×` 2T row-major AVX2 optimizer + WY forward/backward, while `P5-A`
lazy skipping adds proportional savings whenever `T <= 16`, routing specializes, or `E >= 64`.

---

## 5. Target (3): 3-Tier `BCIR-HAM` Sharding/Caching, `L3–L1` Hotpath Batch Decode & `TMSAO` Basis

### 5.1 Live 3-Tier `BCIR-HAM` Sharded Decode (`Tier 3 Disk → Tier 2 RAM Cache → Tier 1 L3–L1`)

All `384` `UPER-Q4` routed experts of `BCIR-ASN1-600M` (`243.0 MiB`) are stored on Tier 3 disk
with per-expert `SHA-256` admission digests and live `PCLMULQDQ` `CRC-32` verification under
`POSIX_FADV_DONTNEED` cold eviction. On every bounded-cache and disk-backed configuration
(`packed_experts_freed_before_timing == 1`), all `243.0 MiB` of packed expert weight payloads are
physically `free()`d from the heap before constructing the bounded Tier 2 cache and timing decode
(while the multi-config sweep harness keeps the caller's FP32 parent model alive across sweep
points, `projected_packed_serving_mib` reports the standalone packed serving footprint
`backbone_l3_mib + ram_cache_mib`). Foreground vs mutex-guarded prefetcher telemetry counters are
aggregated only after joining the prefetcher thread and before executing the post-decode `R11`
`data_gen` invalidation probe. Every single row in `stage3_ham_sharding_sweep.csv` passed
**`bit_diffs_vs_all_ram == 0`** and **`R11 data_gen` epoch invalidation (`coherency_invalidation_ok == 1`)**:

| Routing Regime | Policy | Tier 2 Cache (`slots` / `MiB`) | Proj. Packed Serving (`MiB`) | Hit Rate | `ms/tok` (`comp` + `io`) | Decode (`tok/s`) | Bit Diffs / `R11` Coh |
|---|---|---:|---:|---:|---:|---:|---:|
| `Zipfian_DomainLocal` | `All_In_RAM` (ceiling) | `384` / `243.0 MiB` *(in-RAM)* | `364.7` | `100.0%` | `24.2` (`24.2 + 0.0`) | **`41.26`** | `0` / `PASS` |
| `Zipfian_DomainLocal` | `NoCache_ColdDisk` | `0` / `0.0 MiB` | `121.7` | `0.0%` | `89.9` (`27.7 + 62.2`) | `11.13` | `0` / `PASS` |
| `Zipfian_DomainLocal` | `HAM_LRU` *(scan thrash!)* | `32` / `20.25 MiB` (`8.3%`) | `141.9` | `0.0%` | `96.9` (`33.3 + 63.6`) | `10.32` | `0` / `PASS` |
| `Zipfian_DomainLocal` | **`HAM_LFU_HotPin`** | **`32` / `20.25 MiB` (`8.3%`)** | **`141.9`** | **`71.6%`** | `49.0` (`26.3 + 22.7`) | **`20.43`** (**`1.98×` vs LRU**) | `0` / `PASS` |
| `Zipfian_DomainLocal` | **`HAM_LRU` (L3 knee!)** | **`64` / `40.5 MiB` (`16.7%`)** | **`162.2`** | **`99.5%`** | **`24.8` (`24.5 + 0.2`)** | **`40.40`** (**`97.9%` of RAM!**) | `0` / `PASS` |
| `Zipfian_DomainLocal` | `HAM_LFU_HotPin` | `64` / `96` / `144` (`40.5–91.1 MiB`) | `162.2–212.8` | `99.5%` | `25.5 / 25.6 / 25.4` (`io 0.2`) | `39.25 / 39.10 / 39.35` | `0` / `PASS` |
| `Zipfian_DomainLocal` | `HAM_Lookahead_Prefetch` *(3rd pthread)* | `64` / `40.5 MiB` | `162.2` | `99.5%` | `35.4` (`35.1 + 0.2`) | `28.28` *(2-vCPU contention)* | `0` / `PASS` |
| `Uniform_Control` | `HAM_LRU` / `HAM_LFU_HotPin` | `64` / `40.5 MiB` | `162.2` | `10.1%` / `16.7%` | `86.4` / `89.1` | `11.57` / `11.23` | `0` / `PASS` |
| `Uniform_Control` | `HAM_Lookahead_Prefetch` | `144` / `91.1 MiB` | `212.8` | `40.5%` | `70.1` (`34.2 + 35.9`) | `14.27` | `0` / `PASS` |

Three concrete systems laws emerge directly from this table:
1. **Scan-Thrashing Cliff (`slots < L × k_avg ≈ 36`):** At `32` slots (`20.25 MiB`), `HAM_LRU`
   thrashes cyclically (`0.0%` hit, `10.32 tok/s`), whereas scan-resistant **`HAM_LFU_HotPin`**
   pins hot experts at **`71.6%` hit / `20.43 tok/s` (`1.98×` faster than `LRU`, `1.84×` faster
   than cold disk)**.
2. **Working-Set Knee inside `45 MiB` L3 (`64` slots = `40.5 MiB`):** Once the cache exceeds the
   active Zipfian working set, **`HAM_LRU` reaches `99.5%` hit (`3` misses in 16 decode steps) and
   `40.40 tok/s` (`97.9%` of `All_In_RAM` `41.26 tok/s`, `io = 0.23 ms`)**, while shrinking
   resident expert RAM **`6.0×`** (`243.0 → 40.5 MiB`, projected standalone packed serving
   `162.2 MiB` vs `364.7 MiB` = `2.25×` smaller after physically freeing all `243.0 MiB` of packed
   experts before timing).
3. **2-vCPU Async Prefetcher Thread Contention:** A 3rd userspace `pthread` (`HAM_Lookahead_Prefetch`)
   steals vCPU cycles from the 2 AVX2 workers (`comp` `24.2 → 33.7–35.8 ms/tok`, dropping `64`-slot
   throughput to `28.28 tok/s` vs `40.40 tok/s` foreground-only), proving that small-core CPUs need
   **zero-thread `io_uring`/DMA completion queues (`HAM-UPG-3`)**.

### 5.2 Tier 1 `L3–L1` Hotpath Multi-Token Batch Decode & 5-Level `bcir_io_roofline`

Register-blocked multi-token batch GEMV (`packed_decode_step_batch`, `B ∈ {1, 2, 4, 8}`) reuses
each dequantized `FP16`/`BCIRQ8`/`MXFP6`/`UPER-Q4` weight row across `B` tokens inside `L1d`/`L2`
while preserving exact COER routing and `(slot 0 → slot 1)` FP32 accumulation order (**raw unmasked
`bit_diffs_vs_b1 == 0`** on every `B`). Per-batch weight traffic is counted directly inside
`packed_decode_step_batch()` — shared batched layers once per batch, per-token `tok_emb` rows +
MLA `wkv_b` projections `B` times, and every distinct routed expert executed (`nb > 0`) once per
batch. Inside `bcir_600m_run_ham_roofline()`, L3 residency (`45 MiB`) and Hong-Kung pebble excess
are evaluated strictly on the **distinct batch working-set footprint (`batch_working_set_mib`)**,
and batch DRAM traffic is then normalized by `batch_tokens` (`dram_ms = batch_dram_ms / B`):

| Scenario | Distinct Batch WS (`MiB`, L3 Excess) | Amortized Read (`MiB/tok`) | Measured (`tok/s`, `0` bit diffs) | 5-Level `bcir_io_roofline` Ceiling (`tok/s`) | Bound Bottleneck (`L1..Disk`) |
|---|---:|---:|---:|---:|---|
| `BCIR-ASN1-600M` (`B = 1`, AllRAM) | `136.9` *(+`91.9` > L3)* | `136.9` | `41.77` | `136.7` (`dram = 7.32 ms`) | `DRAM_18GBs` |
| `BCIR-ASN1-600M` (`B = 2`, Batch) | `160.2` *(+`115.2` > L3)* | `80.1` | `46.87` (`1.25×` direct) | `191.2` (`dram = 4.34 ms`, `comp = 5.23 ms`) | `Compute_AVX2_FMA` |
| **`BCIR-ASN1-600M` (`B = 4`, Batch)** | `203.1` *(+`158.1` > L3)* | `50.8` | **`55.46` (`1.41×` direct, `7.64×` PyTorch)** | `191.2` (`dram = 2.79 ms`, `comp = 5.23 ms`) | `Compute_AVX2_FMA` |
| `BCIR-ASN1-600M` (`B = 8`, Batch) | `267.5` *(+`222.5` > L3)* | **`33.4`** | `54.71` (`1.32×` direct) | **`191.2`** (`dram = 1.87 ms`, `comp = 5.23 ms`) | **`Compute_AVX2_FMA`** |
| **`BCIR-Opt-600M` (`B = 1 → 4 → 8`)** | `164.3 → 243.6 → 316.3` | `164.3 → 60.9 →` **`39.5`** | `38.27 → 40.79 →` **`55.71`** (`1.42×`, **`7.67×` PyTorch**) | `112.2` (`B=1`) → `191.2` (`B=8`) | `DRAM_18GBs → Compute` |
| `BCIR-ASN1-600M` (`HAM 95%` / `75%` / `0%`) | `136.9` (+ `1.2 / 5.9 / 23.4` disk) | `136.9` | `40.40` / `20.43` / `11.13` | `136.7` / `107.8` / `26.9` *(`53.9` @ `50%`)* | `DRAM` → `Tier3_Disk_IO` |
| Projected `1.2B-MoE` / `2.4B-MoE` (`HAM 95%`) | `165.0` / `198.0` (+ `1.4 / 1.7` disk) | `165.0` / `198.0` | *Modelled projection* | `111.7` / `91.9` | `DRAM_18GBs` (stays off disk!) |

Because every batch's distinct working-set footprint (`136.9–316.3 MiB`) exceeds the `45 MiB` L3
cache (`pebble_l3_excess = 91.9–222.5 MiB`), batch weights stream from DRAM once per batch rather
than remaining L3-resident across batches, while each loaded row is reused across `B` tokens inside
`L1d`/`L2`/`L3`, reducing amortized DRAM time from `7.32 ms/tok` (`B = 1`) to `1.87 ms/tok`
(`B = 8`) and shifting the roofline from `DRAM_18GBs` into `Compute_AVX2_FMA`.

### 5.3 Real `bcir.kbcir.ham` Compiler Lowering, Freestanding `BSHM` v0, Honest `TMSAO-1..4` Ledger & BCIR HAM Upgrades

- **Compiler + `BSHM` v0 End-to-End Proof:** Lowered a 24-layer `BCIR-ASN1-600M` `HAMWorkload`
  (`72` resources, `72` accesses) through [`bcir.kbcir.ham.lower_ham_workload()`](../../bcir/kbcir/ham.py)
  → **`359` verified HAM actions (`0` `verify_ham_plan()` errors)** → canonical **`75,401 B`
  `StreamPack v4`** → cut into `4` freestanding `BSHM` v0 shards via
  [`bcir_shard_manifest.c`](../../runtime/c/bcir_shard_manifest.c) (`4.68 ms`), reassembled
  **byte-identically** (`3.20 ms`), with 1-bit tamper **fail-closed refused**.
- **Honest `TMSAO-1..4` Certificate Ledger (per [BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md](BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md)):**
  - **`TMSAO-1` (`VERIFIED_ON_MODELED_SUBPROBLEMS`):** Closed optimality gap (`U == L`, `0` BnB expansions) on C++23 `bcir_static_memory` `G26` (`6.625 MiB` `BCIR-Opt/ASN1` vs `16.031 MiB` Dense) and 24-layer `optimize_precision_pareto` exact layered DAG (`-23%` to `-32%` storage).
  - **`TMSAO-2` (`VERIFIED_WITH_EXPLICIT_L_U_BOUNDS`):** 5-level `bcir_io_roofline` + Hong-Kung pebble lower bounds `(L)` (strictly over distinct working-set footprint) paired against measured 600M decode, 3-tier HAM, and batch decode `(U)` with explicit headroom reported per scenario.
  - **`TMSAO-3` (`EXPLICITLY_REFUSED_G7_TWO_TARGET_PMU_RULE`):** Per BCIR `G7` / Stage 6, **no `TMSAO-3` claim is made** without two materially different physical hardware targets equipped with bare-metal PMU counters (this host is one virtualized 2-vCPU KVM slice).
  - **`TMSAO-4` (`VERIFIED_END_TO_END`):** Complete composed 600M pipeline verified legal, bitwise deterministic (`1T == 2T = 0` bit diffs), `R11 data_gen` coherent, and Clang `23.1.6` ASan+LSan+UBSan clean.
- **Concrete BCIR HAM Upgrade Blueprint (`HAM-UPG-1..8`, derived directly from Stage 3 & Stage 4):**
  1. **`HAM-UPG-1` (`bcir/model/` & `bcir/kbcir/ham.py`):** Add explicit `Domain.SRAM` / `L3_CACHE` to `bcir.model.Domain` (currently only `RAM/VRAM/NVM/MMIO/CXL/HBM`), enabling native L3 pinning and Hong-Kung L3 pebble verification.
  2. **`HAM-UPG-2` (`runtime/c/bcir_shard_manifest.c` + new `bcir_ham_cache.c`):** Extend `BSHM` v0 with an optional expert-weight shard directory (`offset`, `byte_len`, `SHA-256`, `PCLMULQDQ CRC-32`, `data_gen`) for freestanding NVMe/flash out-of-core MoE serving.
  3. **`HAM-UPG-3` (`runtime/c/bcir_dma.c` & `bcir_ham_cache.c`):** Pair scan-resistant `LFU` hot-pinning with **zero-thread `io_uring`/DMA completion rings** polled at layer boundaries (avoiding the measured 2-vCPU pthread contention).
  4. **`HAM-UPG-4` (`runtime/cpp/bcir_io_bounds.cpp`):** Extend `bcir_io_roofline` natively from 4 levels (`L1..DRAM`) to 5 levels (`L1..NVM/CXL`) with distinct working-set capacity accounting and hit-rate-parameterized Tier 3 miss traffic for automatic `(cache_slots, B)` selection.
  5. **`HAM-UPG-5` (`runtime/c/bcir_tensor.c` & `bcir_decode.c`):** Add register-blocked multi-token batch GEMV (`B = 2..8`, `0` bit diffs vs `B = 1`) with 64-byte/64-row cache-line-aligned output partitioning.
  6. **`HAM-UPG-6` (`bcir/kbcir/ham.py` & `runtime/c/bcir_decode.c`):** Add **tier-matched format promotion** on AVX2-only CPUs (keep Tier 3 disk & Tier 2 streaming RAM in `UPER-Q4`/`MXFP6`/`Q8`, and pre-unpack only the `<= 24–32 MiB` L3-pinned hot slice into `FP16` for hardware `F16C`).
  7. **`HAM-UPG-7` (`runtime/c/bcir_serve.c` & `bcir/kbcir/context_shard.py`):** Native **tiered L3 Sink+Window (`S=4, W=512`) + Cold RAM blockwise `Q8`/`Q4` MLA KV-cache** bound to PR #836 `ContextShardManifest` quiescent activation.
  8. **`HAM-UPG-8` (`runtime/c/bcir_train.c`):** Add **GA-amortized layer-streamed out-of-core `AdaBF16` optimizer offloading** (`eff_tokens >= 2,048`) to unlock `1.5B–3.0B` fine-tuning inside `7.8 GiB` RAM.

### 5.4 Stage 4: HAM Systems & Haswell-EP Microarchitecture Deep-Dive (`stage4_600m_ham_systems_deep_dive.json`, `fig8`)

Six concrete systems/microarchitecture hypotheses were tested live on the 2-vCPU Haswell-EP host
(`AVX2/FMA/F16C/PCLMULQDQ`, NO `AVX-512`/`AMX`, `L3 = 45 MiB`, `7.77 GiB` RAM, `661.2 MB/s` cold
KVM virtio storage, `0` bit diffs across every determinism check), driven by the verified Stage 0
BPE corpus (`bcir_corpus_v4096.btks` via `load_corpus_tokens()`, `11,006,005` tokens, SHA-256
provenance recorded in JSON):

1. **NVMe-to-RAM Bandwidth Wall, Batched Cold-Disk Amortization & Live `1.67B` / `3.18B` OOC MoE (`stage4_nvme_bandwidth_wall.csv`, `stage4_ham_batch_disk.csv`, `stage4_ooc_moe_scale.csv`):**
   - *5-Level Roofline (`measured_host_bw = 661.2 MB/s` vs `modelled_nvme_gen4 = 7,000 MB/s`):*
     Dense streaming stalls at **`1.33 tok/s`** (`Dense 600M` on host `661 MB/s` virtio) and
     **`3.95 tok/s`** (`Dense 3B Q4` on modelled Gen4 NVMe `7 GB/s`, rising to `12.27 tok/s` only
     at `B = 16`). By contrast, `MoE` sparsity + `HAM 95%` hit keeps disk misses to `1.17–2.10
     MiB/tok`, shifting the roofline off storage to **`136.7 tok/s` (`MoE 600M`, host BW)** and
     **`136.3 tok/s` (`MoE 3B`, modelled Gen4 NVMe)** (`91.9 tok/s` even on host `661 MB/s` virtio).
   - *Live Multi-Stream Batched Cold-Disk HAM (`NoCache_ColdDisk`, `0` RAM slots, `0` bit diffs):*
     Amortizing cold disk fetches across `B = 1 → 4 → 8` shrinks disk traffic **`6.04×` (`22.94 →
     7.55 → 3.80 MiB/tok`)**, lifting decode **`3.11×` (`6.09 → 14.47 → 18.93 tok/s` with zero
     expert RAM cache)**. At `32` slots (`20.2 MiB`), `HAM_LFU_HotPin` delivers **`77.2%` hit
     (`20.89 tok/s`, `3.43×` vs `NoCache`)** at `B = 1`, hits the multi-stream working-set cliff
     (`0%` hit) at `B = 4` (`18.95 tok/s`), and reaches **`23.85 tok/s` at `B = 8`** via batch
     amortization.
   - *Live Out-of-Core `1.67B` & `3.18B` MoE inside `7.8 GiB` VM (`SHA-256` + `PCLMULQDQ CRC-32`,
     `0` bit diffs, `R11` coherent, fail-closed on shard errors):* Streaming `810 MiB` (`1.67B`,
     `24L × 32E`) and `1,620 MiB` (`3.18B`, `24L × 64E`) expert shard pools from cold disk through
     a `64`-slot `HAM_LFU_HotPin` cache (`189.2 MiB` projected standalone serving RAM — **`4.3×`
     and `8.6×` smaller than disk**) reaches **`95.8%` hit**, **`62.0` / `71.7 tok/s` MoE stage
     (`35.6` / `38.5 tok/s` est. full model with `+12 ms` pinned backbone — `4.38×–4.88×` faster
     than `NoCache`'s `7.3` / `8.8 tok/s` est. full)**.
2. **2-Core Cache Coherency & False Sharing (`stage4_cache_coherency.csv`, matched 4-row AVX2 GEMV microkernel, `0` bit diffs across all modes):**
   - Keeping activation vector `x` read-only (`MESI-S`) while interleaving **matched 4-row (`16 B`
     = 1/4 of a 64-byte cache line)** output blocks across 2 cores (`Interleaved_FalseSharing`)
     isolates true cross-core cache-line ownership effects without confounding 1-row vs 4-row
     activation-vector reuse: non-interleaved row partitioning beats interleaved false sharing by
     **`+5%–+6%` (`240.36 → 225.71–229.60 µs`)** on `4096×1024 FP16`, **`+7.1%` (`1.07×`, `81.94 →
     76.49 µs` with `Static_2Core_64B_Aligned`)** on `1024×1024 UPER-Q4`, and **`+5.5%` (`1.055×`,
     `39.29 → 41.44 tok/s` median with `Dynamic_Chunk64_Prior`; `Unaligned_HalfSplit` `40.18`,
     `Static_2Core_64B_Aligned` `39.49 tok/s`)** on full 600M decode (odd-row `390×1024 FP16` sits
     within KVM noise at `16.78–17.68 µs`, `45.5–47.9 GB/s`).
   - Because each 4-row `K = 1024` GEMV executes `4,096` read-only MACs before writing 16 bytes
     once at the end of the inner loop, isolated output-vector false sharing accounts for `1%–7%`
     (while 4-row register blocking of `x` accounts for `~2.4×`), and 64B-aligned non-interleaved
     partitioning (`Dynamic_Chunk64` or `Static_2Core_64B_Aligned`) eliminates cross-core cache-line
     ownership ping-pong at `0` bit diffs.
3. **Haswell AVX2 In-Register Dequantization vs Pre-Unpacked Hot Weights Crossover (`stage4_dequant_vs_preunpack.csv`):**
   - *L3-Resident Hot Matrix (`2048×1024`, fits inside `45 MiB` L3):* Without `AVX-512 VNNI`/`AMX`,
     pre-unpacked **`FP16 F16C` (`4.00 MiB`, hardware `vcvtph2ps`) wins decisively at `B = 1`
     (`7,915.5 op/s`, `33.2 GF/s`)** — **`+23.2%` faster than `UPER_Q4` (`6,425.1`), `+86.7%`
     faster than `MXFP6` (`4,240.5`), `+20.8%` faster than `BCIR_Q8` (`6,553.6`), and `+56.8%`
     faster than `FP32` (`5,049.6`)** — and at **`B = 4` (`11,191.7 op/s`, `46.9 GF/s`, `+57.9%` vs
     `UPER_Q4`)** (`PreUnpack_FP32` wins `B = 8` at `10,184.8 op/s`, `42.7 GF/s`).
   - *Full 600M DRAM-Streaming Decode (`ws = 134–760 MiB >> 45 MiB` L3):* The regime flips!
     **`ASN1_InReg_Q4_MXFP6` (`365 MiB`) leads BOTH `B = 1` (`40.61 tok/s` vs `AllQ8` `39.44` and
     `AllFP16` `39.13`) AND `B = 8` (`60.60 tok/s` vs `AllFP16` `59.12` and `AllQ8` `56.78`)** at
     **`3.16×` smaller total weight footprint (`365` vs `1,154 MiB`)**, while `AllFP16` peaks at
     `B = 4` (`58.77` vs `55.01 tok/s`). Optimal Haswell HAM policy (`HAM-UPG-6`): keep
     cold/streaming RAM & disk tiers tightly quantized (`UPER-Q4`/`MXFP6`/`Q8`), and pre-unpack only
     the `<= 24–32 MiB` L3-hot working slice into `FP16` (`F16C`).
4. **Tiered L3-Pinned Sinks (`S = 4`) + Sliding Window (`W = 512`) + Cold `Q8`/`Q4` MLA KV-Cache (`4K → 128K`, `stage4_kv_tiered_scaling.csv`, `1T == 2T = 0` bit diffs):**
   - Pinning `S = 4` attention sinks + `W = 512` recent tokens in FP32 inside shared L3 (`3.4 MiB`
     across all 6 MLA layers) while streaming blockwise (`blk = 32`) cold `Q8`/`Q4` latent KV from
     RAM with `_mm_prefetch`:
   - At **`128K` (`T = 131,072`)** on the real Stage 0 BPE corpus: uniform `KV_FP16_Baseline`
     (`432.0 MiB`, `1.18 tok/s`, `KL = 4.31e-4`) loses greedy argmax (**`top1 = 0`**), whereas
     pinning the `3.4 MiB` L3 FP32 sink+window preserves **`top1 = 1`** across `4K–128K` for BOTH
     **`KV_L3SinkWin_ColdQ8`** (`232.0 MiB` KV [`3.72×` smaller vs FP32], `596.6 MiB` total serving,
     `1.21 tok/s`, `KL = 1.12e-3`, `top1 = 1`) and **`KV_L3SinkWin_ColdQ4`** (`124.4 MiB` KV
     [`6.95×` smaller], `489.1 MiB` total serving — `17.3×` smaller than `PyTorch-600M`'s `8,465
     MiB` — at `1.19 tok/s`, `KL = 1.36e-3`, `top1 = 1`), while outrunning `KV_FP32` at `4K`
     (`20.33`/`20.29` vs `18.84 tok/s`), `16K` (`8.01` vs `7.96`), and `64K` (`2.35`/`2.34` vs
     `2.34`).
   - Exercised PR #836 [`bcir.kbcir.context_shard`](../../bcir/kbcir/context_shard.py) on the `128K
     ColdQ4` KV shard (`126,877,696 B` `HAMResource`), certifying quiescent activation
     (`quiescent_activation_ok = True`) and verifying fail-closed refusal when `quiescent = False`
     (`non_quiescent_refused = True`).
5. **Small-Batch Training Disadvantage Audit, GA Amortization & Out-of-Core `AdaBF16` (`stage4_train_batch_ga.csv`):**
   - `T = 32, GA = 1` suffers severe arithmetic intensity collapse (`5.6 FLOPs/Byte`, `opt = 16.3%`),
     stalling at **`11.61 tok/s`** (`3.24×` below peak). Raising `GA = 1 → 4` (with per-microbatch
     `dg_fn` reset verified by a `GA = 2` vs `GA = 1` identical-microbatch gradient-norm equality
     check in Stage 0) amortizes optimizer sweeps `3.1×–3.4×` at constant activation memory:
     `T = 64` lifts `18.86 → 22.61 tok/s` (`opt 15.8% → 4.8%`), `T = 128` lifts `26.82 → 30.93
     tok/s` (`opt 11.5% → 3.4%`), and **`T = 256, GA = 4` (`eff = 1,024`) reaches `37.66 tok/s`
     (`AI = 87.5 F/B`, `opt = 2.2%`)**, exceeding `T = 512, GA = 1` (`35.74 tok/s`) at half the
     activation memory. Controlled 4-step gradient-norm `CV` on real BPE tokens drops from
     **`33.79%` (`T64·GA1`, `11.21 ± 3.79`) → `28.79%` (`T64·GA4`, `8.51 ± 2.45`, `-35%` std at
     identical activation RAM) → `18.49%` (`Native T256·GA1`, `6.91 ± 1.28`, `1.83×` lower `CV`)**,
     empirically separating microbatch accumulation from longer-context variance reduction.
   - *Out-of-Core Layer-Streamed `AdaBF16` (`604.9M`, `0` bit diffs vs in-RAM):* Streams
     single-group `32.1 MiB` staging buffers against a `2,307.5 MiB` disk state (`2,347.5 MiB`
     in-RAM state → **`2,315.5 MiB` [`98.6%`] projected standalone persistent optimizer-RAM
     reduction**, while the verification harness retains the caller FP32 model and `w_ref` solely to
     certify `0` bit diffs across all `604.9M` parameters). Host disk I/O (`4,210 ms/step`,
     `comp = 1,329 ms`) amortizes to **`2.06 ms/tok` at `eff = 2,048` and `1.03 ms/tok` at
     `eff = 4,096`** (`~0.68 ms/tok` projected on modelled `7 GB/s` Gen4 NVMe).
6. **`6.625 MiB` Static Activation Scratch & Roofline Gap Decomposition (`41.5 → 136.7 tok/s`):**
   The exact `G26` `6.625 MiB` activation scratch exceeds per-core `L1d` (`32 KiB`) / `L2` (`256
   KiB`) and sits in shared `45 MiB` L3 (`14.7%` of L3, NOT DRAM); `64 KiB` Det-SVD rank-16 factors
   fit strictly inside `L2`, and `384 B` `UPER-12` / `64 B` `PCLMULQDQ` buffers fit inside `L1d`.
   The `B = 1` gap (`41.5` vs `136.7 tok/s` DRAM ceiling = `30.3%` of peak) splits into DRAM
   streaming (`7.3 ms`), Haswell AVX2 software Q4/MXFP6 dequant ALU latency (`~10–12 ms` without
   VNNI/AMX), and ~260 small-matvec barrier transitions/token.

---

## 6. Verification & Reproducibility Gate

All **`49`** study artifacts (`5,774,562 B`, including `8` figures and `7` Stage 4 CSVs) are SHA-256
verified in `Modular-AI` PR #235 (`results/MANIFEST.json`, commit
`db1951452ca41800b62b3b5799852fb01db67cdf`):
- **Clang `23.1.6` ASan+LSan+UBSan:** `CLANG23_ASAN_LSAN_UBSAN_PASS` (`0` errors, `0` leaks, `0` UB across all **22** linked BCIR C/C++23 units + `m600codec.c` + Stages 0–4: WY GDN-2, `P5-A/B`, 3-tier HAM with physically freed packed experts and race-free joined async prefetcher, batch decode, revised 5-level roofline, matched 4-row coherency modes, dequant micro, tiered L3+Cold Q8/Q4 KV, batched cold-disk HAM, fail-closed OOC MoE, GA training with `GA = 2` vs `1` gradient parity, and OOC `AdaBF16`; compiler discovery supports `BCIR_CLANG`/`BCIR_CLANGXX` overrides and `PATH` probing across `clang-23..18`).
- **GCC `13.3` Strict Build:** `-Wall -Wextra -Wpedantic -Werror` clean across all **22** linked BCIR C/C++23 units (`bcir_kplan.c` added for BCIR `main >= 65945118`).
- **Exact AD & Determinism:** `11,005,822` native BPE tokens (`26.66 MiB`, `42,991` SHA-256-verified BTKS windows; Stage 4 loads `bcir_corpus_v4096.btks` via `load_corpus_tokens()` with payload SHA-256 provenance); `Arch7d_MoE_Mini cos = 0.9999968`, `GQA_Mini cos = 0.9999994`, `train == eval = 0.0`, **`1T == 2T = 0` bit diffs** across training, all 5 decode modes, WY GDN-2, Tiled Attn, Parallel MoE, Sparse `AdaBF16`, and Tiered L3+Cold Q8/Q4 KV; `MXFP6_E2M3` `64/64` codepoints & `67 × 128` matvec `0` bit diffs; `P5-A` `5.96e-8` / `0.00e+00` loss diff; `P5-B` `1.19e-7` vs naive `3.55e-3`; `HAM` & batched cold-disk HAM `0` bit diffs & `R11 data_gen` PASS; `B = 1..8` batch decode `0` bit diffs; `GA = 2` vs `GA = 1` identical-microbatch gradient-norm equality verified; OOC `1.67B`/`3.18B` MoE (with fail-closed shard-load error propagation) & OOC `AdaBF16` `0` bit diffs; `BSHM` v0 byte-identical & tamper-refused; PR #836 `ContextShard` quiescent activation PASS & non-quiescent refused; PyTorch cached causal mask `<= 5.01e-7`.
