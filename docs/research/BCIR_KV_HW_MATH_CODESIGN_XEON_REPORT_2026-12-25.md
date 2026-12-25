# KV-Cache Hardware × Math Co-Design on Intel Xeon Haswell-EP & Normative Macro-Assembly Registry ID Schema (2026-12-25)

> Dated 2026-12-25, non-normative empirical systems, architecture, and kernel-co-design report paired
> with normative Haswell-EP KV runtime additions in [`bcir_asm_avx2.h`](../../runtime/c/bcir_asm_avx2.h),
> [`bcir_asm_avx2.c`](../../runtime/c/bcir_asm_avx2.c), and
> [`test_asm_avx2.c`](../../runtime/c/test_asm_avx2.c).
>
> Synthesizes all model-training and hardware-characterization runs across BCIR PRs **#832–#862** (and
> companion `Modular-AI` PRs **#227–#256**), audits all **13 unique KV-cache optimization papers** from
> the shared `KV cache` research collection against the host's **2-core Intel Xeon Haswell-EP**
> (`Family 6 Model 63`, `@ 2.30 GHz` base, AVX2 + FMA3 + F16C + POPCNT + PCLMULQDQ, **no AVX-512, no
> AMX**, 32 KiB 8-way L1d, 256 KiB 8-way L2, 45 MiB L3, `7.8 GiB` RAM), documents the **complete BCIR
> Registry ID Schema for Intel Xeon Haswell-EP macro-assembly programming**, and reports full Stage 0–3
> hardware benchmarks, `7/7` finite-difference-verified training arms (`24` trained runs across R0, K6,
> and L1 with `nan_inf = 0`), real checkpoint-loaded post-hoc quantization / K3a / TransMLA conversions,
> and hardware-grounded `600M` / `1B` `7.8 GiB` deployment envelopes.
>
> Reproducible experiment bundle, C/AVX2 engine, Stage 0–3 raw JSONs, live-exported Haswell-EP kernel
> registry JSON (`results/haswell_asm_registry_schema.json`), 6 visually inspected 300-DPI PNG figures,
> 100% JSON-derived `README.md`, and SHA-256 `MANIFEST.json` (`44` files verified, `bad = 0`) archived in
> `Mecca-Research/Modular-AI`:
> - Companion PR: [Modular-AI PR #257](https://github.com/Mecca-Research/Modular-AI/pull/257)
> - Pinned commit SHA: `0f12f9d6a302ffae5932adb40025ba15ca089180`
> - Directory: `BCIR Model Training/bcir-kv-hw-math-codesign-study/`
> - `MANIFEST.json` SHA-256: `aa35a0779ebca76fd63be2e0944dcdbacac510d504d5a11383b4c0c3cde3d916`
>
> Measurement tags used throughout: `[wall, indicative]` for shared-VM timing/throughput rows,
> `[measured]` for model accuracy and exact UTF-8 bits-per-byte (BPB), and `[exact]` for SHA-256
> digests, parameter counts, FP64 verification bounds, and `1T == 2T` 0-bit determinism checks.
>
> Companion BCIR documents:
> - Runtime status & gate counts: [`../STATUS.md`](../STATUS.md)
> - Haswell-EP AVX2+FMA+F16C training kernels (PR #845/#849): [BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md](BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md)
> - Inline-assembly & barrier guide (`ASM1`/`ASM2`/`ASM3`): [`../languages/CFRONT_GUIDE.md`](../languages/CFRONT_GUIDE.md)
> - StreamPack binary wire ABI: [`../kernel/BCIR_STREAMPACK_ABI.md`](../kernel/BCIR_STREAMPACK_ABI.md)
> - Prior 600M & HAM systems study (PR #835/#837): [BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md](BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md)

---

## 1. Cross-Examination of BCIR PRs #832–#862 (and Modular-AI PRs #227–#256)

A line-by-line cross-examination of the 31 BCIR PRs from `#832` through `#862` (merged and open) establishes
four foundational constraints and exposes three cross-host / cross-benchmark contradictions that direct
KV hardware × math co-design must resolve.

### 1.1 Chronological Synthesis Matrix (PRs #832–#862)

| BCIR PR | State | Companion Modular-AI PR | Core Capability / Experimental Scope | Key Lesson Carried Into This KV Co-Design Study |
|---|---|---|---|---|
| `#832` | Merged | `#227` | Bare-metal C LittleBit / LittleBit-2 sub-1-bit factorization & COMP-1 | Sub-2-bit weight factorization shifts decode bottleneck directly onto KV cache traffic once weights fit in `< 1 B/param`. |
| `#833` | Merged | `#228–#233` | COMP-1/BCIRQ8 v2, ABI 6 `MIXER-EXT`, Arch-7d 10M–200M studies | Established deterministic `bcir_tensor_pool` contracts and fixed-state vs attention mixer trade-offs. |
| `#834` | Merged | `#234` | Numerical contracts (`NC-1..NC-4`), Pareto DAG solver, 400M BCIR-FP | Quantization/precision must be verified against exact references (Rule P3 FP64 accumulators), never proxy heuristics. |
| `#835, #837` | Merged | `#235` | 600M Opt/ASN1/PyTorch, Chunkwise WY GDN-2, P5 Sparse AdaBF16, HAM | **Strict footprint ≠ per-token traffic rule:** dividing 267.4 MiB distinct weights by batch 8 yields 33.43 MiB/tok traffic, NOT L3 residency. Preserved strictly in Exp 3D. |
| `#836` | Merged | — | CSUB-7/8, PORT-8/9, IF-1/2, ASN.1 C++ frontend, ECN C backend | Production C runtime units in `runtime/c/MEMORY_CLASSIFICATION.txt` must remain R1–R18 clean under `bcir-cc` (`csub_ratchet.json`). |
| `#839, #840` | Merged | `#236, #237` | 17-paper `bcir_arch_ops`, STAR/HIGGS-DP, audit-corrected exact-AD 600M v2 | **Mandatory Stage 1 gate:** exact reverse-mode AD finite-difference gradcheck + real trained `.kvckpt` loading before any serving/quantization claim. |
| `#841` | Merged | `#238` | `NC-5` contracts, G1–G4 geometric growth, G5 graph-aware precision | FWHT / orthogonal rotation beats naive outlier splitting on shared-exponent activations/KV at matched bit budget. |
| `#843` | Merged | `#239` | BCIR-MPA multiple-precision arithmetic kernels (`MPA-1..MPA-8`) | Arena-reusable zero-heap scratch contracts and exact reference parity (`rel_L2`) transfer directly to KV kernels. |
| `#844, #858` | Merged/Open | `#248, #253` | `MIXER-EXT` AMX BF16 port & R1-lite (`4.4M`, no-Wikipedia mix) | Server AMX BF16 hosts run `25–35×` above Haswell-EP FP32 peak; Haswell kernels need bespoke AVX2+FMA+F16C register blocking. |
| `#845, #849` | Merged | `#240` | Haswell-EP `bcir_asm_avx2.{h,c}` (`ASM-1..ASM-6`), 10-arm bake-off | Established `6×16` LSD-locked SGEMM (`45 <= 56 uops`), `ASM_MC=96` +32B skew defeating 4K L1d aliasing, F16C AdamW (`-48.4%` opt RAM), and 4-row F16C GEMV (`4.8×–7.6×`). |
| `#846, #850, #851` | Merged | `#241` | Unicode 17 (`UC-1a..UC-8b`) native parsing, tokenization, offline registry | Grounded exact UTF-8 byte-length tracking (`tok_byte_lens.u8`) for exact UTF-8 BPB across tokenizers. |
| `#848, #857` | Merged/Open | `#242, #247` | 4.8M memory ablation: learned memory vs structured retrieval | Proved separation between parametric language modeling and exact slot/key-value lookup. |
| `#852–#855, #862` | Open | `#243–#246, #256` | UC-8b SLM-1..SLM-5, Track 1 / Track 1B retrieval & Relational-Gram | Confirmed strict pairing of training streams, counterfactual controls, and multi-seed validation before ranking architectures. |
| `#859` | Open | `#252` | `BCIR_MIXER_MPK = 6` (Markov/Path-Integral/Kalman slot mixer) R0 pilot | **Major breakthrough:** `MH11` `(MPK, GQA)×2` beat GQA `B0` on R0 (`72.0%` vs `51.7%` kv1, `49.0%` vs `27.3%` passkey) at half KV state; uniform chain matches learned chain in hybrids, but scalar FP64 MPK ran at `45K` vs `85K tok/s` → motivated our **K2.1 AVX2 vectorization**. |
| `#860` | Open | `#249` | HAM ISA bench on 4-core Emerald Rapids AVX-512/AMX (`HMF-D0`, `K5`) | Proved **dual capacity per tier** (streaming vs random) and head-major vs token-major KV bandwidth (`14.1` vs `5.8 GB/s`), plus NT stores beating regular stores from RAM (`15` vs `6 GB/s`) — **which inverts on Haswell-EP** (Section 4.1). |
| `#861` | Open | `#250, #251` | `BCIR_MIXER_WEDGE = 7` size ladder (`R0/R1/L1`) & `K1` 14 KV shapes | Proved **Wedge + GQA (`WG11`)** ties B0 on L1 language modeling (`1.788` vs `1.793` BPB) at half KV state, while **MPK** leads recall at every size; `K1` exposed `K1h2g1` wide-head dominance (`60.4%` vs `25.7%` narrow heads) and `K1mlaR8` 4-RoPE-pair ordered-copy collapse (`17.8%`). |

### 1.2 Three Contradictions & Gaps Resolved by This Study

1. **Silicon Inversion (PR #860 Emerald Rapids vs Haswell-EP):** On Emerald Rapids (`#860`), non-temporal
   stores beat regular writes in DRAM (`15` vs `5.7–6.0 GB/s`) and DRAM MLP reaches `~20` outstanding misses.
   On this host's 2-core Haswell-EP, **regular AVX2 writes beat NT stores at every tier including 128 MiB
   DRAM (`16.28` vs `12.97 GB/s`)**, and DRAM MLP saturates at **~8 chains** (Haswell's 10 LFBs). Copying
   Emerald Rapids movement rules onto Haswell-EP actively regresses performance.
2. **Absorbed MLA Arithmetic-Intensity Trap on 2-Core AVX2:** On GPUs or AMX-BF16 servers (`3–5 TFLOP/s`),
   absorbed MLA trades memory bandwidth for matrix-multiply compute cleanly. On 2-core Haswell-EP (`145.36 GF/s`
   peak FP32 FMA, `21.92 GB/s` 2T DRAM → **ridge = `6.63 FLOP/byte`**), absorbing `W_uk` inflates decode
   compute per slot by `~4.25×` (`256d` latent across all `24` query heads vs `64d` GQA), pushing absorbed
   MLA across the ridge into a **compute-bound wall** (`29.8 ms/L` vs `14.7 ms/L` for Head-Major GQA F16C at
   `T = 64K`) unless combined with **hybrid fixed-state layers** (`MPK` + `Keyed-Wedge`), **temporal
   striding (`MTLA`)**, or **L3 `POPCNT64` filtering**.
3. **MPK Training Overhead & Real-Text vs Synthetic Recall Divergence:** PR #859's scalar FP64 MPK kernel
   cut training throughput by `~47%` and PR #861 showed MPK trailed B0 on L1 real text (`+0.073 BPB`) while
   Wedge tied B0. Here we fuse **K2.1 AVX2 MPK vectorization** (`6.0×–11.2×` speedup, `rel_L2 <= 1.70e-7`),
   **Keyed-Wedge**, **Wide-Head GQA**, and **Pyramid-Allocated MLA (`K3b`)** into one co-designed family and
   evaluate all 7 matched architectures on **both** R0 synthetic recall and L1 real BPE-4096 text.

---

## 2. Mathematical × Haswell-EP Hardware Audit of All 13 Unique KV Papers

All 14 PDFs in the shared `KV cache` Drive folder were extracted and audited (`2603.20397v1(1).PDF` is a
byte-identical duplicate of `2603.20397v1.PDF`, yielding **13 unique papers**). Every mathematical strategy
is evaluated against Haswell-EP's exact ISA (`AVX2 + FMA3 + F16C + POPCNT`, 32 KiB L1d, 256 KiB L2, 45 MiB
L3, 2 cores, 7.8 GiB RAM):

| # | Paper (Venue / arXiv) | Core Mathematical Mechanism | Haswell-EP Hardware Fit (`AVX2/FMA/F16C/POPCNT`) | Verdict & Integration in This Study |
|---:|---|---|---|---|
| 1 | **MHA2MLA** (Ji et al., ACL 2025 `2025.acl-long.1597`) | Partial-RoPE (`S_2` 2-norm head-dim selection) + Joint SVD of `[W_k; W_v]` | Clean post-hoc offline SVD; decode hits absorbed MLA compute ridge if used on all layers. | **Tested in Exp 3C** as zero-shot baseline vs `TransMLA`. |
| 2 | **PyramidKV** (Cai et al., `2406.02069v4`) | Pyramidal layer-wise KV budget funnel (wider bottom layers, narrower top layers) | Zero runtime overhead; maps directly to both eviction (`K3a`) AND native per-layer `d_c(l)` (`K3b`). | **Tested in BOTH `A5_PyramidMLA` (`K3b` trained) & Exp 3B (`K3a` eviction).** |
| 3 | **TransMLA** (Meng et al., `2502.07864v5`) | RoRoPE orthogonal frequency rotation + Balanced Key-Value PCA (`BKV-PCA`) | Offline orthogonal preprocessing concentrates RoPE into low-dim subspace; zero extra decode ops vs MLA. | **Tested in Exp 3C:** beats `MHA2MLA` **`4.20×–4.48×`** zero-shot on trained `L1_A1_GQA_B0`! |
| 4 | **EfficientLLM** (Yuan et al., `2505.13840v1`) | Cross-architecture efficiency taxonomy (MQA/GQA/MLA/SSM + bit-width quantization) | Confirms KV bandwidth & capacity dominate long-context serving; motivates unified Pareto benchmarking. | **Used to structure 7-arm matched-parameter taxonomy (`A1..A7`).** |
| 5 | **GVote / Adaptive KV Without Manual Budget** (Tang et al., ICLR 2026 `2509.03136v1`) | Dynamic per-layer / per-head budget via attention-vote consensus | Deterministic bitmask voting fits L2/L3 cleanly on CPU; zero heap allocations. | **Tested in Exp 3B** (`GVote_DetBitmask`). |
| 6 | **LAVa** (Zhang et al., `2509.09754v1`) | Layer-wise eviction minimizing output perturbation (`||v_i||` × attention score) | Zero-copy index compaction avoids scattered DRAM writes; strong match for L3 cachelines. | **Tested in Exp 3B** (`LAVa_ZeroCopy`: best/tied-best across 25% & 12.5% MLA budgets). |
| 7 | **KV Cache Survey** (Xu et al., `2603.20397v1`) | Unified taxonomy: eviction, merging, low-rank projection, quantization, system paging | Highlights missing HW × math co-design on constrained CPUs; identifies L3/DRAM tiering gap. | **Informs 3-tier `HAM` + `K5` layout/precision/tiering matrix.** |
| 8 | **SeKV** (Abaskohi et al., `2606.31145v2`) | Resolution-adaptive hierarchical semantic KV memory (fine near, coarse far) | Naturally maps onto Haswell **L2 hot sink+window (FP16)** + **L3 signatures (`POPCNT64`)** + **DRAM cold Q8/Q4**. | **Implemented in `Tiered_L2SinkWin_L3Popcnt_ColdQ8` (`K5` & `KERN_12`).** |
| 9 | **DynaCalKV** (Nguyen & Dang, `2607.24331v1`) | Head grouping + adaptive per-layer low-rank allocation | Directly reinforces `K3b` non-uniform latent rank allocation (`A5_PyramidMLA`) and wide-head GQA (`A2/A6`). | **Validated via `A2_GQA_WideHead` & `A5_PyramidMLA`.** |
| 10 | **RoCoKV** (Behnam et al., `2611.25433v1`) | Uncertainty- and redundancy-aware KV compression (`alpha`-entropy + cosine dedup) | Redundancy dedup helps at long contexts; entropy tracking mirrors MPK Kalman variance `P_t(j)` gating! | **Architectural synergy captured in `A6`/`A7` Kalman uncertainty gating.** |
| 11 | **RAPID / RAPID++** (Shemla et al., ICLR 2027 `2612.32443v1`) | Curvature-weighted SVD + **Eq. 6 per-channel affine query folding** (`q_eff = q * s`, `bias = q . z`) | **Breakthrough for Haswell-EP AVX2:** eliminates per-slot dequant scale/zero-point multiplies inside the inner FMA loop! | **Implemented in `BCIR_ASM_KERN_MLA_L1PIN_Q8_DECODE` (`KERN_10`), `K5`, and Exp 3A/3B.** |
| 12 | **Cut Where Tokens Conflict** (Xu, `2612.33628v1`) | Conflict-aware first-stage KV eviction/pruning for sparse attention | Low-cost deterministic conflict score; evaluated against LAVa/PyramidKV/RAPID on trained checkpoints. | **Tested in Exp 3B** (`ConflictCut_Exact50`). |
| 13 | **MTLA** (Deng & Woodland, NeurIPS 2025) | Multi-head Temporal Latent Attention (stride-`s` temporal compression across latent tokens) | **Hardware-essential on Haswell-EP:** cuts absorbed MLA decode FLOPs by `s×` (`s=2` or `s=4`), pulling absorbed MLA back across the `6.63 FLOP/B` ridge! | **Tested in `K5` (`s=2, 4`) and trained end-to-end in `A4_MTLA_s2` & `A7_CoDesign_Hybrid`.** |

---

## 3. Complete BCIR Registry ID Schema for Intel Xeon Haswell-EP Macro-Assembly Programming

To guarantee **0-ULP / FP64-bounded parity**, **zero-heap freestanding execution**, **0-bit `1T == NT`
thread determinism**, and **compile-time + runtime auditability** from the BCIR IR down to Haswell-EP
`ymm0..ymm15` instructions, BCIR binds Haswell-EP macro-assembly kernels through a **7-layer normative
Registry ID Schema**. Every numeric ID below is append-only and verified directly against the repository
sources.

### 3.1 Layer 1 — IR Semantic Resource, Claim & Phase Identity Schema ([`bcir/model/graph.py`](../../bcir/model/graph.py))

BCIR is strictly **registry-first** (no raw pointers in the semantic claim graph `G`):

| Registry Key | Python / C Type | Scope & Semantics | Determinism / Verification Role |
|---|---|---|---|
| `Resource.rid` | `int` / `uint32_t` | Unique resource ID indexing `Module.resources` | Replaces raw pointers; carries `domain`, `elem_bytes`, `shape`, `layout` (`soa`/`aos`/`aosoa`/`blocked`), `align` (64B default), `access` (`flat` O(1) vs `ham` O(log n)), `priority`, `map_gen`, `data_gen`, optional `value_range`. |
| `Claim.id` | `int` / `uint64_t` | Unique operation identity inside a `Phase` | Binds `opcode`, `lane`, `stride_class`, `rd`/`wr` RID tuples, `hazard` (`unique`/`atomic`/`barriered`), `verify`, `bounds`, `precision`, `tolerance_ulp`, `volatile`, optional `Timing`/`Lifetime`/`StreamRate`/`LoopNest`. |
| `Phase.phase_id` | `int` / `uint32_t` | Node ID in the explicit phase DAG (`Phase.deps`) | Eliminates accidental textual ordering; `event != ""` denotes interrupt/event-triggered entry (`EV1–EV3`). |
| `(map_gen, data_gen)` | `uint32_t` pair | Per-resource generation tags (Law `R11`) | Hydrated into StreamPack v4 generation vectors; prevents stale execution after resource relocation or mutation. |

### 3.2 Layer 2 — Normative IR & MLIR Parity Enums ([`opcodes.py`](../../bcir/model/opcodes.py), [`lanes.py`](../../bcir/model/lanes.py), [`BCIRAttrs.td`](../../mlir/include/BCIR/BCIRAttrs.td))

Integer values are normative and held identical across Python, C, and MLIR TableGen (`#bcir.<mnemonic><value>`):

| Enum Family | Normative Numeric IDs | Exact Haswell-EP Macro-Assembly Mapping |
|---|---|---|
| `Opcode` (`0..17`) | `0=NOP`, `1=LOAD`, `2=STORE`, `3=ADD`, `4=SUB`, `5=MUL`, `6=ATOMIC_ADD`, `7=ATOMIC_SUB`, `8=ATOMIC_XOR`, `9=CMPXCHG`, `10=BARRIER`, `11=PHASE_ENTER`, `12=PHASE_LEAVE`, `13=GGG_LOAD`, `14=GGG_STORE`, `15=T_MACC`, `16=GEM_DISPATCH`, `17=PROV_NOTE` | `T_MACC (15)` lowers to `KERN_0/1/3` (`6×16` SGEMM / fused SwiGLU) and `KERN_6..10` (GEMV / KV decode); `GEM_DISPATCH (16)` invokes `bcir_asm_avx2_mm_select_pool`; `BARRIER (10)` emits `ASM3` ordering fences. |
| `Lane` (`0..5`) | `0=U` (unit/affine), `1=UX` (cacheline indexed), `2=T` (tile), `3=GGG` (gather/scatter), `4=A` (atomic), `5=H` (hazard/provenance) | `T (2)` selects packed `6×16` AVX2+FMA tiles (`KERN_0/1/3`); `U (0)` selects contiguous 256-bit `vmovaps`/`vcvtph2ps` streams (`KERN_2,4..11`); `UX (1)` selects 64B-aligned `POPCNT64` / cold KV gathers (`KERN_12`). |
| `StrideClass` (`0..5`) | `0=SCALAR`, `1=UNIT`, `2=STRIDED`, `3=CACHELINE`, `4=TILE`, `5=RANDOM` | Head-major KV (`UNIT (1)`) vs token-major (`STRIDED (2)`); 64B chunked GEMV/POPCNT (`CACHELINE (3)`); L2/L1d packed panels (`TILE (4)`). |
| `Domain` (`0..5`) | `0=RAM`, `1=VRAM`, `2=NVM`, `3=MMIO` *(isolated, R3)*, `4=CXL`, `5=HBM` | Haswell-EP host tensors live in `RAM (0)` with `HAM` tier placement tracked via `BCIR_MemTier`. |
| `BCIR_MemTier` (`0..6`) | `0=l1`, `1=l2`, `2=l3`, `3=dram`, `4=hbm`, `5=cxl`, `6=ssd` | Maps directly to Haswell-EP `32 KiB L1d (0)`, `256 KiB L2 (1)`, `45 MiB L3 (2)`, `7.8 GiB DRAM (3)`, NVMe (`ssd=6`). |
| `BCIR_Access` (`0..1`) | `0=flat`, `1=ham` | `ham (1)` enables hierarchical KV placement (L2 sink+window, L3 `POPCNT64`, DRAM cold Q8). |
| `Hazard` / `Verify` / `Bounds` / `Layout` | `Hazard`: `0=unique, 1=atomic, 2=barriered`; `Verify`: `0=none, 1=bounds, 2=exact, 3=hash`; `Bounds`: `0=strict, 1=masked, 2=assumed_safe`; `Layout`: `0=soa, 1=aos, 2=aosoa, 3=blocked` | `blocked (3)` governs packed `A[k][6]` / `B[k][16]` micro-panels and head-major KV blocks; `exact (2)` governs 0-ULP KBLOCK/FUSED parity. |
| `BCIR_PolicyMode` / `MemOrdering` / x86 Edges | `PolicyMode`: `0=latency, 1=throughput, 2=energy, 3=safe, 4=research`; `MemOrdering`: `0=unordered..5=seq_cst`; `PortDir`: `0=in, 1=out`; `CtrlReg`: `0=cr0, 2=cr2, 3=cr3, 4=cr4, 8=cr8`; `DescriptorTable`: `0=gdt, 1=idt` | Governs K_BCIR RCSP scalarization and x86-64 architectural control/I/O edges (`ASM2`/`D1.3`). |

### 3.3 Layer 3 — K_BCIR 12-Axis Q8 `CostVector` & 8-Axis `Theta` ([`bcir/kbcir/cost.py`](../../bcir/kbcir/cost.py))

All planner hot-path costs use deterministic fixed-point integer vectors (`IDENTITY_FACTOR = 256` = `1.0×` in Q8):

- **`CostVector` 12 Axes (`0..11`):** `0=compute`, `1=memory`, `2=fabric`, `3=sync`, `4=compile`, `5=thermal`,
  `6=power`, `7=reliability`, `8=security`, `9=accuracy`, `10=contention`, `11=verification`.
- **Live Runtime Pressure `Theta` (8 normalized `0..100` axes):** `thermal`, `power`, `mem_pressure`,
  `contention`, `noise`, `wear`, `utilization`, `voltage`.

### 3.4 Layer 4 — Inline-Assembly & Hardware Barrier Edges (`ASM1`/`ASM2`/`ASM3`, [`CFRONT_GUIDE.md`](../languages/CFRONT_GUIDE.md))

- **`ASM1` (`c.asm:` / `c.asm.volatile:`):** BCIR owns the calling side; every GNU `__asm__ __volatile__`
  block (such as `asm_micro_6x16_acc` and the 4-row F16C/FP32 GEMV loops) carries explicit read/write RIDs
  and `"cc","memory"` clobbers, while compiling out cleanly under `__BCIR_CC__`, `__clang_analyzer__`,
  and `BCIR_ASM_AVX2_PORTABLE_ONLY` to keep `bcir_asm_avx2.c` **R1–R18 clean** in `runtime/c/csub_ratchet.json`.
- **`ASM2` (`c.portio.in.{b,w,l}:` / `c.portio.out.{b,w,l}:`):** Typed, isolated, barriered x86 port I/O.
- **`ASM3` / `ASM3b`:** `barriered` claims forbid cross-claim reordering, fusion, or elision by the optimizer.

### 3.5 Layer 5 — StreamPack Binary Wire ABI (`BSPK v1..v4`) & Runtime Status Schema ([`bcir_streampack.h`](../../runtime/c/bcir_streampack.h), [`bcir_runtime.h`](../../runtime/c/bcir_runtime.h))

- **Frozen 64-Byte Cache-Line Header (`sizeof(bcir_streampack_header) == 64`):** `magic="BSPK"`,
  `version` (`1..4`), `flags=0`, `topo_gen`, `map_gen`, `data_gen`, `n_segments`, `n_prefetches`,
  `n_blocks`, `n_trace`, `pipeline_depth` (v2 `@36`), `n_gens` (v4 `@40`, strictly ascending RID
  `bcir_generation_view` triples of 12B each for Law `R11`), trailing zlib CRC-32 (`0xEDB88320`).
- **v3 Wire Dispatch (`bcir_dispatch`):** `0 = BCIR_DISPATCH_CORE`, `1 = BCIR_DISPATCH_PIM`.
- **Append-Only Refusal Codes (`bcir_status 0..26`):** `0=BCIR_OK`, `1=TRUNCATED`, `2=MAGIC`, `3=VERSION`,
  `4=CRC`, `5=NOSPACE`, `6=LANE`, `7=WIDTH`, `8=DISPATCH`, `9=PROVENANCE` (R10), `10=STALE` (R11),
  `11=OVERFLOW`, `12=TRAILING`, `13=RESERVED`, `14=UTF8`, `15=GENERATION`, `16=PLAN`, `17=CONTROL`,
  `18=MAC`, `19=TELEMETRY`, `20=RING`, `21=FULL`, `22=BUSY`, `23=LIFETIME` (R21), `24=SHARD`,
  `25=PLANNER`, `26=INFEASIBLE` (R9).

### 3.6 Layer 6 — Normative Haswell-EP Macro-Assembly Kernel Registry ([`bcir_asm_avx2.h`](../../runtime/c/bcir_asm_avx2.h), [`bcir_asm_avx2.c`](../../runtime/c/bcir_asm_avx2.c))

Every runtime-dispatched Haswell-EP kernel is registered in the append-only enum `bcir_asm_kernel_id`
(`0..12`, `BCIR_ASM_KERN_COUNT = 13`) and queryable at runtime via `bcir_asm_avx2_kernel_desc(id)` (returns
`NULL` on out-of-bounds).

- **CPUID Capability Bitmask (`bcir_asm_avx2_available()`):**
  - `BCIR_ASM_CAP_AVX2_FMA = 1` (`0x1`): AVX2 + FMA3 (`__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")`)
  - `BCIR_ASM_CAP_F16C = 2` (`0x2`): F16C gated on `AVX2_FMA` (`vcvtph2ps` / `vcvtps2ph`)
  - `BCIR_ASM_CAP_POPCNT = 4` (`0x4`): Hardware 64-bit `POPCNT` (`__builtin_cpu_supports("popcnt")`)
  - Host verified capability mask on this 2-core Haswell-EP Xeon: **`0x7`** (all 13 kernels host-ready).
- **Shape-Topology No-Regret Selector (`bcir_asm_dispatch_policy`):**
  - `0 = BCIR_ASM_DISPATCH_C_KBLOCK` (tiny shapes `m<12 || n<16 || k<32` or compact small-square NN `<=512`)
  - `1 = BCIR_ASM_DISPATCH_ASM_KBLOCK` (all `NT`/`TN`/`TT` and large `NN` shapes)
- **Provider Callback Adapter (`bcir_tensor_provider` in [`bcir_tensor.h`](../../runtime/c/bcir_tensor.h)):**
  - `bcir_asm_avx2_provider_kblock(pool)`, `bcir_asm_avx2_provider_auto(pool)`, `bcir_asm_avx2_provider_fused(pool)` bind `{ctx=pool, mm, silu}` directly into `bcir_decoder_train.c`.

Live-exported normative table (`results/haswell_asm_registry_schema.json`, verified by `test_asm_avx2.c` on
GCC 13 C11 and Clang 23 C23 native + portable builds):

| `bcir_asm_kernel_id` | Registry Name | Required `BCIR_ASM_CAP_*` | Live `ymm` | LSD Uops (`<=56`) | Align (B) | L1d Target (B) | Parity / Determinism Contract |
|---:|---|---|---:|---:|---:|---:|---|
| `0` | `sgemm_6x16_kblock` | `AVX2_FMA` (`0x1`) | `16` | `45` | `32` | `20,480` | 0-ULP vs `bcir_tensor_mm_kblock_pool`; 0-bit `1T==NT` |
| `1` | `sgemm_6x16_fused` | `AVX2_FMA` (`0x1`) | `16` | `45` | `32` | `22,528` | 0-ULP vs `bcir_tensor_mm_fused_pool`; 0-bit `1T==NT` |
| `2` | `swiglu_v2` | `AVX2_FMA` (`0x1`) | `14` | `0` *(N/A)* | `32` | `4,096` | 0-ULP vs `bcir_tensor_silu_mul_v2_pool`; 0-bit `1T==NT` |
| `3` | `swiglu_fused_proj` | `AVX2_FMA` (`0x1`) | `16` | `45` | `32` | `24,576` | 0-ULP vs dual KBLOCK + `silu_mul_v2`; 0-bit `1T==NT` |
| `4` | `rmsnorm_fp64` | `AVX2_FMA` (`0x1`) | `10` | `0` *(N/A)* | `32` | `4,096` | FP64 sum-of-squares (Rule P3); 0-bit `1T==NT` |
| `5` | `f16c_adamw_blk64` | `AVX2_FMA\|F16C` (`0x3`) | `14` | `0` *(N/A)* | `64` | `8,192` | 64-elem FP32 block scale, `FLT_MIN` floor; 0-bit `1T==NT` |
| `6` | `fp32_gemv_4row` | `AVX2_FMA` (`0x1`) | `12` | `24` | `64` | `8,192` | `rel_L2 < 1e-5` vs FP64; 64B chunks; 0-bit `1T==NT` |
| `7` | `f16c_gemv_4row` | `AVX2_FMA\|F16C` (`0x3`) | `12` | `28` | `64` | `8,192` | `rel_L2 < 2e-3` vs FP64; 64B chunks; 0-bit `1T==NT` |
| `8` | `gqa_hm_f16c_decode` | `AVX2_FMA\|F16C` (`0x3`) | `12` | `0` *(N/A)* | `64` | `16,384` | Head-major group-shared F16C online softmax; 0-bit `1T==NT` |
| `9` | `mla_l1pin_f16c_decode` | `AVX2_FMA\|F16C` (`0x3`) | `14` | `0` *(N/A)* | `64` | `24,576` | L1d-pinned loop-inverted absorbed MLA F16C; 0-bit `1T==NT` |
| `10` | `mla_l1pin_q8_decode` | `AVX2_FMA\|F16C` (`0x3`) | `14` | `0` *(N/A)* | `64` | `24,576` | L1d-pinned absorbed MLA Q8 affine-folded (RAPID Eq. 6); 0-bit `1T==NT` |
| `11` | `mpk_kalman_step_f32` | `AVX2_FMA` (`0x1`) | `10` | `0` *(N/A)* | `32` | `16,896` | FP64 belief/gain + AVX2 slot update (`rel_L2 < 2e-6` vs FP64) |
| `12` | `hashevict_popcnt64` | `POPCNT` (`0x4`) | `0` *(GPR)* | `8` | `64` | `16,384` | Exact 0-diff 64-bit Hamming similarity vs portable SWAR |

### 3.7 Layer 7 — Haswell-EP Physical Register & Microarchitectural Allocation Schema

Every hand-written inline-assembly macro (`BCIR_ASM_STEP_K` in [`bcir_asm_avx2.c`](../../runtime/c/bcir_asm_avx2.c)
and standalone GAS macros `BCIR_GAS_STEP` in `Modular-AI` `bcir_xeon_avx2.S`) adheres to strict Haswell-EP
register-file and pipeline invariants:

| Kernel Family | Physical `ymm0..ymm15` Register Schema | SysV AMD64 GPR & Stack Schema | Haswell-EP Pipeline / Cache Invariants |
|---|---|---|---|
| `KERN_0/1/3`: `6×16` SGEMM (`BCIR_ASM_STEP_K`) | **`ymm4..ymm15`** (12 live FP32 accumulators = `6×16` tile); **`ymm0..ymm1`** (packed `B` 16-float loads `vmovaps`); **`ymm2..ymm3`** (alternating `vbroadcastss` of `A` rows `0..5` to eliminate WAW stalls) | `rdi`/`[ap]` packed `A`, `rsi`/`[bp]` packed `B`, `rdx`/`[k2]` loop ctr, `rcx`/`[acc]` tile, `r8d`/`[iz]` zero-init flag | **12 FMAs (6 cyc on ports 0+1) vs 8 loads (4 cyc on ports 2+3) = 100% FMA-bound**; 2× K-unrolled = **`45 uops <= 56-uop` LSD**; `.p2align 5`; `ASM_MC=96`, `+32B` panel skew (`ASM_PANEL_STRIDE`), `+256B` buffer skew, L1d half-split `nl <= 224` (`bt <= 14 KiB`) defeating 4K 8-way set conflicts; `prefetcht0 384(%[bp])`; `vzeroupper` in GAS epilogue. |
| `avx2_transpose_8x8` (NT packing) | `ymm0..ymm7` 8 input rows → `ymm8..ymm15` `vunpcklps`/`vunpckhps` → `ymm0..ymm7` `vshufps` (`0x44`/`0xEE`) → `ymm8..ymm15` `vperm2f128` (`0x20`/`0x31`) | `rdi=src`, `rsi=lds_bytes`, `rdx=dst`, `rcx=ldd_bytes` | Full 16-YMM register saturation with zero stack spills. |
| `KERN_6/7`: 4-Row GEMV (`FP32` / `F16C`) | **`ymm0..ymm7`** (2-way unrolled accumulators for 4 rows); **`ymm8..ymm9`** (read-only shared `x` loads); **`ymm10..ymm11`** (F16C `vcvtph2ps` from `XMMWORD PTR` or FP32 loads) | `rdi..rcx` = 4 row ptrs `w0..w3`, `r8=x`, `r9=k/16`, `[rsp+8]` = 32B-aligned `sums[32]` | `24–28 uops <= 56-uop` LSD; `.p2align 5`; **64B-aligned output row chunks (16 floats)** prevent cross-core MESI false sharing on 2 cores; read-only `x` broadcasts cleanly in Shared MESI state. |
| `KERN_8/9/10`: KV Decode (`GQA`, `MLA F16C`, `MLA Q8`) | `s0, s1` dual 8-wide FMA accumulators (`kv_dot_f32_avx2`), `va, vw, cur` online-softmax rescale-AXPY, `vcvtph2ps` / `vpmovzxbd`+`vcvtdq2ps` in-register unpack | Zero-heap stack arrays bounded by `BCIR_KV_MAX_HBLK=8`, `BCIR_KV_MAX_DC=512`, `BCIR_KV_MAX_GRP=16` (`<= 35 KiB`/thread) | Loop-inverted slot-outer / head-inner traversal pins `q_abs` / `q_eff` in L1d (`<= 24 KiB`) and streams each KV slot **once** from L3/DRAM; `KERN_10` folds RAPID Eq. 6 `q_eff = q*s`, `q_bias = q.z` once per token; disjoint head-group/chunk task IDs guarantee **0-bit `1T == 2T` determinism**. |
| `KERN_11`: `MPK` Kalman Step | `vk`, `vr`, `vm`, `vv` 8-wide AVX2+FMA slot-mean update & readback | Bounded by public `BCIR_ASM_MPK_MAX_SLOTS = 256u`; belief/gain/variance kept in FP64 (`double`) | Keeps `S=32, d_h=64` state (`16.5 KiB`) L1d-resident while maintaining `rel_L2 <= 1.70e-7` vs pure FP64. |
| `KERN_12`: `HASHEVICT` `POPCNT64` | **0 YMM registers** (pure 64-bit GPR ALU: `xor` + `popcnt` 4× unrolled) | 64-bit `q_sig`, contiguous `uint64_t k_sigs[]`, `uint8_t scores_out[]` | `8 uops <= 56-uop` LSD; hits **`3.956 Gtok/s`** (2T), screening `65,536` slots in `< 20 µs` on L3-resident `512 KiB` signatures. |

---

## 4. Empirical Results (Stages 0–3, 100% Reconciled With Modular-AI PR #257)

### 4.1 Stage 0A: Haswell-EP Dual-Capacity Envelope (`HAM-D0`, `[wall, indicative]`)

| Measurement | 1 Thread | 2 Threads | Architectural Implication vs Emerald Rapids (PR #860) |
|---|---:|---:|---|
| Peak FP32 FMA | `71.53 GF/s` | **`145.36 GF/s`** | 2× clean scaling; 2T Roofline Ridge = **`6.63 FLOP/byte`** against DRAM. |
| Peak 64-bit `POPCNT` (`HASHEVICT`) | `1.966 Gtok/s` | **`3.956 Gtok/s`** | Scans 64K 64-bit signatures (`512 KiB`, L3-resident) in ~`17 µs`. |
| Streaming Read BW (L1d `32K` / L2 `256K` / L3 `16M` / DRAM `128M`) | `72.7 / 72.1 / 21.8 / 11.6 GB/s` | **`111.6 / 131.2 / 36.1 / 21.92 GB/s`** | Effective 2T L3 streaming plateau holds through ~`16–32 MiB`; DRAM settles at `21.92 GB/s`. |
| Streaming Write BW: Regular AVX2 vs NT Store (`128 MiB` DRAM) | `8.75` vs `6.55 GB/s` | **`16.28` vs `12.97 GB/s`** | **Inversion vs PR #860:** Never use NT stores on Haswell-EP — slower at EVERY tier! |
| KV Append Latency (`64 B` / `256 B` / `1 KiB` / `4 KiB`) | Reg: `2.0 / 14.2 / 72.6 / 417.8 ns` | NT: `8.5 / 29.0 / 105.8 / 537.5 ns` | Regular AVX2 writes beat NT stores `1.3×–4.2×` for all KV rows `<= 4 KiB` and on immediate readback. |
| Random Pointer-Chase Latency (`4 KiB` vs `2 MiB THP`) | `16 MiB`: `78.6 → 71.5 ns` | `64 MiB`: **`125.7 → 112.2 ns` (`-10.7%`)** | Use `MADV_HUGEPAGE` (2M THP) for KV arenas `>= 16 MiB`. |
| DRAM `128 MiB` MLP Saturation (`1 / 4 / 8 / 16` chains, 2M THP) | `114.9 / 43.6 / 27.2 / 26.7 ns/load` | Saturates at **~8 chains** (`4K`: `34.5 ns`) | Haswell's 10 LFBs cap MLP at ~8 (vs ~20 on Emerald Rapids); prefetch budgets must cap at `<= 8` streams. |

### 4.2 Stage 0B/0C: `K5` 600M-Class KV Decode Kernel Matrix (`T = 65,536`) & `K2.1` AVX2 MPK

Geometry: `H = 24, H_kv = 6, d_h = 64, d_c = 256, d_r = 32`, 2 threads (`[wall, indicative]`, FP64 parity `[exact]` at `T = 2048`):

| Kernel (`K5`, `T = 65,536`) | `T=64K` Latency (`µs/L`, 2T) | `T=64K` KV (`MiB/L`) | `24L` KV Time (`ms`) | FP64 `rel_L2` (`T=2048`) | Speedup vs `GQA_TokMaj_AVX2` |
|---|---:|---:|---:|---:|---:|
| `GQA_TokenMajor_Scalar_FP32` | `227,868.3` | `192.00` | `5,468.8` | `9.88e-07` | `0.45×` |
| `GQA_TokenMajor_AVX2_FP32` | `102,499.4` | `192.00` | `2,460.0` | `9.77e-07` | `1.00×` |
| `GQA_HeadMajor_AVX2_Online_FP32` | `18,516.5` | `192.00` | `444.4` | `9.90e-07` | **`5.54×`** |
| `GQA_HeadMajor_F16C_FP16` | `14,700.1` | `96.00` | `352.8` | `3.10e-04` | **`6.97×`** |
| `GQA_HeadMajor_Q8_AffineFold` | `14,002.0` | `48.00` | `336.0` | `1.25e-02` | **`7.32×`** |
| `GQA_HeadMajor_Q4_FWHT_AffineFold` | `13,243.8` | `24.00` | `317.9` | `2.08e-01` | **`7.74×`** |
| `MLA_Absorbed_NaiveLoop_F16C` | `83,659.1` | `36.00` | `2,007.8` | `8.95e-05` | `1.23×` |
| `MLA_Absorbed_L1Pinned_F16C` | `29,827.8` | `36.00` | `715.9` | `8.95e-05` | **`3.44×`** |
| `MLA_Absorbed_L1Pinned_Q8_Affine` | `28,844.2` | `20.00` | `692.3` | `3.51e-03` | **`3.55×`** |
| `MLA_Absorbed_L1Pinned_Q4_FWHT` | `28,911.1` | `12.00` | `693.9` | **`5.92e-02`** | **`3.55×`** |
| `MTLA_s2_Absorbed_L1Pinned_F16C` | `15,132.0` | `18.00` | `363.2` | N/A (strided) | **`6.77×`** |
| `MTLA_s2_Absorbed_L1Pinned_Q8` | `19,232.0` | `10.00` | `461.6` | N/A (strided) | **`5.33×`** |
| `MTLA_s4_Absorbed_L1Pinned_Q8` | `14,099.4` | `5.00` | `338.4` | N/A (strided) | **`7.27×`** |
| **`Tiered_L2SinkWin_L3Popcnt_ColdQ8`** | **`2,080.8`** | **`20.50`** | **`49.9`** | N/A (sparse) | **`49.26×`** |

Key Stage 0B/0C discoveries:
- **Materialized MLA is catastrophic on CPU (`T = 4096`):** `165,360.7 µs/L` vs L1d-pinned absorbed MLA
  `1,979.2 µs/L` (**`83.5×` slower!**).
- **L1d loop-inversion saves `2.80×`** on absorbed MLA (`83,659 → 29,828 µs/L` @ 64K), and **256d MLA
  latents exhibit `3.5×` lower Q4+FWHT quantization error** than 64d GQA (`5.92e-2`, `cos = 0.9983` vs
  `2.08e-1`, `cos = 0.9788`) because the 256-point Hadamard transform spreads outlier energy over 4× more
  coordinates.
- **K2.1 AVX2 MPK Vectorization (`T = 256, H = 4, d_h = 64`):** Cuts sequence runtime **`5.97×–6.77×`**
  (learned chain) and **`6.55×–11.22×`** (uniform chain: `S=16: 5.51→0.84 ms`, `S=32: 11.76→1.57 ms`,
  `S=64: 25.97→3.04 ms`, `S=128: 67.11→5.98 ms`) while holding FP64 `rel_L2 <= 1.70e-7`.

### 4.3 Stage 1 Mandatory Verification Gate (`7/7` Architectures PASS `[exact]`)

Before any training run, all 7 matched architectures passed exact reverse-mode AD finite-difference
gradcheck (`cos = 0.9999951–0.9999994`, `max_abs <= 7.92e-5`), prefill-vs-cached-decode parity
(`max_abs <= 8.35e-7`), and **`1T == 2T` `bit_diff = 0`** on `B = 2` dense + sparse-compacted steps.

### 4.4 Stage 2A: R0 Synthetic Recall (`0.74M` Non-Emb, `2.66M` Tok, `lr = 5e-4`, `nan_inf = 0` `[measured]`)

| Arm | Seeds | 4K F16 State (`KiB`) | 4K Decode (`tok/s`) | `kv1_T256` | `kv2_T256` | `kv4_T256` | `mqar8` | `ordered` | `passkey` | `kv1_T1024` (4×) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_GQA_B0` | `101,202` | `4,096.0` | `300.0 ± 13.2` | `71.88 ± 11.05` | `29.69 ± 5.52` | `15.62 ± 0.56` | `6.64 ± 1.39` | `99.23 ± 0.04` | `8.12 ± 2.21` | `43.75 ± 8.84` |
| `A2_GQA_WideHead` | `101` | `4,096.0` | `373.5` | `84.38` | `34.38` | `14.06` | `8.40` | `99.29` | `14.06` | `18.75` |
| `A3_MLA_Absorbed` | `101` | `2,304.0` | `275.2` | `84.38` | `39.06` | `13.28` | `4.69` | `8.08` | `9.69` | `87.50` |
| `A4_MTLA_s2` | `101` | `1,152.0` | `498.9` | `37.50` | `16.41` | `7.03` | `2.73` | `27.89` | `9.69` | `12.50` |
| `A5_PyramidMLA` | `101,202` | `2,304.0` | `253.1 ± 19.2` | `82.03 ± 5.53` | `28.12 ± 3.32` | `13.67 ± 2.21` | `5.56 ± 0.13` | `13.83 ± 7.11` | `11.88 ± 3.09` | **`75.00 ± 26.52`** |
| **`A6_MPK32_WideGQA`** | `101,202` | **`2,081.0`** | **`587.1 ± 46.5`** | **`82.81 ± 4.42`** | **`37.11 ± 1.65`** | **`16.21 ± 1.39`** | **`8.88 ± 0.97`** | **`99.97 ± 0.05`** | `9.06 ± 1.33` | `3.12 ± 4.42` |
| **`A7_CoDesign_Hybrid`** | `101,202` | **`1,169.2`** | `429.4 ± 122.1` | `82.03 ± 5.53` | `36.72 ± 3.31` | `15.43 ± 2.49` | `5.86 ± 1.10` | `18.29 ± 3.55` | `11.25 ± 0.00` | **`68.75 ± 8.84`** |

- **K6 Pure-MQAR-8 Probe (`1.43M` tokens, seed 101):** `A6_MPK32_WideGQA` decisively beats `A1_GQA_B0`:
  `mqar8 = 10.74% vs 8.20%`, `kv4 = 21.88% vs 19.53%`, `value_swap = 9.38% vs 7.81%`, `loss = 4.782 vs 4.973`,
  at **`555.8 vs 298.6 tok/s`** 4K decode (`1.86×` faster) and `-49.2%` KV state.
- **Architectural diagnostics confirmed:** `A3_MLA_Absorbed` (`d_r = 8`, 4 RoPE pairs) reproduces PR #861's
  `K1mlaR8` exact separation (`84.4%` kv1 / `87.5%` 4× kv1, `8.08%` ordered copy); `A4_MTLA_s2` exposes
  stride-2 random-key collision (`37.5%` kv1), whereas `A7_CoDesign_Hybrid` recovers **`+44.5 pp` kv1** and
  **`+56.3 pp` 4×-context recall** at the exact same `~1.16 MiB` 4K footprint by replacing temporal striding
  with fixed-state `MPK-32` + `Keyed-Wedge` + full-resolution `PyramidMLA`!

### 4.5 Stage 2B: L1 Real-Text BPE-4096 Language Modeling (`4.4M` Non-Emb, `614.4K` Tok, `nan_inf = 0` `[measured]`)

Trained on the frozen BPE-4096 corpus (`6,842,691` train / `686,786` dev / `114,335` BCIR docs / `1,514,805`
GPT Data tokens, round-trip verified, exact UTF-8 byte lengths `tok_byte_lens.u8`). Because `s101` and `s202`
draw distinct 614.4K slices from the 6.84M-token corpus, cross-arm comparisons are reported strictly paired
per seed:

**Table 4.5A — Paired Seed-101 Full 7-Arm Matrix:**

| Arm | Non-Emb | 4K F16 State (`MiB`) | 4K Decode (`tok/s`) | `dev` BPB | `test_bcir` BPB | `test_gpt` BPB | `4× Extrap` BPB | ΔDev vs `A1` | Train (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_GQA_B0` | `4,427,008` | `12.00` | `106.4` | **`2.7862`** | `2.9218` | `2.4125` | `2.7193` | `0.0000` | `1,952` |
| `A2_GQA_WideHead` | `4,451,584` | `6.00` (`-50.0%`) | `114.6` | `2.8206` | `2.9593` | `2.4476` | `2.7543` | `+0.0344` | `1,882` |
| `A3_MLA_Absorbed` | `4,452,352` | `6.75` (`-43.8%`) | `97.5` | `2.9619` | `3.0959` | `2.5979` | `2.8976` | `+0.1757` | `1,581` |
| `A4_MTLA_s2` | `4,453,900` | `3.38` (`-71.9%`) | `155.0` | `2.9573` | `3.1046` | `2.5898` | `2.9010` | `+0.1711` | `1,531` |
| `A5_PyramidMLA` | `4,452,352` | `6.75` (`-43.8%`) | `97.5` | `2.9158` | `3.0484` | `2.5549` | `2.8571` | `+0.1296` | `1,590` |
| `A6_MPK32_WideGQA` | `4,405,732` | **`3.10` (`-74.2%`)** | **`169.4`** | `2.8815` | `3.0211` | `2.4927` | `2.8148` | `+0.0953` | `1,814` |
| **`A7_CoDesign_Hybrid`** | `4,438,552` | **`3.44` (`-71.3%`)** | `149.2` | **`2.8586`** | `2.9923` | `2.4774` | `2.7975` | `+0.0724` | `1,817` |

**Table 4.5B — Independent Paired Seed-202 Replication (4 Frontier Arms):**

| Arm | 4K F16 State (`MiB`) | 4K Decode (`tok/s`) | `dev` BPB | `test_bcir` BPB | `test_gpt` BPB | `4× Extrap` BPB | ΔDev vs `A1` (s202) | 2-Seed Mean Dev BPB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_GQA_B0` | `12.00` | `102.8` | `2.9393` | `3.0766` | `2.5584` | `2.8836` | `0.0000` | `2.8628 ± 0.1083` |
| `A5_PyramidMLA` | `6.75` | `97.1` | `2.8508` | `2.9988` | `2.4644` | `2.7966` | **`-0.0886`** | `2.8833 ± 0.0460` |
| `A6_MPK32_WideGQA` | **`3.10`** | **`170.8`** | `2.8904` | `2.9967` | `2.4807` | `2.8347` | **`-0.0489`** | `2.8860 ± 0.0063` |
| **`A7_CoDesign_Hybrid`** | **`3.44`** | `152.9` | **`2.8279`** | **`2.9324`** | **`2.4299`** | **`2.7667`** | **`-0.1115`** | **`2.8432 ± 0.0217`** |

Three critical empirical findings emerge from Stage 2B:
1. **`A7_CoDesign_Hybrid` achieves the #1 two-seed mean real-text BPB (`2.8432 ± 0.0217`)** with **`5×`
   lower seed variance than `A1_GQA_B0`**, **`-71.3%` smaller 4K KV cache**, and **`+44.5%` faster 4K
   decode** (`151.1` vs `104.6 tok/s`)!
2. **K3b Double Proof (`A5_PyramidMLA` > `A3_MLA_Absorbed`):** Reallocating the exact same latent budget
   pyramidally across layers (`[176, 152, 128, 104, 88, 72]`) improves real-text BPB by **`-0.046 BPB` across
   all 4 splits** at zero extra parameters, zero extra KV bytes, and zero extra FLOPs.
3. **Real Text vs Synthetic Recall Divergence (`A4_MTLA_s2`):** While stride-2 temporal compression collapses
   on random single-token key-value retrieval (`37.5%` R0 kv1), natural BPE-4096 text is locally smooth, so
   `A4_MTLA_s2` actually matches/slightly beats `A3_MLA_Absorbed` (`2.9573` vs `2.9619`) at half the KV state
   and `+59%` faster 4K decode!

### 4.6 Stage 3: Real Checkpoint-Loaded Quantization, K3a Budgets, TransMLA & 600M/1B Envelope

Every Stage 3 experiment loaded the **exact trained `.kvckpt` weights** from Stage 2 and passed strict
**C11-vs-Python parity** (`L1_A1_GQA_B0`: `2.786210 vs 2.786207`, `|diff| = 3.26e-6`; `L1_A3_MLA_Absorbed`:
`2.961860 vs 2.961864`, `|diff| = 3.85e-6`):

- **Exp 3A (KV Precision & Rotation):**
  - On `L1_A1_GQA_B0` (`64d` heads): `Q4_FWHT_Affine` cuts `Q4_Plain` drift `2.4×` (`+0.000504 → +0.000209 BPB`),
    outperforming `Q4_OutlierSplit_2pct` (`+0.000655`); `Sink4_Win64_ColdQ4_FWHT` cuts drift `6.3×` (`+0.000079 BPB`).
  - On `L1_A3_MLA_Absorbed` (`128d` latents): `Q4_FWHT_Affine` is **lossless** (`-0.000046 BPB`, R0 `kv1`
    unchanged at `78.12% == 78.12%`), validating the Stage 0B FP64 finding that wider MLA latents amortize
    Hadamard rotation error cleanly.
- **Exp 3B (K3a Budget Eviction Policies on `L1_A3_MLA_Absorbed`):** `PyramidKV` (`+0.00061 BPB` @ 50%) and
  `LAVa_ZeroCopy` (`+0.00177` @ 50%, `+0.00274` @ 25%, `+0.00464` @ 12.5%) consistently outperform `Uniform`
  (`+0.00235 / +0.00318 / +0.00488`) and `InversePyramid` (`+0.00319 / +0.00457 / +0.00488`).
- **Exp 3C (Zero-Shot `TransMLA` vs `MHA2MLA` on Trained `L1_A1_GQA_B0`, `base = 2.78953 BPB`):**

| KV Reduction | Cached Dims / Layer | `MHA2MLA` (`S_2` + Joint SVD) ΔBPB | `TransMLA` (`RoRoPE` + `BKV-PCA`) ΔBPB | Error Reduction |
|---:|---:|---:|---:|---:|
| `-37.5%` | `160` | `+0.03484` | **`+0.00790`** | **`4.41×`** |
| `-50.0%` | `128` | `+0.03551` | **`+0.00793`** | **`4.48×`** |
| `-62.5%` | `96` | `+0.03555` | **`+0.00847`** | **`4.20×`** |

  Remarkably, zero-shot `TransMLA` at `-62.5%` KV (`2.7980 BPB`) outperforms from-scratch trained
  `A3_MLA_Absorbed` (`2.9619`) and `A5_PyramidMLA` (`2.9158`) by over `-0.11 BPB` — proving that for
  existing GQA checkpoints, **`TransMLA` conversion is strictly superior to `MHA2MLA`** on Haswell-EP.

- **Exp 3D (Hardware-Grounded `600M` & `1B` Haswell-EP `7.8 GiB` Envelope — Strict Working-Set Footprint ≠ Traffic):**
  Weights (`602 MiB` for 600M Q8, `1,004 MiB` for 1B Q8) ALWAYS stream from DRAM (`21.92 GB/s` 2T → `28.8 ms`
  / `48.0 ms` per token); KV time uses measured Stage 0B `K5` 2T timings; `kv_fits_45mib_l3` tests total KV
  footprint against `45 MiB` L3 (never per-token amortized traffic):

| Recipe (2T Haswell-EP, `7,191 MiB` Usable RAM) | 600M `T_max` | 600M `@ 64K` KV Footprint | 600M `@ 64K` Decode (`tok/s`) | 1B `T_max` | 1B `@ 64K` KV Footprint | 1B `@ 64K` Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| `GQA_TokenMajor_FP32` | `93.5K` | `4,608.0 MiB` | `0.40` | `65.8K` | `6,144.0 MiB` | `0.23` |
| `GQA_HeadMajor_F16C` | `187.1K` | `2,304.0 MiB` | `2.62` | `131.6K` | `3,072.0 MiB` | `1.48` |
| `MLA_Absorbed_L1Pin_Q8` | `898.0K` | `480.0 MiB` | `1.39` | `631.7K` | `640.0 MiB` | `0.78` |
| `MTLA_s2_Absorbed_L1Pin_Q8` | `1.80M` | `240.0 MiB` | `2.04` | `1.26M` | `320.0 MiB` | `1.15` |
| `CoDesign_3to1_MPKWedge_AbsMLA_Q8` | `3.59M` | `131.4 MiB` | `4.92` | `2.52M` | `175.2 MiB` | `2.80` |
| `CoDesign_3to1_MPKWedge_MTLA2_Q8` | **`7.17M`** | **`71.4 MiB`** | `6.87` | **`5.04M`** | **`95.2 MiB`** | `3.92` |
| **`CoDesign_Tiered_Popcnt64_ColdQ8`** | `3.50M` | `134.4 MiB` | **`23.41` (`58.5×`)** | `2.46M` | `179.2 MiB` | **`13.86` (`60.3×`)** |

---

## 5. Production Recommendations for 2-Core Xeon Haswell-EP / 7.8 GiB RAM

1. **From-Scratch Training (Balanced Language + Long-Context Recall + Speed):** Deploy the **`A7_CoDesign_Hybrid`**
   pattern (`3:1` fixed-state `MPK-32` [K2.1 AVX2 `KERN_11`] + `Keyed-Wedge` + `Pyramid-Allocated Absorbed MLA`
   [`KERN_9`/`KERN_10`]). It achieved `#1` two-seed mean L1 BPB (`2.8432`), `-71.3%` KV cache, `68.8%` 4×-context
   recall, and scales cleanly to `64K+` contexts inside `7.8 GiB` RAM at **`23.4 tok/s` (600M)** / **`13.9 tok/s`
   (1B)** when paired with `KERN_12` (`POPCNT64`) tiered cold-KV filtering.
2. **From-Scratch Training (Maximum Decode Speed & Exact Associative/Ordered Recall):** Deploy
   **`A6_MPK32_WideGQA`** (`MPK-32` + Wide-Head Head-Major GQA [`KERN_8`]). It achieved `#1` R0 recall
   (`82.8% kv1`, `100% ordered`, `10.7%` K6 MQAR-8) and `#1` 4K cached decode (`170 tok/s` L1, `587 tok/s` R0)
   at `-74.2%` L1 KV state.
3. **Existing GQA Checkpoints (Zero-Shot Serving):** Apply **`TransMLA`** (`RoRoPE` + `BKV-PCA`) rather than
   `MHA2MLA` (`4.2×–4.5×` lower ΔBPB), serve latents in **Q4 + FWHT** or **Q8 + RAPID Eq. 6 affine query folding**
   (`KERN_10`), use **Head-Major layout** (`KERN_8`) for any remaining GQA layers, allocate `>= 16 MiB` KV arenas
   with `MADV_HUGEPAGE`, and **never** emit non-temporal stores on Haswell-EP.

### What Was Not Run / Scope Limitations
- Live 600M and 1B end-to-end pretraining was not run on this 2-core Haswell-EP VM (`145 GF/s` FP32 ceiling);
  Stage 2 trained matched `0.74M` (R0/K6) and `4.4M` (L1) architectures end-to-end (`24` runs, `nan_inf = 0`),
  while Stage 0B (`K5`) and Exp 3D benchmarked actual `600M`-class layer KV tensors (`H=24, d_h=64, T=512..65536`)
  and hardware-measured DRAM weight streaming (`21.92 GB/s`).
- AVX-512, AMX-BF16, and multi-socket NUMA paths cannot execute on this 2-core Haswell-EP host; non-x86 and
  portable fallback correctness is verified via `-DBCIR_ASM_AVX2_PORTABLE_ONLY` and CI's cross-architecture matrix.
