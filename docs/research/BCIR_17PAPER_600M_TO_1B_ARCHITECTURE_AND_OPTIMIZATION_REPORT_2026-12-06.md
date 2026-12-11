# 17-Paper Architecture & Optimization Study (Audit-Corrected v2 — Exact Reverse-Mode AD, Matched 3-Seed 600M Shootout, Full-Model Serving, Real-Prefill MLA KV & `O_DIRECT` `BCIR-HAM`) (2026-12-06, Audit-Corrected 2026-12-07)

> Dated 2026-12-06; **audit-corrected 2026-12-07**, non-normative empirical architecture and
> optimization report.
> Evaluates **17 arXiv research papers** (`arXiv:2506.01049`, `2411.07501`, `2411.09944`,
> `2502.02737`, `2504.00927`, `2411.17800`, `2404.19737`, `2410.03943`, `2407.14679`,
> `2501.13074`, `2410.13166`, `2501.19399`, `2411.17525`, `2411.05007`, `2502.01804`,
> `2502.06049`, `2408.16737`) paired with BCIR's native C11/Python kernel library
> (`runtime/c/bcir_arch_ops.{h,c}`, `bcir/kbcir/arch_ops.py`) on a real **98.94 MiB
> (`28,599,630`-token, 640-document)** 4-domain corpus built from `Modular-AI/GPT Data` plus
> BCIR `docs/`/`training/`.
>
> ### Audit Correction & Retraction Notice (2026-12-07)
>
> BCIR PR #839 resolved its three in-tree code review findings in commit `c95d77a3` (`STAR`
> crossover, `HIGGS-DP` budget rounding, and depth-aware lowering); the native BCIR kernel
> library (`runtime/c/bcir_arch_ops.{h,c}`, `runtime/c/test_arch_ops.c`, `bcir/kbcir/arch_ops.py`,
> `bcir/tests/test_arch_ops.py`) remains valid and unchanged.
>
> However, the initial external study archive referenced by PR #839 (`Mecca-Research/Modular-AI`
> PR #236, commit `2012c888`) contained **nine verified methodological and code defects**:
> 1. **Broken backward pass on `GDN-2` and `MLA`:** `bcir_17p_core.c` used fixed-multiplier
>    surrogates (`0.35`, `0.25`, `0.50`) instead of exact reverse-mode VJPs for `GDN-2` and `MLA`,
>    while `LinOSS-IM` used exact BPTT — invalidating v1's Stage 1 and Stage 2 loss rankings.
> 2. **Partial finite-difference check:** v1 Stage 0 only checked embedding/head slices rather than
>    every mixer, FFN, residual, router, and MTP parameter group.
> 3. **Fresh untrained models in Stage 3:** v1 Stage 3 initialized fresh random models instead of
>    loading Stage 2 checkpoints.
> 4. **Simplified 2-projection serving surrogate, KL-derived PPL delta, and dummy MTP check:**
>    v1 `bcir_17p_serve.c` timed a 2-projection surrogate (`2×d×d` per layer) rather than the full
>    stateful L-layer model, derived `ppl_delta` from logit KL rather than held-out next-token
>    cross-entropy, and evaluated `mtp_exact_match` on deliberately matching dummy arrays.
> 5. **Synthetic 4K → 128K planted KV test with artificial salience boosting & unfair timing:**
>    v1's "100% needle recall at 128K" boosted eight planted slots by construction inside a
>    4,096-slot synthetic buffer (recording `5.80` relative L2 attention error on 1B), extrapolated
>    storage and timing to 128K, and omitted `Q·K` dot products from the NAMM timing loop.
> 6. **Warm Linux page cache reported as cold disk I/O:** v1's `BCIR-HAM` benchmark ran buffered
>    `pread()` immediately after writing a file, reporting OS page cache (`1.23–3.40 GB/s`) rather
>    than uncached disk reads.
> 7. **Incomplete `Minitron` transfer:** v1 dropped mixer, router, LM2, LAuReL, and MTP weights.
> 8. **Incomplete `Soup-of-Experts` isolation:** v1 failed to restore routed experts and optimizer
>    state between domain specialists.
> 9. **Teacher forward excluded from `distill_step` timing & tiny single-seed evals (4 windows).**
>
> **Formal Retraction:** All v1 empirical rankings, `800M`/`1.01B` loss tables, `Minitron`/`Soup`/
> `WC-vs-SE` comparative deltas, `115–120 tok/s` 2-projection decode numbers, KL-derived `ΔPPL`,
> "100% recall at 128K" synthetic KV figures, and page-cached HAM cold-disk rates published in PR
> #839 are **retracted**. All nine defects have been fixed in the study engine and re-executed
> live under a strictly validated, multi-seed 600M scope archived in `Mecca-Research/Modular-AI`
> ([PR #237](https://github.com/Mecca-Research/Modular-AI/pull/237), pinned commit
> `750a37a73be7109dd4f49469b2a3205c33a22dd9`, directory
> `BCIR Model Training/bcir-17papers-600m-to-1b-study/`, `22` SHA-256-verified artifacts in
> `MANIFEST.json`).
>
> Companion BCIR documents:
> - Oracle native-coverage inventory: [`../BCIR_ORACLE_INVENTORY.md`](../BCIR_ORACLE_INVENTORY.md)
> - Prior 600M comparative study & `BCIR-HAM` basis: [BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md](BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md)
> - Prior 400M floating-point & Pareto precision report: [BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md](BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md)
> - Interface phase roadmap and §4.3 codec claim discipline: [`../BCIR_INTERFACE_PHASE_ROADMAP.md`](../BCIR_INTERFACE_PHASE_ROADMAP.md)
> - GEM+ / `TMSAO` certificate ladder (`TMSAO-1..4`): [BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md](BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md)
> - Architecture & training roadmaps: [BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md](BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md), [BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md](BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md)

---

## 0. Executive Summary & Confirmed Hardware Scope

All validated v2 measurements ran on one isolated **2-vCPU x86-64 Intel Xeon Haswell-EP @
`2.30 GHz` (`KVM`)** with **`7.77 GiB` physical RAM**, **`L1d = 32 KiB`**, **`L2 = 256 KiB`**,
**`L3 = 45.0 MiB`**, and virtualized virtio storage (**`0.068–0.089 GB/s`** real uncached
`O_DIRECT` disk reads vs **`3.91–4.12 GB/s`** warm Linux page-cache `pread()`). Direct ISA
probing confirmed **`AVX2 = True`**, **`FMA = True`**, **`F16C = True`**, **`PCLMULQDQ = True`**
(`bcir_digest_probe() == 0x4`), and **`AVX-512 = False`**, **`AMX = False`**, no GPU, no native
ARM, and no bare-metal PMU counters. PCIe Gen4 NVMe throughput (`6.0 GB/s`) is separated as a
labelled analytical projection, and `TMSAO-3` remains unconditionally refused on KVM per Law G7.

### Validated v2 Headline Results (Matched 3-Seed `600M` Shootout & Checkpoint-Loaded Full-Model Serving)

| Model (`Seed 101/202/303`) | Total / Active (`k=2`) | 3-Seed Mean Val CE@128 (`12×128`) | 3-Seed Mean Extrap CE@384 (`4×384`) | Train tok/s (Peak RSS) | Full-Model `FP16 (F16C)` `B1 / B8` tok/s | Full-Model `HIGGS-4` MiB / `B8` tok/s | Real-Prefill KV `@ T=2,048` (`Dense → NAMM`) | `O_DIRECT` Cold HAM `B1 / B8` (`192 MiB` Cap) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M2_BCIR_Next_600M` | `621.60M / 225.24M` | `8.4863 ± 0.1126` (`PPL 4,868`) | `8.5656 ± 0.2023` | `3.02` (`2,009 MiB`) | `33.36 / 59.82` (`KL 0.00001`) | `364.4 MiB / 13.69` | `6.75 → 1.35 MiB` (`L2=0.062`, `1.71×` fair `Q·K`) | `1.93 / 3.68 tok/s` (`0.089 GB/s`) |
| `M3_BCIR_AoE_LinOSS_600M` | `620.08M / 248.54M` | `8.5565 ± 0.1396` (`PPL 5,234`) | `8.4958 ± 0.2060` | `2.98` (`1,971 MiB`) | **`34.36 / 71.33`** (`KL 0.00000`) | `425.9 MiB / 14.31` | `6.75 → 1.27 MiB` (`L2=0.056`, `1.99×` fair `Q·K`) | `0.95 / 2.05 tok/s` (`0.068 GB/s`) |

Five validated empirical takeaways (reporting negative and null results transparently):

1. **Fixing `GDN-2` and `MLA` reverse-mode AD flips the v1 proxy ranking and eliminates v1's claimed 600M `M3` accuracy win.** Verified by central finite differences across **361 / 361 parameter groups** (`min_cos = 0.9959..1.0000`), exact AD cuts proxy gradient norms from v1's `1,600–7,940` down to `3.09–4.41`. On `~14M` proxies (`16 × 128` held-out windows), **`GDN-2` (`7.6474`) beats pure `LinOSS-IM` (`7.7671`) by `-0.1197 CE`**. On the matched 3-seed `600M` shootout (`6` steps × `T=128`), paired `M3 − M2 = +0.0702 ± 0.0953` nats (`t(df=2) = +1.28`, **not statistically significant at `p < 0.05`**); `M2` is lower on 2/3 seeds at `T=128` while `M3` is lower on 2/3 seeds at `T=384` (`-0.0698` nats).
2. **Full-model stateful serving on verified Seed 101 checkpoints proves Haswell-EP's `F16C` roofline (`59.8 / 71.3 tok/s`) and `M3`'s `+19.2%` decode advantage.** With all 24 layers executed statefully (`FP32` self-check vs `bcir_17p_eval` max diff `<= 4.34e-05`), `FP16 (F16C)` reaches **`59.82 tok/s` (`M2`)** and **`71.33 tok/s` (`M3`)** at `B = 8` (`ΔCE <= +0.0003`, `100.0%` top-1 agreement) — **`4.4×–5.0×` faster** than 4-bit LUT `HIGGS-4` (`13.69 / 14.31 tok/s`) and **`12×–13×` faster** than scalar `UPER-Q4` (`4.94 / 5.50 tok/s`). Conversely, `M2` prefills `+25.6%–30.6%` faster (`16.66 → 15.68 tok/s` vs `M3` `13.26 → 12.01 tok/s` at `T = 128..512`).
3. **Real lossless `MTP-4` (`eq = 1`, verified with full state rollback) exposes the CPU verification break-even wall.** Real drafted continuations yield `1.00×` acceptance on `M2` (`12.58 tok/s` FP16) and **`2.00×` acceptance on `M3` (`25.90 tok/s` FP16)**. Even at `2.00×` acceptance, verifying `B = 4` draft tokens costs `~2.65×` a plain `B = 1` step on 2 Haswell cores, leaving `MTP-4` slower than plain `B = 1` (`34.36 tok/s`) until future heads exceed `~2.7×` acceptance.
4. **Real-prefill MLA KV eviction (`T = 256..2,048`, zero synthetic boosting, fair timed `Q·K`) achieves `-80%` KV bytes and `1.71×–1.99×` attention speedup, but untrained NAMM does NOT preserve cold passkeys.** At `T = 2,048`, `NAMM + ColdQ4` compresses MLA KV from `6.75 MiB → 1.35 MiB` (`M2`) / `1.27 MiB` (`M3`) with low real attention L2 error (`0.056–0.062`, vs v1's broken `5.80`) and `<= 0.004` nat suffix CE drift. Without artificial salience boosting, however, the fixed-weight NAMM MLP retains only **`0.0%–45.8%`** of cold-zone natural BPE passkey tokens (`PK_CE ≈ 9.89–10.10` for both dense and NAMM on 6-step checkpoints).
5. **Bypassing Linux page cache via `O_DIRECT` exposes a `46×–58×` storage bandwidth gap on KVM.** Real uncached disk reads measure **`0.089 GB/s` (`M2`) / `0.068 GB/s` (`M3`)** — throttling `192 MiB`-capped cold `BCIR-HAM` decode to **`1.93 / 3.68 tok/s`** (`M2`, `B=1/8`) and **`0.95 / 2.05 tok/s`** (`M3`, `B=1/8`), versus warm OS page-cache `pread()` (`4.12 / 3.91 GB/s`, `12.43 / 13.16 tok/s @ B=8`) and analytically projected PCIe Gen4 NVMe (`6.0 GB/s`, `12.64 / 13.61 tok/s @ B=8`).

---

## 1. Native BCIR Kernel Library (Landed in PR #839 — Verified & Unchanged)

The production C11 target runtime and Python conformance twins landed in PR #839 (with all three
PR #839 review fixes in commit `c95d77a3`) remain valid and tested by BCIR CI:

| Component | Path | What It Implements & Gates |
|---|---|---|
| C11 Kernel Header & Implementation | `runtime/c/bcir_arch_ops.h`, `runtime/c/bcir_arch_ops.c` | Zero-heap, `-ffp-contract=off` (via `runtime/manifest.json`), C-subset clean (`csub-ratchet`), AVX2-guarded C11 kernels for all 11 algorithmic primitives: `SSMax`, `LAuReL-RW+LR` (fwd+bwd), `LinOSS-IM` & `LinOSS-IMEX` (step/scan/bwd), `MTA` (2D causal score conv + head mix), `AoE` (low-rank norm self-selection), `LM2` (16-slot persistent memory step), `FWHT` + `HIGGS-4` 16-level Lloyd-Max quantize/matvec + fused `SVDQuant(r)` branch, `NAMM` STFT+MLP eviction scoring, `SGG` 1D K-means MDA grouping, `MTP-4` lossless greedy verification, and `Soup-of-Experts` linear bank blend. |
| C11 Unit & Parity Test + Section Gate | `runtime/c/test_arch_ops.c`, `tools/c/sections/arch_ops.sh` | Standalone C11 test binary registered in `runtime/manifest.json`, `runtime/c/MEMORY_CLASSIFICATION.txt`, `tools/c/check_runtime.sh`, `tools/c/analyze_hosted.sh`, `tools/c/check_memory_discipline.sh`, and CMake/CTest (`c-section-arch_ops`). |
| Python Reference Twin, `HIGGS-DP` & `STAR` Synthesis | `bcir/kbcir/arch_ops.py`, `bcir/tests/test_arch_ops.py` | Dependency-free reference twins differentially verified against `libbcir_arch_ops`, exact-quantum `allocate_higgs_bitwidths_dp`, `StarGenome` + `synthesize_star_pareto`, and depth-scaled `lower_arch_genome` emitting canonical verified BCIR StreamPacks. Tracked in [`../BCIR_ORACLE_INVENTORY.md`](../BCIR_ORACLE_INVENTORY.md). |

---

## 2. Corpus & Stage 0 Exhaustive Exact-AD Verification

Stage 0 (`stage0_corpus_and_verify.json`) builds **640 real Markdown documents (`98.94 MiB`
cleaned, `28,599,630` tokens)** encoded by a corpus-native `V = 8,192` byte-level BPE tokenizer
(SHA-256 `41739a06b6c34f5a...`) through BCIR's `runtime/c/bcir_bpe.c` (`4.34 MB/s`, `1.20M tok/s`):

| Domain | Source | Docs | Cleaned Size | Train Tokens | Val Tokens | Bytes / Tok | `BTKS` 512-tok Windows |
|---|---|---:|---:|---:|---:|---:|---:|
| `D0_bcir_ir_spec` | BCIR `docs/` + `training/` | 430 | `7.53 MiB` | `2,413,655` | `48,020` | `3.206` | `4,714` |
| `D1_gpt_ai_math_systems` | `Modular-AI/GPT Data` (AI/Math/CS) | 58 | `24.55 MiB` | `7,168,887` | `17,240` | `3.581` | `14,001` |
| `D2_gpt_science_strategy` | `Modular-AI/GPT Data` (Science/Strategy) | 135 | `56.88 MiB` | `15,695,892` | `400,230` | `3.703` | `30,656` |
| `D3_gpt_narrative_dialogue` | `Modular-AI/GPT Data` (Narrative) | 17 | `9.98 MiB` | `2,212,827` | `642,879` | `3.782` | `4,321` |
| **Total** | **4 Domains (`V = 8,192`)** | **640** | **`98.94 MiB`** | **`27,491,261`** | **`1,108,369`** | **`3.628`** | **`53,692`** |

Stage 0 verification gates (all `PASS` in `stage0_corpus_and_verify.json`):
- **ASN.1 `UPER-13` Token Packing & Hardware CRC-32**: exact round-trip across 256 chunks (`512 B → 416 B`, `-18.75%` 13-bit vs `uint16` packing ratio for `V = 8,192`, not a general cross-codec throughput claim per [`../BCIR_INTERFACE_PHASE_ROADMAP.md`](../BCIR_INTERFACE_PHASE_ROADMAP.md) §4.3); `PCLMULQDQ` CRC-32 active (`hw_digest_mask = 0x4`, `crc32 = 0x21e4df78`).
- **Clang 23.1.6 Sanitizer Gate (`ASan + LSan + UBSan`)**: **`PASS` (0 errors, 0 leaks)** exercising exact AD (`coer_cos = 0.999319`, `aoe_cos = 0.999899`), full-model stateful serving (`fp32_diff = 3.73e-07`), real lossless `MTP-4`, real-prefill KV, `O_DIRECT` HAM (`uncached = 0.08 GB/s`, `cached = 3.76 GB/s`), full `Minitron` transfer, full `Soup` base/optimizer reset, and teacher-inclusive `distill_step`.
- **Exhaustive Per-Group Central Finite-Difference AD (`361 / 361 Groups PASS`)**:
  - `tiny_allmix_coer_moe` (covers `GDN-2`, `LinOSS-IM`, `LinOSS-IMEX`, `MLA+RoPE+SSMax+MTA+LM2`, `LAuReL-1/2`, `Shared FFN`, `COER-MoE`, `MTP-4`, `embed/norm/head`): `89/89 PASS`, `min_cos = 0.998776`, `1T == 2T = 0` bit diffs, `OOC == RAM = 0` bit diffs.
  - `tiny_allmix_aoe`: `97/97 PASS`, `min_cos = 0.999639`, `1T == 2T = 0`, `OOC == RAM = 0`.
  - `proxy14m_hybrid_coer` (`d=256, L=8, V=8192`): `94/94 PASS`, `min_cos = 0.995861`.
  - `proxy14m_linoss_aoe` (`d=256, L=8, V=8192`): `81/81 PASS`, `min_cos = 0.998304`.
- **BCIR C++23 Hosted Solvers**: solved `M1/M2/M3` 600M specs in `0.06–0.24 ms` each (`M2`: exact arena `7.88 MiB` vs first-fit `12.60 MiB`, `-37.5%` scratch peak; `M3`: `9.06 MiB` vs `13.78 MiB`, `-34.2%`).

---

## 3. Stage 1: Controlled Exact-AD `~14M` Proxy Screen & Updated 17-Paper Verdicts

Fourteen controlled `~13.8M` proxy ablations (24 steps × `T = 128`, `3,072` tokens) evaluated on
**16 non-overlapping held-out `T = 128` windows (`2,048` tokens)** plus **4 `T = 384` extrapolation
windows (`1,536` tokens)** (`stage1_17paper_viability_and_star.json`):

| Run | Mechanism Tested (arXiv) | Val CE@128 | Δ vs P0 | Val CE@384 | 3× Drift | Top-1 | Train tok/s | Mean Grad Norm | Real MTP (`eq`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A3`** | + `MTA` 2D Conv + HeadMix (`2504.00927`) | **`7.6429`** | **`-0.0045`** | `7.8935` | `+0.2506` | `6.20%` | `185.3` | `3.34` | `1.00× (1)` |
| `P0` | Baseline GDN-2 + MLA + COER MoE | `7.6474` | `+0.0000` | `7.8840` | `+0.2366` | `5.91%` | `177.6` | `3.43` | `1.00× (1)` |
| `A6` | Hybrid GDN-2 + `LinOSS-IM` | `7.6517` | `+0.0043` | **`7.8588`** | `+0.2071` | `5.66%` | `195.6` | `4.41` | `1.00× (1)` |
| `A8` | + `LM2` 16-Slot MemBank (`2502.06049`) | `7.6531` | `+0.0057` | `7.8682` | `+0.2151` | `5.76%` | `185.1` | `3.26` | `1.00× (1)` |
| `A2` | + `SSMax` (`2501.19399`) | `7.6664` | `+0.0190` | `7.8609` | `+0.1945` | `5.86%` | `189.5` | `3.18` | `1.00× (1)` |
| `A9` | + `MTP-4` (`2404.19737`) | `7.6689` | `+0.0215` | `7.8783` | `+0.2094` | `5.91%` | `157.8` | `3.50` | `1.00× (1)` |
| `A11` | `SmolLM2` 2-Stage Curr (`2502.02737`) | `7.6732` | `+0.0258` | `7.8937` | `+0.2205` | `6.15%` | `173.8` | `4.01` | `1.00× (1)` |
| `A10` | + `SGG` K=3 MDA (`2506.01049`) | `7.6821` | `+0.0347` | `7.8781` | `+0.1960` | `5.71%` | `169.4` | `3.19` | `1.00× (1)` |
| `A7` | Router-Free `AoE` (`2501.13074`) | `7.6860` | `+0.0386` | `7.8979` | `+0.2119` | `5.27%` | **`211.9`** | **`3.09`** | `1.00× (1)` |
| `A1` | + `LAuReL-RW+LR` (`2411.07501`) | `7.6982` | `+0.0508` | `7.8672` | `+0.1689` | **`6.35%`** | `166.3` | `3.24` | `1.00× (1)` |
| `A5` | Pure `LinOSS-IMEX` 6L (`2410.03943`) | `7.7232` | `+0.0758` | `7.9219` | `+0.1986` | `4.98%` | `206.8` | `3.14` | `1.00× (1)` |
| `A4` | Pure `LinOSS-IM` 6L (`2410.03943`) | `7.7671` | `+0.1197` | `7.8906` | **`+0.1235`** | `5.27%` | `198.4` | `3.18` | `1.00× (1)` |
| `A12` | Combined `BCIR-Next` Stack | `7.8034` | `+0.1560` | `8.0002` | `+0.1968` | `5.76%` | `129.6` | `3.54` | `1.00× (1)` |
| `A13` | Combined `AoE` + `LinOSS-IM` Stack | `7.8212` | `+0.1738` | `8.0301` | `+0.2089` | `5.08%` | `137.8` | `3.44` | `1.00× (1)` |

### Audit-Corrected 17-Paper Verdict Table

| # | arXiv ID | Paper / Technique | v2 Verdict | Validated Quantitative Basis |
|---:|---|---|---|---|
| 1 | `2506.01049` | `SGG` (Statistical Gradient Grouping) | **CONDITIONAL (Stability)** | Clean exact-AD norms are already `3.19` vs `3.43`; `SGG` cuts 3× drift (`+0.196` vs `+0.237`) at `+0.035 CE` short-horizon cost; worth enabling only on deep/unstable runs. |
| 2 | `2411.07501` | `LAuReL-RW+LR` (`r=4`) | **CONDITIONAL (Longer Runs)** | Highest proxy Top-1 (`6.35%`) and lower `CE@384` (`7.8672`), but `+0.0508 CE@128` over 24 steps; requires longer pretraining to amortize low-rank residual adaptation. |
| 3 | `2411.09944` | `SlimLM` | **ADOPT (Sizing)** | Grounds the validated `620M` (`<= 2.01 GiB` OOC train RSS / `1.14–1.17 GiB` FP16 serving) edge envelope. |
| 4 | `2502.02737` | `SmolLM2` 2-Stage Curriculum | **CONDITIONAL (Domain Focus)** | Improved `D0` BCIR IR CE to `7.5046` (best of all 14 runs, `-0.0603` vs `P0`) at `+0.0258` macro trade-off on 24 steps. |
| 5 | `2504.00927` | `MTA` (2D Causal Conv + Head Mix) | **ADOPT** | Only single mechanism beating exact-AD `P0` at `T=128` (`7.6429`, `-0.0045 CE`, `6.20%` Top-1, `+4.3%` faster train) with exact incremental serving parity (`<= 4.3e-5`). |
| 6 | `2411.17800` | `STAR` Evolutionary Synthesis | **ADOPT (Native BCIR)** | Native Pareto search with fixed crossover/depth scaling lowers top genomes to verified 979 B BCIR StreamPacks (`108c9459ba88...`). |
| 7 | `2404.19737` | `MTP-4` (Multi-Token Prediction) | **DEFER (Throughput Break-Even)** | Exact lossless rollback verified (`eq = 1`, `M3` reached `2.00×` accept), but `B=4` verification requires `>~2.7×` accept on 2-core CPU to beat plain `B=1` (`25.9` vs `34.4 tok/s`). |
| 8 | `2410.03943` | `LinOSS-IM` / `LinOSS-IMEX` | **ADOPT IN HYBRID (`A6`)** | Under exact AD, `GDN-2` (`7.6474`) beats pure `LinOSS-IM` (`7.7671`), but hybrid `GDN-2 + LinOSS-IM` (`A6`) matches `P0` (`7.6517`), wins `CE@384` (`7.8588`), and trains `+10.1%` faster (`195.6 tok/s`). |
| 9 | `2407.14679` | `Minitron` Prune + KL KD | **FIXED IN CODE / UNBENCHMARKED AT 1B** | Full mixer/router/LM2/LAuReL/MTP weight transfer and teacher-inclusive `distill_step` timing are implemented and ASan-verified; PR #236's `1.01B → 600M` comparative result is retracted pending an exact-AD run. |
| 10 | `2501.13074` | `AoE` (Autonomy-of-Experts) | **ADOPT (Decode Throughput)** | Fastest proxy train (`211.9 tok/s`, `+19.3%`) and **`+19.2%` faster full-model `600M` FP16 decode (`71.33` vs `59.82 tok/s`)**; 3-seed `600M` accuracy delta vs `M2` is statistically non-significant (`t = +1.28`). |
| 11 | `2410.13166` | `NAMM` (STFT + MLP KV Eviction) | **CONDITIONAL (Needs Trained MLP)** | Cuts real-prefill `T=2,048` MLA KV `-80.0% / -81.2%` with `0.056–0.062` L2 error, `<= 0.004` suffix ΔCE, and `1.71×–1.99×` fair `Q·K` speedup, but untrained weights retain only `0–45.8%` of cold passkeys. |
| 12 | `2501.19399` | `SSMax` (Scalable-Softmax) | **ADOPT (Extrapolation)** | Cuts 3× extrapolation drift (`+0.1945` vs `+0.2366`, `CE@384 = 7.8609`) at zero extra parameters and `+6.7%` train speed (`189.5 tok/s`). |
| 13 | `2411.17525` | `HIGGS-4` & `HIGGS-DP` | **ADOPT (Cold Storage)** | Compresses `600M` to `364–435 MiB` (`4.92–5.88 bpw`), runs `2.6×–2.8×` faster than `UPER-Q4`, and on `M3` cuts KL `6.0×–6.5×` (`0.00036–0.00039` vs `0.00233`, `90.6%–92.6%` top-1 agree). |
| 14 | `2411.05007` | `SVDQuant(r=16)` + `HIGGS-4` | **ADOPT (Outlier Layers)** | Cuts full-model `M2` KL `2.25×` vs pure `HIGGS-4` (`0.00381 → 0.00169`) at `+18.6%` footprint (`432 MiB`) and `-16%` `B=8` throughput (`11.50` vs `13.69 tok/s`). |
| 15 | `2502.01804` | `Soup-of-Experts` | **FIXED IN CODE / UNBENCHMARKED AT 800M** | Full base/routed-expert/optimizer reset fixed and ASan-verified; PR #236's `M4-800M` `-0.4057 CE` claim is retracted pending an exact-AD multi-domain run. |
| 16 | `2502.06049` | `LM2` Persistent Memory Bank | **ADOPT (Low-Cost Memory)** | Within `+0.0057 CE@128` of `P0`, lowers `CE@384` (`7.8682`), and fits in `20 KiB/layer` L2-resident state. |
| 17 | `2408.16737` | `Smaller-Weaker-Yet-Better` (`WC` vs `SE`) | **UNBENCHMARKED IN v2** | PR #236's `600M vs 1.01B` sampling comparison is retracted along with the broken-AD `1.01B` checkpoint. |

---

## 4. Stage 2: Validated Matched 3-Seed `600M` Shootout (`stage2_600m_to_1b_training_accuracy.json`)

Both `M2_BCIR_Next_600M` (`621.60M` total / `225.24M` active `k=2`) and `M3_BCIR_AoE_LinOSS_600M`
(`620.08M` total / `248.54M` active `k=2`) were trained across **3 matched seeds (`101, 202, 303`)**,
`6` steps × `T = 128` (`768` tok/seed, µP LR `1.0e-3`, layer-streamed OOC `AdaBF16 + SGG`), and
evaluated on **12 non-overlapping held-out `T = 128` windows (`1,536` tok/seed)** + **4 `T = 384`
extrapolation windows (`1,536` tok/seed)** after checkpoint save/reload verification:

| Model | Seed | `D0` IR | `D1` AI/Math | `D2` Sci/Strat | `D3` Narr | Val CE@128 (`PPL`) | Extrap CE@384 | Top-1 / Top-5 | Real MTP (`eq`) | Train tok/s (RSS) | Reload Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M2_Next_600M` | `101` | `8.2514` | `8.3532` | `8.4234` | `8.4120` | **`8.3600`** (`4,273`) | `8.3851` | `2.08% / 5.79%` | `1.00× (1)` | `3.04` (`2,009 MiB`) | `0.00e+00` |
| `M2_Next_600M` | `202` | `8.4604` | `8.5954` | `8.7136` | `8.3215` | **`8.5227`** (`5,028`) | **`8.5275`** | `3.19% / 9.18%` | `1.00× (1)` | `2.90` (`2,009 MiB`) | `3.00e-08` |
| `M2_Next_600M` | `303` | `8.4497` | `8.6004` | `8.6094` | `8.6446` | `8.5761` (`5,303`) | `8.7842` | `0.91% / 6.84%` | `1.00× (1)` | `3.13` (`2,009 MiB`) | `4.00e-08` |
| **`M2_Next_600M`** | **Mean ± Std** | — | — | — | — | **`8.4863 ± 0.1126`** | `8.5656 ± 0.2023` | **`2.06% / 7.27%`** | `1.00×` | **`3.02 ± 0.12`** | **Retained `s101`** |
| `M3_AoE_600M` | `101` | `8.2317` | `8.4080` | `8.6237` | `8.3989` | `8.4156` (`4,517`) | **`8.2612`** | `2.41% / 8.20%` | **`2.00× (1)`** | `2.85` (`1,971 MiB`) | `5.00e-08` |
| `M3_AoE_600M` | `202` | `8.6786` | `8.7362` | `8.7483` | `8.6159` | `8.6947` (`5,971`) | `8.5787` | `0.26% / 3.52%` | `1.00× (1)` | `2.94` (`1,971 MiB`) | `5.00e-08` |
| `M3_AoE_600M` | `303` | `8.4087` | `8.5553` | `8.4686` | `8.8038` | **`8.5591`** (`5,214`) | **`8.6475`** | `0.52% / 4.23%` | `1.00× (1)` | `3.14` (`1,970 MiB`) | `4.00e-08` |
| **`M3_AoE_600M`** | **Mean ± Std** | — | — | — | — | `8.5565 ± 0.1396` | **`8.4958 ± 0.2060`** | `1.06% / 5.32%` | `1.00–2.00×` | `2.98 ± 0.15` | **Retained `s101`** |

- **Paired Comparison (`M3 − M2`, `df = 2`)**: `ΔCE@128 = +0.0702 ± 0.0953` (`t = +1.28`, **not statistically significant at `p < 0.05`**); `ΔCE@384 = -0.0698` (`M3` lower on Seeds 101 and 303). Note `M3` Seed 202 experienced a transient training spike on steps 3–4 (`10.31 → 10.38`) before recovering to `9.00` by step 6, illustrating why single-seed comparisons were unreliable.
- **Verified Checkpoints Passed to Stage 3**:
  - `M2_BCIR_Next_600M_seed101.bin` (`1,580,640,896 B`, SHA-256 `3449b9f51367a86c...`, reloaded `ValCE12 = 8.35999`, diff vs Stage 2 `3.53e-06`).
  - `M3_BCIR_AoE_LinOSS_600M_seed101.bin` (`1,573,758,080 B`, SHA-256 `4ce4a842fecaeef1...`, reloaded `ValCE12 = 8.41557`, diff vs Stage 2 `2.72e-07`).

---

## 5. Stage 3: Checkpoint-Loaded Full-Model Serving, Real-Prefill KV & `O_DIRECT` `BCIR-HAM` (`stage3_throughput_quant_kv_ham.json`)

### 5.1 Full-Model Quantization Fidelity & Batched Decode (`4×64 = 256` Real Held-Out Targets)

| Model | Mode | Packed MiB (`bpw`) | `B=1` tok/s | `MTP-4` (`acc, eq`) | `B=4` tok/s | `B=8` tok/s | Measured `ΔCE` | Measured `ΔPPL` | Top-1 Agree | KL vs FP32 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `M2_Next_600M` | `FP32` *(diff `4.34e-5`)* | `2,335.4` (`31.52`) | `22.49` | `8.02` (`1.00×, 1`) | `34.80` | `38.54` | `+0.0000` | `+0.0` | `100.0%` | `0.00000` |
| `M2_Next_600M` | **`FP16 (F16C)`** | **`1,168.7`** (`15.77`) | **`33.36`** | `12.58` (`1.00×, 1`) | **`51.94`** | **`59.82`** | **`+0.0003`** | **`+1.1`** | **`100.0%`** | **`0.00001`** |
| `M2_Next_600M` | `BCIRQ8 (g=32)` | `679.1` (`9.16`) | `7.96` | `2.07` (`1.00×, 1`) | `7.89` | `8.53` | `-0.0005` | `-2.1` | `97.7%` | `0.00006` |
| `M2_Next_600M` | `UPER-Q4` | `399.4` (`5.39`) | `4.71` | `1.22` (`1.00×, 1`) | `4.81` | `4.94` | `-0.0033` | `-14.7` | `84.0%` | `0.00124` |
| `M2_Next_600M` | `HIGGS-4` | **`364.4`** (`4.92`) | `12.46` | `3.27` (`1.00×, 1`) | `13.16` | **`13.69`** | `-0.0121` | `-53.0` | `86.3%` | `0.00381` |
| `M2_Next_600M` | `SVDQuant(r=16)+H4` | `432.4` (`5.83`) | `11.86` | `2.79` (`1.00×, 1`) | `11.76` | `11.50` | `+0.0042` | `+18.5` | `83.2%` | **`0.00169`** |
| `M2_Next_600M` | `HIGGS-DP Mixed` | `373.7` (`5.04`) | `11.25` | `3.14` (`1.00×, 1`) | `12.82` | `12.73` | `-0.0060` | `-26.6` | **`87.1%`** | `0.00370` |
| `M3_AoE_600M` | `FP32` *(diff `4.29e-6`)* | `2,281.6` (`30.87`) | `21.81` | `16.06` (`2.00×, 1`) | `22.47` | `46.44` | `-0.0000` | `-0.0` | `100.0%` | `0.00000` |
| `M3_AoE_600M` | **`FP16 (F16C)`** | **`1,141.9`** (`15.45`) | **`34.36`** | **`25.90` (`2.00×, 1`)** | **`62.28`** | **`71.33`** | **`+0.0001`** | **`+0.3`** | **`100.0%`** | **`0.00000`** |
| `M3_AoE_600M` | `BCIRQ8 (g=32)` | `684.2` (`9.26`) | `7.80` | `4.05` (`2.00×, 1`) | `9.31` | `9.55` | `+0.0001` | `+0.3` | `99.6%` | `0.00000` |
| `M3_AoE_600M` | `UPER-Q4` | `422.3` (`5.71`) | `5.21` | `2.37` (`2.00×, 1`) | `5.18` | `5.50` | `-0.0046` | `-20.7` | `86.7%` | `0.00233` |
| `M3_AoE_600M` | `HIGGS-4` | **`425.9`** (`5.76`) | `12.87` | `5.87` (`2.00×, 1`) | `14.11` | **`14.31`** | `+0.0011` | `+5.2` | `90.6%` | `0.00039` |
| `M3_AoE_600M` | `SVDQuant(r=16)+H4` | `479.3` (`6.48`) | `12.18` | `5.53` (`2.00×, 1`) | `12.78` | `13.02` | `-0.0012` | `-5.6` | `91.8%` | `0.00039` |
| `M3_AoE_600M` | `HIGGS-DP Mixed` | `434.7` (`5.88`) | `12.44` | `5.30` (`2.00×, 1`) | `13.44` | `13.21` | `-0.0017` | `-7.6` | **`92.6%`** | **`0.00036`** |

Full-model prefill scaling (`T = 128 / 256 / 512`):
- `M2_BCIR_Next_600M`: **`16.66 / 16.61 / 15.68 tok/s`** (`7.68 / 15.42 / 32.65 s` TTFT)
- `M3_BCIR_AoE_LinOSS_600M`: `13.26 / 13.11 / 12.01 tok/s` (`9.66 / 19.53 / 42.63 s` TTFT)

*(Note: on 6-step high-entropy checkpoints where `ValCE ≈ 8.4`, small random 4-bit logit perturbations produce signed `ΔCE` noise of `±0.012` nats around zero — which is why reporting true held-out `ΔCE/ΔPPL`, top-1 agreement, and logit KL together is strictly superior to deriving `ΔPPL` from KL.)*

### 5.2 Real-Prefill MLA KV Eviction & Natural Unboosted BPE Passkey Recall (Exact `T = 256..2,048`)

| Model | Exact `T` | Dense FP16 KV | Sink+Win ColdQ4 | NAMM+ColdQ4 (`Evict %`) | MLA Rel L2 (`SQ4 / NAMM`) | Held-Out Suffix CE (`D / SQ4 / NAMM`) | Unboosted Passkey Keep % | Passkey CE (`D / NAMM`) | Fair Timed `Q·K` Attn (`D → N`) |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| `M2_Next_600M` | `256` | `0.84 MiB` | `0.44 MiB` | `0.39 MiB` (`28.5%`) | `0.020 / 0.053` | `8.365 / 8.365 / 8.363` | `45.8%` | `9.887 / 9.885` | `2.57 → 1.81 ms` (`1.42×`) |
| `M2_Next_600M` | `512` | `1.69 MiB` | `0.68 MiB` | `0.54 MiB` (`33.9%`) | `0.023 / 0.058` | `8.371 / 8.371 / 8.372` | `33.3%` | `9.896 / 9.895` | `5.83 → 3.86 ms` (`1.51×`) |
| `M2_Next_600M` | `1,024` | `3.38 MiB` | `1.11 MiB` | `0.82 MiB` (`34.7%`) | `0.025 / 0.060` | `8.521 / 8.522 / 8.525` | `0.0%` | `9.889 / 9.887` | `15.14 → 8.70 ms` (`1.74×`) |
| `M2_Next_600M` | **`2,048`** | **`6.75 MiB`** | `1.98 MiB` | **`1.35 MiB`** (`36.9%`) | **`0.026 / 0.062`** | **`8.200 / 8.199 / 8.199`** | **`20.8%`** | `9.894 / 9.891` | **`36.74 → 21.53 ms` (`1.71×`)** |
| `M3_AoE_600M` | `256` | `0.84 MiB` | `0.44 MiB` | `0.38 MiB` (`32.4%`) | `0.022 / 0.045` | `8.360 / 8.360 / 8.356` | `37.5%` | `10.081 / 10.079` | `2.66 → 1.76 ms` (`1.52×`) |
| `M3_AoE_600M` | `512` | `1.69 MiB` | `0.68 MiB` | `0.53 MiB` (`37.4%`) | `0.024 / 0.048` | `7.681 / 7.682 / 7.678` | `12.5%` | `10.081 / 10.077` | `5.82 → 4.05 ms` (`1.44×`) |
| `M3_AoE_600M` | `1,024` | `3.38 MiB` | `1.11 MiB` | `0.77 MiB` (`40.3%`) | `0.027 / 0.056` | `8.173 / 8.174 / 8.172` | `4.2%` | `10.078 / 10.075` | `18.20 → 9.17 ms` (`1.99×`) |
| `M3_AoE_600M` | **`2,048`** | **`6.75 MiB`** | `1.98 MiB` | **`1.27 MiB`** (`41.4%`) | **`0.027 / 0.056`** | **`8.154 / 8.154 / 8.152`** | **`8.3%`** | `10.097 / 10.092` | **`41.64 → 20.89 ms` (`1.99×`)** |

### 5.3 Honest `O_DIRECT` Uncached vs Warm Page-Cache 3-Tier `BCIR-HAM` (`192 MiB` RAM Cap, Law G7 Compliant)

| Model | `HIGGS-4` Bundle | Resident RAM Cap (`Hit %`) | `io_mode` | **Uncached Cold Disk** | Warm Page-Cache `pread` | **Cold `O_DIRECT` `B1 / B4 / B8`** | Warm Cache `B8` | Modelled Gen4 NVMe (`6.0 GB/s`) `B8` | Byte Parity / `TMSAO-3` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `M2_Next_600M` | `364.4 MiB` | `192.0 MiB` (`56.2%`) | `O_DIRECT` | **`0.089 GB/s`** | `4.12 GB/s` (`46.3×`) | **`1.93 / 2.95 / 3.68 tok/s`** | `12.43 tok/s` | `12.64 tok/s` | `0-diff` / `REFUSED (G7)` |
| `M3_AoE_600M` | `425.9 MiB` | `192.0 MiB` (`46.5%`) | `O_DIRECT` | **`0.068 GB/s`** | `3.91 GB/s` (`57.8×`) | **`0.95 / 1.58 / 2.05 tok/s`** | `13.16 tok/s` | `13.61 tok/s` | `0-diff` / `REFUSED (G7)` |

---

## 6. Revised Engineering Recommendations & Next Kernel Sprint

Grounded strictly in the validated v2 measurements (with zero reliance on retracted v1 claims):

1. **Recommended 600M Architecture Split (`M2` Prefill/Hybrid vs `M3` Decode):**
   - For **prefill-heavy or balanced workloads** on 2-core Haswell-EP: keep the lean **`GDN-2 + LinOSS-IM + MLA (+SSMax +MTA +LM2)`** hybrid (`M2` / `A6`), which matched exact-AD `GDN-2` accuracy, achieved the best proxy 3× extrapolation (`7.8588`), and prefilled `+25.6%–30.6%` faster (`16.7 → 15.7 tok/s`) than `M3`.
   - For **decode-latency-critical edge serving**: **`AoE + LinOSS-IM` (`M3`)** delivers **`71.33 tok/s @ B=8`** in `FP16 (F16C)` (`+19.2%` over `M2`'s `59.82 tok/s`) and `6.0×` lower 4-bit `HIGGS-4` KL (`0.00039` vs `0.00233` `UPER-Q4`), with statistically indistinguishable 6-step accuracy (`t = +1.28`, n.s.).
2. **Prioritized Next Engineering Targets:**
   - **Hot-Tile `HIGGS-4 → FP16` L3 Pre-Unpack Bridge for AVX2-Only CPUs:** `HIGGS-4`/`HIGGS-DP` cuts 600M storage `3.1×` (`1,142–1,169 MiB → 364–435 MiB`), while `FP16 (F16C)` decodes `4.4×–5.0×` faster (`59.8–71.3` vs `13.7–14.3 tok/s`). Unpacking active hot expert tiles into a `<= 24 MiB` L3 `FP16` slab on miss amortizes dequantization across `B = 4..8` without requiring AVX-512 VNNI.
   - **Batched `B = 8` `AVX2` `HIGGS-4` LUT Micro-Kernel & Long-Trained `MTP-4` / `NAMM` Qualification:** Vectorizing `bcir_arch_higgs4_matvec` over `B = 8` simultaneous activation vectors removes the flat `B=1 → B=8` 4-bit ceiling (`12.9 → 14.3 tok/s`), while longer multi-epoch pretraining is required before qualifying (a) `MTP-4` past its `~2.7×` CPU throughput break-even, (b) learned `NAMM` eviction weights for genuine cold-passkey retention, and (c) exact-AD `Minitron` / `Soup-of-Experts` / `800M–1B` scaling claims.
   - **Real Bare-Metal PCIe Gen4 NVMe `BCIR-HAM` Qualification:** Virtualized KVM `O_DIRECT` throughput (`0.068–0.089 GB/s`) confirms the storage bandwidth wall; cold-tier `BCIR-HAM` streaming (`12.6–13.6 tok/s @ B=8` projected) must be qualified on bare-metal PCIe Gen4 NVMe hardware where `TMSAO-3` is legally permitted.
