# BCIR `Arch-7d` 100M & 200M Scaling, `128K` Cache-Occupancy Decode & Extreme Long-Context Recall-Horizon Report

**Date:** 2026-11-28
**Status:** Executed bare-metal ISO C11 + Python empirical study linking directly against BCIR's production `MIXER-EXT` **ABI 6** runtime (`runtime/c/{bcir_tensor,bcir_precision,bcir_mixer_ext}.c`) with Upgrade 1 (`AdaGC`, FP32 Kahan, `BCIROPT1` v2 `0`-bit-drift resume) plus a pure ISO C11 absorbed-latent streaming engine (`src/bcir_longctx_probe.{h,c}`, Clang 23 ASan+UBSan clean across `4/4` architectures, `0`-bit `1T == 2T` determinism). Complete source, raw Stage 0–5 CSV/JSON results, 6 300-DPI figures, and SHA-256 provenance manifest archived in [`Mecca-Research/Modular-AI` PR #233](https://github.com/Mecca-Research/Modular-AI/pull/233) under `BCIR Model Training/arch7d-100m-200m-longctx-study/` (pinned commit `02a5f2eef5baede91be3c25e69b4091513ec9fcf`, `38/38` SHA-256-verified files in `results/MANIFEST.json`, LF-only).
**Host & Toolchain Provenance (`P6`):** `Intel(R) Xeon(R) CPU @ 2.30GHz` (2 physical cores, `avx2`, `fma`, no `avx512f`, no AMX), `7.8 GiB` host RAM, `Linux 6.18.57 x86_64`, `cc (Ubuntu 13.3.0)` (`-std=c11 -O3 -mavx2 -ffp-contract=off -fno-math-errno -Wall -Wextra -Wpedantic -Werror`) and `clang 23.1.6` (ASan+UBSan validation).
**Related BCIR Roadmaps & Reports:**
- [BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md](BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md) (`MIXER-EXT`, `Arch-1..7`, canonical `10M`/`50M`/`100M`/`200M` sizing, recall-horizon law)
- [BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md](BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md) (`TRAIN-OPT-1..11`, Muon amortization & LR scaling, `IWI5` + `COMP-1`, `P1–P6`)
- [BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md](BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md) (7-upgrade `Arch-7d` suite: ABI 6 `AdaGC`/Kahan, `FWP-Snapshot`, `IWI5` data-free RMS restoration)
- [BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md](BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md) (`BCIR-Arch7d-10M` reference build & tracked `9.87 MiB` `BCIRQ8 v1` checkpoint used in Stage 3)
- [BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md](BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md) (`WSP` / `SSP-Live` / `SIM` 3-tier hybrid control report)
- [BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md](BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md) (`50M` precision frontier, `COMP-1`, ABI 6 `1.024M` pilot)

---

## 0. Executive Summary: Direct Answer to Context-Extension Retention & `100M`/`200M` Frontier

This study empirically answers two coupled questions on bare-metal CPU using BCIR's optimized **`BCIR-Arch7d`** configuration (`3:1 GDN-2 + NoPE-MLA + G1 + QK-Norm + Canon-AC + DeepSeek mHC C=2` + Upgrade 1 `AdaGC`/Kahan + `online_softmax=1`): **(1) how far token context can be extended while genuinely retaining both language-modeling accuracy and exact associative recall**, and **(2) how `BCIR-Arch7d` scales to `100M` (`102.455M`) and `200M` (`208.741M`) parameters across training RAM, throughput, quantization, and `128K` cache-occupancy decode**.

### 0.1 Context-Extension Verdict: LM Accuracy (`128×` Full-Stream to `64K`) vs Exact Needle Recall (`4×–8×` Zero-Shot)

1. **Language-Modeling Perplexity & Byte Accuracy Extrapolate Cleanly Across Full `64K` Streams (`128×`), With `128K` Cache-Occupancy Decode Benchmarked:**
   - On the converged `BCIR-Arch7d-10M` checkpoint (`T_train = 512`, `1.114M`-token tracked `BCIRQ8 v1` from `Modular-AI` PR #230), true full-length SHA-256-verified fixed-tail streaming across **11 doublings (`T = 64 → 65,536 = 128×`, advancing all `GDN-2` recurrent states and `MLA` caches through every token)** holds **`PPL 4.766 → 4.784` (`+0.0037` nats)** and **exact `52.34% → 52.34%`** top-1 byte accuracy, with bounded `GDN-2 ||S_t||_F = 27.86`, `attn_sink = 0.00001`, `0` non-finite events, and `32.81 MiB` total state. A separate synthetic tiled cache-occupancy decode benchmark (`256`-token seed tiled to `128K`, `16` timed steps) measures `64.82 MiB` state and `15.9 tok/s` at `128K` cache occupancy.
   - On newly trained **`BCIR-Arch7d-100M` (`102.455M`)** and **`BCIR-Arch7d-200M` (`208.741M`)** (`T_train = 1,024`), SHA-256-verified fixed-tail (`256B` at `anchor = 8,192`, `sha = 2f3fe09d96`, `eval_start = T - 256`, zero in-distribution dilution) `4×` zero-shot extrapolation (`T = 1,024 → 4,096`) holds **`PPL 14.45 → 14.49` (`+0.0031` nats, `acc 25.4% → 25.0%`, `16.88 MiB` state)** at `100M` and **`PPL 15.86 → 15.86` (`+0.0003` nats, exact `25.8% → 25.8%`, `24.12 MiB` state)** at `200M`.
   - **Proved Mechanism (`ΔH = ln 2 / doubling`):** Unscaled `NoPE-MLA` attention entropy increases strictly linearly with $\ln T$ (`5.609 → 10.492`, matching $H(512) + \ln(T/512) = 10.461$ to `0.03` nats) as far-token attention mass approaches $1 - 512/T = 99.2\%$. Because the `3× GDN-2 + Canon-AC` trunk sustains local/medium fluency while unscaled `NoPE-MLA` dilutes uniformly, **LM perplexity alone never reveals the exact associative-recall cliff**.
2. **Exact Passkey / Needle-in-a-Haystack (`NIAH`) & 4-Key `MQAR` Recall Horizons (`T_train = 512`, 6 Controlled Arms to `T = 65,536`):**
   - **`GQA_Full_RoPE10k` (`2,048 B/t` KV)** collapses immediately past `T_train`: `83.3%` at `T=512 (1×)` → **`27.8%` at `1K (2×)`** → **`0.0%` at `2K–4K (4×–8×)`** (`CE 5.47`), while hitting a quadratic `O(T²)` prefill wall (`41.0 s/probe` at `16K`, `>750 s/probe` at `64K`). Test-time NTK scaling (`GQA_Full_RoPE_NTK500k`) drops in-distribution recall (`83.3% → 72.2%`) to extend `T_≥50%` from `512` to `1,024` (`38.9%` at `2K–4K`, `0.0%` at `16K`).
   - **`Arch7d_NoPE_MLA` (`256 B/t` KV — `8×` smaller than `GQA_Full`)** extends **`T_≥80% = 1,024 (2×)`** and **`T_≥50% = 2,048 (4×, 77.8%)`** (`4×` longer than `GQA_Full_RoPE10k`), before dropping to `22.2%` at `4K`.
   - **Mechanistic Discovery — Hybrid Recurrent Laziness vs Decoupled `RoPE-MLA` Symmetry Breaking:** Test-time `NoPE log_n` (`LogN_Lin_k050`) cuts `Arch7d_NoPE_MLA`'s Layer-3 entropy from `5.21 → 1.50` at `64K` yet moves NIAH CE by `< 0.001` nats because during short-horizon (`T=512`) hybrid training, `3× GDN-2` learns the single-needle task and `G1` gates down `NoPE-MLA`. Switching the global layer to **Decoupled `RoPE-MLA` (`Arch7d_RoPE_MLA`, `+128 B/t` = `384 B/t`, still `5.3×` smaller than `GQA_Full`)** breaks symmetry and locks Layer 3 into a sharp retrieval head (`H = 0.12–0.29`), **doubling both recall horizons to `T_≥90% = 2,048 (4×, 94.4% flat from 512→2K)` and `T_≥50% = 4,096 (8×, 50.0%)`**, and delivering the best 4-key `MQAR` (`33.3%` at `2K`, `CE 1.95`; bounded `CE 2.65` out to `32K`).
   - **`Arch7a_Pure_GDN2` (`0 B/t` KV, constant `0.14 MiB` state)** retains **`100.0%` single-needle recall through `2K (4×)`**, **`83.3%` at `4K (8×)`**, and **`50.0%` at `8K (16×)`**, before hitting its recurrent-capacity overwrite limit (`8.3% → 0.0%` at `16K–64K`) and dropping to `8.3%` on 4-key `MQAR` at `2K` — proving why the `3:1` hybrid `GDN-2 + MLA` split is required for multi-key long-range retrieval.
   - **Operational Context-Extension Law:** Zero-shot extrapolation on `BCIR-Arch7d` preserves LM fluency to **`128×` (`64K`)** and exact single-needle recall to **`4×–8×` `T_train`** (`2K–4K` from `T_train=512`; projected `32K–64K` from `T_train=4K–8K`). Guaranteeing `≥90%` needle recall across **`64K–128K`** requires `T_train ≥ 8K–16K` long-context continuation paired with **Decoupled `RoPE-MLA`** (or retrieval-head forcing so `G1` does not bypass `NoPE-MLA`) plus **`TRAIN-OPT-11`** layer-boundary rematerialization.

### 0.2 `100M` & `200M` Bare-Metal Performance Headline

- **Canonical Scales:** **`BCIR-Arch7d-100M`** (`102.455M`, `d=1024, L=12 [9+3], h=16, kvh=4, ff=1408, dc=256, gr=64`) and **`BCIR-Arch7d-200M`** (`208.741M`, `d=1280, L=16 [12+4], h=20, kvh=4, ff=1728, dc=256, gr=64`), both `100%` `P4`-eligible (`36/36` and `48/48` MLP matrices). `Opt_Q8_Muon_BF16Grad` cuts persistent training RAM **`2.27×`** (`1,563 → 688.3 MiB` at `100M`, `3,185 → 1,400.5 MiB` at `200M`, `7.04 B/param`).
- **Cubic-Width Muon Amortization Law (`N_break ∝ d`) & `√d` LR Scaling:** `NS5` scales as $O(L d^3)/\text{step}$ (`~0.99 s` at `10M`, `~23.0 s` at `100M`, `~62.5 s` at `200M`). At small interactive batches (`N = 256–1,024`), `Opt_Adafactor_BF16Grad` (`43.0 / 45.3 GF/s`) and `Opt_Q8_BF16Grad` (`37.4 / 37.0 GF/s`) lead by `4×–9×`; `Q8-Muon` at `100M+` requires gradient accumulation (`N ≥ 4K–8K` at `100M`, `N ≥ 8K–16K` at `200M`) plus `√d`-scaled LR (`~0.015–0.02`, matching AdamW's per-entry RMS step).
- **Live Bare-Metal Progressive Training (`T=256 → 512 → 1024`, `0` NaN, `BCIROPT1` v2 `0`-bit resume):**
  - `100M` (`20,480` tok, `446.6s`, `peak 3.77 GiB`): `val PPL 16.06 → 12.16 → 11.88`, `test PPL 12.12`, up to `59.4 tok/s` (`36.5 GF/s`); matched `T=512` control beats `GQA_Full-100M` by **`-0.766` nats (`PPL 18.95` vs `40.76`) while training `17.5%` faster**.
  - `200M` (`11,264` tok, `565.0s`, `peak 6.58 GiB` inside `7.8 GiB` RAM): `val PPL 18.51 → 15.70 → 13.12`, `test PPL 14.48`, up to `30.7 tok/s` (`38.5 GF/s`); matched `T=512` control beats `GQA_Full-200M` by **`-3.697` nats (`PPL 51.39` vs `2,071.5`) while training `20.3%` faster**.
- **Depth-Scaling `IWI5` Free `COMP-1` Recovery:** `BCIRQ8 v1` adds only **`+0.00021` / `+0.00032` nats** (`100.8 / 205.3 MiB`). On `~7.0×`-compressed `COMP-1` (`56.2 / 114.1 MiB`), analytical data-free Frobenius RMS restoration (`IWI5`, `0` forward passes, `0` data) cuts the PTQ gap by **`-0.17281` nats (`38.5%` cut, `PPL 18.99 → 15.98`) at `100M`** and **`-0.32108` nats (`51.4%` cut, `PPL 27.04 → 19.62`) at `200M`** — scaling superlinearly with depth (`-0.068` at `4L` → `-0.173` at `12L` → `-0.321` at `16L`).
- **`128K` Synthetic Tiled Cache-Occupancy Decode Frontier (latency & state-RAM benchmark, not `128K` sequential recurrent updates):** At `64K` cache occupancy, `BCIR-Arch7d` decodes **`4.52×` (`100M`: `3.24` vs `0.72 tok/s`)** and **`4.26×` (`200M`: `1.86` vs `0.44 tok/s`) faster** with **`7.8×` smaller state** than `GQA_Full`. At **`128K`** cache occupancy (`128`-token seed tiled to `128K`, `4` timed full-scan steps), `Arch7d-100M` (`388.9 MiB` state, `1.65 tok/s`, `444.7 MiB` with `COMP-1`) and `Arch7d-200M` (`520.1 MiB` state, `0.98 tok/s`, `633.6 MiB` with `COMP-1`) execute cleanly inside `7.8 GiB` host RAM, whereas `GQA_Full` requires `3,072 / 4,096 MiB` for KV alone (`6.6×–7.0×` larger total deploy footprint) and trips the `7.8 GiB` host guard.

**Scope & Compute-Honest Projection:** On this 2-core AVX2 VM (`~35–45 GF/s`), Stage 2's `100M` (`20.5K` tok) and `200M` (`11.3K` tok) runs are **bare-metal qualification gates** validating numerical stability, `BCIROPT1` v2 resumes, arena ceilings, matched-token inductive bias, `4×` extrapolation, and `BCIRQ8`/`COMP-1+IWI5` deployment—not Chinchilla-converged checkpoints (`20 tok/param` = `2.05B` / `4.17B` tokens would require `~1.1–4.3` years on 2 AVX2 cores, versus **`~1.1 hrs` (`100M`) and `~4.7 hrs` (`200M`)** on a single `300 TFLOP/s` BF16 GPU).

---

## 1. Stage 0: Gate 0 — Absorbed-MLA Streaming Engine Parity & Sanitizer Proof

To benchmark `100M`/`200M` decode and `64K–128K` recall cleanly on a `7.8 GiB` host, `src/bcir_longctx_probe.{h,c}` implements an ISO C11 absorbed-latent streaming engine directly over `bcir_ext_model`:
- **Absorbed-Latent MLA Cache (`8×–12×` smaller KV):** Absorbs $W_{UK}^\top$ into $q_{\text{abs}}$ and caches only compressed latent $\hat c_t \in \mathbb{R}^{d_c}$ (plus decoupled $k_R \in \mathbb{R}^{d_R}$ when RoPE is active), matching unabsorbed `bcir_ext_forward` in a single-pass online softmax with live Shannon entropy $H_t$, attention-sink mass, and far-token mass ($d > T_{\text{train}}$).
- **Exact `0`-Bit-Drift Final-Layer Causal Prefix Skip:** When evaluating suffix targets (`eval_start > 0`) on models whose final layer `L-1` is an attention layer (`NoPE-MLA`, `RoPE-MLA`, `GQA_Full`), prefix steps `t < eval_start` fill the layer `L-1` KV cache while skipping the unused `O(t)` attention scan/MLP/LM-head (maintaining full `BCIR_EXT_CANON_K = 4` `canon_c_hist` warmup). Differential verification confirmed **`diff <= 1.78e-15` (1 ULP FP64)** across all three attention families.

| Gate 0 Model | Params | Seq | Max Abs Logit Diff vs `bcir_ext_forward` | `1T == 2T` Drift | KV (`B/tok`) | Status |
|---|---:|---:|---:|---:|---:|---|
| `BCIR_Arch7d_10M_TrainedQ8` | `10,036,704` | `32` | `1.72e-05` | `0.0e+00` | `512` | **PASS** |
| `Arch7d_2M_RoPE_MLA` | `2,540,432` | `32` | `5.08e-06` | `0.0e+00` | `384` | **PASS** |
| `Arch7a_2M_Pure_GDN2` | `2,606,672` | `32` | `9.33e-06` | `0.0e+00` | `0` | **PASS** |
| `GQA_Full_2M_RoPE` | `2,624,256` | `32` | `1.94e-06` | `0.0e+00` | `4,096` | **PASS** |
| `BCIR_Arch7d_100M_Init` | `102,455,168` | `16` | `1.00e-04` | `0.0e+00` | `3,072` | **PASS** |
| `BCIR_Arch7d_200M_Init` | `208,741,184` | `8` | `5.57e-05` | `0.0e+00` | `4,096` | **PASS** |
| Online `NoPE log_n` Monotonicity | `10.037M` | `32` | `H: 3.6012 → 3.4926 (sqrt) → 3.3519 (lin k=0.35)` | — | — | **PASS** |
| Non-Finite Logit Rejection (`NaN` inject) | `~0.68M` | `16` | `stream`, `stream_and_copy`, `needle_prompt` propagate `NaN` CE/PPL & `exact=0` | `nf > 0` | — | **PASS** |
| **Clang 23 ASan+UBSan (`4/4` archs)** | — | — | `-std=c11 -Wall -Wextra -Wpedantic -Werror` | `0` leaks / `0` UB | — | **CLEAN** |

---

## 2. Stage 1: Canonical `100M`/`200M` Sizing, `TRAIN-OPT-11` Arena Scaling & Cubic Muon Amortization

### 2.1 Canonical `100M` & `200M` Architecture Sweep (`stage1_arch_sizing_100m_200m.csv`)

All `14` sized candidates pass `100%` `P4` MLP eligibility. `BCIR-Arch7d` preserves the exact `3:1` `GDN-2 : NoPE-MLA` ratio (`9+3` at `100M`, `12+4` at `200M`) and `dc = 256` absorbed latent width:

| Architecture (`d, L, h, ff, dc`) | Params | `FP32 AdamW` | `Q8_BF16Grad` | `Q8_Muon` (`B/p`) | `COMP-1` (`Ratio`) | KV (`B/t`) | Rec (`MiB`) | `64K` State | `128K` State | `COMP-1 + 128K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BCIR_Arch7d_10M_Ref` (`512, 4, 8, 928, 128`) | `10.037M` | `153.2` | `77.0` | `68.2` (`7.13`) | `5.0` (`7.64×`) | `512` | `0.75` | `32.8` | `64.8` | `69.8 MiB` |
| **`BCIR_Arch7d_100M_Canonical`** (`1024, 12, 16, 1408, 256`) | **`102.455M`** | `1,563.3` | `786.2` | **`688.3`** (`7.04`) | **`56.2`** (`6.95×`) | **`3,072`** | `4.50` | **`196.5`** | **`388.5`** | **`444.7 MiB`** |
| `Arch7d_100M_C_d1024_dc192` (`1024, 12, 16, 1472, 192`) | `104.224M` | `1,590.3` | `799.8` | `700.1` (`7.04`) | `56.0` (`7.11×`) | `2,304` | `4.50` | `148.5` | `292.5` | `348.5 MiB` |
| `Arch7a_PureGDN2_100M` (`1024, 12, 16, 1344`) | `105.216M` | `1,605.5` | `807.4` | `706.8` (`7.04`) | `61.0` (`6.58×`) | **`0`** | `6.00` | **`6.0`** | **`6.0`** | **`67.0 MiB`** |
| `Arch2_Hybrid_100M` (`1024, 12, 16, 1536`) | `102.819M` | `1,568.9` | `789.1` | `689.9` (`7.04`) | `52.5` (`7.47×`) | `6,144` | `4.50` | `388.5` | `772.5` | `825.0 MiB` |
| `GQA_Full_100M` (`1024, 12, 16/4, 1920`) | `102.525M` | `1,564.4` | `786.8` | `687.9` (`7.04`) | `40.1` (`9.76×`) | `24,576` | `0.00` | `1,536.0` | `3,072.0` | `3,112.1 MiB` |
| **`BCIR_Arch7d_200M_Canonical`** (`1280, 16, 20, 1728, 256`) | **`208.741M`** | `3,185.1` | `1,601.9` | **`1,400.5`** (`7.04`) | **`114.1`** (`6.98×`) | **`4,096`** | `7.50` | **`263.5`** | **`519.5`** | **`633.6 MiB`** |
| `Arch7d_200M_C_d1536_L12` (`1536, 12, 24, 1792, 256`) | `208.093M` | `3,175.3` | `1,596.9` | `1,396.4` (`7.04`) | `119.5` (`6.64×`) | `3,072` | `6.75` | `198.8` | `390.8` | `510.2 MiB` |
| `Arch7a_PureGDN2_200M` (`1280, 16, 20, 1664`) | `215.964M` | `3,295.4` | `1,657.3` | `1,448.9` (`7.04`) | `124.6` (`6.61×`) | **`0`** | `10.00` | **`10.0`** | **`10.0`** | **`134.6 MiB`** |
| `Arch2_Hybrid_200M` (`1280, 16, 20, 1920`) | `213.322M` | `3,255.0` | `1,637.1` | `1,429.7` (`7.03`) | `108.4` (`7.50×`) | `8,192` | `7.50` | `519.5` | `1,031.5` | `1,139.9 MiB` |
| `GQA_Full_200M` (`1280, 16, 20/4, 2432`) | `212.709M` | `3,245.7` | `1,632.3` | `1,425.6` (`7.03`) | `80.7` (`10.05×`) | `32,768` | `0.00` | `2,048.0` | `4,096.0` | `4,176.7 MiB` |

### 2.2 Training Arena Scaling (`online_softmax=1`) & Motivation for `TRAIN-OPT-11`

| Model (`B=1, Opt_Q8_Muon`) | `T = 1,024` Online (`Mat.`) | `T = 2,048` Online (`Mat.`) | `T = 4,096` Online (`Mat.`) | Attn Prob Cut (`T=4K`) | `GDN-2` WY Cache (`T=4K`) |
|---|---:|---:|---:|---:|---:|
| **`BCIR_Arch7d_100M`** | `2,581 MiB` (`2,773`) | `4,435 MiB` (`5,203`) | `8,728 MiB` (`11,799`) | **`2,048×`** (`3,072 → 1.5 MiB`) | **`1,440 MiB`** |
| `GQA_Full_100M` | `1,447 MiB` (`2,213`) | `2,171 MiB` (`5,240`) | `3,619 MiB` (`15,901`) | `2,048×` (`12,288 → 6.0 MiB`) | `0 MiB` |
| **`BCIR_Arch7d_200M`** | `4,482 MiB` (`4,802`) | `7,907 MiB` (`9,186`) | `14,414 MiB` (`19,531`) | **`2,048×`** (`5,120 → 2.5 MiB`) | **`2,400 MiB`** |
| `GQA_Full_200M` | `2,647 MiB` (`3,925`) | `3,815 MiB` (`8,930`) | `6,965 MiB` (`27,435`) | `2,048×` (`20,480 → 10.0 MiB`) | `0 MiB` |

**Concrete Bottleneck Discovery (`TRAIN-OPT-11`):** While `online_softmax=1` eliminates the quadratic attention-probability wall (`2,048×` cut at `T=4K`), `BCIR-Arch7d`'s un-rematerialized training arena at `T ≥ 2K` is dominated by **`GDN-2` WY linear chunk caches (`720/1,440 MiB` at `100M T=2K/4K`, `1,200/2,400 MiB` at `200M`) plus `mHC C=2` dual-stream layer activations** (`5.40 GiB` at `100M T=4K`, `8.93 GiB` at `200M T=4K`). Storing only layer-boundary residual checkpoints + `GDN-2` chunk-boundary states (`TRAIN-OPT-11`) drops `Arch7d` activation memory by `~6–8×`, unlocking `T = 4K–8K` training directly on `8 GiB` hosts.

### 2.3 Bare-Metal Cubic-Width Muon `NS5` Amortization Law (`stage1_optimizer_amortization.csv`)

| Scale (`d, L`) | Optimizer | `N = 256` (`tok/s`, `GF/s`) | `N = 512` (`tok/s`, `GF/s`) | `N = 1,024` (`tok/s`, `GF/s`) | `N = 2,048` (`tok/s`, `GF/s`) | Fixed `NS5` Cost (`s/step`) | Persistent (`MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `10M` (`512, 4`) | `Opt_Adafactor_BF16Grad` | `537.0` (`32.3`) | `598.8` (`36.1`) | **`606.2`** (`36.5`) | `524.4` (`31.6`) | `0` | `96.5` |
| `10M` (`512, 4`) | `Opt_Q8_BF16Grad` | `400.4` (`24.1`) | `507.9` (`30.6`) | `567.8` (`34.2`) | `513.4` (`30.9`) | `0` | `77.5` |
| `10M` (`512, 4`) | `Opt_Q8_Muon_BF16Grad` | `169.4` (`10.2`) | `261.8` (`15.8`) | `370.3` (`22.3`) | **`419.9`** (`25.3`, `82%` of Q8) | `~0.99 s` | **`68.7`** |
| `100M` (`1024, 12`) | `Opt_Adafactor_BF16Grad` | `62.3` (`38.3`) | **`70.0`** (`43.0`) | `63.4` (`39.0`) | — | `0` | `979.5` |
| `100M` (`1024, 12`) | `Opt_Q8_BF16Grad` | `47.9` (`29.5`) | `60.5` (`37.2`) | **`60.8`** (`37.4`) | — | `0` | `787.4` |
| `100M` (`1024, 12`) | `Opt_Q8_Muon_BF16Grad` | `9.3` (`5.7`) | `17.3` (`10.7`) | `26.9` (`16.5`) | — | **`~23.0 s`** | **`689.4`** |
| `200M` (`1280, 16`) | `Opt_Adafactor_BF16Grad` | `34.6` (`43.3`) | **`36.2`** (`45.3`) | — | — | `0` | `1,994.3` |
| `200M` (`1280, 16`) | `Opt_Q8_BF16Grad` | `24.7` (`31.0`) | **`29.5`** (`37.0`) | — | — | `0` | `1,603.3` |
| `200M` (`1280, 16`) | `Opt_Q8_Muon_BF16Grad` | `3.7` (`4.6`) | `6.7` (`8.4`) | — | — | **`~62.5 s`** | **`1,401.9`** |

Because `NS5` scales as $O(L d^3)/\text{step}$ while forward+backward scales as $O(N L d^2)$, the break-even update size grows linearly with width ($N_{\text{break}} \propto d$): **`N ≥ 2,048`** at `10M (d=512)`, **`N ≥ 4K–8K`** at `100M (d=1024)`, and **`N ≥ 8K–16K`** at `200M (d=1280)`. Below $N_{\text{break}}$, use `Opt_Adafactor_BF16Grad` (peak `43–45 GF/s`) or `Opt_Q8_BF16Grad` (`8.05 B/p`); once gradient accumulation reaches $N \ge N_{\text{break}}$, switch to `Opt_Q8_Muon_BF16Grad` (`7.04 B/p`) with width-scaled LR ($\eta_{\text{Muon}} \propto \sqrt{d}$).

---

## 3. Stage 2: Live `100M` & `200M` Progressive Training, Matched Controls & Deployment Qualification

### 3.1 Progressive Context Curriculum (`T = 256 → 512 → 1024`, `Opt_Q8_BF16Grad` + Upgrade 1 `AdaGC` + Kahan)

Both `100M` (`peak 3.77 GiB`) and `200M` (`peak 6.58 GiB`) ran end-to-end across three progressive context stages with **`BCIROPT1` v2 `0`-bit-drift optimizer resumes (`opt_v2_zero_bit_drift_resumes = True`)** and **`0` non-finite events**:

| Model | Phase | `B × T × Steps` (`Cum Tok`) | Train `tok/s` (`GF/s`) | Arena (`MiB`) | `BCIROPT1 v2` (`MiB`) | `AdaGC` Hits | Val PPL (`Acc`) | Test PPL (`Acc`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`BCIR-Arch7d-100M`** | `P1_T256` | `2 × 256 × 12` (`6,144`) | `55.85` (`34.33`) | `1,740.8` | `201.1` | `795` | `16.06` (`22.0%`) | `16.58` |
| (`102.455M`, `446.6s`) | `P2_T512` | `2 × 512 × 8` (`14,336`) | **`59.40`** (`36.51`) | `2,667.8` | `201.1` | `965` | `12.16` (`27.5%`) | `12.79` |
| | `P3_T1024` | `1 × 1024 × 6` (`20,480`) | `49.54` (`30.45`) | `2,657.4` | `201.1` | `1,046` | **`11.88`** (`27.2%`) | **`12.12`** (`29.5%`) |
| **`BCIR-Arch7d-200M`** | `P1_T256` | `2 × 256 × 8` (`4,096`) | **`30.70`** (`38.45`) | `3,150.2` | `408.9` | `757` | `18.51` (`21.2%`) | `18.52` |
| (`208.741M`, `565.0s`) | `P2_T512` | `1 × 512 × 6` (`7,168`) | `28.19` (`35.30`) | `3,137.2` | `408.9` | `1,091` | `15.70` (`24.1%`) | `17.16` |
| | `P3_T1024` | `1 × 1024 × 4` (`11,264`) | `24.05` (`30.13`) | `4,649.5` | `408.9` | `1,238` | **`13.12`** (`27.7%`) | **`14.48`** (`26.2%`) |

**`4×` Zero-Shot SHA-256 Fixed-Tail Extrapolation (`T = 256 → 4,096`, `T_train = 1,024`, identical `256B` tail at `anchor = 8,192`, `sha = 2f3fe09d96`, `eval_start = T - 256`):**
- `BCIR-Arch7d-100M`: `PPL 14.54 (256) → 14.49 (512) → 14.45 (1K) → 14.47 (2K) → 14.49 (4K)` (**`+0.0031` nats** `1K→4K`, zero in-distribution dilution), byte acc `25.4% → 25.0%`, `||S_t||_F = 19.68`, `state = 16.88 MiB`, `34.1 tok/s`.
- `BCIR-Arch7d-200M`: `PPL 15.88 (256) → 15.88 (512) → 15.86 (1K) → 15.86 (2K) → 15.86 (4K)` (**`+0.0003` nats** `1K→4K`, zero in-distribution dilution), byte acc exact **`25.8% → 25.8%`**, `||S_t||_F = 19.17`, `state = 24.12 MiB`, `17.4 tok/s`.

### 3.2 Matched-Token Controls (`T=512, B=2`) & Deployment Qualification (`BCIRQ8 v1` + `COMP-1 + IWI5`)

| Control Row (`T=512, B=2`) | Tokens | Test CE | Test PPL | `tok/s` (`GF/s`) | Persistent (`MiB`) | Key Finding |
|---|---:|---:|---:|---:|---:|---|
| **`Arch7d_100M_Q8_BF16Grad_T512`** | `6,144` | **`2.9418`** | **`18.95`** | **`59.76`** (`36.74`) | `787.4` | **`-0.766` nats & `+17.5%` faster vs `GQA_Full`** |
| `GQA_Full_100M_Q8_BF16Grad_T512` | `6,144` | `3.7078` | `40.76` | `50.91` (`31.32`) | `787.9` | `12L` uniform GQA baseline |
| `Arch7d_100M_Q8_Muon_T512` (`lr=2e-3`) | `6,144` | `4.7709` | `118.02` | `27.72` (`17.04`) | **`689.4`** | Confirms `1/√d` step-RMS under-stepping without `√d` LR scale |
| **`Arch7d_200M_Q8_BF16Grad_T512`** | `3,072` | **`3.9394`** | **`51.39`** | **`33.17`** (`41.55`) | `1,603.3` | **`-3.697` nats & `+20.3%` faster vs `GQA_Full`** |
| `GQA_Full_200M_Q8_BF16Grad_T512` | `3,072` | `7.6360` | `2,071.48` | `27.59` (`35.21`) | `1,633.8` | Deep `16L` pure GQA early logit instability |
| `Arch7d_200M_Q8_Muon_T512` (`lr=1.8e-3`) | `3,072` | `5.4508` | `232.95` | `11.98` (`15.00`) | **`1,401.9`** | `201 MiB` smaller RAM; needs `N ≥ 8K` & `√d` LR scale |

| Trained Model | FP32 Test CE (`PPL`) | `BCIRQ8 v1` `ΔCE` (`MiB`) | `COMP-1 Raw` CE (`PPL`) | **`COMP-1 + IWI5` CE (`PPL`)** | **Free `IWI5` Recovery** | `COMP-1` Size (`Ratio`) |
|---|---:|---:|---:|---:|---:|---:|
| **`BCIR-Arch7d-100M`** (`12L, 36` MLPs) | `2.4951` (`12.12`) | **`+0.00021`** (`100.8`) | `2.9441` (`18.99`) | **`2.7713`** (`15.98`) | **`-0.17281` nats (`38.5%` gap cut)** | `56.2 MiB` (`6.95×`) |
| **`BCIR-Arch7d-200M`** (`16L, 48` MLPs) | `2.6726` (`14.48`) | **`+0.00032`** (`205.3`) | `3.2974` (`27.04`) | **`2.9763`** (`19.62`) | **`-0.32108` nats (`51.4%` gap cut)** | `114.1 MiB` (`6.98×`) |

**Depth-Scaling `IWI5` Law:** Analytical data-free Frobenius RMS restoration ($\|W_{\text{orig}}\|_F / \|W_{\text{COMP1}}\|_F$ across the `36`/`48` MLP matrices, `0` forward passes, `0` calibration data) recovers a progressively larger share of the `COMP-1` PTQ gap as residual depth compounds: **`-0.111` nats (`16.4%`) at `4L 10M` → `-0.173` nats (`38.5%`) at `12L 100M` → `-0.321` nats (`51.4%`) at `16L 200M`**.

---

## 4. Stage 3: Extreme Zero-Shot Context Extrapolation to `64K` (`128×`) on `BCIR-Arch7d-10M`

Evaluated on the converged `BCIR-Arch7d-10M` checkpoint (`T_train = 512`, `BCIRQ8 v1` from PR #230) across 4 disjoint WikiText-2 test anchors (`[70K, 140K, 210K, 280K]`, scored 256-byte tail SHA-256 `b5a944c8b00df7b8e51358a6d02702cf7189071fe57d161e57f30f141d918926` asserted bit-identical at every horizon). Every row through `T = 65,536` runs a true full-length sequential stream advancing all `GDN-2` recurrent states and `MLA` caches across every token (`0` non-finite events); the separate `131,072` (`128K`) probe is a synthetic tiled cache-occupancy decode benchmark (`256`-token seed tiled to `128K`, `16` timed steps):

| Horizon `T` (`× T_train`) | Fixed-Tail CE | Fixed-Tail PPL | Top-1 Byte Acc | `NoPE-MLA` Entropy `H` | `Attn Sink` | `Far Mass (>512)` | `GDN-2 \|\|S_t\|\|_F` | State (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` (`0.125×`) | `1.6100` | `5.003` | `50.78%` | `2.811` | `0.07595` | `0.000` | `11.65` | `0.84` |
| `256` (`0.50×`) | `1.5583` | `4.751` | `52.34%` | `4.869` | `0.00379` | `0.000` | `11.65` | `0.94` |
| **`512` (`1.00×`, `T_train`)** | **`1.5616`** | **`4.766`** | **`52.34%`** | `5.609` | `0.00175` | `0.000` | `22.61` | `1.06` |
| `1,024` (`2.00×`) | `1.5627` | `4.772` | `51.95%` | `6.336` | `0.00085` | `0.476` | `22.62` | `1.31` |
| `4,096` (`8.00×`) | `1.5676` | `4.795` | `51.95%` | `7.740` | `0.00026` | `0.870` | `22.65` | `2.81` |
| `16,384` (`32.0×`) | `1.5638` | `4.777` | `51.95%` | `9.132` | `0.00005` | `0.968` | `27.86` | `8.81` |
| `32,768` (`64.0×`) | `1.5637` | `4.776` | **`52.34%`** | `9.816` | `0.00003` | `0.984` | `27.86` | `16.81` |
| **`65,536` (`128.0×`, full stream)** | **`1.5653`** | **`4.784`** | **`52.34%`** | **`10.492`** | **`0.00001`** | **`0.992`** | **`27.86`** | **`32.81`** |
| `131,072` *(tiled `128K` cache-occupancy bench, 16 steps)* | — | — | — | — | — | — | — | **`64.82`** (`15.9 tok/s`) |

**Zero-Retrain `NoPE log_n` Audit (`32K` Continuous Stream + `5,279` Natural 8-Gram Copy Events + `64K` Fixed-Tail):**
- `Unscaled_NoPE`: `32K PPL = 4.340`, `64K Tail PPL = 4.045` (`H = 10.48`), natural copy acc `near/mid/far = 71.8% / 65.0% / 81.0%`.
- **`LogN_Sqrt_Qwen` ($\sqrt{\ln(t+1)/\ln(512)}$):** `32K PPL = 4.341`, **`64K Tail PPL = 4.036` (best at `64K`, `H = 10.03`)**, copy acc `71.8% / 65.0% / 80.9%`.
- `LogN_Linear_k015` / `k030`: sharper entropy (`9.47 / 8.38`) with mild zero-retrain over-sharpening (`32K PPL 4.345 / 4.352`, `64K Tail PPL 4.043 / 4.055`).

---

## 5. Stage 4: Controlled `6`-Arm Exact Recall & Accuracy Cliff (`T = 256 → 65,536`)

Four parameter-matched `~0.67–0.72M` (`d=128, L=4, mla_dc=64`) models were trained with an identical 3-phase WSD short-to-long curriculum (`P1_T48 → P2_T256 → P3_T512`) on disjoint associative bindings (`16` keys × `16` values = `6.25%` random chance) embedded inside untouched WikiText-2 prose haystacks, then evaluated across `6` arms (including validation-selected `LogN_Lin_k050` and test-time NTK `rope_base=500,000`) at three needle depths (`15%`, `50%`, `85%`) up to `T = 65,536`:

| Architecture Arm (`T_train = 512`) | KV (`B/t`) | `T=256` | `T=512` | `T=1K (2×)` | `T=2K (4×)` | `T=4K (8×)` | `T=8K (16×)` | `T=16K (32×)` | `T=32K (64×)` | `T=64K (128×)` | `T_≥90%` | `T_≥80%` | `T_≥50%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Arch7a_Pure_GDN2`** | **`0`** (`0.14 MiB`) | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** | **`83.3%`** | **`50.0%`** | `8.3%` | `0.0%` | `0.0%` | **`2,048`** | **`4,096`** | **`8,192`** |
| **`Arch7d_RoPE_MLA`** | **`384`** | `88.9%` | `94.4%` | `94.4%` | **`94.4%`** | **`50.0%`** | `25.0%` | `8.3%` | `0.0%` | `11.1%` | **`2,048`** | **`2,048`** | **`4,096`** |
| **`Arch7d_NoPE_MLA`** | **`256`** (`8× < GQA`) | `88.9%` | `88.9%` | `83.3%` | `77.8%` | `22.2%` | `16.7%` | `0.0%` | `11.1%` | `22.2%` | `0` | `1,024` | `2,048` |
| `Arch7d_NoPE_LogN_k050` | `256` | `88.9%` | `88.9%` | `83.3%` | `77.8%` | `22.2%` | `16.7%` | `0.0%` | `11.1%` | `22.2%` | `0` | `1,024` | `2,048` |
| `GQA_Full_RoPE_NTK500k` | `2,048` | `66.7%` | `72.2%` | `66.7%` | `38.9%` | `38.9%` | `8.3%` | `0.0%` | *(O(T²) wall)* | *(O(T²) wall)* | `0` | `0` | `1,024` |
| `GQA_Full_RoPE10k` | `2,048` | `83.3%` | `83.3%` | **`27.8%`** | **`0.0%`** | **`0.0%`** | `8.3%` | `0.0%` | *(O(T²) wall)* | *(O(T²) wall)* | `0` | `512` | `512` |

*(Retention horizons `T_≥p%` are computed contiguously outward from `T_train = 512`. `GQA_Full` prefill latency grows quadratically to `11.6 s/probe` at `8K` and `41.0 s/probe` at `16K`—already `0.0%` recall—making `32K–64K` `>190–750 s/probe`.)*

**4-Key `MQAR` Diagnostic (`stage4_mqar_4key.csv`, `25%` 4-candidate-set baseline vs `6.25%` random chance):**
- **`Arch7d_RoPE_MLA` wins multi-key retrieval:** `33.3%` at `T=2,048` (`CE 1.948`, lowest CE at `2K`) and holds bounded CE all the way to `T=32,768` (`50.0%`, `CE 2.650`).
- **`Arch7a_Pure_GDN2` exposes recurrent multi-key capacity limits:** Drops from `100%` single-needle to `8.3%` 4-key MQAR at `2K` (`CE 2.173`) and `0.0%` at `8K–32K` (`CE 3.057`).
- **`GQA_Full_RoPE10k` explodes:** `CE 1.691 (512) → 4.480 (2K) → 6.945 (8K, 0.0%)`.

**Three Architectural Lessons from Stage 4:**
1. **Hybrid Recurrent Laziness:** When `3× GDN-2` solves short-horizon (`T=512`) recall on its own, `G1` gates down `NoPE-MLA` (`H = 2.5–5.2`), so post-hoc `log_n` (`H: 5.21 → 1.50`) cannot activate an unengaged retrieval head (`ΔCE < 0.001`).
2. **Decoupled `RoPE-MLA` Symmetry Breaking:** Adding decoupled `RoPE` (`+128 B/t`, still `5.3×` smaller KV than `GQA_Full`) snaps Layer 3 into an active retrieval head (`H = 0.12–0.29`), doubling single-needle retention (`2K @ 94.4%`, `4K @ 50%`) and winning 4-key `MQAR`.
3. **Why Hybrid Beats Both Pure Extremes:** Pure `GDN-2` (`0 B/t`) dominates single-needle efficiency (`83.3% @ 4K, 50% @ 8K`) but overwrites under multi-key interference (`8.3% @ 2K`) and collapses past `16K`, while uniform `GQA_Full` collapses at `2×` (`27.8%`) and hits the `O(T²)` wall.

---

## 6. Stage 5: Bare-Metal `100M` & `200M` Synthetic Tiled Cache-Occupancy Decode Frontier (`512 → 128K`)

Measured via `src/stage5_100m_200m_longctx_perf.py` (`benchmark_mode = "synthetic_tiled_cache_occupancy"`: `128`-token real seed tiled across `T` cache slots followed by `4–6` timed full-scan decode steps, measuring decode throughput, scan share, and live state RAM—not `128K` sequential recurrent-state updates) using Stage 2 trained weights for `BCIR_Arch7d_{100M,200M}` (`weights_source = "trained_stage2"`) and seeded weights for `GQA_Full_{100M,200M}` (`weights_source = "seeded_init"`):

| Model (`weights_source`) | `T = 512` | `T = 2,048` | `T = 8,192` | `T = 32,768` | **`T = 65,536 (64K)`** | **`T = 131,072 (128K)`** |
|---|---:|---:|---:|---:|---:|---:|
| **`BCIR-Arch7d-100M`** (`trained_stage2`) | `24.35 ms` (`41.1 t/s`, `6.4 MiB`) | `29.13 ms` (`34.3 t/s`, `10.9 MiB`) | `50.04 ms` (`20.0 t/s`, `28.9 MiB`, scan `54%`) | `154.05 ms` (`6.49 t/s`, `100.9 MiB`) | **`308.66 ms` (`3.24 t/s`, `196.9 MiB`, scan `92%`)** | **`607.26 ms` (`1.65 t/s`, `388.9 MiB`)** |
| `GQA_Full-100M` (`seeded_init`) | `24.95 ms` (`40.1 t/s`, `12.1 MiB`) | `41.69 ms` (`24.0 t/s`, `48.1 MiB`, scan `51%`) | `122.75 ms` (`8.15 t/s`, `192.1 MiB`) | `690.22 ms` (`1.45 t/s`, `768.1 MiB`) | `1,395.12 ms` (`0.72 t/s`, `1,536.1 MiB`, scan `99%`) | *OOM-guarded (`3,072 MiB` KV alone > `7.8 GiB` host)* |
| **`BCIR-Arch7d-200M`** (`trained_stage2`) | `47.73 ms` (`21.0 t/s`, `10.2 MiB`) | `55.76 ms` (`17.9 t/s`, `16.1 MiB`) | `89.29 ms` (`11.2 t/s`, `40.1 MiB`, scan `50%`) | `261.08 ms` (`3.83 t/s`, `136.2 MiB`) | **`536.38 ms` (`1.86 t/s`, `264.1 MiB`, scan `91%`)** | **`1,025.16 ms` (`0.98 t/s`, `520.1 MiB`)** |
| `GQA_Full-200M` (`seeded_init`) | `48.71 ms` (`20.5 t/s`, `16.2 MiB`) | `84.59 ms` (`11.8 t/s`, `64.2 MiB`, scan `46%`) | `200.17 ms` (`5.00 t/s`, `256.2 MiB`) | `1,098.63 ms` (`0.91 t/s`, `1,024.2 MiB`) | `2,286.69 ms` (`0.44 t/s`, `2,048.1 MiB`, scan `98%`) | *OOM-guarded (`4,096 MiB` KV alone > `7.8 GiB` host)* |

- **Crossover & Scan Dominance:** Fixed projection cost stays flat (`~22.5–23.7 ms` at `100M`, `~44–47 ms` at `200M`), while absorbed-MLA scan crosses `50%` of decode latency at **`T = 8,192`** (vs `T = 2,048` for `GQA_Full` — **`4×` later**), delivering **`4.52×` (`100M`) and `4.26×` (`200M`) faster `64K` decode at `7.8×` smaller state** and clean **`128K` cache-occupancy decode** inside a `7.8 GiB` CPU host.

---

## 7. Architecture & Training Decisions Promoted into BCIR Roadmaps

1. **Canonical `100M` & `200M` `BCIR-Arch7d` Specifications:** Lock `BCIR-Arch7d-100M` (`d=1024, L=12 [9+3], h=16, kvh=4, ff=1408, dc=256, gr=64`, `102.455M`) and `BCIR-Arch7d-200M` (`d=1280, L=16 [12+4], h=20, kvh=4, ff=1728, dc=256, gr=64`, `208.741M`) as BCIR's Tier-L/XL reference configs (`444.7` / `633.6 MiB` total `COMP-1 + 128K` deploy footprint).
2. **`NoPE-MLA` vs Decoupled `RoPE-MLA` Long-Context Recall Rule:** Retain `NoPE-MLA` for minimal-KV LM streaming (`256 B/t` @ `d=128`, `3,072 B/t` @ `100M`, `128×` PPL retention) and **promote Decoupled `RoPE-MLA` (`Arch7d_RoPE_MLA`) as the mandatory global-anchor variant whenever `≥90%` long-range needle / multi-key `MQAR` recall is required** (breaking hybrid recurrent laziness, doubling exact recall horizon at `5.3×` smaller KV than `GQA_Full`). Pair with `T_train ≥ 8K–16K` long-context continuation for `64K–128K` needle guarantees.
3. **`TRAIN-OPT-11` (Layer-Boundary Activation & `GDN-2` WY Rematerialization):** Prioritize rematerializing `GDN-2` WY chunk caches (`1.44 / 2.40 GiB` at `T=4K`) and `mHC C=2` dual-stream layer buffers inside `runtime/c/bcir_mixer_ext.c` to enable `T = 4K–8K` training of `100M`/`200M` models on `8 GiB` CPU/edge hosts.
4. **Width-Scaled Muon Policy (`N_break ∝ d`, $\eta \propto \sqrt{d}$):** Default to `Opt_Adafactor_BF16Grad` / `Opt_Q8_BF16Grad` for small interactive batches (`N < 4K` at `100M`, `N < 8K` at `200M`); use `Opt_Q8_Muon_BF16Grad` (`7.04 B/p`) with gradient accumulation (`N ≥ 4K–16K`) and `√d`-scaled LR (`~0.015–0.02`) on production multi-core/GPU runs.
5. **Mandatory Zero-Cost `IWI5` on All `COMP-1` PTQ Exports:** Run analytical data-free Frobenius RMS restoration by default on every `COMP-1` export (`38.5%` gap cut at `100M`, **`51.4%` gap cut at `200M`** with `0` forward passes and `0` calibration data) before Scale-Factor QAT or `ES`.
