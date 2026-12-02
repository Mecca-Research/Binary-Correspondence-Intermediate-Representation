# BCIR-FP 400M Floating-Point, OCP MX v1.0, MPAT & AEDACI Empirical Report (2026-12-01)

> Dated 2026-12-01, non-normative empirical performance and numerical-architecture report.
> Consolidates the bare-metal ISO C11 **405.055M (`BCIR-Arch7d-400M`)** floating-point,
> OCP Microscaling (MX) v1.0, `Philox4x32-10` stochastic rounding, **MPAT** (`CGD`, `APT`,
> compensated reductions, backward propagation vs exact whole-layer Pareto DAG), and **AEDACI**
> safe-boundary guard study archived in `Mecca-Research/Modular-AI`
> ([PR #234](https://github.com/Mecca-Research/Modular-AI/pull/234), pinned commit
> `c6a9058887868143c865d877913d9f02404c16a9`, directory
> `BCIR Model Training/bcir-fp-400m-precision-study/`).
>
> Companion BCIR code and roadmaps:
> - Opt-in exact rational numerical contracts and Pareto DAG planner (Phases NC-1–NC-4):
>   [`bcir/kbcir/precision_contracts.py`](../../bcir/kbcir/precision_contracts.py),
>   [`bcir/tests/test_precision_contracts.py`](../../bcir/tests/test_precision_contracts.py)
> - Numerical contract specification and adoption roadmap:
>   [BCIR_NUMERICAL_CONTRACT_AND_PRECISION_PROPAGATION_2026-11-23.md](BCIR_NUMERICAL_CONTRACT_AND_PRECISION_PROPAGATION_2026-11-23.md)
> - Architecture build roadmap:
>   [BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md](BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md)
> - Training strategy and precision policy (`P1–P6`) roadmap:
>   [BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md](BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md)

---

## 0. Executive Summary & Architecture Decision Matrix

The `BCIR-FP` specification (backed by earlier `MPAT` and `AEDACI` proposals) states that **no
single number format wins universally**; numerical precision must be partitioned by tensor role,
hardware execution cost, and verifier-enforced error contracts (`P1–P6`). Scaling BCIR's hybrid
`Arch7d` architecture (`3:1` Gated DeltaNet `GDN-2` + Multi-Head Latent Attention `MLA`) to
**`405.055M` parameters (`20L`, `d = 1536`, `h = 24`, `ff = 2368`, `d_c = 256`)** in freestanding
ISO C11 (`AVX2` + `FMA` + `F16C`, `-ffp-contract=off`, linked against BCIR's freestanding
[`runtime/c/bcir_rng.c`](../../runtime/c/bcir_rng.c) `Philox4x32-10` PRNG, with full exact
reverse-mode mixer AD verified by central finite differences to `cos = 0.9999995`) and testing
every `BCIR-FP` §7 experiment yields eight decisive engineering verdicts:

| Research Proposal | Empirical Verdict at 400M / 10M / Microkernel Scale | BCIR Adoption Decision |
|---|---|---|
| **Role-heterogeneous precision (`BCIR-FP` §3)** | Isolated 100%-role-quantized ablation (non-selected roles kept `FP32`) shows `Embed+Head` (`0.19%` params) is **`112.4×`** (`MXFP4` `KL/M`) / **`475.1×`** (`COMP-1` `|ΔCE|/M`, `144×` `KL/M`) more sensitive per parameter than `MLP_SwiGLU_20L`. In live 400M training, **`RoleHetero_BCIR_FP` achieves the #1 best test CE (`4.8530`, `-0.0737` vs FP32)** while cutting underflows `> 40%` vs uniform `MXFP8`. | **ADOPT (Default Policy):** Keep `Embed/Head/Norm/MLA` high-precision (`FP32`/`FP16`/`BCIRQ8`), `GDN-2` mid (`BF16`/`BCIRQ8`), compress `MLP` (`MXFP6_E2M3` / `MXINT8` / `COMP-1`). |
| **Hardware-qualified latent-cache packed decode (`BCIR-FP` §2D/§4)** | With **100% packed weights** (all linear + norm/Canon-AC/MLA/GDN auxiliary tensors decoded from packed storage) and true compressed MLA latent caching (`mla_c_cache[5][T][256] = 5,120 B/tok`), hardware `F16C` `FP16_RNE` runs **`1.36×`** (`Arch7d-400M`, `11.46 tok/s`) to **`1.30×`** (`GQA_Full-400M`, `12.71 tok/s`) faster than `FP32` at `KL = 3.51e-6` (`67×` tighter than `BF16`). `BCIRQ8_v1` (`8.50 bpw`, `410.4 MiB`) cuts RAM `3.77×` at `0.80×–0.81×` speed. SW-emulated `FP8`/`MXFP8`/`MXFP4` run `2.4×–11.7×` slower without native tensor cores. | **ADOPT (`P1` Hardware Gate):** Select `FP16` (`F16C`) or `BCIRQ8`/`MXINT8` on AVX2 CPUs; emit `FP8`/`MXFP6_E2M3`/`MXFP4` only when native silicon lowering is present. |
| **OCP MX v1.0 mantissa vs exponent (`MXFP6_E2M3` vs `E3M2`) & P4 co-gating** | Quantizing 100% of all `405.055M` parameters per role, **`MXFP6_E2M3` (`6.25 bpw`, `KL_f64 = 1.19e-2`, `91.7%` top-1) beats `MXFP8_E4M3` (`1.48e-2`, `87.5%` top-1) at `24%` fewer bytes** and beats `MXFP6_E3M2` (`5.90e-2`) by `5.0×`. Co-gated `P4` (`|ΔCE| ≤ 0.04`, `KL_f64 ≤ 0.01`, `top-1 ≥ 90%`, `0` nonfinites) passes exactly `8/22` faithful configs (`FP64`/`FP32`/`FP16*`/`BF16*`/`MXINT8`/`BCIRQ8_v1`) while blocking logit-damped `MXFP4` (`ΔCE = -0.346` / `-0.439`, `KL = 0.234` / `0.608`, `22.9%–31.2%` top-1 flips). | **ADOPT:** Prefer `MXINT8`/`BCIRQ8` (8b) and `MXFP6_E2M3` (6b) over `E5M2`/`E3M2` for block-scaled weights, and **require `P4` to co-gate `KL_f64` + top-1 alongside `|ΔCE|`**. |
| **Uncalibrated 20L `COMP-1` + Data-Free `IWI5` RMS scaling (Honest Negative)** | Exact 2-bitmap Dual-SVID `COMP-1` deploy fits `Arch7d-400M` in `242.2 MiB` (`5.02 bpw`, `6.38×`). On the 12-step 20L checkpoint, blind data-free `IWI5` (`mean_gamma = 1.1514`) **degrades CE by `+0.11455` nats (`5.1407 → 5.2552`, `KL = 2.051 → 2.113`)** by over-sharpening noisy logits across 60 uncalibrated SwiGLU matrices. | **GATE BY VALIDATION / QAT:** Never enable `IWI5` blindly at 20L depth without held-out validation gating or QAT/temperature calibration. |
| **MPAT `CGD` Kahan vs `Philox-SR` (`BCIR-FP` §2E / Exp C3)** | On 2-seed `10M` cosine training (strictly-within-budget `<=` equal-wall-time checkpoints), **`BF16_Master_Kahan_CGD` reaches `3.1598` eqTime CE (`15.5 st`, `941 ms/st`) — `2.00×` faster** than `BF16_Master_PhiloxSR` (`4.2855` eqTime @ `7.5 st`, `1,886 ms/st`) and beating `BF16_Master_RNE` (`3.4844`). Even with exact SR counter replay, `MXFP4_E2M1_PhiloxSR` degrades eqTok CE by `+0.0333` nats vs `MXFP4_E2M1_RNE`. In 10K-step swamping sweeps, `BF16+Kahan` beats `BF16+SR` by `10×–10^6×`. | **ADOPT (`CGD` over `SR` on CPU):** Use Kahan/Neumaier compensated master updates as the deterministic default for low-precision masters; keep `Philox-SR` opt-in for master updates only (never coarse 4-bit forward weights). |
| **MPAT Exact Whole-Layer Pareto DAG Solver (`BCIR` Phase NC-3 / Exp B)** | Probing **complete residual layers** (`mixer + MLP`) on the 20L `405.055M` activation stream with **unclipped measured amplification** (`lip_clipped = false`, empirical-probe calibration DAG), `optimize_precision_pareto` solves all 7 budgets in `34–262 ms`, cutting planned storage **`-11.9%` to `-16.7%` vs `propagate_precision`** and **up to `-27.4%` vs Uniform**, while rejecting `100%` of stochastic/predicted distractors. | **SHIPPED (`bcir/kbcir/precision_contracts.py`):** Exact `Fraction` Pareto DP solver verified in `test_precision_contracts.py`. |
| **Smart Tensor / `NEC-Net` (`BCIR-FP` §1 / Exp A)** | On deployed `MXFP4` and 2-bitmap Dual-SVID `COMP-1`, `NEC-Net` cuts in-dist error `2.30×–2.40×` (`0.1153 → 0.0500` MXFP4; `0.3643 → 0.1520` `COMP1_DualSVID`), but **blows up worse than raw uncompensated quantization** under Laplace tails (`+42%–84%` MXFP4; `+28%–50%` `COMP1_DualSVID`) and `20×` outlier channels (`0.1284` / `0.3844–0.4079`), while `Det-SVD` and `IWI5` remain strictly improving and scale-equivariant. | **REJECT from Proof Path:** Keep learned corrections strictly outside BCIR's deterministic verification boundary; use `Det-SVD` and validation-gated `IWI5` for certified residuals. |
| **AEDACI Safe-Boundary Guard (`BCIR-FP` Exp C1/C2) & Full-Matrix Verifier-Gated Selector (Exp D)** | Eliminates `4,640%` naive FP32 dot error at `κ = 10^8` (`0.00` err) and cuts 2D wedge residual `8,500×–470,000×`; **however**, on scalar x86-64 CPUs `Always-FP64` (`3.4–4.1 ns/op`) beats per-op branched AEDACI (`6.2–17.4 ns/op`). In Exp D over `100` **full contiguous `400M` matrices** with intact MX32 blocks and live OOD feature re-extraction, unverified ML leaks **`11/100` (`Tight_MX8`) / `7/100` (`Mid_MX6`) / `1/100` (`OOD_12x`)** violations; BCIR Verifier-Gated holds **`0/100` independent post-gate violations** while saving **`-22.5%` storage** at the MX6 boundary (`151.4` vs `195.3 MiB`). | **ADOPT WITH HARDWARE BOUNDARY:** Use `Always-FP64` for scalar x86-64 wedge/Gram ops; apply `FallbackGuardContract` (Phase NC-4) strictly to tile-amortized SIMD/GPU/NPU ops; gate all offline ML selectors with BCIR's deterministic full-matrix verifier. |

---

## 1. Gate-0 Provenance, Exact Mixer AD Verification & 400M Sizing Atlas

### Host & Verification Gate (`stage0_gate0_verify.json`)
- **Host:** Intel Xeon CPU @ 2.30 GHz (`2` cores, `AVX2` + `FMA` + `F16C`, `7.8 GiB` RAM, Linux 6.18.57 x86_64).
- **Production build:** GCC 13.3.0 `-std=c11 -O3 -mavx2 -mfma -mf16c -ffp-contract=off -fno-math-errno -Wall -Wextra -Wpedantic -Werror`.
- **Sanitizer build:** Clang 23.1.6 `-fsanitize=address,undefined -fno-omit-frame-pointer -Werror` → **`PASS` (`0` leaks, `0` UB across all 17 formats, `quantize_weights_by_role`, and all 8 packed decode formats)**.
- **Bitwise determinism, exact AD & latent-cache decode parity:**
  - `1T == 2T` produces **`0` forward** and **`0` training** bit diffs.
  - Shared `forward_layer_f32` (including `Canon-AC` and `MLA` per-head QK-Norm): `train_step(lr=0)` vs `eval_seq` CE diff = **`0.0e+00`**.
  - **Central finite-difference gradient check across EVERY parameter role:** `Arch7d_Mini` **cosine = `0.9999995`**, `max_rel_err = 0.00364` across `29` roles (within the `0.5 ULP_BF16 = 0.0039` gradient-storage floor); `GQA_Mini` **cosine = `0.9999998`**, `max_rel_err = 0.00247` across `18` roles.
  - **Stateful latent-cache packed `FP32` decode vs `bcir_fp_model_eval(FP32)`:** max abs logit diff = **`4.77e-7` (`Arch7d_Mini`) / `0.0e+00` (`GQA_Mini`)** (`top1 = 1`), runtime KV/recurrent buffer sizes are asserted **byte-for-byte equal** to atlas accessors, and sub-BF16 auxiliary-weight perturbation witnesses (`packed_bf16_aux_weight_diff = 0.019933` / `0.013892`) prove `norm1`/`norm2`/`canon`/`bg1`/`wa1..wb2`/`final_norm` decode strictly from packed storage.
  - **Extreme-magnitude & guard witnesses:** nonfinite preservation and tiny-tensor `[1e-38f, 0, ...]` finite `double`-precision scaling pass across all `17/17` formats; Kahan+AEDACI RMSNorm guards `1e20f` inputs in BOTH forward (`72/72` escalations, `0` nonfinites) AND backward (`final_norm` max grad = `0.0845`, strictly nonzero `L0.norm1` grad); MPAT APT escalates `act_fmt`/`grad_fmt` alongside `layer_fmts` (`0` FP16 subnormals after FP32 escalation).
  - `Philox4x32-10` counter-SR cuts `BF16` rounding bias `858.3×` (`0` chunked counter-replay bit diffs) and `MXFP4` bias `364.6×`, with deterministic per-`(step, layer, tensor)` stream replay across forward, rematerialization, and backward `dX`.
  - `BCIRQ8_v1` (1-byte `int8` + 2-byte `int16` group-32 exponent = `8.50 bpw`, matching [`decoder_program.py`](../../bcir/frontends/models/decoder_program.py) and `"POW2_I16"` in [`precision_contracts.py`](../../bcir/kbcir/precision_contracts.py)) obeys exact $|w - \hat w| \le 2^{e-1}$ (`max_bound_ratio = 0.999997` on normal weights, `0.847` on `3e38f`/`FLT_MAX` with `0` clips).

### Canonical 400M Sizing & 128K Context Footprint (`stage1_400m_sizing_atlas.csv`)

`COMP-1` deploy footprints count the exact physical 2-bitmap Dual-SVID representation (`2` full 1-bit sign bitmaps + `2(r+c)+2` FP16 scales per MLP matrix) plus `BCIRQ8_v1` (`8.50 bpw`) on non-MLP roles. For `BCIR_Arch7d_400M_NoPE` and `GQA_Full_400M`, the KV and recurrent/Canon-AC state figures match the live runtime buffers allocated in `bcir_fp_model_packed_decode_bench` byte-for-byte (`BCIR_Arch7d_400M_RoPE` is an analytical sizing row adding `32` decoupled RoPE dimensions per MLA layer):

| Model | Params (M) | Layout (`d / L / h / ff / d_c`) | FP32 Weights | FP32 AdamW | AdaBF16 Train | COMP-1 Deploy (2-Bitmap) | KV B/tok | 128K State | COMP-1 + 128K |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`BCIR_Arch7d_400M_NoPE`** | **405.055** | `1536 / 20 (15+5) / 24 / 2368 / 256` | 1,545.2 MiB | 6,180.7 MiB | **2,323.9 MiB** | **242.2 MiB (6.38×)** | **5,120** | **646.1 MiB** | **888.3 MiB** |
| **`BCIR_Arch7d_400M_RoPE`** | 405.547 | `1536 / 20 (15+5) / 24 / 2368 / 256+32` | 1,547.0 MiB | 6,188.2 MiB | 2,326.7 MiB | 242.7 MiB (6.37×) | 5,760 | 726.1 MiB | 968.8 MiB |
| `GQA_Full_400M` | 405.985 | `1536 / 20 / 24 (4 KV) / 3200` | 1,548.7 MiB | 6,194.8 MiB | 2,329.3 MiB | 183.9 MiB (8.42×) | 40,960 | **5,120.5 MiB** | **5,304.4 MiB** |

At `405M` parameters, standard FP32 AdamW (`6,181 MiB` persistent plus activations) overflows a `7.8 GiB` host, whereas `TRAIN-OPT-11` layer-boundary checkpointing paired with bias-corrected `Adafactor-BF16Grad` (`2,324 MiB` persistent, `< 3.26 GiB` peak RSS) executes full `405.055M` forward, exact reverse-mode backward, and optimizer steps cleanly on CPU. At 128K context, `BCIR-Arch7d-400M` cuts KV+recurrent state **`7.93×`** vs `GQA_Full-400M` (`646.1 MiB` vs `5,120.5 MiB`), keeping total exact 2-bitmap `COMP-1` weights plus 128K context at **`888.3 MiB`**.

---

## 2. True Latent-Cache Packed-Storage 400M Decode vs 17-Format PTQ Atlas (`Stages 1 & 3`)

### True Stateful Latent-Cache Packed-Storage 400M Single-Token Decode (`stage1_400m_packed_decode.csv`)

Every candidate stores **100% of model weights** (embeddings, norms, `Canon-AC`, `MLA` `bg1`, `GDN-2` `wa1`/`wa2`/`wb1`/`wb2`, and all linear projections) in its counted packed physical representation, executes the complete stateful autoregressive decoder with **true compressed MLA latent caching (`mla_c_cache[5][T][256] = 5,120 B/tok`, zero expanded K/V cache, on-the-fly `W_uk`/`W_uv` latent reconstruction + per-head QK-Norm + `G1` gate)**, `GDN-2` recurrent state (`15` layers) + `Canon-AC` ring buffer (`20` layers, `6.09 MiB` total), and compares logits against `bcir_fp_model_eval(..., FP32)`:

| Model | Format | BPW | Packed MiB | ms/tok | tok/s | vs FP32 | KL vs FP32 | Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Arch7d-400M` | `FP32` | 32.00 | 1,545.2 | 118.59 | 8.43 | 1.00× | `0.00e+00` | 1 |
| `Arch7d-400M` | **`FP16_RNE` (hw F16C)** | 16.00 | 772.6 | **87.29** | **11.46** | **1.36×** | **`3.51e-06`** | **1** |
| `Arch7d-400M` | `BF16_RNE` | 16.00 | 772.6 | 87.76 | 11.39 | 1.35× | `2.35e-04` | **1** |
| `Arch7d-400M` | `MXINT8` | 8.25 | **398.4** | 137.98 | 7.25 | 0.86× | `4.80e-03` | 0 |
| `Arch7d-400M` | **`BCIRQ8_v1`** | 8.50 | **410.4** | 147.46 | **6.78** | **0.80×** | `4.57e-03` | 0 |
| `Arch7d-400M` | `FP8_E4M3` (SW unpack) | 8.00 | 386.3 | 280.86 | 3.56 | 0.42× | `4.18e-02` | 0 |
| `Arch7d-400M` | `MXFP8_E4M3` (SW unpack) | 8.25 | 398.4 | 348.98 | 2.87 | 0.34× | `6.23e-02` | 1 |
| `Arch7d-400M` | `MXFP4_E2M1` (SW unpack) | 4.25 | 205.2 | 1,386.08 | 0.72 | 0.09× | `4.64e-01` | 0 |
| `GQA_Full-400M` | `FP32` | 32.00 | 1,548.7 | 102.25 | 9.78 | 1.00× | `0.00e+00` | 1 |
| `GQA_Full-400M` | `BF16_RNE` | 16.00 | 774.4 | **77.82** | **12.85** | **1.31×** | `3.93e-05` | 1 |
| `GQA_Full-400M` | `FP16_RNE` (hw F16C) | 16.00 | 774.4 | 78.70 | 12.71 | 1.30× | **`5.30e-07`** | 1 |
| `GQA_Full-400M` | `BCIRQ8_v1` | 8.50 | 411.4 | 126.27 | 7.92 | 0.81× | `7.03e-04` | 1 |
| `GQA_Full-400M` | `MXFP4_E2M1` (SW unpack) | 4.25 | 205.7 | 1,320.13 | 0.76 | 0.08× | `1.33e-01` | 0 |

### 17-Format 400M PTQ Sweep vs True `IEEE binary64` (`FP64`) Oracle (`stage3_400m_17fmt_sweep.csv`)

On the live-trained `405.055M` checkpoint (12 steps `FP32_Ref`, `test CE = 4.89684` on the held-out `T = 128` tail; exact `FP64` vs `FP32` divergence on `T = 48`: `max_logit = 1.23e-5`, `KL = 1.46e-12`), quantizing **100.00% (`405,055,232 / 405,055,232`) of parameters per role** via `bcir_fp_model_quantize_weights_by_role` and enforcing co-gated P4 (`p4_cogated_pass`: `|ΔCE| ≤ 0.04`, `KL_f64 ≤ 0.01`, `top-1 ≥ 90%`, `0` nonfinites):

| Format / Policy | Eff. BPW | Artifact MiB | Test CE (`T=128`) | ΔCE vs FP32 | `KL` vs `FP64` | Top-1 vs `FP64` | Co-Gated `P4` Verdict (`p4_cogated_pass`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `FP32` | 32.00 | 1,545.2 | 4.89684 | `+0.00000` | `1.46e-12` | 100.0% | **PASS** |
| **`FP16_RNE`** | 16.00 | 772.6 | 4.89670 | `-0.00014` | **`6.70e-07`** | **100.0%** | **PASS (`61×` tighter than BF16)** |
| `BF16_RNE` | 16.00 | 772.6 | 4.89532 | `-0.00152` | `4.06e-05` | 97.9% | **PASS** |
| **`MXINT8`** | 8.25 | 398.4 | 4.90189 | `+0.00506` | **`9.12e-04`** | **93.8%** | **PASS** |
| **`BCIRQ8_v1`** | 8.50 | 410.4 | 4.90284 | `+0.00601` | **`9.43e-04`** | **93.8%** | **PASS (`0` overflow clips)** |
| `FP8_E4M3` | 8.00 | 386.3 | 4.87040 | `-0.02643` | `1.04e-02` | 89.6% | FAIL (`KL > 1e-2`, `top-1 < 90%`) |
| **`MXFP6_E2M3`** | **6.25** | **301.8** | 4.81228 | `-0.08455` | **`1.19e-02`** | **91.7%** | FAIL PTQ (**beats `MXFP8_E4M3` at `-24%` B**) |
| `MXFP8_E4M3` | 8.25 | 398.4 | 4.77739 | `-0.11945` | `1.48e-02` | 87.5% | FAIL (`4.46M` overflow clips) |
| `MXFP8_E5M2` | 8.25 | 398.4 | 4.79800 | `-0.09884` | `5.90e-02` | 87.5% | FAIL (`KL` `64×` worse than Q8) |
| `MXFP6_E3M2` | 6.25 | 301.8 | 4.79839 | `-0.09844` | `5.90e-02` | 87.5% | FAIL (`5.0×` worse than `E2M3`) |
| `MXFP4_E2M1` | 4.25 | 205.2 | 4.55042 | `-0.34642` | **`2.34e-01`** | **77.1%** | **FAIL (norm-shrinkage drift; CE-only fools gate)** |
| `MXFP4_E2M1_SR` | 4.25 | 205.2 | 4.45762 | `-0.43921` | **`6.08e-01`** | **68.8%** | **FAIL (severe SR drift; CE-only fools gate)** |
| `BCIR_FP_Hetero_Q8_MX6` | 7.29 | 351.9 | 4.83197 | `-0.06486` | `3.12e-02` | 89.6% | FAIL PTQ (QAT / calibration required) |
| `BCIR_FP_Hetero_Q8_MX4` | 6.21 | 299.9 | 4.61579 | `-0.28105` | `1.32e-01` | 83.3% | FAIL PTQ (QAT / calibration required) |
| `COMP1_Raw_PTQ` | 5.02 | 242.2 | 5.14069 | `+0.24385` | `2.05e+00` | 25.0% | FAIL (uncalibrated PTQ) |
| `COMP1_Plus_IWI5_RMS` | 5.02 | 242.2 | 5.25524 | `+0.35840` | `2.11e+00` | 14.6% | **FAIL (`+0.1146` nats worse; requires validation/QAT gate)** |

**Isolated Per-Role Sensitivity Ablation (`stage3_400m_role_sensitivity.csv`):**
Compressing 100% of one tensor role at a time (including its norms/Canon-AC/gate tensors) while preserving all non-selected roles in `FP32` on the `405.055M` model shows:
- **`Embed_and_Head` (`0.79M`, `0.19%` of params):** `MXFP4 KL/M = 6.88e-2` (**`112.4×` MLP**), `COMP-1 |ΔCE|/M = 0.5069` (**`475.1×` MLP**; `COMP-1 KL/M = 1.35` vs `9.37e-3` = `144×` MLP).
- **`GDN2_Recurrent_15L` (`144.69M`, `35.72%`):** `MXFP4 KL/M = 1.63e-4` (`0.27×` MLP), `COMP-1 |ΔCE|/M = 1.29e-3` (`1.21×` MLP).
- **`MLA_GlobalAnchor_5L` (`41.34M`, `10.21%`):** `MXFP4 KL/M = 1.80e-4` (`0.29×` MLP), `COMP-1 |ΔCE|/M = 8.84e-4` (`0.83×` MLP).
- **`MLP_SwiGLU_20L` (`218.24M`, `53.88%`):** baseline `1.0×` sensitivity carrying the majority of weight bytes (`MXFP4 KL/M = 6.12e-4`, `COMP-1 |ΔCE|/M = 1.07e-3`).

---

## 3. Live 400M & Multi-Seed 10M Training Frontier (`Stage 2`)

### Live `405.055M` Mixed-Precision Training (`stage2_400m_training_frontier.csv`)
Across 9 live `BCIR-Arch7d-400M` policies plus `GQA_Full_400M` (`T = 32`, `lr = 1.5e-5`, `grad_clip = 1.0`, `AdaBF16`, exact reverse-mode mixer AD + deterministic Philox-SR counter replay, 4 matched steps + 12-step `FP32_Ref` export):
- **`BCIR-Arch7d-400M` (`FP32_Ref`)** reaches **`test CE = 4.9267` (`PPL = 137.93`)** at `10,085 ms/st` (`3.17 tok/s`, `0` exceptions) — **outperforming parameter-matched `GQA_Full_400M` (`5.1240`, `PPL = 168.00`) by `-0.1973` nats** on identical batches while cutting 128K KV state **`7.93×`**.
- **`RoleHetero_BCIR_FP`** (FP32 Embed+MLA, BF16 GDN-2, MXFP8 MLP, Kahan RMSNorm, AEDACI guard) achieves the **#1 best 400M held-out CE across all 9 policies (`4.8530`, `PPL = 128.13`, `ΔCE = -0.0737` vs FP32)** while cutting underflows/subnormals `> 40%` relative to uniform `MXFP8` (`4,604` vs `8,233` underflows) and `29,184×` relative to `MXFP4`.
- **`FP16_RNE_Compute`** (`4.9273`, `+0.0006`) triggers **`8,910,203` subnormals** and **`4,261` underflows to zero** in 4 steps (vs **`0`** in `BF16_RNE_Compute` `4.9134`).
- **`MXFP4_E2M1_RNE`** (`5.0716`, `+0.1449`) triggers **`51.35M` overflow clips, `134.36M` underflows, and `260.89M` subnormals** (`446.6M` total exception events in 4 steps, `0` nonfinite).

### Multi-Seed `10M` Equal-Token vs Equal-Wall-Time Frontier (`stage2_10m_multiseed_trajectories.csv`)
Over 2 seeds (`42, 137`), 20 cosine-scheduled steps (`lr = 4e-4 → 4e-5`, `T = 128`, `2,560` tokens/seed), where equal-wall-time strictly evaluates the **last checkpoint whose cumulative wall time satisfies `<= fp32_wall_budget_s`**:
1. **`BF16` Master Swamping vs `MPAT CGD` vs `Philox-SR`:** **`BF16_Master_Kahan_CGD`** reaches `3.1088` equal-token CE (`+0.0015` vs `FP32_Ref` `3.1073 ± 0.0734`) and **`3.1598` equal-wall-time CE (`15.5 st`, `941.1 ms/st`)**, outperforming `BF16_Master_RNE_Swamp` (`3.4844` eqTime @ `12.0 st`) and running **`2.00×` faster** than software `BF16_Master_PhiloxSR` (`1,885.6 ms/st`, **`4.2855` eqTime CE @ `7.5 st`**).
2. **`MXFP4` Forward Operand Variance:** Even with deterministic forward/backward Philox-SR counter replay, **`MXFP4_E2M1_PhiloxSR` (`3.1269`) degrades equal-token CE by `+0.0333` nats relative to `MXFP4_E2M1_RNE` (`3.0937`)** and collapses to `4.7075` at equal wall time, confirming `BCIR-FP` §2E that SR removes bias in master updates (`BF16_Master_PhiloxSR` `-0.0050` nats vs `BF16_Master_RNE`) but hurts coarse 4-bit forward operands.
3. **`RoleHetero_BCIR_FP`** delivers the strongest sub-16-bit equal-wall-time CE (`3.3693` at `12.0` steps; `3.0931` eqTok) with `30,000×` fewer underflows than `MXFP4` (`1,076` vs `32.59M`).

---

## 4. `BCIR-FP` §7 Experiments A–D: `NEC-Net`, Unclipped Whole-Layer Pareto DAG, `AEDACI`, `CGD` & Full-Matrix Verifier Gate

- **Experiment A (Smart Tensor `NEC-Net` vs `IWI5` & `Det-SVD`, `stage4_expA_necnet_ood.csv`):**
  On frozen trained `400M` Layer 0 (`w1`) and Layer 18 (`w2`) `512×512` MLP blocks quantized with the **deployed C11 `MXFP4_E2M1` and 2-bitmap Dual-SVID `COMP1_DualSVID` (`bcir_fp_comp1_svid_matrix`)** routines, matched-byte (`64 KiB`) `NEC-Net r=16` cuts in-distribution `MXFP4` error `2.30×` (`0.1153 → 0.0500`) and `COMP1_DualSVID` error `2.40×` (`0.3643 → 0.1520` L0; `0.3600 → 0.1641` L18), outperforming `Det-SVD r=16` (`0.1092` / `0.3365`). Under OOD stress, however, `NEC-Net` **actively degrades accuracy worse than raw uncompensated quantization** on both Laplace heavy tails (`0.1671` `+42%` / `0.2160` `+84%` MXFP4 vs Base `0.1178`; `0.4598–0.5413` `+28%–50%` `COMP1_DualSVID` vs Base `0.359–0.360`) and `20×` outlier channels (`0.1284` MXFP4 / `0.3844–0.4079` `COMP1_DualSVID`), whereas `Det-SVD r=16` (`0.1083` / `0.3399` / `0.3263`) and 4-byte `IWI5` (`0.3611` / `0.3459`) stay strictly improving and exact under `5×` scale shifts (`0.1092 → 0.1092`, `0.3365 → 0.3365`).
- **Experiment B (`MPAT` Conservative vs `BCIR` Exact Whole-Layer Pareto DAG, `stage4_expB_400m_pareto_dag.csv`):**
  Probing **complete residual layers** (`RMSNorm1 + Canon-AC + GDN-2/MLA mixer + RMSNorm2 + SwiGLU MLP`, advancing along the true full-model activation stream) and preserving the **exact unclipped measured layer amplification** (`lip_clipped = false`, including Layer 1 `1.7265` and Layer 2 `1.3718`, explicitly scoped as an **empirical-probe calibration DAG** for planner comparison rather than a worst-case global Lipschitz proof over unseen inputs): [`optimize_precision_pareto`](../../bcir/kbcir/precision_contracts.py) solves all 7 budgets in **`34–262 ms`** (rejecting `100%` of injected `Philox-SR` and `NEC-Net` distractors), beating [`propagate_precision`](../../bcir/kbcir/precision_contracts.py) by **`-11.9%` to `-16.7%`** across every budget and uniform formats by **up to `-27.4%`** (`T4_MXFP8_Budget`: `313.9` vs `375.5 Cons / 397.6 Unif MiB`; `T5_Mid_MX8_MX6`: `288.6` vs `342.2 Cons / 397.6 Unif MiB`; `T7_Relaxed_MX4`: `224.7` vs `263.3 Cons / 301.2 Unif MiB`).
- **Experiment C (`AEDACI` Guard, Compensated Reductions & `CGD` Swamping, `stage4_expC*.csv`):**
  - *C1 (Dot `N = 4096`):* Naive `FP32` reaches `46.4` (`4,640%`) relative error at `κ = 10^8`; Kahan reaches `1.46e-3`; Neumaier, Ozaki-2 EFT, and AEDACI Guard (`κ ≥ 10^3 → FP64`) all achieve `0.00`.
  - *C2 (2D Wedge `c = 10^6`, `200K` trials):* AEDACI tracks true ill-conditioned fractions (`0.0% → 0.11%` through `100.0% → 99.98%`) and cuts max residual `8,500×–470,000×` (`8.70e-2 → 1.85e-7`), **but** on scalar x86-64 hardware `Always-FP64` (`3.4–4.1 ns/op`) outperforms branched conditional AEDACI (`6.2–17.4 ns/op`, peaking at 50% branch misprediction).
  - *C3 (`10,000`-step Swamping):* `BF16-RNE` stalls `100.0%` for step ratio `≤ 10^-3`; `BF16+Kahan` (`MPAT CGD`) achieves `0.00` to `1.7e-3` error.
- **Experiment D (Full-Matrix Verifier-Gated Policy Selector, `stage4_expD_verifier_gated_selector.csv`):**
  Across `100` held-out **full contiguous `400M` weight matrices** preserving original 32-element MX block alignment, with live OOD feature re-extraction and independent post-gate verification, an unverified Ridge selector leaks **`11/100` (`11.0%`)** violations at `Tight_MX8_Boundary` (`τ = 0.0312`), **`7/100` (`7.0%`)** at `Mid_MX6_Boundary` (`τ = 0.0546`), and **`1/100` (`1.0%`)** under `12×` outlier spikes (`τ = 0.0300`, even after live RMS/outlier-ratio/kurtosis feature recomputation lets the surrogate self-escalate on most spiked matrices). Passing proposals through BCIR's deterministic full-matrix verifier vetoes every violation (**`0/100` independent violations**) while saving **`-22.5%` storage** over Uniform Safe at the MX6 boundary (`151.4` vs `195.3 MiB`; `Oracle = 148.2 MiB`).

---

## 5. Limitations & Open Scope

1. **400M Token Horizon:** Live `405.055M` training runs (`4–12` steps, `128–384` tokens) validate bare-metal RAM envelopes, exact reverse-mode mixer AD, exception counts, and early convergence, not multi-billion-token Chinchilla convergence.
2. **CPU Emulation of `FP8`/`MXFP`:** The `AVX2`+`F16C` Xeon host lacks native `AVX512_BF16`, `AMX`, and `FP8`/`MXFP4` tensor cores; native hardware speedups for `BF16`/`FP8`/`MXFP` require target-specific silicon benchmarking (`P1`).
3. **Uncalibrated 20L `IWI5`:** Data-free Frobenius rescaling (`IWI5`) on a lightly trained 12-step 20L 400M checkpoint over-sharpens noisy logits (`+0.1146` nats worse); QAT-calibrated 20L `COMP-1 + IWI5` remains future work.
4. **Prior PR #833 Branch Scope:** The earlier 100M/200M long-context study (BCIR PR #833) merged into branch `docs/littlebit-sub1bit-study` rather than `main`; this report and PR #834 stand self-contained directly on `main`.
