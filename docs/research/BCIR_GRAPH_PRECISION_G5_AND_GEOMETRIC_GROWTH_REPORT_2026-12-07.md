# BCIR Graph-Aware Precision (G5), Open Numerical Contracts (N1–N6) and Geometric Growth Models (G1–G4) (2026-12-07)

**Status:** opt-in reference contracts and empirical study complete; no production hot-path lowering changed.
**BCIR implementations:** `bcir/kbcir/precision_contracts.py` (Phase NC-5, 26 unit tests in `bcir/tests/test_precision_contracts.py`) and `bcir/kbcir/geometric_growth.py` (G1–G4 instruments, 5 unit tests in `bcir/tests/test_geometric_growth.py`; both quarantined off the hot import path in `tools/perf/import_graph.py`).
**Companion archive:** `Mecca-Research/Modular-AI` [PR #238](https://github.com/Mecca-Research/Modular-AI/pull/238), commit `72e57b09c846410fe41dae5aed0059a8cf6c2230`, directory `BCIR Model Training/bcir-g5-precision-and-geometric-growth-study/` (C11+AVX2 engine, Stages 0–4 JSON artifacts, 15 `50.48M` exact-AD shards, 8 300-DPI figures, SHA-256 `MANIFEST.json`).
**Hardware & Gate-0 witness:** 2-core Intel Xeon @ 2.30 GHz (Haswell-EP, AVX2 + FMA + F16C; no AVX-512 / AMX), 7.8 GiB RAM. Compiled with GCC 13 (`-std=c11 -O3 -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`) and verified under Clang 23.1.6 (`-fsanitize=address,leak,undefined -fno-sanitize-recover=all -Werror`, **0 errors, 0 leaks**, `bcir_g5_posit32_selftest() == 0`).

## Executive Verdict

This study closes the open empirical questions left after PR #833 and PR #834 (`N1–N6`) alongside the full geometric-growth investigation (`G1–G5`), enforcing BCIR's core separation between **graph/algebraic proposals**, **analytic numerical contracts**, and **empirical measurements**:

1. **G5 (Priority #1) — Graph shape materially amplifies rounding error at fixed operator, depth, and FLOP budget (`8.16×` spread):** holding depth (`8`) and total MACs (`1,669–1,674`) matched across 6 topologies and averaging over 32 exact-`Fraction` trials, `Uniform_BF16` RMS relative error rises from `1.108e-2` (`G_chain`) to `1.671e-2` (`G_apollonian_dag`, `1.51×`), `2.406e-2` (`G_fanout_reconverge_coherent`, `2.17×`), and `9.040e-2` (`G_fanout_reconverge_cancel`, `8.16×`). Two planner laws emerge:
   - **Unsigned L1-path bounds fail under cancelling reconvergence:** on `G_fanout_reconverge_cancel`, unsigned L1 path adjoints inflate to `1.20×10^7` on early inputs, mis-allocating precision away from the cancelling sink (`1.028e-1` error), whereas signed-adjoint + local-cancellation Pareto (`GraphAware_Pareto_AdjointKappa`) cuts error **`11.9×`** (`7.618e-3`) at `29%` lower cost than `Uniform_FP32`.
   - **High degree alone does not equal high numerical sensitivity:** in the matched-cost accumulator-only ablation (`K = 8` upgraded accumulators, all `BF16` storage), upgrading by true sensitivity cuts error **`2.69×`** more than upgrading by raw node degree on `G_apollonian_dag` (`4.362e-3` vs `1.175e-2`) and **`3.97×`** more on `G_fanout_reconverge_cancel` (`1.860e-2` vs `7.392e-2`).
   - **Real 16-node BCIR layer transfer (`d=768, h=12, d_c=192, ff=2048`, `T=64` vs `FP64`):** 5 of the top-6 empirically sensitive nodes are zero/tiny-weight graph ops (`softmax`, `norm1`, `resid1`, `kv_down`, `resid2`). `GraphAware_BCIR_G5_LowByte` (`12.38 MiB`, `+2.3%` over BF16) slashes output L2 error **`23.0×`** (`8.035e-3`, `cos = 0.999968`), whereas naive `Hetero_Naive_MLP_FP32` spends `+9.00 MiB` (`21.10 MiB`) widening bulky FFN weights for only `-1.6%` error reduction (`1.846e-1 → 1.818e-1`).
2. **N1–N5 — Concrete numerical boundaries, not slogans:**
   - **Streaming error feedback (N1):** `EF_AntiWindup` cuts sub-LSB drift **`15,328×`** vs `Det_RNE` (`-0.022` vs `-337.21`) and cuts `10×` post-clip windup lag **`1,800×`** vs `EF_Unclamped` (`1` step vs `1,800`). Dropping residual state across `1,176` periodic checkpoints leaks `+31.625` drift vs `1.53e-14` when persisted.
   - **Long-horizon ODE/PDE stepping (N2):** `BF16_RNE`/`FP16_RNE` stagnate `100%` at `dt = 2^-12`; `BF16_SR` breaks freeze but injects Brownian energy drift (`0.300`) and PDE mass drift (`1.22e-2`); **`BF16_Kahan`** delivers `ODE L2 = 1.39e-3` (`1,034×` better than `BF16_RNE`) and `PDE L2 = 2.07e-6` (**`35.8×` better than `FP32_RNE`**) with `8.88e-16` exact mass drift.
   - **Shared-exponent outliers (N3):** no single mitigation wins everywhere — axis-aligned norm outliers (`act_norm1`, `κ_4 = 100.9`) favor **`Outlier_Split 1.56%`** (`3.21×–3.95×` error drop), while SwiGLU spikes (`act_silu`, `κ_4 = 22.5`) and real-prefill MLA KV (`T = 2048`, `κ_4 = 3.2`) favor zero-byte **`Hadamard_FWHT`** (`2.77×` lower `MXFP8` attention-output L2, `1.69×` in `MXFP4`, at `1.66×–2.81×` encode+decode latency).
   - **Reference & fallback paths (N4):** `MidRadBall-128` certifies `κ = 10^16` where `FP64` fails `100%` and beats `Fraction` by **`3.23×`** under depth-14 denominator blowup (`24,576`-bit denominators), while `Fraction` remains `4×` faster on short exact dyadic dots. Software `IEEE-FP32 Kulisch` (`9.2–10.2 ns/elem`) matches `Posit(32,2)+512b Quire` (`24–47 ns/elem`) at exact `0.00` error up to `κ = 10^15` while running **`2.5×–5.1×` faster** on AVX2 without Posit's `10^20` tapered tail loss. `Tile-AEDACI` hits `~1.0×` against `Always-FP64` on L3-bandwidth-bound `float` dots (where `vcvtps2pd` hides behind L3 read latency), but reaches **`10.8×–23.6×`** against `Always-Kulisch` at `p_ill ≤ 5%`.
   - **Reformulate before widening (N5):** verified exact contracts for local coordinates (`65,536×` ULP gain), Unix timestamps (`int64_epoch_plus_relative_offset` below `~238 ns` even in `FP64`), dominant-uncertainty cutoffs, and Ramanujan's modular discriminant `Δ(q)` (naive FP32 loses `100%` at `q ≤ 10^-11` while Dedekind holds `3.76e-9`).
3. **G1–G4 — Honest structural vs learned separation:**
   - **G2 (`V=43, E=123`, 3 seeds):** `local_strided` wins real byte LM (`3.0102` CE) but fails 2-hop long-range recall (`11.7%` ≈ `12.5%` chance); `apollonian_det` (`diam=3`) wins 2-hop recall (**`34.8% ± 0.8%`**, `2.97×` over `local_strided`, `1.99×` over `expander`) while trailing local LM (`3.0949`). Pure Apollonian does not replace local sliding windows; its role is low-diameter hub routing.
   - **G3 (3 seeds, strict val/test):** zero-init `Selective_Apollonian_FaceSplit` (`func_delta = 0.0`, BCIR `S(g) = +0.0004`) recovers `86.1%` of `Fixed_Large`'s gain at `-16.7%` training FLOPs (`3.1296` vs `3.1196`), tying `Net2Net_Widen` (`3.1289`).
   - **G4 (with shuffled-activation null controls):** real checkpoints separate cleanly from shuffled controls (`H_0` `3.85 → 8.22` vs `0.00`; transient `H_1` `0 → 6 → 2` loops vs `0`; effective rank expands `19.16 → 23.03` post-split vs flat `27.8` shuffled; Gromov `δ = 0.145 → 0.316 → 0.277` vs `0.06` shuffled, refuting simplistic tree-like assumptions).
4. **N6 (`50.48M` Multi-Seed Exact-AD Sweep, 3 seeds × 5 policies × 36 cosine steps):** equal-token val CE sits within seed variance (`3.587–3.654`, `0` non-finites), whereas on **equal wall time (`132s`)** software `BF16_Master_PhiloxSR` (`14.00 tok/s`, `2.48×` slower than `FP32_Ref` `34.78 tok/s`) stalls at step `14.0` (`loss 6.476`) while all deterministic policies converge below `3.50`.

---

## 1. Stage 1 (G5) — Graph-Aware Precision, Rounding & Accumulation

### 1A. Small Exact-Reference Computation Graphs (`N = 25`, Depth = 8, Matched MACs, 32 Exact-`Fraction` Trials)

Every graph executes the identical fused operator `y_v = sum_{u->v} w_{u,v} y_u + dot(a_v, x_v)` across `32` independent exact dyadic rational input draws evaluated against a zero-rounding `fractions.Fraction` oracle (`stage1_g5_graph_precision_and_bcir_layer.json`).

| Graph Topology (Exact Depth=8) | MACs | `Uniform_BF16` | `DepthOnly_Het` | `Pareto_L1Path` | `Pareto_AdjointKappa` (Cost) | `AccHi_K8` | `AccDeg_K8` | `AccLo_K8` | `Uniform_FP32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G_chain` (fanout=1) | 1,674 | `1.108e-2` | `1.100e-2` | `4.072e-4` | **`4.072e-4`** (`98`) | `3.011e-3` | `3.092e-3` | `1.125e-2` | `0.000e+0` |
| `G_tree` (fanout=1) | 1,674 | `1.113e-2` | `1.113e-2` | `4.550e-4` | **`4.550e-4`** (`98`) | `3.462e-3` | `6.933e-3` | `1.113e-2` | `0.000e+0` |
| `G_expander_dag` | 1,669 | `1.677e-2` | `1.597e-2` | `8.445e-4` | **`8.445e-4`** (`118`) | `8.960e-3` | `1.603e-2` | `1.577e-2` | `3.210e-8` |
| `G_apollonian_dag` (hubs) | 1,669 | `1.671e-2` | `1.191e-2` | `1.105e-3` | **`1.105e-3`** (`89`) | **`4.362e-3`** | `1.175e-2` | `1.671e-2` | `1.040e-7` |
| `G_fanout_reconverge_coherent` | 1,669 | `2.406e-2` | `1.418e-2` | `2.899e-3` | **`2.899e-3`** (`110`) | `1.745e-2` | `2.120e-2` | `2.031e-2` | `3.970e-8` |
| `G_fanout_reconverge_cancel` | 1,669 | `9.040e-2` | `1.007e-1` | `1.028e-1` | **`7.618e-3`** (`98`) | **`1.860e-2`** | `7.392e-2` | `9.335e-2` | `0.000e+0` |

*Cost reference:* `Uniform_BF16 = 75`, `Uniform_FP32 = 138`. All `Acc*_K8` policies hold every node in `BF16` storage and upgrade exactly `8` accumulators (`cost = 91`).

### 1B. Transfer to One Real 16-Node BCIR Layer (`d=768, h=12, d_c=192, ff=2048`, `T=64` Real Text Activations vs `FP64`)

Measured empirical per-node output RMS sensitivity (`||ΔY||_RMS / ε`) ranked the top-6 sensitive nodes as: **`softmax` (`5.03`), `norm1` (`1.39`), `o_proj` (`1.24`), `resid1` (`1.24`), `kv_down` (`1.01`), `resid2` (`1.00`)** — 5 of 6 are zero- or tiny-weight graph operators, whereas the heaviest MLP weight matrices (`ffn_gate`, `ffn_up`) ranked near the bottom (`0.49`, `0.48`).

| Real BCIR Layer Policy | Output Rel L2 vs `FP64` | Cosine Sim | Weight MiB | Error Reduction vs `Uniform_BF16` |
|---|---:|---:|---:|---:|
| `Uniform_BF16` | `1.846e-1` | `0.992257` | `12.10` | `1.00×` |
| `Hetero_Naive_MLP_FP32` | `1.818e-1` | `0.992780` | `21.10` (`+74.4%`) | `1.02×` (wasted `+9.00 MiB`!) |
| `AccOnly_LowSens_6` | `1.609e-1` | `0.992053` | `12.10` | `1.15×` |
| `AccOnly_HighSens_6` | `1.087e-1` | `0.994947` | `12.10` | `1.70×` (`3.2×` larger drop than LowSens) |
| `GraphAware_BCIR_Pareto` | `4.136e-2` | `0.999146` | `12.10` | `4.46×` (at `0.00 MiB` extra!) |
| `Uniform_BF16_FP32Acc` | `1.241e-2` | `0.999927` | `12.10` | `14.88×` |
| **`GraphAware_BCIR_G5_LowByte`** | **`8.035e-3`** | **`0.999968`** | **`12.38`** (`+2.3%`) | **`22.98×`** |
| `Uniform_FP32` | `1.090e-6` | `1.000000` | `24.19` | `1.69×10^5×` |

---

## 2. Stage 2 (N1–N5) — Streaming Feedback, Scientific Stepping, Outliers, Reference & Fallback Paths

### N1. Stateful Error Feedback for Streaming Values (`N = 20,000`, `q = 2^-4`)

| Mode | Sub-LSB Cum. Err | Laplace Cum. Err | `10×` Clip Events | Post-Clip Recovery Steps | `10×` Clip `p99` Abs Err | Stateful Replay Diffs |
|---|---:|---:|---:|---:|---:|---:|
| `Det_RNE` | `-337.209` | `+6.125` | `200` | `0` | `0.0156` | `0` |
| `Philox_SR` (5 seeds) | `+1.285` | `-1.108` | `200` | `0` | `0.0621` | `0` |
| `EF_Unclamped` | `-0.022` | `-0.0002` | `1,999` | **`1,800`** | **`1.0156`** (windup!) | `0` |
| **`EF_AntiWindup`** | **`-0.022`** | `+0.375` | **`200`** | **`1`** | `0.1251` | `0` |

Across `1,176` non-commensurate periodic checkpoints (`interval = 17` on sub-LSB input `0.21 q`), persisting residual state keeps cumulative error at **`1.53e-14`**, whereas resetting residual state on restart leaks **`+31.625`** drift. As formalized in `ErrorFeedbackContract(clipping_loss_recoverable=False)`, anti-windup prevents post-overload distortion without falsely claiming to recover clipped energy (`-1,799.85` lost during physical `10×` saturation).

### N2. Long-Horizon Scientific Stepping (`100,000`-Step Verlet ODE & `20,000`-Step 1D Heat PDE)

| Solver | Harmonic ODE (`dt=2^-12`, 100k) Rel L2 | Max Energy Drift `|ΔE|` | Stagnation Frac | 1D Heat PDE (`M=128`, 20k) Rel L2 | Heat Mass Drift |
|---|---:|---:|---:|---:|---:|
| `FP64_Ref` | `0.000e+0` | `7.451e-9` | `0.00` | `0.000e+0` | `8.882e-16` |
| `FP32_RNE` | `5.615e-5` | `9.974e-5` | `0.00` | `7.404e-5` | `4.148e-5` |
| `FP16_RNE` | `1.453e+0` | `3.125e-2` | `1.00` | `2.538e-1` | `1.020e-1` |
| `FP16_SR` (5 seeds) | `4.775e-2` | `7.751e-2` | `0.51` | `2.673e-3` | `2.669e-3` |
| `BF16_RNE` | `1.433e+0` | `4.883e-4` | `1.00` | `3.945e-1` | `6.104e-4` |
| `BF16_SR` (5 seeds) | `1.982e-1` | `3.002e-1` | `0.88` | `1.236e-2` | `1.223e-2` |
| **`BF16_Kahan`** | **`1.386e-3`** | **`2.754e-3`** | `0.88` | **`2.068e-6`** | **`8.882e-16`** |

Stochastic rounding breaks deterministic sub-ULP freezing at the cost of injecting Brownian energy and mass non-conservation; compensated Kahan updates break stagnation while preserving symplectic energy (`109×` better than `BF16_SR`) and exact heat mass (`8.88e-16`).

### N3. Shared-Exponent Outlier Handling on Real BCIR Activations & Real-Prefill MLA KV (`T = 512..2048`)

Real exported `T = 2048` tensors from Stage 1B exhibited three distinct outlier regimes: `act_norm1` (axis-aligned persistent channel outliers, `κ_4 = 100.9`), `act_silu` (token-varying SwiGLU spikes, `κ_4 = 22.5`), and `mla_k`/`mla_v` (post-projection near-isotropic KV, `κ_4 = 3.17`).

| Real Tensor & Format | `Plain_Block32` | `Outlier_Split 1.56%` | `Outlier_Split 3.12%` | `Hadamard_FWHT` (0B extra) | Winner & Tradeoff |
|---|---:|---:|---:|---:|---|
| `act_norm1` (`κ_4=100.9`) `MXFP4` L2 | `1.854e-1` | **`5.775e-2`** | **`5.689e-2`** | `1.070e-1` | **Outlier Split (`3.21×`↓)** |
| `act_norm1` (`κ_4=100.9`) `MXINT8` L2 | `1.646e-2` | **`4.170e-3`** | **`4.123e-3`** | `6.199e-3` | **Outlier Split (`3.95×`↓)** |
| `act_silu` (`κ_4=22.5`) `MXFP4` L2 | `1.557e-1` | `1.512e-1` | `1.474e-1` | **`1.139e-1`** | **Hadamard FWHT (`1.37×`↓)** |
| `act_silu` (`κ_4=22.5`) `MXINT8` L2 | `1.333e-2` | `1.292e-2` | `1.252e-2` | **`7.422e-3`** | **Hadamard FWHT (`1.80×`↓)** |
| `MLA KV T=2048` `MXFP8` Attn-Out L2 | `9.819e-2` (`63.6ms`) | `9.869e-2` (`80.5ms`) | `9.762e-2` (`79.1ms`) | **`3.545e-2`** (`105.5ms`) | **Hadamard FWHT (`2.77×`↓, `1.66×` lat)** |
| `MLA KV T=2048` `MXFP4` Attn-Out L2 | `4.209e-1` (`23.5ms`) | `4.200e-1` (`42.7ms`) | `4.229e-1` (`40.1ms`) | **`2.490e-1`** (`65.8ms`) | **Hadamard FWHT (`1.69×`↓, `2.81×` lat)** |

### N4 & N5. Verified Reference Paths, Posit/Quire vs Kulisch, Tile-AEDACI & Reformulation

- **Fixed-width interval faults (N4A):** C11 `bcir_g5_fixed_interval_fault_bench` confirms silent `int16` wraparound and saturation faults while `int32` stays exact, matching `fixed_width_dot_overflow_check` (`i16` rejected, `i32` certified `[-230400, 230400]`).
- **`MidRadBall` vs `Fraction` (N4B):** On Rump's polynomial (`exact = -0.8273960599...`, naive `FP64 = -1.18e21`), `MidRadBall(53)` contains exact and refuses sign certification (`None`), while `MidRadBall(128)` certifies `-1`. On ill-conditioned dots at `κ = 10^16`, `FP64` fails `100%`, `MidRadBall(53)` refuses (`None`), and `MidRadBall(128)` certifies `+1`. Under depth-14 iterated non-dyadic logistic maps (`24,576`-bit rational denominators), `MidRadBall(128)` runs **`3.23×` faster** than `Fraction` (`575.1 us` vs `1,855.7 us`), whereas on short exact dyadic dots `Fraction` remains `4×` faster (`57 us` vs `238 us`).
- **`Posit(32, es=2) + 512b Quire` vs `IEEE-FP32 1024b Kulisch` (N4C):** At `κ = 10^15`, both `FP32` and `FP64` fail `100%` (`rel_err = 1.0`), whereas **both `Kulisch` and `Posit+Quire` deliver exact `0.00` error**. In software on AVX2, **`Kulisch` (`9.2–10.2 ns/elem`) is `2.5×–5.1×` faster than `Posit(32,2)+Quire` (`24.0–47.0 ns/elem`)** and avoids Posit's `O(10^20)` tapered-precision tail degradation (`11` fraction bits at `10^20` vs IEEE FP32's flat `24`).
- **Tile-Level AEDACI Crossover (N4D):** With `0` accuracy violations across all 42 `(tile_size, p_ill)` cells, `Tile-AEDACI (FP32 → FP64)` runs at **`0.95×–1.14×`** vs `Always-FP64` on L3-bandwidth-bound `float` dots (`51.5 ns` vs `48.0 ns` because AVX2 `vcvtps2pd` hides behind L3 read latency). Against an expensive exact fallback (`Always-Kulisch = 1,221 ns/dot`), the same measured tile guard yields **`23.64×`** (`p=0%`), **`19.12×`** (`p=1%`), **`10.83×`** (`p=5%`), and **`7.03×`** (`p=10%`) speedup.
- **Reformulate before widening (N5):** Exact BCIR witnesses prove `6,400,000 m` in `FP32` has `0.5 m` ULP vs `7.63e-6 m` at local `100 m` (`65,536×` gain); `1.8×10^9 s` Unix timestamps require `int64_epoch_plus_relative_offset` for `1 ns` resolution (since `FP64` spacing is `2.38e-7 s`); and modular discriminant `Δ(q) = (E_4^3 - E_6^2)/1728` triggers FP32 interval overlap at `q = 10^-10` (`31.0%` err) and collapses `100%` at `q ≤ 10^-11`, while the Dedekind rewrite holds `3.76e-9` in plain `FP32`.

---

## 3. Stage 3 (G1–G4) — Geometric Growth Models for Neural Networks

### G1. Exact Apollonian & Farey/Ford Invariants (Stage 0 Gate-0)

Exact deterministic Apollonian networks verify `V_t = (3^t + 5)/2` and `E_t = 3 V_t - 6` through `t = 7` (`V_7 = 1,096`, `E_7 = 3,282`, clustering `0.826601`). Exact Farey/Ford sequences through `F_64` (`1,261` fractions, `min_gap = 1/4032`) verify `|ad - bc| = 1` unimodularity, exact Ford tangency `dx^2 = 4 r_1 r_2`, and the strict ordering cap `2ε < 1/(bd)` (proving `BF16` violates ordering by `D = 16`, while `FP32` holds through `D = 64`).

### G2. Matched-Budget 5-Topology Comparison (`V = 43, E = 123`, `166` Mask Entries, 3 Seeds)

| Topology Family (Exact Matched Budget) | Diam | Clustering | Real GPT-Data LM Test CE (nats, ↓) | 2-Hop Long-Range Recall Acc (%, ↑; chance=12.5%) |
|---|---:|---:|---:|---:|
| `local_strided` | `14` | `0.634` | **`3.0102 ± 0.0118`** (`4.343 bpb`) | `11.7% ± 1.1%` (at chance!) |
| `expander` | `5` | `0.000` | `3.0212 ± 0.0062` (`4.359 bpb`) | `17.5% ± 0.5%` |
| `preferential_attachment` | `4` | `0.182` | `3.0442 ± 0.0081` (`4.392 bpb`) | `31.3% ± 2.5%` |
| `apollonian_rand` | `5` | `0.760` | `3.0856 ± 0.0089` (`4.452 bpb`) | `33.6% ± 2.1%` |
| `apollonian_det` | **`3`** | **`0.795`** | `3.0949 ± 0.0083` (`4.465 bpb`) | **`34.8% ± 0.8%`** (`2.97×` vs local, `1.99×` vs expander) |

**Architectural interpretation:** `local_strided` captures short-range byte n-grams (`#1` LM) but cannot route 30+ hops in 2 layers; `apollonian_det`'s early hub triangle `(0, 1, 2)` achieves diameter `3` and dominates 2-hop long-range recall (`34.8%`) at the expense of local-window edges (`+0.085` nats LM). This empirically confirms that geometric hub topologies complement rather than replace local-window / recurrent layers.

### G3. Adaptive Growth During Training (3 Seeds, Strict `val → select / held-out test`)

| Regime | Final `H` | Held-Out Test CE (nats, ↓) | Training MFLOPs | Function Delta at Growth | BCIR `S(g)` Decision |
|---|---:|---:|---:|---:|---|
| `Fixed_Small` | `16` | `3.1918 ± 0.0273` | `1,710.3` | `0.00e+0` | baseline |
| `Fixed_Large` | `28` | `3.1196 ± 0.0100` | `2,994.3` | `0.00e+0` | upper capacity ref |
| `Selective_Apollonian_FaceSplit` | `28` | **`3.1296 ± 0.0266`** | **`2,495.0`** (`-16.7%`) | **`0.00e+0`** (exact zero-init) | **`S(g)=+0.0004` (Accepted)** |
| `Net2Net_Widen` | `28` | **`3.1289 ± 0.0246`** | `2,504.6` | `1.91e-6` | control (ties Apollonian) |
| `RigL_Rewire` | `16` | `3.2465 ± 0.0095` | `1,511.5` | `2.87e-1` | sparse constant-param control |

Zero-init `Selective_Apollonian_FaceSplit` recovers `86.1%` of `Fixed_Large`'s test improvement at `-16.7%` training FLOPs while tying `Net2Net_Widen` within `0.0007` nats.

### G4. Dual-Graph `(G_s, G_f)` & Exact Persistent Homology With Shuffled-Activation Null Controls

Tracking `Selective_Apollonian_FaceSplit` across 7 checkpoints (`steps 0..360`) against column-wise shuffled activations (`stage3_geometric_growth_g2_g3_g4.json`):
- **Effective rank:** compresses `15.74 → 14.06` pre-split (shuffled null flat `15.94`), jumps to `19.16` at zero-init face split (`step 140`), and expands organically to **`23.03`** by step `240` (shuffled null flat `27.83`) as newly split faces specialize.
- **Exact Vietoris–Rips persistence:** shuffled controls stay at **`H_0 = 0.000`** and **`H_1 = 0` loops** across every checkpoint, while real activations build persistent `H_0` hierarchy (`3.850 → 8.216`) and transient `H_1` 1D cycles (`0 → 6 → 5 → 2`).
- **Gromov `δ`-hyperbolicity & `G_s–G_f` alignment:** real `δ` rises from `0.145 → 0.316 → 0.277` (vs shuffled `0.054–0.072`), showing learned functional geometry is **less** tree-like than isotropic noise, while functional correlation on Apollonian `G_s` edges grows from `-0.0067` (step 0) to a modest `+0.0558` (step 360).

---

## 4. Stage 4 (N6) — `50.48M` Multi-Seed Exact-AD Precision Sweep

Using PR #834's verified exact-AD C11 engine (`BCIR-Arch7d`: `L=8, d=768, h=12, ff=1664, d_c=192`, `50,478,592` parameters) across `3` seeds (`42, 137, 271`) × `36` cosine steps × `T=128` (`4,608` tokens/seed, `0` non-finites across all 15 runs):

| Policy | Held-Out Val CE (nats, 3 seeds) | Paired Δ vs `FP32_Ref` | Val PPL | Throughput (`tok/s`) | Equal-Wall (`132s`) Train Loss | Steps @ `132s` |
|---|---:|---:|---:|---:|---:|---:|
| `BF16_Master_Kahan` | **`3.5872 ± 0.0731`** | `-0.0466` | `36.20` | `29.65` | `3.3206` | `29.7` |
| `BF16_Master_RNE` | `3.5890 ± 0.0485` | `-0.0448` | `36.23` | `30.44` | **`3.2908`** | `31.0` |
| `BF16_Master_PhiloxSR` | `3.6035 ± 0.1730` | `-0.0303` | `37.10` | **`14.00`** (`2.48×` slower) | **`6.4762`** | **`14.0`** |
| `FP32_Ref` | `3.6338 ± 0.0332` | `+0.0000` | `37.87` | **`34.78`** (fastest) | `3.4991` | `35.3` |
| `GraphAware_BCIR_G5` | `3.6539 ± 0.0771` | `+0.0201` | `38.70` | `31.05` | `3.3649` | `31.7` |

**Honest limitations:** Over 36 early-training steps at `LR = 1.5e-3`, all 5 policies sit within seed-to-seed variance on equal tokens (`std = 0.033–0.173`, with `BF16_Master_PhiloxSR` showing `5.2×` higher seed variance than `FP32_Ref`). On equal wall time on x86-64 Haswell-EP without hardware SR instructions, software `BF16_Master_PhiloxSR` loses decisively (`6.476` vs `3.29–3.50`), confirming that `BF16_Master_Kahan` and `FP32_Ref` remain the dominant CPU baselines until hardware SR or low-LR late-training swamping regimes are tested over multi-thousand-step horizons.
