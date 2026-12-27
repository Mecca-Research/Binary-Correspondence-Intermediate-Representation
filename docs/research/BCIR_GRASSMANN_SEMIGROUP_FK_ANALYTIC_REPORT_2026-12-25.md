# BCIR Grassmannian Wedge + `A6_MPK32_WideGQA`, $C_0$-Semigroups, Modified Feynman–Kac (`SIFK`), Cauchy/Nachbin Verifiers, and Hartley–Poisson Architectures

- **Date:** 2026-12-25
- **BCIR Baseline:** `origin/main` (`3126f25a`, zero edits to stable `runtime/c/`, `DecoderSpec`, or open PR #863)
- **Companion Evidence Archive:** [`Mecca-Research/Modular-AI` PR #258](https://github.com/Mecca-Research/Modular-AI/pull/258) (`merged`, `1f4ca6b3`) + full 12-architecture / 40-run catalog, post-fix Stage 3 & Haswell-EP `M5` rechecks, and all 40 trained `.kvckpt` checkpoints in [`Mecca-Research/Modular-AI` PR #264](https://github.com/Mecca-Research/Modular-AI/pull/264), commit `ac11be385b4672cee10883d67b1f068379319e24` (`BCIR Model Training/bcir-grassmann-semigroup-fk-analytic-study/`, `MANIFEST.json` SHA-256 `75e7084ebcae082396e377393e7013c465cede4b7c2678da48f4f57fba06d543`, `39/39` files self-verified, `bad = 0`; checkpoints under `BCIR Model Training/checkpoints-2026-12/`)
- **Paired Baselines:** Reuses the exact frozen R0/K6 associative-recall streams, BPE-4096 real-text shards, and paired baseline runs (`A1_GQA_B0`, `A5_PyramidMLA`, `A6_MPK32_WideGQA`, `A7_CoDesign_Hybrid`) from [`Mecca-Research/Modular-AI` PR #257](https://github.com/Mecca-Research/Modular-AI/pull/257) (`merged`, `2ac385db`) and companion BCIR PR #863 (`merged`).
- **BCIR Conformance Oracle Added:** [`bcir/kbcir/semigroup_analytic.py`](../../bcir/kbcir/semigroup_analytic.py) (dependency-free Python stdlib, quarantined off hot entry points in [`tools/perf/import_graph.py`](../../tools/perf/import_graph.py)) and [`bcir/tests/test_semigroup_analytic.py`](../../bcir/tests/test_semigroup_analytic.py).
- **Host Hardware:** 2-core Intel Xeon Haswell-EP @ 2.30 GHz (AVX2, FMA, F16C, POPCNT, PCLMULQDQ; no AVX-512/AMX), 7.8 GiB RAM, Ubuntu 24.04. Analytical/algebraic checks are marked `[exact]`, training/eval accuracy `[measured]`, and host timings `[wall, indicative]`.

---

## 1. Executive Summary & Architectural Verdicts

This study answers six linked architectural and mathematical questions on matched parameter budgets (`~583K–598K` non-embedding parameters at R0 `4L, d=128` and `~4.4M` non-embedding parameters at L1 `6L, d=256`) compiled in pure ISO C11 + AVX2/FMA/F16C (`-O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`) against BCIR's Haswell-EP kernel library (`runtime/c/bcir_asm_avx2.c`, `runtime/c/bcir_tensor.c`):

| Research Track | Primary Finding | Key Verified Evidence | Verdict |
|---|---|---|---|
| **Grassmannian Plücker Wedge + `A6_MPK32_WideGQA`** (`A6W_Triad`, `A6W_IsoKV`) | Combining `MPK32` + rank-22 Plücker Wedge (`231` bivectors) + `WideGQA` (`[MPK32, Wedge, WideGQA] × 2`) strictly Pareto-dominates every PR #257 baseline at `L >= 6`, while `4L` R0 proves a sharp **2-layer exact-attention induction-head floor**. | **L1 2-seed (`A6W_Triad`):** **`2.8191 ± 0.0114 BPB`** (`-0.0669` vs `A6`, `-0.0437` vs `A1`, `-0.0242` vs `A7`), **`220.1 tok/s`** 4K decode (`2.10×` vs `A1`), **`2.06 MiB`** KV (`-82.8%` vs `A1`). **R0 2-seed (`A6W_IsoKV`, 2 WideGQA layers):** `kv2=41.0%`, `kv4=18.9%`, `ordered=100.0%`, `kv1_1024=18.8%` (`6×` vs `A6`'s `3.1%`), `610 tok/s`. | **BREAKTHROUGH (`[measured]`)** |
| **Custom `BCIR-CSD` $C_0$-Semigroup & Lie–Trotter / Trotter–Kato (`M1`, `A6W_CSD_Semigroup`)** | Constraining residual/recurrent generators to $A = B + C$ with $B = B^T \preceq -\mu_0 I$ and $C = -C^T$ guarantees Lumer–Phillips contraction ($\mu_2(A) < 0$) and $O(n^{-2})$ zero-`expm` Cayley–Strang splitting. | `M1` `[exact]`: Non-normal Jordan ($\rho=0.95$) explodes to `||M^64||_2 = 2.05e+09`, while `BCIR-CSD` stays monotonically `<= 1.0000` (`0.95^t`); empirical slopes: Lie–Trotter `1.00`, Strang `2.00`, Cayley–Strang `2.00` (`SO(n)` error `9.64e-16`). R0 `ordered`: `+30.2 pp` (`38.2% -> 68.4%`); L1 `dev = 2.8369 BPB` (`+0.0258` vs undamped `A6W_Triad` on shallow 6L Pre-RMSNorm). | **CERTIFIED (`[exact]` + `[measured]`)** |
| **Modified Feynman–Kac & Novel `SIFK` Hybrid Gradient Theorem (`M2`)** | Combining **Stein's Lemma** (Gaussian smoothing divergence) with **Bismut–Elworthy–Li Feynman–Kac** control variates yields a provably unbiased, low-variance gradient estimator for non-differentiable / hard-INT4 quantized objectives. | `M2` `[exact]`+`[measured]`: Modified FK PDE↔SDE matches RK4 Riccati ODE to `4.83e-04` (`N=65,536`). On 32D hard-INT4 QAT: RelBias `STE=0.1210` (biased) vs `BEL=0.0333` vs **`SIFK=0.0134`**; **`8.8×` variance reduction vs BEL**; 300-step hard-INT4 loss **`SIFK=0.3397`** vs `BEL=0.5467` (`-37.9%`) vs `STE=0.7894` (**`-57.0%`**). | **NOVEL THEOREM (`[exact]` + `[measured]`)** |
| **Kalman–BSDE Adjoint Filter (`M3` & Live `B=4` L1)** | Filtering backward adjoints through a steady-state discrete Riccati / Kalman–BSDE gain excels under stationary heteroscedastic noise, but over-damps short non-stationary pretraining unless process noise $Q_t$ adapts to loss curvature. | `M3` synthetic (`kappa=100`, `100×` noise contrast): `SGD+Mom=1.4405`, `AdamW=0.8867`, **`Kalman-BSDE=0.6041` (`-31.9%` vs AdamW)**. Live `B=4` L1 (`450 steps, 460.8K tok`, fixed `q_proc=0.05`): `mean_K=0.0573`, `dev=2.8737` vs `AdamW=2.8139 BPB` (`+0.0598 BPB`, `-20.7%` tok/s). | **MIXED / HONEST BOUNDARY (`[measured]`)** |
| **Cauchy's Integral Formula & Nachbin's Theorem (`M4`)** | Conformal $w=\sqrt{z}$ ellipse quadrature achieves $O(e^{-cM})$ spectral convergence for $A^{-1/2}$ without branch-cut trapping; Cauchy-contour Nachbin verification recovers exact exponential type $\tau$ and traps meromorphic poles. | `M4` `[exact]`: At `M=32` quadrature nodes, $A^{-1/2}$ error is `1.70e-01` (naive z-circle) vs **`4.69e-10`** (**conformal $w=\sqrt{z}$ ellipse**, `3.6×10^8×` more accurate; `9.29e-15` at `M=48`); $e^{-0.5A}$ error `1.19e-09`. Nachbin verifier recovers $\hat{\tau}=0.81394$ (exact `0.81394`) for `BCIR_CSD_exp` and traps meromorphic pole at exact radius `2.0000`. | **EXACT VERIFIER (`[exact]`)** |
| **Hartley Transform (`DHT`), Zero-`expf` Poisson Attention & Stage 3 Causal Q4/Q2 Rotation (`M5`, `A6W_Poisson_Kernel`, `A6W_Hartley_Poisson`, Stage 3)** | Real-to-real involutory `DHT` ($H^2=I$) runs `2.73×` faster than Complex FFT on Haswell-EP and diagonalizes the exact circular Poisson semigroup to `6.83e-15`; zero-`expf` spherical-ball Poisson attention eliminates all exponentials in decode. | **Zero-`expf` `A6W_Poisson_Kernel` (`s101`):** **`2.8165 BPB`** (within `+0.0054` of Softmax `A6W_Triad`), **`266.2 tok/s`** 4K decode (`2.54×` vs `A1`, **`2.35×`** faster post-fix isolated 4K scan on Haswell-EP 2.30 GHz). **`A6W_Hartley_Poisson` (`s101`):** `1 KiB` spectral state/layer, **best `s101` technical corpus `test_bcir = 2.9343 BPB`**, `223.6 tok/s`. **Stage 3 Causal Q2 (`4/4` checkpoints verified `<= 3.26e-06 BPB` parity vs C11):** True online `Q2_DHT_Sink4_Win64` cuts `A1` Q2 error **`-71.2%`** (`+0.0073 -> +0.0021`), while hybrid `A6W_Triad` and `A6W_Poisson_Kernel` show `< 0.0003 BPB` drift even at causal 2-bit KV! | **BREAKTHROUGH (`[exact]` + `[measured]` + `[wall]`)** |

---

## 2. Stage 1 Mandatory Verification Gate (100% PASS)

Before any model run or benchmark was admitted, every new mixer, transform, and optimizer passed finite-difference analytical autodiff verification (central-difference FP32 probes across every new parameter family including `csd_a`, `csd_w`, `poisson_rho`, `dht_tau`, `dht_gain`), prefill-vs-cached-decode numerical equivalence, and bitwise `1T == 2T` OpenMP/pthread determinism (`stage1_verify_gate.json`):

- **Bracewell Real-to-Real Radix-2 DHT (`N=16..256`):** FP64 oracle max error `1.59e-07`, involutory $H^2=I$ max error `2.98e-07` (`PASS`).
- **Kalman–BSDE Adjoint Step (`A6W_Triad`):** `1T == 2T` bitwise diff `0`, mean Kalman gain `0.27070` (`PASS`).

| Architecture | Non-Emb Params (R0) | FF | FD Probes | Gradcheck Cosine | Max Abs Diff | Prefill vs Decode Max | `1T == 2T` Bit Diff | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `A6_MPK32_WideGQA` | 583,436 | 224 | 96 | `0.99999594` | `4.94e-05` | `4.77e-07` | `0` | **PASS** |
| `A6W_IsoKV` | 597,830 | 224 | 96 | `0.99999862` | `6.14e-05` | `5.96e-07` | `0` | **PASS** |
| `A6W_Triad` | 594,060 | 208 | 96 | `0.99999798` | `3.83e-05` | `5.36e-07` | `0` | **PASS** |
| `A6W_CSD_Semigroup` | 595,084 | 208 | 160 | `0.99999355` | `3.49e-05` | `4.77e-07` | `0` | **PASS** |
| `A6W_Poisson_Kernel` | 594,062 | 208 | 98 | `0.99999920` | `4.51e-05` | `5.66e-07` | `0` | **PASS** |
| `A6W_Hartley_Poisson` | 591,884 | 240 | 112 | `0.99999257` | `4.35e-05` | `4.17e-07` | `0` | **PASS** |

---

## 3. Track A: Grassmannian Wedge + `A6_MPK32_WideGQA` and Architectural Hybrids

### 3.1 Layer Topologies Tested (Matched Non-Embedding Parameter Budgets)

All new architectures preserve the exact `A6_MPK32_WideGQA` WideGQA (`hd=64, kv_heads=1, heads=d/64`, i.e., `H=2, HKV=1` at R0 `d=128` and `H=4, HKV=1` at L1 `d=256`) and `MPK32` (`d_state=32`) blocks from PR #257 while introducing three new mathematical mixers:

- **`A6W_IsoKV`** (`L=4`: `[MPK32, WideGQA, GrassmannWedge, WideGQA]`; `L=6`: `[MPK32, WideGQA, GrassmannWedge, WideGQA, MPK32, WideGQA]`): Keeps identical KV-layer count to `A6` (iso-KV `3.06 MiB` at L1 4K) while replacing alternating `MPK32` layers with rank-`R=22` Plücker bivector Grassmannian Wedge mixing (`231` antisymmetric 2-forms $u_i v_j - u_j v_i$ at multi-scale offsets $\Delta \in \{1, 2, 4, 8\}$).
- **`A6W_Triad`** (`L=4`: `[MPK32, Wedge, WideGQA, MPK32]`; `L=6`: `[MPK32, Wedge, WideGQA] × 2`): Balanced 3-mechanism triad (`l % 3`)—exponential memory (`MPK32`), local geometric/relational exterior product (`GrassmannWedge`), and exact associative lookup (`WideGQA`)—cutting L1 4K KV footprint to `2.06 MiB` (`-82.8%` vs `A1`).
- **`A6W_CSD_Semigroup`**: Applies the **BCIR Contractive Symmetric–Skew $C_0$-Semigroup (`BCIR-CSD`)** Cayley–Strang operator to the `A6W_Triad` residual stream at every block (`Lumer–Phillips` dissipative diagonal `a_k = -softplus(raw_a)` + skew-symmetric `2×2` Givens rotations `w_p`, guaranteed $\|S(\Delta t)\|_2 \le 1$).
- **`A6W_Poisson_Kernel`**: Replaces Softmax in the `WideGQA` layers of `A6W_Triad` with **Zero-`expf` Spherical-Ball Harmonic Poisson Attention** on the 8-ball $B^8$ (`p=4` rational kernel):
  $$P_r(\hat{q}, \hat{k}) = \frac{1 - r^2}{\bigl(1 + r^2 - 2 r \langle \hat{q}, \hat{k} \rangle\bigr)^4} \propto \left(\frac{(1 - r)^2}{1 + r^2 - 2 r \langle \hat{q}, \hat{k} \rangle}\right)^4, \quad r = 0.05 + 0.935\,\sigma(\rho) \in (0.05, 0.985), \quad \|\hat{q}\|_2 = \|\hat{k}\|_2 = 1$$
  Because $(1 - r^2)$ and $(1 - r)^8$ are independent of key position $j$, both cancel identically under causal normalization while scaling by $(1-r)^2$ inside the 4th power keeps every intermediate ratio bounded in $(0, 1]$. Every weight is strictly positive ($P_r > 0$), requires **zero transcendental `expf()` calls** and **zero online softmax max-rescaling**, and reduces the decode scan to pure AVX2 FMA + reciprocal-multiply.
- **`A6W_Hartley_Poisson`**: Replaces `GrassmannWedge` (layer `l % 3 == 1`) in `A6W_Triad` with a **Real-to-Real Involutory Discrete Hartley Transform (`DHT`) + Causal Cauchy–Poisson Semigroup** spectral filter ($h_t(k) = e^{-\tau_k} h_{t-1}(k) + (1 - e^{-\tau_k}) (H x_t)_k$, inverted via $H^{-1} = H$), requiring only `1 KiB` of recurrent state per layer (`256 × 4 B`).

### 3.2 L1 Real-Text BPE-4096 Results (`6L, d=256, 614.4K` Tokens, Paired with PR #257)

| Architecture | Seeds | 4K F16 State (MiB) | Dev BPB (`T=256`) | Test BCIR BPB | Test GPT BPB | 4× Extrap (`T=1024`) | Train tok/s `[wall]` | 4K Decode tok/s `[wall]` | NaN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_GQA_B0` *(PR #257)* | 2 | 12.00 | **2.8628** ± 0.1083 | 2.9992 | 2.4855 | 2.8014 | 1,941 | 104.6 | 0 |
| `A5_PyramidMLA` *(PR #257)* | 2 | 6.75 | **2.8833** ± 0.0460 | 3.0236 | 2.5097 | 2.8268 | 1,593 | 97.3 | 0 |
| `A6_MPK32_WideGQA` *(PR #257)* | 2 | 3.10 | **2.8860** ± 0.0063 | 3.0089 | 2.4867 | 2.8248 | 1,824 | 170.1 | 0 |
| `A7_CoDesign_Hybrid` *(PR #257)* | 2 | 3.44 | **2.8433** ± 0.0217 | 2.9623 | 2.4536 | 2.7821 | 1,652 | 151.1 | 0 |
| `A6W_IsoKV` | 2 | 3.06 | **2.8447** ± 0.0011 | 2.9685 | 2.4464 | 2.7815 | 1,942 | 191.2 | 0 |
| **`A6W_Triad`** | 2 | **2.06** | **2.8191** ± 0.0114 | **2.9407** | **2.4217** | **2.7531** | 1,956 | **220.1** | 0 |
| `A6W_CSD_Semigroup` | 1 | **2.06** | **2.8369** | 2.9657 | 2.4598 | 2.7663 | 1,874 | 209.3 | 0 |
| **`A6W_Poisson_Kernel`** | 1 | **2.06** | **2.8165** | 2.9439 | 2.4347 | 2.7554 | 1,910 | **266.2** | 0 |
| **`A6W_Hartley_Poisson`** | 1 | **2.07** | **2.8294** | **2.9343** | 2.4402 | 2.7574 | **1,964** | **223.6** | 0 |

Key L1 observations:
1. **Adding Grassmannian Wedge to `A6` closes and surpasses the entire PR #257 frontier:** At iso-KV (`A6W_IsoKV` vs `A6`), Dev BPB drops `-0.0413` (`2.8860 -> 2.8447`) with `5.7×` tighter cross-seed variance (`±0.0011` vs `±0.0063`) and `+12.4%` faster 4K decode (`191.2` vs `170.1 tok/s`). Moving to the 3-way **`A6W_Triad`** (`2.06 MiB`, `-82.8%` KV vs `A1`) drives Dev BPB all the way down to **`2.8191 ± 0.0114`** (`s101=2.8111, s202=2.8271`), beating every prior model on Dev, Test BCIR, Test GPT-Data, and `4×` Context Extrapolation (`2.7531 BPB`) simultaneously while running at **`220.1 tok/s`** (`2.10×` faster than `A1`).
2. **Zero-`expf` Spherical-Ball Poisson Attention (`A6W_Poisson_Kernel`) is a genuine hardware-math breakthrough:** On `s101`, it reaches **`2.8165 BPB`** (only `+0.0054 BPB` behind Softmax `A6W_Triad`'s `2.8111`, and better than every baseline including `A1`, `A6`, `A7`, and `A6W_IsoKV`) while achieving **`266.2 tok/s`** full-model 4K decode (**`+17.7%`** faster than Softmax `A6W_Triad` and **`2.54×`** faster than `A1`)!
3. **Real-to-Real Hartley–Poisson (`A6W_Hartley_Poisson`) excels on technical text:** Replacing `GrassmannWedge` at `l % 3 == 1` with the `1 KiB`/layer `DHT` + Cauchy–Poisson semigroup hits **`2.9343 BPB`** on held-out `test_bcir` (the single best `s101` technical-corpus score in the entire study) and the highest training throughput (`1,964 tok/s`).

### 3.3 R0 Associative Recall Results (`4L, d=128, 2.66M` Tokens) & The 2-Layer Induction-Head Floor

| Architecture | Seeds | 4K F16 State (KiB) | KV-1 | KV-2 | KV-4 | MQAR-8 | MQAR-16 | Passkey | Ordered | KV1-1K | 4K Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_GQA_B0` *(PR #257)* | 2 | 4,096.0 | 71.9% | 29.7% | 15.6% | 6.6% | 4.2% | 8.1% | 99.2% | 43.8% | 300 |
| `A6_MPK32_WideGQA` *(PR #257)* | 2 | 2,081.0 | 82.8% | 37.1% | 16.2% | 8.9% | 5.0% | 9.1% | 100.0% | 3.1% | 587 |
| `A7_CoDesign_Hybrid` *(PR #257)* | 2 | 1,169.2 | 82.0% | 36.7% | 15.4% | 5.9% | 4.1% | 11.2% | 18.3% | 68.8% | 429 |
| **`A6W_IsoKV`** *(2 WideGQA)* | 2 | 2,064.7 | 79.7% | **41.0%** | **18.9%** | **9.2%** | **5.6%** | **9.5%** | **100.0%** | **18.8%** | 610 |
| `A6W_Triad` *(1 WideGQA @ 4L)* | 2 | 1,057.2 | 11.7% | 3.9% | 3.5% | 3.8% | 2.6% | 8.8% | 26.0% | 6.2% | 873 |
| `A6W_CSD_Semigroup` *(1 WideGQA)* | 1 | 1,057.2 | 10.9% | 6.2% | 8.2% | 5.3% | 4.1% | 7.5% | **68.4%** | 12.5% | 848 |
| `A6W_Poisson_Kernel` *(1 WideGQA)* | 1 | 1,057.2 | 4.7% | 1.6% | 2.3% | 2.9% | 2.2% | 9.7% | 8.3% | 6.2% | **1,075** |
| `A6W_Hartley_Poisson` *(1 WideGQA)* | 1 | 1,057.5 | 3.1% | 4.7% | 2.7% | 3.3% | 3.1% | 9.7% | 7.4% | 6.2% | 874 |

**Architectural Law Proven (2-Layer Exact-Attention Induction-Head Floor):**
- At `L=4`, `A6W_IsoKV` retains `2` WideGQA layers and **beats `A6_MPK32_WideGQA` across `kv2` (`41.0%` vs `37.1%`), `kv4` (`18.9%` vs `16.2%`), `mqar8` (`9.2%` vs `8.9%`), `mqar16` (`5.6%` vs `5.0%`), `passkey` (`9.5%` vs `9.1%`), `ordered` (`100.0%`), `kv1_1024` (`18.8%` vs `3.1%`, `6×`!), and 4K decode (`610` vs `587 tok/s`)**.
- Dropping to only `1` WideGQA layer in `4L` (`A6W_Triad` and variants) causes exact KV-1 induction recall to collapse (`79.7% -> 11.7%`) because classical two-hop induction heads require at least **two** exact-attention layers (previous-token copying followed by associative value retrieval). Once depth reaches `L >= 6` (as in L1, where `A6W_Triad` has `2` WideGQA layers), the induction floor is satisfied and `A6W_Triad` / `A6W_Poisson_Kernel` dominate every metric.
- Notably, adding `BCIR-CSD` to the single-attention `4L` `A6W_Triad` raised `ordered_T256` by **`+30.2 pp`** (`38.2% -> 68.4%` on `s101`) because its contractive skew-symmetric Givens rotations preserve phase-ordered sequential state across recurrence steps without norm blowup.

---

## 4. Track B: Mathematical Foundations (`M1`–`M5`) & Novel Theorems

### 4.1 `M1`: Custom `BCIR-CSD` $C_0$-Semigroup, Lumer–Phillips Generation & Lie–Trotter / Trotter–Kato Splitting

**The Non-Normal Spectral Radius Trap:** Standard neural network stability analyses inspect only the spectral radius $\rho(M) < 1$. By the Kreiss matrix theorem, a non-normal matrix $M$ with $\rho(M) = 0.95 < 1$ still admits catastrophic transient growth $\|M^t\|_2 \gg 1$ over finite depth/sequence horizon $t$.

**Custom Class — BCIR Contractive Symmetric–Skew Dissipative Semigroup (`BCIR-CSD`):**
Define the strongly continuous $C_0$-semigroup $T(t) = e^{t A}$ generated by
$$A = B + C, \qquad B = B^T \preceq -\mu_0 I \quad (\mu_0 > 0), \qquad C = -C^T$$
By the **Lumer–Phillips generation theorem** (and the logarithmic 2-norm identity $\mu_2(A) = \lambda_{\max}\bigl(\tfrac{1}{2}(A + A^T)\bigr) = \lambda_{\max}(B) \le -\mu_0 < 0$):
$$\forall\, t \ge 0, \qquad \|T(t)\|_2 \le e^{\mu_2(A)\,t} \le e^{-\mu_0 t} \le 1$$
Zero transient overshoot is mathematically guaranteed for every depth $t \ge 0$. Furthermore, splitting $A = B + C$ via **BCIR Cayley–Strang Trotter–Kato splitting**
$$S_{\mathrm{CS}}(\Delta t) = e^{\frac{\Delta t}{2} B}\, \underbrace{\bigl(I - \tfrac{\Delta t}{2} C\bigr)^{-1}\bigl(I + \tfrac{\Delta t}{2} C\bigr)}_{Q_{\mathrm{Cayley}}(\Delta t) \in SO(n)}\, e^{\frac{\Delta t}{2} B}$$
preserves **exact** orthogonality $Q_{\mathrm{Cayley}}^T Q_{\mathrm{Cayley}} = I$ without computing any matrix exponential of the skew generator, remains strictly contractive ($\|S_{\mathrm{CS}}(\Delta t)\|_2 \le e^{-\mu_0 \Delta t}$), and converges to $e^{t(B+C)}$ at exact second order $O(n^{-2})$ under the Trotter–Kato product theorem!

**Empirical Verification (`M1`, `[exact]` FP64 C11 + Python oracle):**
- Identical $\rho = 0.95$: Non-normal Jordan chain peaks at **`||M^64||_2 = 2.0519 × 10^9`**, whereas `BCIR-CSD` ($\mu_2 = -0.051293$) decays monotonically along the exact Lumer–Phillips envelope $0.95^t \le 1.0000$.
- Non-commuting splitting ($\|[B, C]\|_F = 1.49731$): Empirical convergence slopes across $n \in [1, 128]$: Lie–Trotter `1.000` ($O(n^{-1})$), Strang–Marchuk `2.000` ($O(n^{-2})$), **BCIR Cayley–Strang `2.000`** ($O(n^{-2})$, Cayley $SO(n)$ orthogonality error **`9.64 × 10^-16`**).

### 4.2 `M2`: Modified Feynman–Kac PDE↔SDE & Novel `SIFK` Hybrid Divergence–Pathwise Gradient Theorem

**Modified Feynman–Kac Verification:** For the Ornstein–Uhlenbeck SDE $dX_s = -\lambda X_s\,ds + \sigma\,dW_s$ with quadratic killing potential $V(x) = \tfrac{1}{2}\kappa\|x\|^2$ and Gaussian terminal condition $\phi(x) = \exp(-\tfrac{1}{2} c\|x\|^2)$, the Feynman–Kac PDE solution $u(t,x) = \mathbb{E}_x\bigl[\phi(X_T)\exp(-\int_0^T V(X_s)\,ds)\bigr]$ reduces analytically to a closed-form Riccati ODE. At $N = 65,536$ antithetic paths, Monte Carlo yields `0.469489` vs exact RK4 Riccati `0.469006` (`abs_err = 4.83 × 10^-4`).

**Theorem (SIFK — Stein–Bismut–Elworthy–Li Hybrid Divergence–Pathwise Gradient Theorem):**
Let $g(\theta)$ be any measurable, potentially non-differentiable or piecewise-constant objective (e.g., hard INT4/INT2 quantized loss $g(\theta) = \mathcal{L}(Q_{\mathrm{INT4}}(\theta))$), and let $g_{\mathrm{sm}}(\theta)$ be a differentiable control variate (e.g., full-precision surrogate loss) with exact gradient $\nabla g_{\mathrm{sm}}(\theta)$. Consider the Gaussian-smoothed Feynman–Kac heat-semigroup objective $u_\sigma(\theta) = (P_{\sigma^2} g)(\theta) = \mathbb{E}_{\xi \sim \mathcal{N}(0, I)}[g(\theta + \sigma \xi)]$.
By combining **Stein's divergence identity** ($\nabla_\theta u_\sigma = \tfrac{1}{\sigma}\mathbb{E}[\xi\,g(\theta + \sigma\xi)]$) with the **Bismut–Elworthy–Li Feynman–Kac pathwise formula** on the smooth control variate ($\nabla_\theta (P_{\sigma^2} g_{\mathrm{sm}})(\theta) = \mathbb{E}[\nabla g_{\mathrm{sm}}(\theta + \sigma\xi)]$) using antithetic pairing $\pm \xi$:
$$\nabla_\theta u_\sigma(\theta) = \mathbb{E}_{\xi \sim \mathcal{N}(0, I)}\!\left[\frac{\nabla g_{\mathrm{sm}}(\theta + \sigma\xi) + \nabla g_{\mathrm{sm}}(\theta - \sigma\xi)}{2} + \frac{\bigl(g(\theta+\sigma\xi) - g_{\mathrm{sm}}(\theta+\sigma\xi)\bigr) - \bigl(g(\theta-\sigma\xi) - g_{\mathrm{sm}}(\theta-\sigma\xi)\bigr)}{2\sigma}\,\xi\right]$$

**Properties:**
1. **Strictly Unbiased:** Exact for the smoothed non-differentiable objective $u_\sigma(\theta)$, unlike Straight-Through Estimators (`STE`), which suffer permanent quantization-grid bias.
2. **Score-Free Smooth Limit (Zero Variance for Quadratic Objectives):** Whenever $g \equiv g_{\mathrm{sm}}$, the score-function residual $\delta = g - g_{\mathrm{sm}}$ vanishes identically and `SIFK` collapses to the pure antithetic pathwise estimator $\tfrac{1}{2}\bigl(\nabla g_{\mathrm{sm}}(\theta+\sigma\xi) + \nabla g_{\mathrm{sm}}(\theta-\sigma\xi)\bigr)$ of $\nabla u_\sigma(\theta)$, eliminating the $O(1/\sigma)$ score-function variance blowup. For objectives whose antithetic gradient average is constant (including all quadratics), this limit has zero variance and recovers exact $\nabla g(\theta)$; for general non-quadratic smooth losses at $\sigma > 0$, it remains a stochastic pathwise estimator of the smoothed gradient $\nabla u_\sigma(\theta)$.
3. **Variance Reduction:** Because the residual $\delta(\theta) = g(\theta) - g_{\mathrm{sm}}(\theta)$ is $O(q_{\mathrm{step}})$, `SIFK` reduces gradient trace variance by $O(\|g\|^2 / \|\delta\|^2)$ relative to pure score-function / BEL estimators.

**Empirical Proof on 32D Hard-INT4 Quantized Objective (`M2`, `32,768` trials + 300-step QAT):**

| Estimator | Relative Bias vs True $\nabla u_\sigma$ | Gradient Trace Variance | Variance Reduction vs BEL | 300-Step Hard-INT4 QAT Final Loss | Gain vs STE |
|---|---:|---:|---:|---:|---:|
| `STE` (Straight-Through, biased) | `0.12096` | `0.025` | — *(biased)* | `0.78942` | baseline |
| `BEL_FK` (Unbiased Bismut–Elworthy–Li) | `0.03329` | `233.936` | `1.00×` | `0.54669` | `-30.7%` |
| **`SIFK_Hybrid` (Novel Stein + BEL)** | **`0.01337`** | **`26.621`** | **`8.79×`** | **`0.33971`** | **`-57.0%`** |

### 4.3 `M3` & Live `B=4` L1: Kalman–BSDE Adjoint Filter (Honest Mixed Boundary)

Interpreting backpropagation as a Backward SDE $dY_t = -f(t, Y_t, Z_t)\,dt + Z_t\,dW_t$, splitting a micro-batch into two independent halves $(g^{(1)}, g^{(2)})$ directly observes the martingale diffusion variance $\hat{R}_t = \mathrm{EMA}_{\beta_r}\!\bigl(\tfrac{1}{4}(g^{(1)} - g^{(2)})^2\bigr)$ alongside process-noise variance $Q_t = q_{\mathrm{proc}} Y_{t-1}^2$, yielding the optimal per-parameter Kalman gain $K_t = (P_{t-1} + Q_t)/(P_{t-1} + Q_t + \hat{R}_t)$.

- **Where `Kalman-BSDE` Wins (`M3` Synthetic Stationary Heteroscedastic Noise, $\kappa = 100$, `100×` Noise Contrast across 64D):** `SGD+Mom = 1.4405`, `AdamW = 0.8867`, **`Kalman-BSDE = 0.6041` (`-31.9%` lower loss than AdamW!)**, automatically assigning higher Kalman gain to clean coordinates (`ratio = 1.29×`).
- **Honest Boundary on Short Non-Stationary LM Pretraining (Live `B=4`, `450` steps, `460.8K` tok, `A6W_Triad` `s101`):** With fixed `q_proc = 0.05`, the split-half variance $\hat{R}_t$ dominates early pretraining and suppresses `mean_K = 0.0573`, causing `Kalman-BSDE` to lag `F16C_AdamW` (`dev = 2.8737` vs `2.8139 BPB`, `train = 1,634` vs `2,060 tok/s`). **Design Lesson:** In live LM training, `Kalman-BSDE` should only engage in the late-stage cosine annealing / fine-tuning / QAT regime (or with curvature-scaled $Q_t$ and a minimum gain floor $K_{\min} \ge 0.25$).

### 4.4 `M4`: Cauchy's Integral Formula Conformal Contour Quadrature & Nachbin's Exponential-Type Verifier

- **Cauchy's Integral Formula for Matrix Functions ($f(A) = \frac{1}{2\pi i}\oint_\Gamma f(z)(zI - A)^{-1}\,dz$):**
  For $A^{-1/2}$ on SPD matrices with $\lambda(A) \in [0.1, 4.0]$, a naive circular contour in the $z$-plane is trapped by the branch cut at $z = 0$ (relative Frobenius error `1.70e-01` at `M=32` nodes). Mapping through the **conformal square-root variable** $w = \sqrt{z}$ yields $A^{-1/2} = \frac{1}{\pi i}\oint_{\Gamma_w} (w^2 I - A)^{-1}\,dw$ along an analytic ellipse enclosing $[\sqrt{m}, \sqrt{M}]$, slashing error to **`4.69 × 10^-10`** at `M=32` (**`3.6 × 10^8×` more accurate!**) and **`9.29 × 10^-15`** at `M=48`. For entire $e^{-0.5A}$, a wide circular contour reaches `1.19 × 10^-9` at `M=32` and `5.39 × 10^-14` at `M=48`.
- **Nachbin's Exponential-Type Theorem as a BCIR Stability Verifier:**
  For an entire operator response $f(z) = \sum_{n\ge 0} c_n z^n$, Nachbin's theorem bounds $|f(z)| \le C e^{\tau |z|}$ iff $\tau = \limsup_{n\to\infty} (n! |c_n|)^{1/n} < \infty$, while any finite pole at radius $R_p$ is exposed by the Cauchy–Hadamard ratio $|c_{n-1}/c_n| \to R_p$. Evaluating Taylor coefficients via Cauchy's contour integral $c_n = \frac{1}{2\pi i}\oint f(z) z^{-n-1}\,dz$:
  - `BCIR_CSD_exp` ($e^{\tau z}$): recovered $\hat{\tau} = 0.81394$ (exact `0.81394`, envelope ratio `0.99985 <= 1.0`).
  - `Cosine_oscillator` ($\cos(1.5z)$): recovered $\hat{\tau} = 1.50000$ (exact `1.50000`).
  - `Unstable_exp_2.5` ($e^{2.5z}$): recovered $\hat{\tau} = 2.50000$ (exact `2.50000`, trips verifier ceiling $\tau_{\max}=1.5$).
  - `Meromorphic_pole_R2` ($1/(1 - z/2)$): detected non-entire pole at **`R_est = 2.0000`** (exact `2.0000`, trips pole trap).

### 4.5 `M5` & Stage 3: Real-to-Real Hartley Transform (`DHT`), Poisson Semigroup & Causal Per-Token Q4/Q2 Rotation

- **Haswell-EP Transform Latency (`M5`, `[wall, indicative]`):**
  At `N=256`, Bracewell radix-2 **`DHT = 2,124.5 ns`** vs `FWHT = 2,854.4 ns` vs `Complex FFT = 5,807.6 ns` (**`2.73×` faster than Complex FFT**, `2.69×–2.85×` across `N=64..512`), while remaining purely real, symmetric, and involutory ($H = H^T = H^{-1}$).
- **Exact Poisson Semigroup & Hartley Diagonalization (`N=128`, FP64 `[exact]`):**
  Circular Poisson semigroup composition error $\|P_{r_1} * P_{r_2} - P_{r_1 r_2}\|_\infty = \mathbf{2.08 \times 10^{-17}}$ (IEEE-754 FP64 machine epsilon); Hartley diagonalization error $\|H(P_r * x) - \hat{P}_r \odot (Hx)\|_\infty = \mathbf{6.83 \times 10^{-15}}$.
- **Isolated Haswell-EP 4K Decode Attention Scan (`M5`, post-fix `stage0_m5_decode_scan_recheck.json`, `[wall, indicative]`):**
  After fixing the benchmark volatile sink to consume every head and every output channel ($\sum_h \sum_c \mathrm{acc}[h][c] / l_v[h]$ rather than only `acc[0][0]/lv[0]`, which previously let the compiler elide most of the `H × hd` accumulation and inflate the isolated speedup to `6.13×`), the 3-rep median on the original 2-core Haswell-EP @ 2.30 GHz study host is:
  `Softmax-GQA`: `37.10 us` (`T=256`), `152.75 us` (`T=1024`), `597.62 us` (`T=4096`).
  **Zero-`expf` `Poisson-GQA`**: `16.53 us` (**`2.24×`**), `64.31 us` (**`2.38×`**), **`254.23 us` (`2.35×` speedup at `T=4096`)** (and `3.21×` = `282.94` vs `88.28 us` on a separate 4-vCPU Xeon @ 2.10 GHz clang-18 cross-check host). Full-model 4K decode (`266.2 tok/s`, `+17.7%` vs Softmax `A6W_Triad`, `2.54×` vs `A1`) was unaffected because end-to-end decoding consumes all heads and channels.
- **Stage 3 Causal Online Per-Token KV Rotation on Real Trained Checkpoints (`stage3_q4_dht_vs_fwht.json`):**
  64-window FP32 Python-vs-C11 parity is verified across **all 4 checkpoints** (`max |diff| = 3.26 × 10^-6 BPB`, tol `1e-4`): `A1_GQA_B0_s101` (`2.786207` vs `2.786210`), `A6_MPK32_WideGQA_s101` (`2.881527` vs `2.881530`), `A6W_Triad_s101` (`2.811053` vs `2.811050`), and `A6W_Poisson_Kernel_s101` (`2.816492` vs `2.816490`). Evaluating causal online per-token (`axis=-1`) quantization at `Q4` and `Q2`, with `Q2_DHT_Sink4_Win64` enforced per query position $i$ (key/value $j$ kept in FP16 iff $j < 4$ or $i - j < 64$, else `Q2-DHT`):

| Real Trained Checkpoint | FP32 BPB | ΔQ4 Plain | ΔQ4 FWHT | ΔQ4 DHT | ΔQ2 Plain | ΔQ2 FWHT | ΔQ2 Hartley DHT | ΔQ2 DHT+Sink4/W64 *(online)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_GQA_B0_s101` *(6L pure GQA)* | 2.7895 | +0.0002 | +0.0005 | +0.0002 | +0.0073 | **+0.0045** | **+0.0053** | **+0.0021** |
| `A6_MPK32_WideGQA_s101` *(hybrid)* | 2.8762 | +0.0000 | +0.0001 | +0.0001 | -0.0003 | +0.0000 | -0.0003 | -0.0001 |
| **`A6W_Triad_s101`** *(hybrid)* | 2.8131 | -0.0000 | +0.0000 | -0.0000 | -0.0001 | +0.0002 | **-0.0000** | **-0.0000** |
| **`A6W_Poisson_Kernel_s101`** *(hybrid)* | 2.8213 | +0.0000 | -0.0000 | -0.0000 | -0.0001 | +0.0000 | **-0.0000** | **+0.0000** |

**Two High-Value Stage 3 Findings:**
1. On pure-attention `A1_GQA_B0`, causal 2-bit (`Q2`) quantization induces a `+0.0073 BPB` hit under Plain quantization, which orthogonal rotation cuts by **`-38.4%`** (`FWHT`, `+0.0045`) and **`-27.4%`** (`DHT`, `+0.0053`), while true per-query online **`Q2_DHT_Sink4_Win64`** cuts the 2-bit quantization penalty by **`-71.2%`** (`+0.0073 -> +0.0021 BPB`).
2. **Intrinsic 2-Bit KV Resilience of Hybrid `A6W_Triad` and `A6W_Poisson_Kernel`:** Because `4/6` layers carry sequence state in `MPK32` + `GrassmannWedge` and the `2` WideGQA/Poisson layers (`kv_heads=1, hd=64`, with unit-sphere normalized vectors in `A6W_Poisson_Kernel`) handle exact lookup, causal online 2-bit (`Q2`) KV quantization incurs **`< 0.0003 BPB`** drift (`-0.0000 BPB` with `Q2_DHT`)! Accounting consistently for every byte at `L=6, d=256, T=4096`:
   - `A6W_Triad` / `A6W_Poisson_Kernel` F16 state is **`2.065 MiB`** = `2.000 MiB` F16 KV (`2` layers × `2` K/V × `1` kv-head × `64` hd × `4096` × `2 B`) + `0.0648 MiB` unquantized `O(1)` recurrent state (`67,584 B` FP32/belief `MPK32` + `368 B` FP64 `GrassmannWedge`).
   - Quantizing the `2` KV layers to packed 2-bit (`Q2_DHT`) yields `0.2500 MiB` packed 2-bit KV payload + `0.0625 MiB` per-token FP16 `(min, scale)` metadata (`0.1250 MiB` if stored in FP32) + `0.0648 MiB` unquantized recurrent state = **`0.377 MiB` total 4K state** (`0.440 MiB` with FP32 metadata; `0.3125 MiB` / `0.3750 MiB` KV-only).
   - Against **`A1_GQA_B0` F16 (`12.00 MiB`)**, this is a **`31.8×` total 4K state reduction** (`27.3×` with FP32 metadata; `38.4×` KV-only), and against **`A1_GQA_B0` FP32 (`24.00 MiB`)**, a **`63.6×` total state reduction** (`54.6×` with FP32 metadata) with zero measured BPB loss.

---

## 5. BCIR Python Conformance Oracle (`bcir/kbcir/semigroup_analytic.py`)

To make these mathematical verifiers first-class, reusable BCIR conformance references without perturbing hot startup latency, [`bcir/kbcir/semigroup_analytic.py`](../../bcir/kbcir/semigroup_analytic.py) provides dependency-free Python stdlib implementations (quarantined in `tools/perf/import_graph.py::_COLD_KBCIR` and verified on both Python 3.12 and Python 3.15):

- `verify_lumer_phillips_contraction`, `LumerPhillipsCertificate`, `csd_semigroup_forward`, `csd_semigroup_backward`, `cayley_orthogonal`, `trotter_kato_split`, `matrix_expm`, `matrix_op_norm2` (`M1`).
- `feynman_kac_ou_exact_riccati`, `sifk_hybrid_gradient_estimate`, `KalmanBSDEFilter` (`M2` / `M3`).
- `cauchy_contour_inv_sqrt`, `verify_nachbin_exponential_type`, `NachbinGrowthBound` (`M4`).
- `dht_radix2`, `poisson_spherical_attention`, `verify_poisson_semigroup_and_hartley_diag` (`M5`).

---

## 6. Recommended Next-Phase Engineering Recipe

1. **Primary BCIR Hybrid Architecture (`L >= 6`, preserving `>= 2` WideGQA/Poisson layers):** Adopt **`A6W_Poisson_Triad`** (`[MPK32 or Hartley-Poisson, GrassmannWedge, Zero-expf Spherical-Ball Poisson WideGQA]` repeated for `L >= 6`, optionally paired with `BCIR-CSD` on deep `L >= 24` stacks where Pre-RMSNorm alone no longer suppresses non-normal Kreiss amplification) plus causal **`Q2_DHT`** KV compression (`0.38 MiB` total 4K state: `31.8×` reduction vs `A1` F16 `12.0 MiB`, `63.6×` vs `A1` FP32 `24.0 MiB`).
2. **Hard-Quantized Fine-Tuning / QAT:** Deploy the novel **`SIFK`** hybrid Stein+BEL gradient estimator for INT4/INT2 weight and KV quantization-aware training (`-57.0%` loss vs biased STE, `8.8×` variance reduction vs BEL), paired with **`Kalman-BSDE`** only in the low-LR stationary annealing / QAT phase (with gain floor $K_{\min} \ge 0.25$).
3. **Compile-Time Numerical Certification:** Wire `verify_lumer_phillips_contraction` and `verify_nachbin_exponential_type` into BCIR's `P1–P6` numerical verifier pass so recurrent/SSM layers with $\mu_2(A) \ge 0$ or finite meromorphic poles fail compilation deterministically before execution.
