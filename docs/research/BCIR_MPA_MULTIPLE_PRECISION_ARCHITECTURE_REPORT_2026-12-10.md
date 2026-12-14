# BCIR-MPA: Multiple-Precision Arithmetic Architecture, C11/Python Reference Kernels & Empirical Evaluation (MPA-1 through MPA-8) (2026-12-10)

> Dated 2026-12-10; non-normative empirical architecture and evaluation report.
> Evaluates the five-level **BCIR-MPA** architecture (`L1–L5`) and implementation roadmap
> (`MPA-0` through `MPA-7`) across all eight empirical experiments (`MPA-1` through `MPA-8`),
> pairing BCIR's dependency-free C11 kernel library ([`runtime/c/bcir_mpa.h`](../../runtime/c/bcir_mpa.h),
> [`runtime/c/bcir_mpa.c`](../../runtime/c/bcir_mpa.c)) and Python conformance oracle
> ([`bcir/kbcir/mpa.py`](../../bcir/kbcir/mpa.py)) against **GMP 6.3.0**, **MPFR 4.2.1**,
> **FLINT 3.0.1** (including native Arb real/complex balls `arb_t`/`acb_t`), and **SymPy 1.12**.
>
> Complete reproducible study archive (source harnesses, raw JSON artifacts, 8 visually verified
> 300-DPI figures, and SHA-256 `MANIFEST.json` over `22` files):
> `Mecca-Research/Modular-AI` ([PR #239](https://github.com/Mecca-Research/Modular-AI/pull/239),
> pinned commit `93bf0ec90baaeb27890485b569f211f3ad004e66`, directory
> `BCIR Model Training/bcir-mpa-arithmetic-study/`).
>
> Companion BCIR documents:
> - Repository status and static inventories: [`../STATUS.md`](../STATUS.md)
> - Oracle native-coverage inventory: [`../BCIR_ORACLE_INVENTORY.md`](../BCIR_ORACLE_INVENTORY.md)
> - Prior 400M floating-point & Pareto precision report: [BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md](BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md)
> - Native port audit (`N5` static memory, `N12` DMA): [BCIR_NATIVE_PORT_AUDIT_2026-11-09.md](BCIR_NATIVE_PORT_AUDIT_2026-11-09.md)
> - Verified C subset audit (`CSUB` ratchet): [BCIR_C_SUBSET_AUDIT_2026-11-10.md](BCIR_C_SUBSET_AUDIT_2026-11-10.md)

---

## 1. Architecture Summary (`L1–L5` & `MPA-0..MPA-7`)

Rather than unifying all multiple-precision arithmetic inside a single number field (such as
cyclotomic fields) or a single symbolic reduction engine (Buchberger), **BCIR-MPA** separates
mathematical domain semantics, hardware-calibrated kernels, lifetime-aware memory execution, and
verification behind typed numerical contracts:

| Level | Responsibility | In-Tree BCIR Realization |
|---|---|---|
| **L5: Precision planner & verification** | Adaptive precision ladder separating operation error from input uncertainty; joint `(representation, algorithm, accumulator, memory_layout)` Pareto selection; exact substitution & two-way ideal certificates (including reverse ideal containment) | `bcir/kbcir/mpa.py` (`evaluate_precision_ladder`, `select_mpa_execution_plan`, `verify_rational_solution`, `verify_groebner_ideal_equivalence`) |
| **L4: Mathematical algorithm library** | Exact modular LU, fraction-free Bareiss, multi-prime CRT+Farey (with unlucky-prime rejection), Dixon `p`-adic lifting, modular F4/F5 Macaulay RREF, `Q(zeta_n)` cyclotomic arithmetic, algebraic rewrite certification | `runtime/c/bcir_mpa.c`, `bcir/kbcir/mpa.py` |
| **L3: Mathematical domain registry** | 10 typed domains (`binary_fixed_point`, `binary_float`, `big_int`, `rational`, `modular_prime_field`, `cyclotomic_field`, `complex_float`, `real_ball`, `complex_ball`, `posit_quire`) + 16-field fail-closed `MpaNumericalContract` | `bcir/kbcir/mpa.py` (`DOMAIN_REGISTRY`, `MpaNumericalContract`, `RealBall`, `ComplexBall`) |
| **L2: Arithmetic kernels** | Multi-limb base-`2^32` arithmetic, Knuth D `divmod`, Euclidean GCD, Schoolbook / iterative Karatsuba / Toom-3 / 3-prime 30-bit NTT+CRT multiplication, scalar & multi-limb CRT + extended-Euclidean Farey rational reconstruction | `runtime/c/bcir_mpa.c`, `bcir/kbcir/mpa.py` |
| **L1: BCIR memory & hardware execution** | Zero-heap, zero-recursion caller-owned resettable scratch arena (`bcir_mpa_arena_t`); C++23 lifetime-aware static-memory planning (`runtime/cpp/bcir_static_memory.cpp`); freestanding strided-view DMA descriptors (`runtime/c/bcir_dma.c`); `O_DIRECT` HAM staging | `runtime/c/bcir_mpa.{h,c}`, `runtime/c/bcir_dma.c`, `runtime/cpp/bcir_static_memory.cpp` |

### Native Verification & Hygiene Gates
- **Strict ISO C11, zero heap, zero recursion, zero `__uint128_t`:** `runtime/c/bcir_mpa.c` compiles
  cleanly under GCC `-std=c11 -Wall -Wextra -Wpedantic -Werror -Wshadow` and Clang 23.1.6
  `-fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `0` errors, `0` leaks).
- **Static analysis:** `0` diagnostics under both Clang 18 and Clang 23 `--analyze` (`tools/c/analyze_hosted.sh`).
- **Verified C subset (`bcir-cc`):** `runtime/c/bcir_mpa.c` compiles **clean** through `bcir-cc`
  (`runtime/c/csub_ratchet.json`, `71 clean, 1 blocked of 72 units`).
- **Oracle & hot/cold quarantine:** `bcir/kbcir/mpa.py` is pure Python stdlib, quarantined cold in
  `tools/perf/import_graph.py`, and passes `bcir/tests/test_mpa.py` (including live `ctypes` C-twin
  parity) on both Python 3.12 and Python 3.15.2.
- **Stage 0 differential verification (`stage0_verify.json`):** `100%` exact agreement verified across
  `bcir_mpa.c`, `bcir/kbcir/mpa.py`, **GMP 6.3.0**, **MPFR 4.2.1**, **FLINT 3.0.1 (`fmpz`, `fmpq`, `arb`, `acb`)**,
  and **SymPy 1.12** on 4,096-bit and 65,536-bit (`repeats=1`) products, scaled Hilbert `n = 8`, Cyclic-3
  `grevlex` Gröbner basis, primitive 8th roots mod 17 (`9^8 == 1 mod 17`), worked CRT+Farey
  (`[[3,2],[5,7]] x = [1,2] -> (3/11, 1/11)`), and `Q(zeta_8)` orthogonality.

---

## 2. Host Environment & Measurement Protocol

All empirical experiments (`MPA-1` through `MPA-8`) executed serially on the study host:
- **CPU:** `Intel(R) Xeon(R) CPU @ 2.30GHz` (`2` vCPUs, Haswell-EP AVX2/FMA/BMI2, no AVX-512)
- **OS / Libraries:** `Linux-6.18.65-x86_64-with-glibc2.39`, GCC `-std=c11 -O3 -march=native`, G++ `-std=c++23 -O3`,
  GMP `6.3.0`, MPFR `4.2.1`, FLINT `3.0.1` (with bundled Arb), SymPy `1.12`.
- **Timing discipline:** Median of repeated warm runs (`CLOCK_MONOTONIC`), batched inner loops at
  sub-microsecond operand widths and small `n` LU solves to avoid timer-floor noise; zero concurrent
  background load during benchmarking.

---

## 3. Empirical Results (`MPA-1` through `MPA-8`)

### 3.1 MPA-1: Integer Multiplication & NTT Crossovers (`64..65,536` bits)

Every BCIR C11 algorithm (`Schoolbook`, iterative `Karatsuba`, `Toom-3`, and `3-Prime 30-bit NTT+CRT`)
matched **GMP 6.3.0 `mpz_mul`** and **FLINT 3.0.1 `fmpz_mul`** bit-for-bit across all 10 operand widths
(`all_exact_vs_gmp = 1` on `10/10` widths; `stage1_mpa1_mpa4.json`, `fig01`):

| Bits | Limbs | BCIR SB (µs) | BCIR Kar (µs) | BCIR Toom-3 (µs) | BCIR NTT+CRT (µs) | GMP 6.3 (µs) | FLINT 3.0 (µs) | Kar Arena (KiB) | Toom-3 Arena (KiB) | NTT Arena (KiB) | BCIR Fastest |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | 2 | **0.01** | 0.02 | 0.03 | 16.45 | 0.01 | 0.01 | 0.0 | 0.0 | 0.2 | `schoolbook` |
| 256 | 8 | **0.08** | 0.09 | 0.11 | 39.10 | 0.03 | 0.03 | 0.0 | 0.0 | 0.8 | `schoolbook` |
| 512 | 16 | **0.27** | 0.28 | 0.29 | 66.91 | 0.06 | 0.07 | 0.0 | 0.0 | 1.5 | `schoolbook` |
| 1,024 | 32 | **1.01** | 1.19 | 2.22 | 124.12 | 0.22 | 0.23 | 0.5 | 2.4 | 3.0 | `schoolbook` |
| 2,048 | 64 | **3.94** | 4.31 | 5.65 | 245.59 | 0.75 | 0.74 | 1.8 | 4.3 | 6.0 | `schoolbook` |
| 4,096 | 128 | 16.58 | **15.25** | 16.33 | 503.61 | 2.32 | 2.31 | 3.9 | 8.2 | 12.0 | `karatsuba` |
| 8,192 | 256 | 63.72 | 48.64 | **48.49** | 1,068.10 | 7.57 | 7.54 | 7.9 | 15.9 | 24.0 | `toom3` |
| 16,384 | 512 | 250.18 | 147.33 | **144.78** | 2,289.13 | 20.75 | 20.56 | 16.0 | 31.3 | 48.0 | `toom3` |
| 32,768 | 1,024 | 1,067.20 | **489.17** | 501.44 | 4,899.68 | 56.62 | 55.67 | 32.0 | 62.0 | 96.0 | `karatsuba` |
| 65,536 | 2,048 | 4,138.42 | 1,417.08 | **1,342.14** | 10,452.38 | 151.06 | 191.28 | 64.0 | 123.3 | 192.0 | `toom3` |

**Honest engineering findings:**
1. **Measured portable-C11 crossovers:** On Haswell AVX2, `Karatsuba` crosses `Schoolbook` at
   **`4,096` bits** (`128` 32-bit limbs) and `Toom-3` first crosses `Karatsuba` at **`8,192` bits**
   (`3.08x` faster than Schoolbook at `65,536` bits).
2. **Why portable 3-prime scalar-`%` NTT+CRT did NOT cross Toom-3 within `65,536` bits:**
   Splitting 32-bit limbs into 16-bit digits satisfies the elementary coefficient bound
   $0 \le c_k \le L(2^{16}-1)^2 \ll P_1 P_2 P_3 \approx 7.87 \times 10^{25}$ with $>10^{12}\times$ headroom,
   but doubles transform length to $N = 8,192$ across 3 primes while executing a 64-bit hardware integer
   division (`%`) per butterfly (~20 cycles on Haswell vs ~3 cycles with Montgomery/Barrett reduction).
   This empirically demonstrates why crossover policies must be hardware-calibrated rather than imported
   from asymptotic textbook bounds.
3. **Reference-library gap:** GMP 6.3.0 (`151.1 µs`) and FLINT 3.0.1 (`191.3 µs`) hand-tuned BMI2/ADX
   assembly remain **`8.88x`** faster than portable C11 Toom-3 at `65,536` bits. This validates BCIR-MPA's
   design principle: link GMP/FLINT as accelerated reference backends where available while BCIR owns
   numerical contracts, zero-heap lifetime arenas, hardware-calibrated selection, and independent verification.

---

### 3.2 MPA-2: Exact Rational Linear Algebra vs FP32, FP64, MPFR-128, FLINT & Arb

All five matrix families (`Hilbert n=4..14`, `Vandermonde n=4..12`, `Random Dense n=8..64`,
`Sparse Banded n=16..64`, and `Unlucky-Prime Adversarial n=8,16`) achieved **100% exact rational parity**
between BCIR C11 solvers (`Bareiss`, `Multi-Prime LU+CRT+Farey`, `Dixon p-adic`) and FLINT 3.0.1
`fmpq_mat_solve` (`stage2_mpa2_mpa6.json`, `fig03`, `fig04`):

#### Random Dense Exact Crossover (`entries in [-50, 50]`, median µs)

| $n$ | Max Den (bits) | BCIR Bareiss (µs) | BCIR Multi-Prime (µs / $P$) | BCIR Dixon (µs / steps) | FLINT `fflu` (µs) | FLINT `dixon` (µs) | FLINT `auto` (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 42 | **32.6** | 142.5 (4) | 95.0 (4) | 7.3 | 47.7 | 7.7 |
| 12 | 74 | **101.6** | 368.8 (8) | 312.0 (8) | 21.0 | 67.9 | 22.5 |
| 16 | 98 | **242.3** | 637.0 (8) | 609.2 (8) | 107.1 | **98.0** | 96.9 |
| 20 | 130 | **519.6** | 1,357.8 (12) | 1,098.8 (12) | 180.0 | **173.6** | 204.4 |
| 24 | 157 | **922.3** | 2,128.2 (12) | 1,588.1 (12) | 247.1 | **233.8** | 236.2 |
| 28 | 186 | **1,451.0** | 3,942.4 (16) | 2,580.0 (16) | 316.1 | **297.3** | 310.6 |
| 32 | 213 | **2,821.9** | 5,724.7 (16) | 3,759.6 (16) | 515.3 | **461.4** | 414.4 |
| 40 | 274 | **4,994.8** | 11,454.0 (20) | 6,079.3 (20) | 735.7 | **603.8** | 628.8 |
| 48 | 337 | **9,295.0** | 21,774.8 (24) | 10,112.6 (24) | 1,300.2 | **1,106.2** | 1,189.3 |
| 64 | 455 | 27,333.9 | 61,807.5 (32) | **22,183.7** (32) | 2,604.0 | **2,275.9** | 2,307.0 |

- **Crossover verification:** FLINT's own `dixon` crosses `fflu` at **`n = 16`** (directly reproducing FLINT's
  documented `15–25` fraction-free vs modular crossover region), while BCIR's portable C11 `Dixon` crosses
  `Bareiss` at **`n = 64`** (`22.18 ms` vs `27.33 ms`) and beats `Multi-Prime LU+CRT` across all dense sizes
  `n = 8..64` (`2.79x` faster at `n = 64` because Dixon performs only one modular inversion instead of `P = 32`
  full LU factorizations).
- **Unlucky-prime adversarial test:** Multiplying row `0` by `101 * 103 * 107` caused `bcir_mpa_solve_multimodular_exact`
  to detect and skip **`3` unlucky primes** (`unlucky_skipped = 3`) on both `n = 8` and `n = 16`, recovering
  the exact FLINT solution with zero error.

#### Ill-Conditioned Scaled Hilbert Systems (`H_ij = lcm(1..2n-1)/(i+j+1)`): Residual vs Forward Error & Arb Certification

MPFR 128-bit forward errors are computed directly in **256-bit MPFR** against FLINT's exact rational solution
`fmpq_mat_entry` prior to converting the final scalar statistic to `double`, and FLINT/Arb enclosure radii
are aggregated with the Euclidean L2 norm $\sqrt{\sum_i r_i^2} / \|x^*\|_2$ so they directly bound the L2
forward-error vector norm:

| $n$ | $\kappa_2(H)$ | FP64 Wilkinson Residual | FP64 True Forward Error | MPFR-128 True Forward Error | Arb-64 L2 Rel Rad (`ok`) | Arb-128 L2 Rel Rad (`ok`) | Arb-256 L2 Rel Rad (`ok`) | BCIR Multi-Prime (µs) | FLINT Auto (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | `1.6e+04` | `9.8e-18` | `2.34e-14` | `4.13e-37` | `9.4e-16` (1) | `5.1e-35` (1) | `1.5e-73` (1) | 6.8 (`1` prime) | 2.3 |
| 6 | `1.5e+07` | `8.8e-18` | `1.31e-11` | `5.11e-34` | `1.5e-10` (1) | `8.0e-30` (1) | `2.3e-68` (1) | 19.5 (`2` primes) | 5.1 |
| 8 | `1.5e+10` | `1.0e-17` | `2.35e-08` | `7.48e-31` | `5.4e-05` (1) | `2.9e-24` (1) | `8.5e-63` (1) | 30.5 (`2` primes) | 9.3 |
| 10 | `1.6e+13` | `9.2e-18` | `7.53e-06` | `9.87e-28` | `3.7e+01` (1) | `2.0e-18` (1) | `5.9e-57` (1) | 57.7 (`2` primes) | 36.4 |
| 12 | `1.7e+16` | `7.4e-18` | `8.46e-03` | `5.06e-25` | **REFUSED (0)** | `3.7e-12` (1) | `1.1e-50` (1) | 103.7 (`3` primes) | 67.7 |
| 14 | `4.3e+18` | `6.9e-18` | **`1.16` (116%)** | `6.14e-22` | **REFUSED (0)** | `2.3e-05` (1) | `6.6e-44` (1) | **130.7** (`3` primes) | 131.5 |

- At Hilbert `n = 14`, FP64 LU produces a **machine-epsilon Wilkinson backward residual (`6.9e-18`)** while
  losing **every single significant digit (`116%` forward error)**.
- MPFR 128-bit tracks $\kappa_2(H_n) \cdot 2^{-128}$ cleanly from `4.13e-37` (`n=4`) to `6.14e-22` (`n=14`),
  sitting consistently inside Arb-128's rigorous certified L2 enclosure radii (`5.1e-35` to `2.3e-05`).
- FLINT/Arb `arb_mat_solve_lu` **honestly refuses certification at 64-bit (`arb64_ok = 0`)** for `n >= 12`
  and certifies exact rational containment (`arb_contains_fmpq = True`) at 128-bit and 256-bit.
- Because the reduced rational denominator of Hilbert `n = 14` is compact (`29` bits), output-sensitive
  **BCIR Multi-Prime CRT (`130.7 µs`, `3` primes)** edges out FLINT Auto (`131.5 µs`).

---

### 3.3 MPA-3: Modified Buchberger, F4, F5 Signature & C11 Modular RREF vs SymPy

All six polynomial ideals (`grevlex` order over `QQ`) produced identical canonical reduced monic Gröbner
bases matching **SymPy 1.12 `groebner`**, with every basis passing strict two-way ideal equivalence
verification including explicit reverse ideal containment ($\langle G \rangle \subseteq I$) via lifted
rational cofactors (`stage3_mpa3_mpa8.json`, `fig06`):

| Ideal Benchmark | Vars | `|G|` | Buchberger Q (ms) | F4 Sparse Q (ms) | BCIR Mod F4 Py (ms) | BCIR Mod F4+F5+C11 (ms) | C11 RREF (ms) | Primes | S-Pairs / Avoided | Max Macaulay (Density) | SymPy (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `Cyclic-3` | 3 | 3 | 11.14 | 10.64 | 15.78 | 22.53 | 0.00 | 1 | 2 / 8 | `4x5` (57%) | 8.66 |
| `Katsura-3` | 3 | 4 | 24.54 | 39.78 | 57.12 | 69.20 | 0.01 | 1 | 4 / 11 | `8x10` (44%) | 9.72 |
| `Sparse_Quadrics_4v` | 4 | 4 | 6.62 | 5.33 | 10.72 | 14.10 | 0.00 | 1 | 0 / 6 | `0x0` (0%) | 9.00 |
| `BCIR_Plucker_G24` | 6 | 5 | 104.70 | 551.03 | 186.87 | 238.83 | 0.13 | 1 | 3 / 12 | `65x91` (20%) | 28.79 |
| `Cyclic-4` | 4 | 7 | 90.26 | 90.23 | 135.72 | 201.77 | 0.04 | 1 | 11 / 34 | `13x14` (36%) | 24.36 |
| `Katsura-4` | 4 | 7 | *(swell)* | *(swell)* | 592.62 | **581.94** | **0.17** | 2 | 20 / 52 | `24x24` (29%) | 74.19 |

- **Key finding:** Modular F4 + CRT + Farey eliminates rational coefficient swell completely (solving
  `Katsura-4` cleanly over `2` primes and cutting `BCIR_Plucker_G24` by `2.31x–2.95x` over rational F4) while
  now additionally proving reverse ideal containment via lifted exact cofactors, and offloading dense Macaulay
  RREF to C11 `bcir_mpa_f4_reduce_modp` reduces matrix elimination itself to **`<= 0.17 ms`** (`< 0.1%` of wall time).
- **Honest bottleneck:** Total Python wall time remains slower than SymPy on 4–6 variable systems
  because symbolic preprocessing and cofactor verification (`Poly` dict manipulation) stay in Python. Moving
  symbolic preprocessing and packed exponent vectors to C11/C++23 is the clear next step for MPA-5 production performance.

---

### 3.4 MPA-4: Cyclotomic Fields `Q(zeta_n)` vs Finite-Field NTT vs FP64 FFT & Arb `acb_t`

Comparing exact cyclic convolution (`25`-bit signed integer coefficients, `n = 8..256`, `stage1_mpa1_mpa4.json`, `fig02`):

| $n$ | FP64 FFT (µs) | FP64 Max Err (`Wrong / n`) | BCIR 3-Prime NTT+CRT (µs) | BCIR `Q(zeta_{2n})` Negacyc (µs) | FLINT/Arb `acb_dft` 128b (µs / Rad) |
|---:|---:|---|---:|---:|---|
| 8 | 0.38 | `0.1` (`0/8`) | 24.52 | **0.83** | 11.24 (`4.6e-23`) |
| 16 | 0.81 | `0.5` (`0/16`) | 26.43 | **3.21** | 34.28 (`5.7e-22`) |
| 32 | 1.56 | `2.5` (**`17/32`**) | 40.92 | **13.11** | 111.69 (`2.5e-21`) |
| 64 | 3.53 | `8.0` (**`52/64`**) | 69.09 | **53.11** | 307.16 (`1.7e-20`) |
| 128 | 7.67 | `18.0` (**`118/128`**) | **129.99** | 207.44 | 730.84 (`8.6e-20`) |
| 256 | 20.28 | `70.0` (**`245/256`**) | **259.35** (`0/256` wrong) | 946.80 | 1,722.92 (`6.8e-19`) |

- **Hypothesis confirmed:** At 25-bit coefficients, FP64 FFT silently corrupts `245/256` integer outputs
  at `n = 256`, whereas **BCIR 3-prime NTT+CRT** is `100%` exact, beats quadratic negacyclic convolution
  by **`3.65x`** (`n = 256`), and beats certified FLINT/Arb `acb_dft_convol(128)` by **`6.64x`**.
- **Symbolic cyclotomic scaling (`Q[x]/(Phi_n(x))`):** Exact cyclotomic multiplication scales as $O(\varphi(n)^2)$
  (`106.9 µs` at `n=8, phi=4` rising to `8,529.8 µs` at `n=64, phi=32` — **`6.03x` slower** than Python 3-prime
  NTT at `n=64`), confirming cyclotomic fields belong as an optional symbolic domain rather than a general
  numeric engine.

---

### 3.5 MPA-5: Adaptive Precision Ladder & Input-Uncertainty Separation

On the 5-rung ladder (`FP32` -> `FP64` -> `Arb-128` -> `Arb-256` -> `BCIR Exact Dixon / CRT`) with every
rung's latency and forward error measured directly in C (`fp32_lu_solve`, `fp64_lu_solve`, `arb_mat_solve_lu`
with Euclidean L2 radius bounds, `bcir_mpa_solve_{dixon,multimodular}_exact`) under contract target `1e-10`
(`stage4_mpa5_mpa7.json`, `fig08`):

| System | $\kappa_2$ | Selected (`delta_in = 0`) | Cost (µs) | Speedup vs Always-Exact | Selected (`delta_in = 1e-3`) | Cost (µs) |
|---|---:|---|---:|---:|---|---:|
| `well_cond_8` | `1.56e+00` | `fp64_lu` | 0.41 | **`187.1x`** | `fp32_lu` | 0.39 |
| `hilbert_4` | `1.55e+04` | `fp64_lu` | 0.13 | **`51.5x`** | `fp32_lu` | 0.12 |
| `hilbert_6` | `1.50e+07` | `fp64_lu` | 0.27 | **`76.2x`** | `fp64_lu` | 0.27 |
| `hilbert_8` | `1.53e+10` | `arb128_ball` | 22.89 | `1.3x` | `fp64_lu` | 0.43 |
| `hilbert_10` | `1.60e+13` | `arb128_ball` | 39.12 | `1.5x` | `fp64_lu` | 0.67 |
| `hilbert_12` | `1.68e+16` | `arb128_ball` | 61.52 | `1.6x` | `arb128_ball` | 61.52 |
| `hilbert_14` | `4.32e+18` | `bcir_exact_crt` | 122.83 | `1.0x` | `arb128_ball` | 93.78 |

Separating input uncertainty from operation rounding prevents wasting 128-bit/exact compute when input noise
(`delta_in = 1e-3`) already dominates the error budget (`hilbert_6..10` drop from `arb128_ball` to `fp64_lu`,
`hilbert_14` drops from `bcir_exact_crt` to `arb128_ball`, and `well_cond_8` / `hilbert_4` drop to measured C `fp32_lu`).

---

### 3.6 MPA-6: Memory-Aware & HAM-Tiered Elimination (`bcir_static_memory.cpp` + `bcir_dma.c` + `O_DIRECT`)

Linking BCIR's C++23 static-memory solver (`bcir_sm_lower_bound`, `bcir_sm_incumbent`) and freestanding DMA
compiler (`bcir_dma_descriptors`) directly with `bcir_mpa_solve_multimodular_exact` and real 4096-byte-aligned
`O_DIRECT` backing storage (`stage2_mpa2_mpa6.json`, `fig05`, `n_primes = 64`, median of 3 full-solve trials).
The static-memory lifetime model accounts for **every full-solve buffer and runtime capacity** (persistent CRT
accumulators at `n_primes + 4` limbs, rational output arrays `x_num`/`x_den` + limb slabs, per-prime elimination
tiles floored at the 4096-byte `O_DIRECT` slot, periodic Farey reconstruction + exact `A*x == b` verification
scratch, and 4096-aligned checkpoint serialization after CRT release). Mode C enforces complete
`pwrite_all`/`pread_all` slot transfers with intermediate buffer poisoning, then performs and times full Garner
CRT accumulation, periodic Farey reconstruction, exact `A*x == b` verification, limb-for-limb parity checks
against Mode B, and serialized certificate checkpointing while tracking simultaneous live DRAM peaks across
both solve+verify and checkpoint phases:

| $n$ | Primes $P$ | Unrestricted Peak (KiB) | C++23 `bcir_sm` / G26 LB (KiB) | C11 Arena Peak (KiB, % Unres) | HAM Live DRAM Peak (KiB) | Arena Time (ms) | HAM `O_DIRECT` Total (ms) | `O_DIRECT` I/O (ms, %) | DMA Descs | Exact Match |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 16 | 8 | 33.1 | 24.1 / 24.1 | 24.1 (72.8%) | 28.2 | 0.73 | 10.76 | 9.87 (91.8%) | 1 | YES |
| 24 | 12 | 71.0 | 41.8 / 41.8 | 41.8 (58.8%) | 45.8 | 2.19 | 16.35 | 14.18 (86.7%) | 1 | YES |
| 32 | 16 | 138.1 | 70.1 / 70.1 | 70.1 (50.8%) | 74.3 | 5.74 | 25.67 | 20.03 (78.0%) | 1 | YES |
| 48 | 24 | 392.0 | 167.0 / 167.0 | 167.0 (42.6%) | 179.2 | 27.23 | 53.78 | 31.58 (58.7%) | 1 | YES |
| 64 | 32 | 865.4 | 337.4 / 337.4 | 337.4 (39.0%) | 353.7 | 61.55 | 110.21 | 49.13 (44.6%) | 1 | YES |
| 80 | 40 | 1,630.3 | **605.3 / 605.3** (`2.69x` cut) | **605.3** (37.1%) | **633.6** | 144.99 | 221.58 | 76.45 (34.5%) | 1 | YES |

- **Feasible full-solve lifetime scheduling wins cleanly in RAM:** `bcir_sm_incumbent` matches both the G26
  concurrent-live lower bound and the actual measured C11 single-arena peak (`605.3 KiB` vs `1,630.3 KiB`
  unrestricted at `n = 80`, a genuine **`2.69x`** full-solve working-memory reduction, `37.1%` of unrestricted,
  with all CRT, output, verification, and checkpoint buffers accounted for).
- **Honest full-solve HAM `O_DIRECT` trade-off:** Mode C's simultaneous live DRAM peak tracks `arena_reuse_peak`
  plus the 4096-aligned `O_DIRECT` staging tile and modular vectors (`28.2 KiB` at `n = 16` up to `633.6 KiB`
  at `n = 80`), while `O_DIRECT` staging adds real storage I/O overhead (`91.8%` of total time at `n = 16`,
  amortizing down to `34.5%` at `n = 80` as $O(n^3)$ elimination grows faster than $O(n^2)$ I/O, for a `1.53x`
  total full-solve slowdown at `n = 80`). HAM disk streaming should only activate when the in-core working set
  exceeds the declared DRAM budget (`plan_exact_linear_solve`).

---

### 3.7 MPA-7: Joint G5 Graph-Aware Precision + BCIR-MPA Pareto Optimization

Three precision-sensitive neural primitives verified against exact rational truth (`stage4_mpa5_mpa7.json`, `fig08`):
1. **RMSNorm Large-Offset Cancellation ($x_i = 10^4 + d_i$, $N = 1,024$):**
   - Naive one-pass `BF16` and `FP32` suffer **`100%` catastrophic cancellation (`rel_err = 1.00`)**.
   - Algebraic reformulation (`fp32_reformulated_shift`) cuts error **`158,376x`** to `6.31e-06` without leaving
     FP32; under a strict `1e-6` contract, Pareto selection picks `fp64_onepass` (`err = 2.72e-08`, `12.3 µs`),
     and `fp64_reformulated_shift` achieves `3.17e-14` (`24.8 µs`).
2. **G5 Graph-Aware Rounding Amplification (fixed `depth = 8, width = 8`, identical exact output `22.3109`):**
   - Using an exact-dyadic operator family (`17/16`, `3/16`, `1/2`, `3/4`, `3/8`) with every input, coefficient,
     and operation strictly rounded to the active execution precision (`bf16`, `fp32`, `fp64`) so zero
     coefficient-quantization mismatch biases any shape, `high_fanout_reconvergent` amplifies rounding error
     **`52.1x`** in `BF16` (`8.33e-03 -> 4.34e-01`) and **`7.3x`** in `FP32` (`6.78e-08 -> 4.95e-07`)
     relative to `linear_chain` (`binary_tree` at `8.48e-03` BF16 / `1.76e-08` FP32).
   - Promoting only high-fanout reconvergent hubs (`G5+MPA Graph-Aware Policy`) cuts diamond error to
     `3.66e-15` (**`1.35e+08x`** tighter than uniform `FP32`) while keeping low-sensitivity chains in `BF16`
     and binary trees in `FP32`.
3. **MoE Near-Tie Top-2 Routing ($\Delta = 10^{-6}$, Farey bound $2\varepsilon < 1/(bd)$):**
   - `BF16` flips top-2 routing completely (`[0, 1]` vs exact `[15, 14]`), while `FP32` and `FP64` satisfy the
     Farey separation bound and preserve exact top-2 ordering.

---

### 3.8 MPA-8: Algebraic Compiler Rewrite Certification

Across `18` compiler and geometric-algebra rewrite cases (`10` valid including Karatsuba, Gauss 3-mul,
Strassen, Horner, and `G(2,4)` Plücker swap; `8` subtle invalid including axis-vanishing quartics,
small-grid polynomials, and `10^-9` / `10^-13` perturbations; `stage3_mpa3_mpa8.json`, `fig07`), where the
FP32 baseline rounds every intermediate coefficient, power multiplication, term product, and accumulation strictly
in IEEE-754 `binary32`:

| Verification Method | False Certifications (of 8 Invalid) | False Rejections (of 10 Valid) |
|---|---:|---:|
| Small-Grid Probing (`{0, 1, 2}` / axes) | `6 / 8` (`75.0%`) | `0 / 10` |
| Random Continuous FP32 (true `binary32` ops, `tol = 1e-5`) | `2 / 8` (`25.0%`) | `0 / 10` |
| Random Continuous FP64 (`tol = 1e-10`) | `1 / 8` (`12.5%`) | `0 / 10` |
| **BCIR Exact Gröbner Membership (`certify_algebraic_rewrite`)** | **`0 / 8` (`0.0%`)** | **`0 / 10`** |

---

## 4. Architectural Recommendations & Next Milestones

1. **Completed foundation (`MPA-0..MPA-3` + prototypes of `MPA-4..MPA-7`):** Typed L3 domain registry,
   fail-closed 16-field contracts, zero-heap C11/Python arithmetic twins (`bcir-cc` clean), exact rational
   solvers (`Bareiss`, arena-reused `Multi-Prime CRT+Farey`, `Dixon p-adic`), C++23 static-memory + C11 DMA
   integration, modular F4/F5 with C11 RREF, adaptive precision ladder, and exact rewrite certification.
2. **Highest-leverage next engineering steps (for subsequent PRs):**
   - **Montgomery/Barrett modular reduction in `bcir_mpa_ntt_transform_u32`:** Replacing 64-bit `%` in the
     inner NTT butterfly loop will shift the portable NTT crossover well below `65,536` bits.
   - **Optional hosted GMP/FLINT/Arb provider seam:** Keep `runtime/c/bcir_mpa.c` freestanding/dependency-free
     for embedded & verified targets, and allow hosted workloads to dispatch large (`> 4,096b` or `n >= 32`)
     operations to GMP/FLINT/Arb while still verifying outputs under BCIR's `MpaNumericalContract` and
     `bcir_mpa_verify_rational_solution`.
   - **Native C11/C++23 symbolic preprocessing for F4:** Moving polynomial monomial packing and reducer lookup
     from Python into C++23 will unlock the `< 0.15 ms` C11 RREF kernel for larger Gröbner ideals.
