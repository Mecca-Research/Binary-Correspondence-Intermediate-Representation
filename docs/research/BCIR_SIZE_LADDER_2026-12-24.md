# Size ladder for BCIR architectures: the wedge head ported, and stage 1 (2026-12-24)

Status at 2026-12-25 05:56 UTC: stage 1 is running (29 runs finished); this page's result tables are regenerated as
runs land. Everything here is experimental and changes no earlier result.

## Question

Do geometric layers (the October global Grassmann/Pluecker wedge head) close their gap to plain attention
(B0) as models grow, while keyed-memory layers (MPK's Kalman slots, [BCIR_MPK_MIXER_PILOT_2026-12-24.md](BCIR_MPK_MIXER_PILOT_2026-12-24.md))
help most at small size? If a size threshold exists, the wedge arm's gap to B0 shrinks or flips with size.

## The wedge head in MIXER-EXT (BCIR_MIXER_WEDGE = 7)

Ported from Codex's 2026-10-18 query-aware global head (Modular-AI `BCIR Model Training/wedge-query-qware`,
`build/query_compact.c`; formulas in [BCIR_GEOMETRIC_HEAD_REVIEW_2026-10-19.md](BCIR_GEOMETRIC_HEAD_REVIEW_2026-10-19.md) §1).
Until now it lived only in research overlays of the old decoder trainer; the Dec 14 Haswell bake-off's "G1"
arm was a different design (Keyed-Wedge, a delta rule with an antisymmetric term).

| Step | Equation |
|---|---|
| reduce | z_t = Wz n_t (rank R, default 22) |
| prefix | v_t = sum_(j<t) z_j / sqrt(t), v_0 = 0 (FP64 running sum) |
| unit wedge | p_t = (z_t ^ v_t) / max(\|z_t ^ v_t\|, 1e-6), R(R-1)/2 coordinates (231 at R 22) |
| query contraction | c_t = q_t^T P_t, q_t = z_t / max(\|z_t\|, 1e-6) |
| readout | g_t = Wp p_t + Wc c_t (Wp, Wc start at unit standard deviation, as in October) |
| gate | a_t = sigmoid(Wa n_t + Wb g_t); y_t = a_t n_t + (1 - a_t) g_t, then the layer's Wo |

Decode state is R + 1 doubles per layer. New spec field `wedge_rank` (0 = 22, 3 to 64), appended to
`bcir_ext_spec` and the Python binding. Tests (`runtime/c/test_mixer_ext.c`, `bcir/tests/test_mixer_ext.py`):
finite-difference AD alone and in a G1-gated WEDGE/GQA hybrid, a dense FD sweep of every wedge tensor
(268 probes, max relative error 0.0039), 1 vs 3 thread bit identity over 3 AdamW steps, state bytes,
rank bounds. The alone check uses tolerance 1e-2: the unit wedge is sharply curved where z_t nears the
span of v_t, so central differences at eps 3e-3 carry an O(eps^2) error of a few 1e-3 on the embedding
(measured: the error falls with eps until FP32 noise, and the loss along that weight is smooth). Every
existing check still passes under GCC 13 and Clang 18, C11 and C23.

## Runners

- `tools/models/bakeoff_r0/r0_run.py --rung R0|R1|R2|R3`: recall rungs (vocabulary 512, T 256) at
  d 128/256/384/512. Pattern arms tile over the rung's layers; B0, A2, MH11 keep their R0 layouts, and B0
  seed 101 reproduces its 2026-12-20 record bit for bit (loss 1.64351, kv1 57.8%). New arms WG11
  (wedge, GQA alternating), WG11a (attention first), W4 (all wedge), and the K1 key-value shapes.
- `tools/models/bakeoff_r1/r1_run.py` (from #858): the R1-lite language rung (4.4M non-embedding,
  BPE-8192 curated no-Wikipedia mix, 20M tokens) with MH11 and WG11, MLP matched to B0's count. B0 seed 101
  reproduces its 2026-12-24 record (dev BPB 1.42722 against 1.4272), so the L1 table reuses B0 seeds 202 and 303
  from that record (#858, same data hashes) instead of rerunning them.
- Larger recall streams come from `recall_gen train 256 TOKENS SEED` (Modular-AI `bcir-bakeoff-data/src`).

## Plan

Full plans (rungs, budgets, decision rules, other platforms) are in Modular-AI
`BCIR Model Training/size-ladder-2026-12-24/`: `size-ladder-plan-2026-12-24.md` and
`kv-test-plan-2026-12-24.md`. In short: recall rungs R0 to R3 (0.8M to 23.6M) and language rungs L1 to L3
(4.4M to 23.6M) on this 4-core AMX host, where the 24.2M-token curated set caps the language ladder;
65M and 165M rungs need a Wikipedia mix built where Hugging Face is reachable and a many-core AMX machine.
Decision rule: the threshold is supported if WG11's gap to B0 shrinks across rungs by more than seed noise
(about 0.015 BPB, or 5 recall points), rejected if it stays flat.

## Stage 1 results so far

Host: 4-vCPU Xeon @ 2.30 GHz with AVX-512 and AMX, 15 GiB, AMX policy, FP64 guard off, 4 threads. Recall
rates are swept on seed 101 by final loss, language rates by dev BPB; a sweep whose best is its top point
gets one more point above it. Accuracies in %.


### R0

| arm | lr | seeds | non-emb | final loss | kv1_T256 | kv2_T256 | kv4_T256 | mqar16_T256 | value_swap_T256 | query_change_T256 | ordered_T256 | passkey_T256 | kv1_T1024 | ordered_T1024 | passkey_T1024 | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W4 | 0.0005 | 101 | 731,776 | 3.550 | 10.0 | 4.4 | 2.3 | 1.1 | 1.8 | 2.6 | 8.1 | 10.5 | 6.4 | 6.9 | 10.8 | 94318 |
| WG11 | 0.00025 | 101 | 735,104 | 1.730 | 9.5 | 9.8 | 7.3 | 4.5 | 4.4 | 7.4 | 100.0 | 10.5 | 2.1 | 6.3 | 10.6 | 86416 |
| WG11 | 0.0005 | 101,202,303 | 735,104 | 1.817 ± 0.109 | 19.1 ± 5.6 | 16.6 ± 3.6 | 11.9 ± 2.3 | 5.3 ± 0.6 | 6.7 ± 1.7 | 11.4 ± 2.4 | 100.0 ± 0.0 | 15.7 ± 5.0 | 10.2 ± 6.4 | 6.2 ± 0.0 | 13.5 ± 3.2 | 96299 ± 2848 |
| WG11 | 0.001 | 101 | 735,104 | 1.695 | 12.9 | 12.7 | 10.8 | 6.1 | 6.1 | 10.2 | 100.0 | 23.4 | 6.8 | 6.3 | 15.9 | 95673 |
| WG11a | 0.0005 | 101 | 735,104 | 1.676 | 36.7 | 23.8 | 13.4 | 4.9 | 7.4 | 13.4 | 100.0 | 16.6 | 22.8 | 6.2 | 11.7 | 93342 |

### R1

| arm | lr | seeds | non-emb | final loss | kv1_T256 | kv2_T256 | kv4_T256 | mqar16_T256 | value_swap_T256 | query_change_T256 | ordered_T256 | passkey_T256 | kv1_T1024 | ordered_T1024 | passkey_T1024 | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.00025 | 101 | 4,427,008 | 1.289 | 100.0 | 51.6 | 26.7 | 7.5 | 12.8 | 24.4 | 100.0 | 81.9 | 97.5 | 6.3 | 20.9 | 25796 |
| B0 | 0.0005 | 101 | 4,427,008 | 1.200 | 100.0 | 51.4 | 27.5 | 8.0 | 17.5 | 24.3 | 100.0 | 86.9 | 99.9 | 6.3 | 44.2 | 24744 |
| B0 | 0.001 | 101 | 4,427,008 | 1.220 | 100.0 | 57.1 | 31.6 | 8.8 | 15.7 | 23.6 | 100.0 | 69.0 | 100.0 | 6.2 | 38.2 | 30665 |
| MH11 | 0.00025 | 101 | 4,421,092 | 1.097 | 100.0 | 75.3 | 52.1 | 15.2 | 34.1 | 24.6 | 100.0 | 99.9 | 100.0 | 6.2 | 92.7 | 18864 |
| MH11 | 0.0005 | 101 | 4,421,092 | 1.037 | 100.0 | 75.2 | 51.9 | 19.6 | 37.8 | 25.7 | 100.0 | 100.0 | 100.0 | 6.3 | 94.0 | 19096 |
| MH11 | 0.001 | 101 | 4,421,092 | 1.138 | 100.0 | 75.0 | 51.8 | 18.8 | 33.7 | 23.5 | 100.0 | 100.0 | 100.0 | 6.3 | 78.9 | 18691 |
| WG11 | 0.00025 | 101 | 4,417,024 | 1.569 | 100.0 | 49.5 | 23.8 | 5.9 | 12.2 | 23.2 | 100.0 | 26.7 | 95.7 | 6.3 | 18.2 | 30362 |
| WG11 | 0.0005 | 101 | 4,417,024 | 1.495 | 100.0 | 53.9 | 28.3 | 8.3 | 15.2 | 23.7 | 100.0 | 96.8 | 99.8 | 6.2 | 54.0 | 27870 |
| WG11 | 0.001 | 101 | 4,417,024 | 1.346 | 100.0 | 67.3 | 39.8 | 11.5 | 21.1 | 25.6 | 100.0 | 46.0 | 89.6 | 6.3 | 34.3 | 26261 |
| WG11 | 0.002 | 101 | 4,417,024 | 1.580 | 61.5 | 48.5 | 31.7 | 10.5 | 13.5 | 24.1 | 100.0 | 33.2 | 57.5 | 6.2 | 30.6 | 20491 |

### L1 (test BPB at the end; dev BPB chose the rate)

| arm | lr | seeds | non-emb | dev BPB | test BPB | test BCIR docs | test GPT Data | tok/s | 4K state MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.002 | 101,202,303 | 4,427,008 | 1.4231 ± 0.0037 | 1.7928 ± 0.0058 | 1.8755 ± 0.0055 | 1.7835 ± 0.0059 | 13155 ± 1545 | 24.0 |
| MH11 | 0.001 | 101 | 4,421,092 | 1.4626 | 1.8931 | 1.9420 | 1.8876 | 11546 | 12.097 |
| MH11 | 0.002 | 101,202,303 | 4,421,092 | 1.4372 ± 0.0063 | 1.8655 ± 0.0076 | 1.9131 ± 0.0055 | 1.8601 ± 0.0081 | 10033 ± 1562 | 12.097 |
| MH11 | 0.004 | 101 | 4,421,092 | 1.4525 | 1.8784 | 1.9245 | 1.8731 | 11087 | 12.097 |
| WG11 | 0.001 | 101 | 4,417,024 | 1.4499 | 1.8751 | 1.9217 | 1.8698 | 15151 | 12.001 |
| WG11 | 0.002 | 101 | 4,417,024 | 1.4224 | 1.8527 | 1.8842 | 1.8491 | 14879 | 12.001 |
| WG11 | 0.004 | 101,202,303 | 4,417,024 | 1.4085 ± 0.0086 | 1.7879 ± 0.0175 | 1.8569 ± 0.0138 | 1.7801 ± 0.0179 | 11268 ± 1732 | 12.001 |
| WG11 | 0.008 | 101 | 4,417,024 | 1.4741 | 1.9076 | 1.9403 | 1.9039 | 12077 | 12.001 |

## Key-value track K1 (cache shapes)

Not started yet (it waits for stage 1).
