# Size ladder for BCIR architectures: the wedge head ported, and stage 1 (2026-12-24)

Status at 2026-12-25 09:47 UTC: stage 1 is finished (35 runs) and K1 (key-value shapes) is running; the K1 tables are
regenerated as runs land. Everything here is experimental and changes no earlier result.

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

## Stage 1 verdict (0.8M and 4.4M, 3 seeds each)

Gaps are arm minus B0 in accuracy points (recall) or BPB (language, lower is better). R0 B0 and MH11 rows are
the 2026-12-20 and 2026-12-24 records (B0 seed 101 reproduced bit for bit); R1 and L1 are this run.

| test | WG11 at R0 (0.8M) | WG11 at R1 (4.4M) | MH11 at R0 | MH11 at R1 |
|---|---:|---:|---:|---:|
| kv1 T256 | -32.6 | 0.0 (both 100) | +20.3 | 0.0 (both 100) |
| kv2 T256 | -13.9 | +16.2 | +10.4 | +23.8 |
| kv4 T256 | -5.5 | +12.8 | n/a | +26.3 |
| MQAR-16 T256 | +0.1 | +4.5 | +0.4 | +12.0 |
| passkey T256 | -11.6 | -39.4 | +21.7 | +10.2 |
| kv1 T1024 | n/a | -14.8 | n/a | +0.4 |
| test BPB, L1 language rung | (no R0 language rung) | -0.005 (noise about 0.015) | | +0.073 |

- **Geometric layer (wedge):** the recall gap to B0 closes and flips between 0.8M and 4.4M on multi-key
  recall (kv2 from -14 to +16 points, kv4 from -6 to +13), which clears the 5-point noise bar, so the rule
  calls the size threshold **supported for multi-key recall**. Two tests go the other way: passkey (one
  needle in long filler) and kv1 at T1024 get worse relative to B0, so the wedge's running-mean anchor loses
  long-range single-item lookup as context grows. On language modelling WG11 ties B0 at 4.4M (test 1.788 vs
  1.793 BPB, dev 1.409 vs 1.423) with half the 4K decode state (12.0 vs 24.0 MiB); a second language rung
  (L2, 9.7M) is needed before the language side of the threshold can be judged.
- **Keyed memory (MPK):** it does not help most at small size. Its recall lead over B0 holds or grows from
  0.8M to 4.4M (MQAR-16 from +0.4 to +12.0, kv2 from +10 to +24), and MH11 is the strongest recall arm at
  4.4M. Its cost is language quality: +0.073 test BPB at L1, the largest gap of the three arms.
- **Reading:** the two layer kinds split the work. MPK slots carry exact key-value binding at every size
  tested; the wedge head carries language statistics and multi-key structure once the model has 4.4M
  parameters, but not long-range needle lookup. That points to a three-way hybrid (GQA for long range, wedge
  for language, MPK for binding) as the next arm, tested at R2/L2.
- **Caveats:** one language rung only; each arm's learning rate was chosen on seed 101 and the wedge prefers
  a higher rate than B0 at 4.4M (1e-3 recall, 4e-3 language vs 5e-4 and 2e-3); kv1 is at ceiling for every
  arm at R1, so it can no longer separate them; the host was shared with another benchmark for part of the
  run, so tok/s figures are indicative only.

## Stage 1 results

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
| B0 | 0.0005 | 101,202,303 | 4,427,008 | 1.207 ± 0.076 | 100.0 | 50.6 ± 0.8 | 26.7 ± 0.8 | 7.5 ± 0.4 | 18.5 ± 0.8 | 25.4 ± 1.0 | 100.0 ± 0.0 | 89.8 ± 6.2 | 99.6 ± 0.5 | 6.3 ± 0.1 | 55.9 ± 19.2 | 23129 ± 1672 |
| B0 | 0.001 | 101 | 4,427,008 | 1.220 | 100.0 | 57.1 | 31.6 | 8.8 | 15.7 | 23.6 | 100.0 | 69.0 | 100.0 | 6.2 | 38.2 | 30665 |
| MH11 | 0.00025 | 101 | 4,421,092 | 1.097 | 100.0 | 75.3 | 52.1 | 15.2 | 34.1 | 24.6 | 100.0 | 99.9 | 100.0 | 6.2 | 92.7 | 18864 |
| MH11 | 0.0005 | 101,202,303 | 4,421,092 | 1.046 ± 0.071 | 100.0 | 74.4 ± 0.8 | 53.0 ± 0.9 | 19.5 ± 0.1 | 37.7 ± 0.5 | 25.5 ± 0.9 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 | 6.3 ± 0.0 | 79.0 ± 15.6 | 19119 ± 258 |
| MH11 | 0.001 | 101 | 4,421,092 | 1.138 | 100.0 | 75.0 | 51.8 | 18.8 | 33.7 | 23.5 | 100.0 | 100.0 | 100.0 | 6.3 | 78.9 | 18691 |
| WG11 | 0.00025 | 101 | 4,417,024 | 1.569 | 100.0 | 49.5 | 23.8 | 5.9 | 12.2 | 23.2 | 100.0 | 26.7 | 95.7 | 6.3 | 18.2 | 30362 |
| WG11 | 0.0005 | 101 | 4,417,024 | 1.495 | 100.0 | 53.9 | 28.3 | 8.3 | 15.2 | 23.7 | 100.0 | 96.8 | 99.8 | 6.2 | 54.0 | 27870 |
| WG11 | 0.001 | 101,202,303 | 4,417,024 | 1.404 ± 0.080 | 100.0 | 66.8 ± 3.3 | 39.5 ± 3.2 | 12.0 ± 1.1 | 17.6 ± 3.1 | 24.2 ± 1.3 | 100.0 ± 0.0 | 50.4 ± 13.4 | 84.8 ± 14.4 | 6.3 ± 0.0 | 38.2 ± 4.3 | 26788 ± 1230 |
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


### R0

| arm | lr | seeds | non-emb | final loss | kv1_T256 | kv2_T256 | kv4_T256 | mqar16_T256 | value_swap_T256 | query_change_T256 | ordered_T256 | passkey_T256 | kv1_T1024 | ordered_T1024 | passkey_T1024 | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K1h2g1 | 0.0005 | 101,202 | 738,432 | 1.711 ± 0.127 | 60.5 ± 0.8 | 37.3 ± 2.0 | 20.6 ± 1.2 | 5.6 ± 0.1 | 11.5 ± 0.1 | 20.4 ± 1.5 | 100.0 ± 0.0 | 32.2 ± 3.2 | 55.5 ± 3.2 | 6.4 ± 0.1 | 24.7 ± 9.2 | 96634 ± 342 |
| K1h8g1 | 0.0005 | 101,202 | 738,432 | 1.782 ± 0.129 | 23.7 ± 5.5 | 18.5 ± 2.6 | 11.1 ± 1.3 | 4.5 ± 0.2 | 6.4 ± 0.1 | 10.9 ± 2.6 | 100.0 ± 0.0 | 20.9 ± 0.1 | 14.3 ± 0.4 | 6.2 ± 0.1 | 11.8 ± 0.4 | 63570 ± 2903 |
| K1h8g2 | 0.0005 | 101,202 | 730,240 | 1.770 ± 0.135 | 28.6 ± 2.0 | 21.0 ± 2.9 | 12.5 ± 0.7 | 4.8 ± 0.1 | 7.3 ± 1.3 | 13.7 ± 1.0 | 100.0 | 26.9 ± 1.7 | 14.6 ± 5.2 | 6.1 ± 0.0 | 18.3 ± 5.9 | 68229 ± 1611 |
| K1m31 | 0.0005 | 101,202 | 749,316 | 1.774 ± 0.073 | 63.7 ± 9.5 | 38.8 ± 4.9 | 20.7 ± 1.8 | 5.4 ± 0.2 | 10.4 ± 1.1 | 19.9 ± 2.2 | 100.0 ± 0.0 | 34.8 ± 2.6 | 24.6 ± 10.3 | 6.3 ± 0.0 | 30.6 ± 4.0 | 46429 ± 2031 |
| K1mggm | 0.0005 | 101,202 | 729,304 | 1.665 ± 0.129 | 71.0 ± 0.4 | 43.1 ± 0.7 | 23.1 ± 0.6 | 5.8 ± 0.1 | 12.6 ± 0.1 | 19.7 ± 1.4 | 100.0 ± 0.0 | 51.6 ± 0.5 | 34.6 ± 9.0 | 6.3 ± 0.0 | 39.6 ± 0.0 | 54833 ± 6516 |
| K1mh11g4 | 0.0005 | 101,202 | 737,496 | 1.680 ± 0.137 | 77.0 ± 8.1 | 43.1 ± 1.1 | 23.1 ± 0.6 | 5.6 ± 0.1 | 12.4 ± 0.6 | 21.4 ± 1.1 | 100.0 ± 0.0 | 40.9 ± 6.3 | 34.8 ± 6.0 | 6.3 ± 0.0 | 32.2 ± 1.4 | 52534 ± 8235 |
| K1mh11h8 | 0.0005 | 101,202 | 740,560 | 1.753 ± 0.108 | 50.1 ± 4.1 | 30.4 ± 0.7 | 16.6 ± 0.4 | 4.9 ± 0.0 | 9.4 ± 1.0 | 15.5 ± 0.3 | 99.1 ± 1.2 | 34.6 ± 1.2 | 24.1 ± 8.3 | 7.3 ± 1.3 | 30.1 ± 9.4 | 44894 ± 7145 |
| K1mha | 0.0005 | 101,202 | 730,240 | 1.736 ± 0.151 | 52.3 ± 15.2 | 32.0 ± 3.4 | 18.3 ± 1.0 | 5.6 ± 0.1 | 10.2 ± 0.0 | 18.1 ± 1.4 | 100.0 ± 0.0 | 27.8 ± 2.3 | 34.0 ± 11.0 | 6.3 ± 0.0 | 19.6 ± 1.5 | 84269 ± 8297 |
| K1mla25 | 0.0005 | 101,202 | 738,560 | 1.944 ± 0.120 | 30.9 ± 8.4 | 23.1 ± 4.0 | 14.1 ± 0.8 | 4.6 ± 0.2 | 9.2 ± 0.3 | 13.5 ± 1.8 | 84.8 ± 21.4 | 28.8 ± 1.5 | 28.2 ± 9.1 | 6.2 ± 0.1 | 22.0 ± 0.2 | 75212 ± 4482 |
| K1mla50 | 0.0005 | 101,202 | 738,688 | 1.753 ± 0.122 | 45.0 ± 6.4 | 29.8 ± 2.3 | 16.7 ± 1.0 | 4.4 ± 0.1 | 10.3 | 16.7 ± 2.0 | 100.0 | 29.1 ± 1.0 | 44.0 ± 1.3 | 6.3 ± 0.1 | 28.2 ± 1.0 | 74759 ± 1209 |
| K1mlaNoPE | 0.0005 | 101,202 | 746,880 | 3.452 ± 0.063 | 55.9 ± 2.3 | 33.1 ± 2.4 | 19.3 ± 0.4 | 4.5 ± 0.7 | 11.2 ± 0.4 | 18.4 ± 0.8 | 10.1 ± 0.1 | 34.7 ± 2.7 | 55.0 ± 1.3 | 7.7 ± 0.0 | 34.0 ± 0.8 | 80906 ± 4194 |
| K1mlaR25 | 0.0005 | 101,202 | 742,784 | 1.892 ± 0.063 | 39.8 ± 3.0 | 25.7 ± 1.6 | 15.5 ± 0.3 | 5.1 ± 0.2 | 10.0 ± 0.2 | 15.8 ± 0.9 | 100.0 ± 0.0 | 25.9 ± 2.4 | 39.2 ± 3.5 | 6.4 ± 0.1 | 24.5 ± 2.1 | 70204 ± 9604 |
| K1mlaR8 | 0.0005 | 101,202 | 732,544 | 3.321 ± 0.104 | 48.4 ± 3.9 | 32.1 ± 4.7 | 18.0 ± 1.3 | 4.4 ± 0.0 | 10.6 ± 1.2 | 18.4 | 16.2 ± 1.0 | 28.6 ± 1.0 | 47.1 ± 6.1 | 7.5 ± 0.2 | 27.4 ± 1.6 | 69411 ± 8345 |
| K1mqa | 0.0005 | 101,202,303 | 730,240 | 1.776 ± 0.110 | 42.2 ± 3.2 | 26.9 ± 0.6 | 15.7 ± 0.3 | 4.9 ± 0.2 | 10.0 ± 0.2 | 15.6 ± 1.0 | 100.0 | 28.7 ± 0.7 | 32.1 ± 10.5 | 6.2 ± 0.0 | 19.2 ± 4.2 | 81615 ± 8169 |
