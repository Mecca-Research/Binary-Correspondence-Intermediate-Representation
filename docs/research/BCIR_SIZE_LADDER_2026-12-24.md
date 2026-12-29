# Size ladder for BCIR architectures: the wedge head ported, and stage 1 (2026-12-24)

Status at 2026-12-28 11:37 UTC: all runs here are finished. Stage 1 and K1 (key-value shapes), A6, the second-lookup
study, and the Triad and Poisson-kernel arms at 0.8M and 4.4M are in, and stage 2 ran as the shorter test the
user chose on 2026-12-27: the three-way mix MGWG against B0 on language at 13.3M, 3 seeds. Everything here is
experimental and changes no earlier result.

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

Fourteen shapes at R0 on 3 seeds (lr 5e-4), then the best three that pass the R0 keep rule plus the
smallest-state passer at R1. At 10:02 UTC the cloud host restarted onto a Xeon @ 2.10 GHz (also AMX); a
finished run (K1mqa seed 101) repeated bit for bit there, so accuracies are comparable across the move, but
tok/s after that point comes from the new host.

## K1 verdict (key-value cache shapes, 0.8M then 4.4M, 3 seeds each)

All shapes have B0's non-embedding count. Decode memory is the 4K-token cache plus any fixed state, from
the engine's own accounting. B0 and MH11 rows at 4.4M are stage 1's.

| shape at 4.4M | 4K decode memory | kv2 | kv4 | MQAR-16 | passkey | kv1 T1024 |
|---|---:|---:|---:|---:|---:|---:|
| B0 (GQA, 4 heads, 2 groups) | 24.0 MiB | 50.6 | 26.7 | 7.5 | 89.8 | 99.6 |
| K1h2g1 (GQA, 2 wide heads, 1 group) | 24.0 MiB | 51.0 | 26.5 | 7.0 | 87.6 | 100.0 |
| MH11 (MPK, GQA alternating) | 12.1 MiB | 74.4 | 53.0 | 19.5 | 100.0 | 100.0 |
| K1mggm (MPK, GQA, GQA, MPK) | 12.1 MiB | 75.2 | 52.6 | 19.7 | 99.9 | 100.0 |
| K1mh11g4 (MH11 with 4 groups) | 24.1 MiB | 75.3 | 53.1 | 17.6 | 100.0 | 100.0 |
| K1mh11h8 (MH11 with 8 heads, 2 groups) | 6.1 MiB | 75.2 | 53.0 | 19.1 | 99.9 | 99.7 |

- **Pick:** K1mh11h8 keeps MH11's recall with half of MH11's decode memory, a quarter of B0's. Narrower
  heads with fewer groups cost nothing here once MPK slots sit beside the attention layers.
- **Placement does not matter at 4.4M:** MPK alternating with GQA or at both ends of every four layers
  gives the same recall (within 1 point on every test).
- **More groups do not help:** giving MH11 four groups doubles its cache and lowers MQAR-16 by 2 points.
- **Attention alone:** two wide heads with one group match B0 at the same cache size, and no
  attention-only shape beats B0 on recall; one group with 4 heads (MQA) halves the cache and loses 10 kv1
  points at 0.8M.
- **MLA at 0.8M:** a latent of half the width reaches 44% kv1 against B0's 52%, a quarter width 31%. With
  no RoPE share or an eighth of the head, MLA never learns the ordering task (10 to 21% against 100%; a
  quarter share is enough), which keeps its training loss near 3.3, yet it passes the kv1 and MQAR-16 keep
  rule. The keep rule needs an ordering check (ordered T256 at 95% or more) before it is used again.
- **Caveat:** the container moved to another Xeon (2.10 GHz, also AMX) at 10:02 UTC during the 0.8M
  runs. A finished run repeated bit for bit there, so accuracies compare across the move, but tok/s at
  4.4M is from the new host and is not comparable with stage 1's.

**K1's pick on language (L1, 4.4M, 3 seeds, rate 2e-3 chosen over 1e-3 and 4e-3, 2026-12-27):** dev 1.4455 ± 0.0041
BPB (test 1.883) at 10,100 tok/s and 6.1 MiB. That is 0.008 above MH11 (1.4372, 12.1 MiB) and 0.022 above B0, so
halving MH11's cache with narrower heads costs a little on language though nothing on recall. It is the best of the
6 MiB-or-smaller arms here (A6 1.4508, Triad 1.4513, MWMG 1.4515), and the wedge-beside-attention WG11 (1.4085) is
still the only 4.4M arm that beats B0 on language.


### R0

| arm | lr | seeds | non-emb | final loss | kv1_T256 | kv2_T256 | kv4_T256 | mqar16_T256 | value_swap_T256 | query_change_T256 | ordered_T256 | passkey_T256 | kv1_T1024 | ordered_T1024 | passkey_T1024 | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K1h2g1 | 0.0005 | 101,202,303 | 738,432 | 1.730 ± 0.096 | 60.4 ± 0.6 | 37.2 ± 1.4 | 20.6 ± 0.9 | 5.6 ± 0.1 | 11.6 ± 0.2 | 20.1 ± 1.1 | 100.0 ± 0.0 | 32.3 ± 2.3 | 58.7 ± 6.1 | 6.3 ± 0.1 | 22.7 ± 7.4 | 92219 ± 7650 |
| K1h8g1 | 0.0005 | 101,202,303 | 738,432 | 1.805 ± 0.100 | 25.7 ± 5.3 | 19.8 ± 3.0 | 11.7 ± 1.4 | 4.5 ± 0.1 | 7.1 ± 1.2 | 11.5 ± 2.1 | 100.0 ± 0.0 | 21.3 ± 0.6 | 14.6 ± 0.7 | 6.2 ± 0.1 | 11.9 ± 0.4 | 64083 ± 2236 |
| K1h8g2 | 0.0005 | 101,202,303 | 730,240 | 1.792 ± 0.103 | 32.0 ± 6.1 | 21.1 ± 2.1 | 12.4 ± 0.5 | 4.7 ± 0.2 | 7.2 ± 0.9 | 13.3 ± 1.0 | 100.0 ± 0.0 | 26.7 ± 1.2 | 21.1 ± 11.9 | 6.2 ± 0.1 | 17.9 ± 4.2 | 69262 ± 2121 |
| K1m31 | 0.0005 | 101,202,303 | 749,316 | 1.892 ± 0.210 | 55.6 ± 15.6 | 34.1 ± 9.0 | 19.0 ± 3.1 | 5.0 ± 0.7 | 9.7 ± 1.5 | 18.0 ± 3.5 | 100.0 ± 0.0 | 29.0 ± 10.2 | 22.7 ± 8.0 | 6.3 ± 0.0 | 25.2 ± 9.9 | 42436 ± 7064 |
| K1mggm | 0.0005 | 101,202,303 | 729,304 | 1.692 ± 0.102 | 70.5 ± 0.9 | 42.6 ± 0.9 | 22.9 ± 0.6 | 5.8 ± 0.1 | 12.4 ± 0.3 | 20.0 ± 1.1 | 100.0 ± 0.0 | 50.9 ± 1.1 | 32.2 ± 7.6 | 6.2 ± 0.0 | 38.5 ± 1.9 | 52142 ± 6554 |
| K1mh11g4 | 0.0005 | 101,202,303 | 737,496 | 1.697 ± 0.101 | 75.3 ± 6.4 | 43.0 ± 0.8 | 23.4 ± 0.7 | 5.7 ± 0.2 | 12.5 ± 0.4 | 21.5 ± 0.8 | 100.0 ± 0.0 | 45.8 ± 9.5 | 26.6 ± 14.7 | 6.3 ± 0.0 | 32.1 ± 1.0 | 50787 ± 6563 |
| K1mh11h8 | 0.0005 | 101,202,303 | 740,560 | 1.765 ± 0.079 | 50.3 ± 2.9 | 31.2 ± 1.5 | 17.1 ± 1.0 | 5.0 ± 0.2 | 10.1 ± 1.4 | 15.8 ± 0.6 | 99.4 ± 1.0 | 37.4 ± 4.9 | 29.0 ± 10.3 | 7.0 ± 1.0 | 33.3 ± 8.7 | 43075 ± 5954 |
| K1mha | 0.0005 | 101,202,303 | 730,240 | 1.751 ± 0.110 | 57.0 ± 13.4 | 33.8 ± 3.9 | 18.9 ± 1.1 | 5.5 ± 0.1 | 10.7 ± 0.7 | 18.1 ± 1.0 | 100.0 ± 0.0 | 28.5 ± 2.0 | 37.9 ± 10.3 | 6.3 ± 0.0 | 18.5 ± 2.3 | 83410 ± 6052 |
| K1mla25 | 0.0005 | 101,202,303 | 738,560 | 1.929 ± 0.089 | 31.2 ± 6.0 | 22.6 ± 2.9 | 13.6 ± 1.0 | 4.5 ± 0.2 | 9.2 ± 0.2 | 12.9 ± 1.6 | 89.8 ± 17.4 | 28.6 ± 1.1 | 29.8 ± 7.0 | 6.2 ± 0.1 | 22.6 ± 1.1 | 71840 ± 6646 |
| K1mla50 | 0.0005 | 101,202,303 | 738,688 | 1.778 ± 0.096 | 43.7 ± 5.0 | 29.1 ± 2.0 | 16.2 ± 1.1 | 4.5 ± 0.3 | 10.2 ± 0.1 | 16.2 ± 1.7 | 100.0 ± 0.0 | 28.4 ± 1.4 | 43.7 ± 1.1 | 6.3 ± 0.1 | 26.6 ± 2.9 | 70445 ± 7521 |
| K1mlaNoPE | 0.0005 | 101,202,303 | 746,880 | 3.472 ± 0.057 | 52.0 ± 6.9 | 31.0 ± 4.1 | 17.8 ± 2.7 | 4.6 ± 0.5 | 9.9 ± 2.3 | 16.8 ± 2.9 | 10.0 ± 0.2 | 33.1 ± 3.3 | 51.3 ± 6.5 | 7.7 ± 0.1 | 32.4 ± 2.7 | 77293 ± 6925 |
| K1mlaR25 | 0.0005 | 101,202,303 | 742,784 | 1.882 ± 0.048 | 41.0 ± 2.9 | 26.0 ± 1.2 | 15.8 ± 0.6 | 5.0 ± 0.2 | 10.2 ± 0.4 | 15.8 ± 0.7 | 99.8 ± 0.2 | 27.1 ± 2.6 | 40.3 ± 3.1 | 6.4 ± 0.1 | 25.6 ± 2.3 | 66976 ± 8796 |
| K1mlaR8 | 0.0005 | 101,202,303 | 732,544 | 3.279 ± 0.104 | 49.4 ± 3.3 | 32.6 ± 3.4 | 18.4 ± 1.2 | 4.5 ± 0.2 | 10.7 ± 0.9 | 18.3 ± 0.2 | 17.8 ± 2.9 | 28.5 ± 0.8 | 48.5 ± 4.9 | 7.3 ± 0.3 | 27.5 ± 1.2 | 66117 ± 8208 |
| K1mqa | 0.0005 | 101,202,303 | 730,240 | 1.776 ± 0.110 | 42.2 ± 3.2 | 26.9 ± 0.6 | 15.7 ± 0.3 | 4.9 ± 0.2 | 10.0 ± 0.2 | 15.6 ± 1.0 | 100.0 | 28.7 ± 0.7 | 32.1 ± 10.5 | 6.2 ± 0.0 | 19.2 ± 4.2 | 81615 ± 8169 |

### R1

| arm | lr | seeds | non-emb | final loss | kv1_T256 | kv2_T256 | kv4_T256 | mqar16_T256 | value_swap_T256 | query_change_T256 | ordered_T256 | passkey_T256 | kv1_T1024 | ordered_T1024 | passkey_T1024 | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K1h2g1 | 0.0005 | 101,202,303 | 4,427,008 | 1.194 ± 0.093 | 100.0 | 51.0 ± 0.3 | 26.5 ± 0.3 | 7.0 ± 0.1 | 17.0 ± 0.7 | 25.0 ± 0.1 | 100.0 ± 0.0 | 87.6 ± 3.9 | 100.0 ± 0.1 | 6.4 ± 0.0 | 48.8 ± 2.4 | 31945 ± 947 |
| K1mggm | 0.0005 | 101,202,303 | 4,421,092 | 1.035 ± 0.070 | 100.0 | 75.2 ± 0.6 | 52.6 ± 0.2 | 19.7 ± 0.3 | 37.5 ± 0.4 | 24.7 ± 1.4 | 100.0 | 99.9 ± 0.1 | 100.0 | 6.3 ± 0.0 | 76.6 ± 29.0 | 15238 ± 3685 |
| K1mh11g4 | 0.0005 | 101,202,303 | 4,396,516 | 1.046 ± 0.076 | 100.0 | 75.3 ± 0.8 | 53.1 ± 0.7 | 17.6 ± 0.5 | 36.5 ± 1.1 | 25.8 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 | 6.3 ± 0.1 | 83.6 ± 10.4 | 17227 ± 716 |
| K1mh11h8 | 0.0005 | 101,202,303 | 4,402,600 | 1.064 ± 0.076 | 100.0 | 75.2 ± 0.5 | 53.0 ± 0.5 | 19.1 ± 0.3 | 36.9 ± 0.2 | 24.2 ± 1.5 | 100.0 ± 0.0 | 99.9 ± 0.1 | 99.7 ± 0.5 | 6.3 ± 0.0 | 81.0 ± 9.3 | 15108 ± 335 |

## Stage 2: the three-way mix at 13.3M (asked for 2026-12-25)

Stage 1 pointed to a split of work: GQA for long-range lookup, the wedge head for language and multi-key
structure, MPK slots for exact binding. MGWG tests that split as one model: MPK, GQA, wedge, GQA tiled over
8 layers (2 MPK, 4 GQA, 2 wedge), so half its layers are GQA as in MH11 and WG11. It runs against B0, MH11
and WG11 at R2 (recall, 60M tokens) and L2 (language, d 384, 8 layers, 13.3M non-embedding, 60M tokens,
about 2.5 passes of the curated mix with each later pass in a fresh seeded order), every arm's MLP matched
to B0's count within 0.5%. Two learning rates per arm on seed 101 (the stage 1 best and half of it; for
MGWG, MH11's and WG11's bests), one more above if the best is the top point, then seeds 202 and 303.
That full plan needs about 70 host hours, and this host stops background runs a few minutes after the agent's
turn ends, so on 2026-12-27 the user chose a shorter test first: MGWG against B0 on L2 only, 3 seeds, both at
lr 2e-3 (B0's 4.4M best and in both arms' sweep lists, so no rate sweep). Runs now checkpoint every 5 minutes.
The two R2 recall runs finished before that (MGWG seed 101 at lr 5e-4 and 1e-3) stay in the table below.

### Verdict for the shorter test (2026-12-28)

MGWG does not match B0 on language at 13.3M. It trails on every seed: dev BPB +0.0115, +0.0025 and +0.0113
(mean +0.0084, against seed spreads of ±0.0024 for B0 and ±0.0041 for MGWG), and test BPB +0.019 on the
mean. It keeps half of B0's 4K decode state (24.1 MiB against 48.0 MiB in FP32, 6,144 against 12,288 key-value
bytes per token) and trains 12% slower (7,200 against 8,200 tokens per second on this host).

| arm | seeds | dev BPB (pooled) | test BPB (pooled) | dev, BCIR docs | train tok/s | 4K decode state MiB | non-embedding params |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 3 | 1.2257 ± 0.0024 | 1.5573 ± 0.0062 | 1.7443 ± 0.0025 | 8,182 | 48.0 | 13,277,568 |
| MGWG | 3 | 1.2341 ± 0.0041 | 1.5767 ± 0.0155 | 1.7627 ± 0.0027 | 7,204 | 24.1 | 13,213,988 |

Per-seed dev gap, MGWG minus B0: +0.0115, +0.0025, +0.0113 (mean +0.0084)

How to read it against 4.4M: the 6-layer hybrids with one attention layer (A6, the Triad, MWMG) trailed B0 by
about 0.028 dev BPB at 4.4M, and WG11 (half wedge, half GQA) led B0 by 0.015 while MH11 (half MPK) trailed
by 0.014. MGWG, half GQA with the other half split between MPK and wedge, lands between those at 13.3M,
closer to B0 than the one-attention hybrids but not inside B0's noise. The data and tokenizer differ between
rungs (L1 20M tokens, L2 60M), so the 4.4M and 13.3M gaps compare in direction, not exactly.

What this test leaves open:
- Learning rate: both arms ran at 2e-3, B0's 4.4M best. MGWG's own sweep list had 4e-3 above it, and WG11's best
  language rate at 4.4M was 4e-3, so part of the gap may be the rate. One MGWG run at 4e-3 (about
  2.4 hours) would settle whether it closes.
- Recall at 13.3M: the R2 recall runs, and MH11 and WG11 at L2, were dropped from the shorter test.
- Decode speed: the 4K state is measured; tokens per second at 4K decode for this shape were not timed.


### R2

| arm | lr | seeds | non-emb | final loss | kv1_T256 | kv2_T256 | kv4_T256 | mqar16_T256 | value_swap_T256 | query_change_T256 | ordered_T256 | passkey_T256 | kv1_T1024 | ordered_T1024 | passkey_T1024 | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MGWG | 0.0005 | 101 | 13,213,988 | 0.508 | 100.0 | 95.8 | 89.8 | 58.2 | 69.9 | 82.3 | 100.0 | 99.9 | 100.0 | 6.3 | 87.1 | 10120 |
| MGWG | 0.001 | 101 | 13,213,988 | 0.497 | 100.0 | 95.9 | 87.8 | 56.2 | 67.4 | 76.2 | 100.0 | 100.0 | 99.9 | 6.0 | 70.8 | 9829 |

### L2 (test BPB at the end; dev BPB chose the rate)

| arm | lr | seeds | non-emb | dev BPB | test BPB | test BCIR docs | test GPT Data | tok/s | 4K state MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.002 | 101,202,303 | 13,277,568 | 1.2257 ± 0.0024 | 1.5573 ± 0.0062 | 1.6334 ± 0.0014 | 1.5487 ± 0.0068 | 8182 ± 458 | 48.0 |
| MGWG | 0.002 | 101,202,303 | 13,213,988 | 1.2341 ± 0.0041 | 1.5767 ± 0.0155 | 1.6465 ± 0.0059 | 1.5688 ± 0.0166 | 7204 ± 47 | 24.097 |

## A6: MPK with 32 slots beside one-group attention (asked for 2026-12-25)

A6 is our reading of an arm from a Gemini run, A6_MPK32_WideGQA, whose exact shape was not shared: MPK with
32 slots alternating with GQA that keeps one key-value group, the MLP widened to B0's non-embedding count.
Its 4K decode memory here is 6.19 MiB, 25.8% of B0's 24.0 MiB, which is the -74.2% the Gemini run reported,
so the cache shape matches. It runs at 4.4M on recall (R1, lr 5e-4, 3 seeds) and language (L1, two rates
on seed 101 then 3 seeds) beside K1's pick, K1mh11h8 (8 heads, 2 groups, 6.10 MiB). B0 and MH11 rows come
from stage 1. This engine has no cached-decode path; the reference decode timer in the next two sections gives ratios between arms.

**A6 verdict (4.4M, 3 seeds on recall and language, 2026-12-26):** A6 keeps MPK's recall at a quarter of
B0's decode memory, but it does not hold B0's language score.

- Recall (R1, 6 layers): kv1 100%, kv2 75.3%, kv4 52.4%, MQAR-16 19.5%, ordering 100%, kv1 at 1,024
  tokens 100%. That is MH11's level (74.4%, 53.0%, 19.5%) and well above B0 (50.6%, 26.7%, 7.5%). The
  other platform's long kv1 loss for MPK hybrids (A6 3.1% at its 4-layer size) does not show here at 6
  layers.
- Language (L1, lr 2e-3 chosen on seed 101): dev 1.4508 ± 0.0065 BPB against B0's 1.4231 ± 0.0037
  (+0.028) and MH11's 1.4372 ± 0.0063 (+0.014); test 1.889 against B0's 1.793 (+0.096) and MH11's 1.866.
  The gap to B0 is more than 4 times the seed spread, so it fails the "BPB within noise" rule. The other
  platform's run agrees on the direction (A6 2.886 vs A1 2.863 dev BPB there).
- Cost: 6.19 MiB of 4K decode memory (B0 24.0, MH11 12.1), and in the reference timer 561 tok/s at 4K
  against B0's 277. Training ran at about 8,100 tok/s against B0's 13,200 here (MPK's slot scan is the
  extra work).

So A6 is the cheapest way here to buy MPK's recall, at about 0.03 dev BPB of language. The wedge
(WG11, dev 1.4085 at 12.0 MiB) remains the language leader at this size.


### R0

| arm | lr | seeds | non-emb | final loss | kv1_T256 | kv2_T256 | kv4_T256 | mqar16_T256 | value_swap_T256 | query_change_T256 | ordered_T256 | passkey_T256 | kv1_T1024 | ordered_T1024 | passkey_T1024 | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A6P | 0.0005 | 101,202,303 | 747,744 | 1.753 ± 0.119 | 52.5 ± 3.4 | 32.5 ± 1.6 | 19.1 ± 0.6 | 5.1 ± 0.3 | 9.1 ± 1.1 | 16.8 ± 1.0 | 100.0 ± 0.0 | 37.1 ± 1.9 | 10.0 ± 5.1 | 6.3 ± 0.1 | 23.1 ± 5.1 | 23539 ± 1347 |
| A6WP | 0.0005 | 101,202,303 | 741,980 | 2.596 ± 0.814 | 62.2 ± 13.1 | 46.1 ± 6.8 | 30.1 ± 5.2 | 4.4 ± 0.5 | 10.1 ± 0.4 | 16.9 ± 1.2 | 69.4 ± 26.7 | 32.8 ± 8.2 | 43.7 ± 10.9 | 6.7 ± 0.1 | 24.7 ± 5.1 | 24637 ± 3892 |
| A6WP | 0.001 | 101,202,303 | 741,980 | 2.253 ± 0.943 | 56.2 ± 9.3 | 42.4 ± 4.9 | 28.8 ± 2.9 | 4.1 ± 0.9 | 9.6 ± 0.8 | 14.8 ± 0.9 | 73.8 ± 45.3 | 31.6 ± 5.9 | 43.8 ± 9.1 | 6.6 ± 0.4 | 19.3 ± 2.0 | 31510 ± 2234 |
| A6WT | 0.0005 | 101,202,303 | 741,976 | 1.735 ± 0.089 | 54.9 ± 4.8 | 40.9 ± 2.3 | 28.0 ± 0.8 | 5.5 ± 0.2 | 11.1 ± 0.6 | 16.8 ± 0.9 | 100.0 ± 0.0 | 38.4 ± 6.0 | 35.2 ± 4.3 | 6.2 ± 0.1 | 24.1 ± 0.7 | 24677 ± 2144 |
| B0P | 0.0005 | 101,202,303 | 738,448 | 1.764 ± 0.097 | 70.8 ± 10.7 | 32.2 ± 3.5 | 15.0 ± 1.5 | 3.5 ± 0.3 | 7.8 ± 0.5 | 13.6 ± 1.6 | 100.0 | 20.9 ± 2.2 | 7.4 ± 9.6 | 6.3 ± 0.0 | 10.5 ± 0.4 | 29360 ± 2466 |

### R1

| arm | lr | seeds | non-emb | final loss | kv1_T256 | kv2_T256 | kv4_T256 | mqar16_T256 | value_swap_T256 | query_change_T256 | ordered_T256 | passkey_T256 | kv1_T1024 | ordered_T1024 | passkey_T1024 | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A6 | 0.0005 | 101,202,303 | 4,418,020 | 1.063 ± 0.074 | 100.0 | 75.3 ± 0.7 | 52.4 ± 0.5 | 19.5 ± 0.2 | 36.8 ± 0.9 | 24.7 ± 1.4 | 100.0 | 99.9 ± 0.1 | 100.0 | 6.3 ± 0.0 | 86.1 ± 6.3 | 11702 ± 1186 |
| A6WP | 0.0005 | 101,202,303 | 4,438,944 | 1.173 ± 0.089 | 100.0 | 74.9 ± 0.3 | 53.4 ± 0.6 | 13.5 ± 0.4 | 14.6 ± 0.5 | 25.1 ± 1.1 | 100.0 | 99.8 ± 0.2 | 100.0 | 6.6 ± 0.2 | 66.2 ± 3.1 | 10925 ± 1779 |
| A6WT | 0.0005 | 101,202,303 | 4,438,936 | 1.095 ± 0.073 | 100.0 | 74.9 ± 0.7 | 53.5 ± 0.2 | 15.9 ± 1.3 | 34.4 ± 0.5 | 25.3 ± 0.8 | 100.0 | 99.9 ± 0.1 | 76.6 ± 40.5 | 6.3 ± 0.0 | 74.0 ± 4.3 | 15763 ± 442 |
| M31 | 0.0005 | 101,202,303 | 4,417,148 | 1.087 ± 0.090 | 100.0 | 75.2 ± 1.0 | 52.8 ± 0.4 | 17.0 ± 0.4 | 23.5 ± 10.4 | 25.7 ± 0.8 | 100.0 | 99.9 ± 0.1 | 99.9 ± 0.1 | 6.3 ± 0.0 | 84.3 ± 10.4 | 15279 ± 896 |
| MWMG | 0.0005 | 101,202,303 | 4,414,436 | 1.079 ± 0.064 | 100.0 | 80.2 ± 5.2 | 55.8 ± 3.0 | 16.2 ± 0.2 | 37.2 ± 1.3 | 32.4 ± 4.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 65.3 ± 29.8 | 6.3 ± 0.1 | 78.9 ± 13.9 | 20155 ± 307 |

### L1 (test BPB at the end; dev BPB chose the rate)

| arm | lr | seeds | non-emb | dev BPB | test BPB | test BCIR docs | test GPT Data | tok/s | 4K state MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A6 | 0.001 | 101 | 4,418,020 | 1.4690 | 1.8982 | 1.9519 | 1.8921 | 8643 | 6.193 |
| A6 | 0.002 | 101,202,303 | 4,418,020 | 1.4508 ± 0.0065 | 1.8892 ± 0.0038 | 1.9277 ± 0.0108 | 1.8848 ± 0.0031 | 8125 ± 410 | 6.193 |
| A6 | 0.004 | 101 | 4,418,020 | 1.4637 | 1.8985 | 1.9378 | 1.8940 | 8659 | 6.193 |
| A6WP | 0.002 | 101,202,303 | 4,438,944 | 1.4615 ± 0.0034 | 1.9027 ± 0.0074 | 1.9411 ± 0.0061 | 1.8984 ± 0.0080 | 6469 ± 214 | 4.129 |
| A6WP | 0.004 | 101 | 4,438,944 | 1.4664 | 1.8995 | 1.9459 | 1.8943 | 5546 | 4.129 |
| A6WT | 0.002 | 101,202,303 | 4,438,936 | 1.4513 ± 0.0033 | 1.8869 ± 0.0175 | 1.9235 ± 0.0075 | 1.8828 ± 0.0187 | 9112 ± 1102 | 4.129 |
| A6WT | 0.004 | 101 | 4,438,936 | 1.4600 | 1.8880 | 1.9287 | 1.8834 | 7773 | 4.129 |
| K1mh11h8 | 0.001 | 101 | 4,402,600 | 1.4697 | 1.9057 | 1.9544 | 1.9001 | 9297 | 6.1 |
| K1mh11h8 | 0.002 | 101,202,303 | 4,402,600 | 1.4455 ± 0.0041 | 1.8828 ± 0.0111 | 1.9235 ± 0.0071 | 1.8782 ± 0.0116 | 10142 ± 66 | 6.1 |
| K1mh11h8 | 0.004 | 101 | 4,402,600 | 1.4618 | 1.8973 | 1.9423 | 1.8922 | 10237 | 6.1 |
| MWMG | 0.002 | 101,202,303 | 4,414,436 | 1.4515 ± 0.0041 | 1.8885 ± 0.0004 | 1.9268 ± 0.0029 | 1.8841 ± 0.0004 | 10199 ± 628 | 4.097 |
| MWMG | 0.004 | 101 | 4,414,436 | 1.4654 | 1.9060 | 1.9371 | 1.9025 | 10911 | 4.097 |

## The cheapest second lookup (asked for 2026-12-26)

Stage 1 and A6 keep two attention layers in four (R0) or three in six (R1). The question is which cheaper
layer can stand in for one of them and keep the two-hop lookup. Candidates at R0 (0.8M, 4 layers, lr 5e-4,
3 seeds; one attention layer each unless named): M31 (three MPK, then attention), MWMG (MPK, wedge, MPK,
attention), W31 (three wedge, then attention), the same three with Canon-A short convolutions on every
mixer input (M31c, MWMGc, W31c), and MSMG (MPK, attention over the last 32 tokens, MPK, attention). A6 and
MGWG are the two-attention references. Arms that hold A6's recall go on to R1 (6 layers) and L1 language.

StreamPack, BCIR's execution-plan artifact, today drives only the native GQA decoder trainer, not this
mixer engine, so the decode costs below come from a reference timer: one FP32 decode step at 4K context on
one thread with each arm's real shapes and random weights, run while training shared the host. Treat them
as ratios between arms, not as a measured deployment speed.

**Second lookup, first answer (R0, 0.8M, 4 layers, 3 seeds, 2026-12-26):** one attention layer is enough
when MPK and the wedge head fill the other three. MWMG (MPK, wedge, MPK, attention) keeps A6's recall with
half of A6's attention layers: kv1 61.5% against A6's 65.4% (two attention layers), and better on the
harder tasks, kv2 45.1% vs 38.0%, kv4 30.0% vs 20.8%, kv1 at 1,024 tokens 41.0% vs 30.9%, with MQAR-16
5.3% vs 5.5% and ordering 99.9%. Canon-A convolutions add nothing to it (MWMGc is the same within noise).
Three MPK layers before the attention (M31) come close on kv1 with Canon-A (63.7 ± 8.0%) but fall behind
on kv2 and kv4. The cheaper stand-ins fail: a second attention layer over only the last 32 tokens (MSMG)
reaches 31.2%, and three wedge layers (W31) 8.3%, so the wedge does not supply the lookup itself; it helps
the one attention layer that is left.

This is the opposite of the other platform's one-attention result at the same size (its Triad, also one
attention layer in four, scored 11.7% kv1). Two differences could explain it: that run's attention keeps
one key-value group and 32 MPK slots where MWMG keeps two groups and 16, and its wedge uses fixed offsets
where ours is a global head. A6WT (the Triad with one group and 32 slots, our wedge) runs next at R0 and
separates the two.

At 6 layers MWMG has one attention layer in six (MWMGMW). It goes to R1 recall (3 seeds) and L1 language,
beside M31, before it is called the answer. In the reference decode timer at 6 layers, one-attention arms
run about 840 to 860 tok/s at 4K against 561 for A6 and 277 for B0, with a 4K cache of about 4 MiB in
FP32 against A6's 6.1 and B0's 24.0.

**Second lookup at 6 layers (R1, 4.4M, 3 seeds, lr 5e-4, 2026-12-26):** both one-attention arms keep A6's
recall with one attention layer in six, at two thirds of A6's 4K cache and about 1.45x its decode speed in
the reference timer (MWMG 860 tok/s at 4.05 MiB, M31 864 at 4.08, A6 600 at 6.09, B0 386 at 24.0, all FP32,
one thread, R1 shape). They differ in what they keep:

| arm (pattern) | kv2 | kv4 | MQAR-16 | value swap | query change | kv1 at 1,024 | passkey 1K | train tok/s |
|---|---|---|---|---|---|---|---|---|
| A6 (MGMGMG, 2 attention) | 75.3 | 52.4 | 19.5 | 36.8 | 24.7 | 100.0 | 86.1 | 11,700 |
| MWMG (MWMGMW) | 80.2 ± 5.2 | 55.8 ± 3.0 | 16.2 | 37.2 | 32.4 | 65.3 ± 29.8 | 78.9 | 20,200 |
| M31 (MMMGMM) | 75.2 ± 1.0 | 52.8 ± 0.4 | 17.0 | 23.5 ± 10.4 | 25.7 | 99.9 ± 0.1 | 84.3 | 15,300 |
| A6WT (MWGMWG) | 75.0 | 53.5 | 15.9 | 34.4 | 25.3 | 76.6 ± 40.5 | 74.0 | 15,800 |
| A6WP (Poisson Triad) | 74.9 | 53.4 | 13.5 | 14.6 | 25.1 | 100.0 | 66.2 | 10,900 |

kv1 at the training length and ordering at 256 are 100% for every arm; no arm keeps ordering at 512 (about
6%). MWMG is the best and the cheapest to train, but its recall at four times the training length depends on
the seed (one seed of three holds it). M31 holds long recall on every seed and comes closest to A6 on MQAR-16,
but loses half of its value-swap accuracy on one seed. The wedge head seems to buy the harder associative
tasks and the training speed; the third MPK layer buys length robustness. The language runs (L1, BPB against
B0) decide between them; until then MWMG is the lead for speed and M31 the safe choice for long context.

**Second lookup on language (L1, 4.4M, BPE-8192, 20M tokens, 3 seeds, 2026-12-26):** the one-attention mix costs
nothing in BPB against the two-attention A6 and trains a fifth faster, but no mix of MPK, wedge and one-group
attention closes the gap to all-attention B0 at this size.

| arm (pattern) | dev BPB | test BPB | train tok/s | train s | 4K cache MiB |
|---|---|---|---|---|---|
| B0 (GGGGGG) | 1.4231 ± 0.0037 | 1.793 | | | 24.0 |
| A6 (MGMGMG, 2 attention) | 1.4508 ± 0.0065 | 1.889 | 8,100 | 2,530 | 6.19 |
| A6WT, Triad (MWGMWG) | 1.4513 ± 0.0033 | 1.887 | 9,100 | 2,280 | 4.13 |
| MWMG (MWMGMW, 1 attention) | 1.4515 ± 0.0041 | 1.889 | 10,200 | 2,030 | 4.10 |
| A6WP, Poisson Triad | 1.4615 ± 0.0034 | 1.903 | 6,500 | 3,170 | 4.13 |

All arms use rate 2e-3 (each beat 4e-3 on seed 101). MWMG is the cheapest way to keep A6's language score and
recall: one attention layer in six, two thirds of A6's cache, 20% less training time, and the best kv2 and kv4 at
R1. The 0.028 BPB gap to B0 is the price of removing four of six attention layers at 4.4M; whether it narrows with
size is what the 13.3M mix (stage 2) measures.


### R0

| arm | lr | seeds | non-emb | final loss | kv1_T256 | kv2_T256 | kv4_T256 | mqar16_T256 | value_swap_T256 | query_change_T256 | ordered_T256 | passkey_T256 | kv1_T1024 | ordered_T1024 | passkey_T1024 | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A6 | 0.0005 | 101,202,303 | 747,736 | 1.714 ± 0.107 | 65.4 ± 2.4 | 38.0 ± 2.6 | 20.8 ± 1.3 | 5.5 ± 0.1 | 11.3 ± 1.1 | 19.1 ± 0.8 | 100.0 ± 0.0 | 48.1 ± 4.1 | 30.9 ± 13.2 | 6.3 ± 0.0 | 30.7 ± 3.6 | 32025 ± 6710 |
| M31 | 0.0005 | 101,202,303 | 749,316 | 1.892 ± 0.210 | 55.6 ± 15.6 | 34.1 ± 9.0 | 19.0 ± 3.1 | 5.0 ± 0.7 | 9.7 ± 1.5 | 18.0 ± 3.5 | 100.0 ± 0.0 | 29.0 ± 10.2 | 22.7 ± 8.0 | 6.3 ± 0.0 | 25.2 ± 9.9 | 42562 ± 7582 |
| M31c | 0.0005 | 101,202,303 | 726,788 | 1.862 ± 0.209 | 63.7 ± 8.0 | 36.1 ± 3.7 | 19.5 ± 1.8 | 5.1 ± 0.2 | 9.6 ± 0.8 | 18.8 ± 0.7 | 100.0 ± 0.0 | 34.4 ± 11.1 | 37.4 ± 14.2 | 6.3 ± 0.0 | 32.1 ± 9.0 | 37442 ± 7807 |
| MGWG | 0.0005 | 101,202,303 | 744,492 | 1.731 ± 0.106 | 62.5 ± 2.9 | 41.2 ± 2.6 | 25.2 ± 1.4 | 5.5 ± 0.1 | 11.9 ± 0.8 | 20.1 ± 1.3 | 100.0 ± 0.0 | 37.3 ± 11.3 | 25.2 ± 11.1 | 6.3 ± 0.0 | 25.3 ± 4.2 | 60744 ± 14332 |
| MSMG | 0.0005 | 101,202,303 | 729,304 | 1.807 ± 0.102 | 31.2 ± 11.9 | 22.4 ± 6.0 | 14.6 ± 2.5 | 5.2 ± 0.2 | 8.4 ± 1.6 | 13.7 ± 3.0 | 100.0 ± 0.0 | 20.5 ± 7.0 | 8.5 ± 3.1 | 6.3 ± 0.0 | 14.9 ± 4.8 | 35808 ± 8697 |
| MWMG | 0.0005 | 101,202,303 | 739,928 | 1.969 ± 0.105 | 61.5 ± 2.2 | 45.1 ± 2.7 | 30.0 ± 1.3 | 5.3 ± 0.1 | 10.9 ± 0.2 | 18.7 ± 1.1 | 99.9 ± 0.0 | 28.3 ± 2.1 | 41.0 ± 9.6 | 6.4 ± 0.1 | 17.9 ± 3.4 | 48443 ± 7510 |
| MWMGc | 0.0005 | 101,202,303 | 741,976 | 1.965 ± 0.106 | 60.7 ± 3.3 | 44.3 ± 4.9 | 29.6 ± 1.9 | 5.4 ± 0.1 | 10.9 ± 0.1 | 18.2 ± 1.3 | 99.9 ± 0.0 | 29.0 ± 2.3 | 41.9 ± 10.3 | 6.4 ± 0.1 | 18.8 ± 3.3 | 39907 ± 8918 |
| W31 | 0.0005 | 101,202,303 | 745,728 | 3.341 ± 0.404 | 8.3 ± 1.3 | 5.7 ± 0.5 | 3.7 ± 0.3 | 1.4 ± 0.2 | 2.1 ± 0.3 | 3.5 ± 0.7 | 32.2 ± 41.1 | 10.2 ± 0.3 | 3.4 ± 0.8 | 6.8 ± 0.5 | 10.2 ± 0.6 | 79059 ± 14571 |
| W31c | 0.0005 | 101,202,303 | 747,776 | 3.114 ± 0.799 | 9.2 ± 1.3 | 5.9 ± 1.0 | 3.9 ± 0.8 | 1.6 ± 0.5 | 2.5 ± 0.7 | 4.2 ± 1.5 | 39.0 ± 52.8 | 10.1 ± 0.5 | 3.0 ± 1.2 | 6.8 ± 0.4 | 10.1 ± 0.9 | 60986 ± 16367 |

## Triad and Poisson-kernel attention, from the other platform's report (asked for 2026-12-26)

Ported from the layer orders and formula in that platform's 2026-12-25 report (its code is not published):

- A6WT, the Triad: MPK32, wedge, MPK32, attention at 4 layers; MPK32, wedge, attention, twice, at 6. Each
  attention layer keeps one key-value group of 64, which is what that report's 2.06 MiB cache implies
  (its text says 2 groups of 128, which would be 4 times the cache). Our wedge is our own global
  Grassmann/Pluecker head (rank 22, 231 coordinates), not that report's version with offsets 1, 2, 4, 8.
- A6WP: the Triad with Poisson-kernel attention in place of softmax. The new engine mixer (kind 8) puts
  unit queries and keys on a ball of learned radius r = 0.99 sigmoid(theta) per head, weights each cached
  token by (1 - r^2) / (1 + r^2 - 2 r cos)^2 and normalizes the row (our reading). It computes
  (u_min / u)^2, so it takes no exp. The radius starts at 0.89 (our choice; the report gives none).
  Gradients agree with central differences and runs match across thread counts.
- A6P (A6 with Poisson attention) and B0P (B0 with every layer Poisson) test the kernel on its own.
- The report's CSD semigroup arm is not ported: it scored 0.026 BPB behind the Triad there, and its gain
  was word order in a one-attention arm, where our two-attention arms already score 100%.

A Poisson training step costs about 1.6 times an A6 step here, because softmax attention runs on the
engine's tuned AMX path and Poisson on a plain vector kernel.

**Triad and Poisson attention at R0 (0.8M, 4 layers, 3 seeds, 2026-12-26):** neither arm collapses here the
way it did on the other platform. The Triad (A6WT: MPK32, wedge, MPK32, one attention layer with one
key-value group) reaches kv1 54.9% (that platform: 11.7%), kv2 40.9%, kv4 28.0%, kv1 at 1,024 tokens 35.2%
and 100% ordering, close to the second-lookup arm MWMG (61.5%; two key-value groups, 16 slots). So one
attention layer in four is enough with our wedge and MPK, whatever the cache shape.

Poisson attention in the Triad (A6WP) scores kv1 62.2 ± 13.1% and keeps long kv1 (43.7%), but it learns
word order late: at lr 5e-4 two of three seeds had not learned ordering when training ended (69% mean), and
at 1e-3 one of three still had not (74% mean). Swapping Poisson in for softmax in A6 (A6P) costs kv1
(52.5% vs 65.4%) and long kv1 (10.0% vs 30.9%). In an all-attention stack (B0P) Poisson lifts short kv1
well above softmax (70.8% vs 51.7%) but loses kv1 at 1,024 tokens (7.4% vs 35.3%) and MQAR-16 (3.5% vs
5.2%). Our reading: the kernel's largest weight ratio is bounded, ((1 + r) / (1 - r))^4 for radius r,
where softmax logits are not, so a match is diluted as the context fills with more tokens.

kv1 by context length (training used 256 tokens), mean of 3 seeds (B0: 2 of its seed files at this rate):

| arm | 128 | 256 | 512 | 1,024 |
|---|---:|---:|---:|---:|
| B0 (softmax) | 46.8 | 48.7 | 45.9 | 31.9 |
| B0P (Poisson) | 69.8 | 70.8 | 34.8 | 7.4 |
| A6 | 64.5 | 65.4 | 64.7 | 30.9 |
| A6P | 52.1 | 52.5 | 40.2 | 10.0 |
| A6WT (Triad) | 55.1 | 54.9 | 48.1 | 35.2 |
| A6WP (Poisson Triad) | 61.5 | 62.2 | 55.5 | 43.7 |

Softmax holds kv1 out to twice the training length; Poisson loses half of it there, which fits the bounded
weight ratio. In the Triad, MPK and the wedge carry the long range, so its Poisson twin keeps it.

**On language at 4.4M (L1, 3 seeds, 2026-12-26):** the Triad scores dev 1.4513 ± 0.0033 BPB, the same as A6
(1.4508 ± 0.0065) and 0.028 above B0, with a third less cache and 12% less training time. Its Poisson twin scores
1.4615 ± 0.0034, worse than the Triad on every seed (+0.011, +0.007, +0.013), and trains 39% slower here because
its kernel has no AMX path while softmax attention does. The other platform's one-seed edge for Poisson attention
(2.8165 vs 2.8191 at BPE-4096) does not reproduce at this vocabulary and these seeds.

| arm | layers | key-value groups | 4K decode state MiB (FP32) | tok/s, 4K, one thread |
|---|---|---:|---:|---:|
| B0 | GGGGGG | 2 | 24.00 | 277 |
| A6 | MGMGMG | 1 | 6.09 | 561 |
| MH11 | MGMGMG | 2 | 12.05 | 513 |
| MGWG | MGWGMG | 2 | 12.03 | 553 |
| A6WT | MWGMWG | 1 | 4.06 | 723 |
| A6WP | MWPMWP | 1 | 4.06 | 738 |
| A6P | MPMPMP | 1 | 6.09 | 617 |
| B0P | PPPPPP | 2 | 24.00 | 290 |

The R0, R1 and L1 rows for these arms are in the A6 tables above.
