# MIXER-EXT on AMX: the ABI 6 architecture engine on the bf16 contract

**Date:** 2026-12-14 (Stage 0 and R0 section added 2026-12-16 and 2026-12-20; limits adopted 2026-12-22; R0b 2026-12-23; R1-lite 2026-12-24)
**Branch:** `claude/mixer-ext-amx-bf16` (from `docs/precision-frontier-and-arch-study`, `950f3545`)
**Host:** Intel Xeon 6 (family 6 model 173), 4 vCPU @ 2.3 GHz under KVM, AVX-512 + AVX512_BF16 + AMX (BF16/INT8/TILE), 15 GiB RAM, L2 2 MiB/core, gcc 13.3.
**Build:** the repo's own flags (`-std=c11 -O3 -ffp-contract=off -fno-math-errno -Wall -Wextra -Wpedantic -Werror`, no `-march`): every AVX-512 and AMX path is chosen at run time, and every one has a portable twin. Timing noise on this host is about 10%.

## What changed

The ABI 6 engine already ran its four linear GEMMs under `BCIR_GEMM_BF16_NDT`. Everything else was binary32 or FP64 scalar code, so the bf16 linears bought little (GQA 2.6k to 5.2k tok/s at 7M, MLA, KDA and GDN-2 under 1.1x). The port adds four policy fields (ABI 6.1: appended to `bcir_prec_policy`; zero in each keeps every ABI 6 value bit for bit) and `bcir_prec_policy_amx()`, which sets them all:

| Field | AMX value | What it does |
|---|---|---|
| `head_gemm` | `BCIR_GEMM_BF16_NDT` | lm_head on the bf16 GEMM (ABI 6 forced FP32); CE rows on the pool |
| `attn_core` | `BCIR_ATTN_CORE_BF16` | materialized GQA and MLA on the tensor library's bf16 attention (`bcir_tensor_attention_bf16_*`); MLA as one attention of head dim dh+dr over `[q_c|q_r]`, `[k_c|k_r]`, `[v_c|0]` |
| `delta_core` | `BCIR_DELTA_CORE_FAST` | KDA / GDN-2 chunkwise WY recurrence still in FP64, rebuilt for the vector units: factored decay (`exp(g_i)*exp(-g_j)`, per-term fallback below -300 nats), GEMM-shaped products, AVX-512 kernels with portable twins, segmented backward replay |
| `ffn_core` | `BCIR_FFN_CORE_EXP` | SwiGLU and its VJP on the dense trainer's EXP contract (BCIR exponential, within 1 ulp) |

Also: the forward's finiteness and |activation| telemetry scans (a serial loop over every logit) run on the pool with an AVX-512 kernel. Python: `PrecisionPolicy` gains the four fields and `PrecisionPolicy.amx()`.

## Correctness

- `runtime/c/test_mixer_ext.c`: all checks pass in the AVX-512 build and with `-DBCIR_MIXER_EXT_NO_AVX512`; also clean under gcc ASan + UBSan; clang 18 compiles it warning-free. New checks: FAST WY verifiers against the token-by-token recurrence (KDA and GDN-2, including the strong-decay fallback, max diff 0), finite-difference gradients under FAST, REF vs FAST parity on segmented and tail-chunk shapes (loss diff 0, gradient diff 0), and `amx_policy` (per-part gradient bounds against ABI 6, then 1 vs 3 threads bit-identical through 4 optimizer steps).
- `bcir/tests/test_mixer_ext.py`: 5 passed, including a new AMX-policy test (4-layer GDN-2/KDA/GQA/MLA, 1 vs 3 threads bit-identical).
- Weights after 3 training steps of a 4-layer hybrid hash the same across 1 and 4 threads, AVX-512 and portable, and delta REF vs FAST.

**Gradient agreement with ABI 6 (first batch, byte-level text, 3.3-3.7M params):**

| Model | grad cos | rel L2 | Note |
|---|---|---|---|
| GQA | 0.99997 | 0.008 | |
| MLA (RoPE) | 0.99994 | 0.011 | |
| KDA | 0.9946 | 0.10 | |
| GDN-2 | 0.940 | 0.38 | the same from ABI 6's own bf16 linears alone (0.941); the port's own parts alone: 0.999999 |
| 3x GDN-2 + MLA | 0.867 | 0.67 | ABI 6's bf16 linears alone: 0.867; the port's own parts alone: 0.999998 |

The large GDN-2 numbers are not new: GDN-2's first-step gradient is very sensitive, so much that ABI 6's pure binary32 path without its FP64 guard already differs from the guarded path by cos 0.976 / rel 0.22 (all of it in `o_norm`).

**300 training steps (lr 3e-3, cosine), held-out CE, AMX minus ABI 6 default:** GQA -0.0005, MLA -0.016, KDA -0.013, GDN-2 +0.009, hybrid 3x GDN-2 + MLA +0.042 / -0.007 / -0.013 over three seeds (mean +0.007). The run-to-run floor on the hybrid (ABI 6 with its FP64 guard off) is +0.011; ABI 6's own bf16 linears alone give +0.023 (hybrid) and +0.033 (GDN-2). No systematic loss penalty is visible at this scale.

## Speed

4 threads, B x T = 8 x 256 (2,048 tokens/step), vocab 8192, tok/s. "Old best" is ABI 6 with bf16 linears and the FP64 guard off; "Old default" is ABI 6's default policy. AMX columns: the AMX policy with the FP64 guard on (its default) and off. Dense: `bcir_decoder_train` at the same width/depth/ff, contract 0x5A (AMX) and 0x0C (FP32).

**~7.5M params (w256, L4, H4, ff688):**

| Mixer | Old default | Old best | AMX guard on | AMX guard off | vs old best |
|---|---|---|---|---|---|
| GQA | 2,577 | 5,230 | 13,576 | 15,626 | 3.0x |
| MLA | 2,116 | 2,608 | 12,935 | 14,758 | 5.7x |
| GDN-2 | 2,172 | 2,223 | 7,156 | 8,034 | 3.6x |
| KDA | 2,212 | 2,429 | 8,034 | 9,238 | 3.8x |
| 3x GDN-2 + MLA | 2,285 | 2,233 | 7,334 | 9,356 | 4.2x |
| Dense trainer | FP32 7,360 | | AMX 15,970 | | |

**~34M params (w512, L8, H8, ff1376):**

| Mixer | Old default | Old best | AMX guard on | AMX guard off | vs old best |
|---|---|---|---|---|---|
| GQA | 782 | 2,578 | 3,693 | 5,290 | 2.1x |
| MLA | 591 | 701 | 3,572 | 5,029 | 7.2x |
| GDN-2 | 652 | 821 | 2,129 | 2,433 | 3.0x |
| KDA | 657 | 866 | 2,336 | 2,769 | 3.2x |
| 3x GDN-2 + MLA | 630 | 847 | 2,166 | 2,850 | 3.4x |
| Dense trainer | FP32 1,858 | | AMX 6,131 | | |

An Arch-7d-shaped model (w512, L4, H8/KV2, ff928, 3x GDN-2 + MLA; 18.8M with the bench's 8192 vocab): old best 1,458, old default 1,194, AMX 4,326 (guard on) and 5,154 (guard off).

GQA under the AMX policy with the guard off runs at 86-98% of the dense trainer (alternating runs, medians: 85-86% at 34M, 92-98% at 7M).

## What's left

1. **Delta-rule backward.** The FAST backward keeps REF's per-step replay; it is near its throughput bound (dh64 C64: 1.25 ms vs REF 2.4 ms per (batch, head) task). A chunk-parallel (WY-form) backward is the next large win for KDA and GDN-2, which now trail attention by about 2x.
2. **bf16 panel writers.** The dense trainer writes its GEMM operands as bf16 panels from the SwiGLU and RMSNorm producers; the engine packs binary32 operands on every GEMM call (about 20 ms/step at 34M). This is most of the remaining gap to the dense trainer at 34M.
3. **The FP64 guard.** With its guard on, the engine runs 15-30% slower at 34M and about 18% slower at 8.6M (75% against 92% of the dense trainer, below). No R0 run with the guard off produced a non-finite value.
4. **Not ported yet:** SWA and online-softmax attention (stay on REF), scalar DeltaNet.
5. **Bake-off Stage 0 gate** (GQA arm within 1e-3 nats of `bcir_decoder_train` after 1,000 steps): run, see "Bake-off Stage 0 and R0 on this engine" below.
6. **Bake-off arms not built:** G1 Keyed-Wedge, R3 scalar-decay and W1 DeltaProduct.


## Bake-off Stage 0 and R0 on this engine (2026-12-16 and 2026-12-20)

Code: this branch at 1616820d. Hosts: 4-vCPU Xeon with AVX-512 and AMX BF16, 15 GiB, family 6 model 173 on
2026-12-16 and model 167 on 2026-12-20. R0 driver and aggregator: `tools/models/bakeoff_r0/`. Raw per-run
records: Modular-AI `BCIR Model Training/bcir-bakeoff-data/results/r0-amx-2026-12-20/`.

### Stage 0 gate: the GQA arm against `bcir_decoder_train`

8.62M parameters (d 256, 6 layers, 4 heads / 2 KV heads, ff 704), batch 8 x 512, 1,000 steps, lr 1e-3, weight
decay 0 (the two engines differ on norm-gain decay), 2% warmup and cosine to 10%, 4 threads, dense contract 0x5A.
Both engines start from the same weights (step-0 loss 9.0600911 in both) and read the same windows. The data is a
stand-in, because the frozen mix's Wikipedia stage needs Hugging Face: a BPE-8192 trained on the first 20 MB of the
curated corpus, 7.56M tokens.

| run (2026-12-16) | last-50 train loss gap | held-out gap at 1,000 | speed vs dense |
|---|---:|---:|---:|
| ext, FP64 guard off | -0.0083 | -0.025 | 0.908 |
| ext, FP64 guard on (default) | -0.0048 | +0.020 | 0.750 |
| noise floor: dense BF16 against dense FP32 | +0.0116 | -0.0004 | — |

Speed recheck on 2026-12-20 (model 167, random tokens, 200 steps, the two settings run alternately twice):
0.915 and 0.928 with the guard off, 0.754 and 0.738 with it on.

- **Loss, within 1e-3 nats: fails as written,** but the gap is no larger than the dense trainer's own drift
  between its BF16 and FP32 runs (0.012 nats), and per-100-step gaps swing 0.01-0.03 nats both ways in every pair,
  dense against itself included. A 1e-3 limit sits below run-to-run noise at 1,000 steps, so the limit is
  restated (see "Limits adopted on 2026-12-22" below); both guard settings pass the restated limit.
- **Speed, at least 90% of dense: passes with the guard off** (91-93% on two hosts), **fails with it on** (74-75%).
- **Choice for the bake-off:** guard off for every arm, logging non-finite events; R0 below ran that way and logged
  none. Rerun the 1,000-step loss check once on the real mix before R1.

### R0: synthetic recall, 7 arms x 3 seeds

About 0.74M non-embedding parameters (d 128, 4 layers, 4 heads / 2 KV heads, vocabulary 512; each arm's ff matched
to B0's count within 2%), one pass over the frozen 5M-token stream `r0_train_T256_s<seed>.rcl` (context 256,
424,713 scored answer tokens), batch 16, AdamW 0.9/0.95, weight decay 0.02, clip 1.0, 2% warmup and cosine to 10%,
AMX policy with the guard off. Every `recall/eval/` set up to T = 1,024 is scored with the weights fixed; the
figures are per-token accuracy on the scored positions, mean ± sd over seeds 101, 202 and 303.

Learning rate: B0 on seed 101 at 5e-3, 2e-3, 1e-3, 5e-4, 2.5e-4 and 1.25e-4 gave kv1 1.3, 4.4, 21.2, 57.8, 48.4
and 14.6%, so the sweep uses 5e-4. Batch 8 and 4 at 1e-3 were worse (15% and 10%). B1 and R2 were also run at 1e-3
and R1 at 1e-3 and 2.5e-4 on seed 101; none of them learned recall at those rates either.

| Arm | seeds | lr | non-emb params (vs B0) | final loss | kv1 | kv2 | kv4 | kv8 | MQAR-8 | MQAR-16 | MQAR-32 | value swap | query change | ordered | passkey |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 3 | 0.0005 | 738,432 (+0.0%) | 1.764 ± 0.106 | 51.7 ± 5.9 | 30.5 ± 2.3 | 17.4 ± 1.4 | 10.1 ± 0.5 | 9.3 ± 0.6 | 5.2 ± 0.1 | 2.9 ± 0.1 | 10.5 ± 0.7 | 17.0 ± 0.6 | 100.0 ± 0.0 | 27.3 ± 2.7 |
| B1 | 3 | 0.0005 | 740,752 (+0.3%) | 1.826 ± 0.111 | 22.7 ± 3.2 | 18.1 ± 3.3 | 12.5 ± 1.3 | 8.6 ± 0.6 | 8.0 ± 0.4 | 4.8 ± 0.3 | 2.6 ± 0.3 | 7.2 ± 1.7 | 11.8 ± 0.6 | 99.6 ± 0.0 | 21.7 ± 1.9 |
| R1 | 3 | 0.0005 | 731,904 (-0.9%) | 3.472 ± 0.076 | 0.9 ± 0.1 | 0.6 ± 0.4 | 0.4 ± 0.1 | 0.6 ± 0.3 | 0.7 ± 0.1 | 0.5 ± 0.1 | 0.5 ± 0.1 | 0.6 ± 0.0 | 0.6 ± 0.3 | 16.4 ± 1.0 | 10.1 ± 0.4 |
| R2 | 3 | 0.0005 | 741,136 (+0.4%) | 3.534 ± 0.063 | 1.0 ± 0.6 | 0.8 ± 0.3 | 0.6 ± 0.2 | 0.6 ± 0.2 | 0.7 ± 0.2 | 0.7 ± 0.2 | 0.6 ± 0.2 | 0.7 ± 0.2 | 0.9 ± 0.2 | 14.0 ± 1.0 | 10.1 ± 0.3 |
| H1 | 3 | 0.0005 | 750,048 (+1.6%) | 3.466 ± 0.065 | 1.6 ± 0.5 | 1.3 ± 0.2 | 1.2 ± 0.3 | 1.0 ± 0.1 | 1.0 ± 0.1 | 0.8 ± 0.0 | 0.6 ± 0.0 | 0.8 ± 0.1 | 1.3 ± 0.2 | 16.4 ± 1.2 | 10.1 ± 0.5 |
| H2 | 3 | 0.0005 | 741,744 (+0.5%) | 3.575 ± 0.065 | 1.2 ± 0.5 | 1.0 ± 0.2 | 0.8 ± 0.2 | 0.8 ± 0.0 | 0.8 ± 0.0 | 0.6 ± 0.0 | 0.6 ± 0.0 | 0.7 ± 0.0 | 1.1 ± 0.3 | 10.4 ± 4.5 | 10.0 ± 0.3 |
| H3 | 3 | 0.0005 | 739,680 (+0.2%) | 3.283 ± 0.055 | 0.6 ± 0.1 | 0.2 ± 0.1 | 0.4 ± 0.1 | 0.5 ± 0.1 | 0.5 ± 0.1 | 0.5 ± 0.1 | 0.5 ± 0.0 | 0.5 ± 0.1 | 0.9 ± 0.3 | 14.6 ± 0.9 | 10.1 ± 0.5 |

tok/s below is each arm alone on 4 threads, 120 steps, on the 2026-12-20 host; the sweep itself ran two 1-thread
jobs at a time beside other work.

| Arm | kv1 T1024 | MQAR-16 T512 | passkey T1024 | ordered T1024 | tok/s | keep (R0 rule of 2026-12-22) |
|---|---:|---:|---:|---:|---:|---|
| B0 | 35.3 ± 12.7 | 5.1 ± 0.0 | 17.3 ± 4.6 | 6.3 ± 0.0 | 81,938 | keep |
| B1 | 4.5 ± 2.9 | 4.6 ± 0.2 | 11.1 ± 0.8 | 6.3 ± 0.3 | 68,026 | drop |
| R1 | 1.0 ± 0.8 | 0.6 ± 0.1 | 10.1 ± 0.5 | 7.7 ± 0.5 | 32,922 | drop |
| R2 | 0.8 ± 0.3 | 0.6 ± 0.1 | 10.2 ± 0.5 | 7.1 ± 0.1 | 38,163 | drop |
| H1 | 1.4 ± 0.3 | 0.7 ± 0.0 | 10.1 ± 0.5 | 7.6 ± 0.6 | 20,448 | drop |
| H2 | 0.7 ± 0.3 | 0.7 ± 0.1 | 10.3 ± 0.5 | 6.7 ± 0.4 | 34,061 | drop |
| H3 | 0.4 ± 0.2 | 0.5 ± 0.1 | 10.0 ± 0.4 | 6.8 ± 0.1 | 32,256 | drop |

- **Only the attention arms learn recall in one pass.** B0 reaches 51.7% on kv1 and 100% on in-length ordered
  recall; B1's gate and QK-norm cost it more than half of that (22.7%). MQAR stays low for every arm (B0 5.2% at
  16 pairs). Every delta-rule and hybrid arm (R1, R2, H1, H2, H3) stays at chance on every set, with final losses of
  3.3-3.6 against 1.8 for B0.
- **No arm passes the plan's original R0 keep rule** (kv1 at least 99%), B0 included, so that rule cannot rank arms
  at this budget; under the rule adopted on 2026-12-22 (below) only B0 is kept. The order agrees with the Haswell R0 (B0 0.503, B1 0.475, H1 0.123).
- **The delta-rule result is not the AMX port.** GDN-2 under the reference (ABI 6 default) policy follows the AMX
  run within 0.0034 nats over 300 steps of the same R0 data. It is not the missing token shift either: GDN-2 with
  Canon-A (k = 4 causal conv on each mixer input) also stays at chance (kv1 0.8%, seed 101).
- **Determinism.** B0 seed 101 run twice gave the same loss and accuracies to every printed digit; no run logged a
  non-finite value.
- **What R0 needs before it can choose arms:** the fixed kv1 99% bar is replaced by a rule set against the best
  attention arm of the day (below). More passes over the stream (one pass gives 425K scored tokens) would still
  help the delta-rule arms show anything. Building G1, R3 and W1 is still open.

### Limits adopted on 2026-12-22

These two limits replace the plan's Stage 0 loss limit and R0 keep rule, as chosen by the project owner on
2026-12-22.

1. **Stage 0 loss limit.** After 1,000 steps from the same weights on the same data, the GQA arm's average train
   loss over the last 50 steps is within the dense trainer's own gap between its BF16 and FP32 runs, measured on
   that data that day (0.012 nats on 2026-12-16). Speed stays at 90% or more of the dense trainer's, with the two
   run one after the other, and the FP64 guard off. On 2026-12-16 the gap was 0.008 nats with the guard off, and
   speed was 91-93% on two hosts, so the GQA arm passes Stage 0.
2. **R0 keep rule.** Keep an arm if its kv1 and MQAR-16 scores are both within 5 points of the best attention arm
   on the day (B0 on 2026-12-20), or if it is 1.3 times as fast and within 15 points on both. On the 2026-12-20
   results this keeps B0 alone: B1's kv1 is 29 points behind B0's, and the five delta-rule and hybrid arms are at
   chance on both sets.

### R0b: attention-ratio sweep and the B1 check (2026-12-23)

Code: this branch's `tools/models/bakeoff_r0/` (`r0_run.py` arms below, `r0b_aggregate.py`, `r0b_b1_diag.py`);
summary, speed and diagnostic records in `tools/models/bakeoff_r0/r0b-2026-12-23/`. Host: 4-vCPU Xeon @ 2.10 GHz,
family 6 model 207, AVX-512 and AMX BF16, 15 GiB. Same recipe as R0 above (one pass over the 5M-token stream, T256,
batch 16, AdamW, peak 5e-4, FP64 guard off, every non-embedding count within 2% of B0's). B0 and B1 on seed 101
reproduce the 2026-12-20 runs to every printed digit on this different CPU model, so the 2026-12-20 B0, B1 and H2
seeds are used as they are. In the hybrids the attention layer follows its delta-rule layers, as in H2.

New arms: H2r21 (GDN-2, GDN-2, GQA x 2, 6 layers, ff 120), H2r11 (GDN-2, GQA x 2), H1r11 (GDN-2, NoPE MLA x 2 with
Canon-A and 2 mHC streams), the same three ratios without the G1 gate (H2n 3:1, H2nr21, H2nr11), A2 (the 1:1
hybrid's two GQA layers alone, ff 832), and B1q / B1g (B1 with only QK-norm / only the gate). `--gate-bias-init`
starts every G1 gate bias at a given value instead of 0 (a diagnostic, not an arm).

kv1 and MQAR-16 at T256, mean ± sd over seeds 101, 202 and 303 unless the seeds column says otherwise; tok/s is each
arm alone on 4 threads for 120 steps; 4K state is one sequence's decode state at 4,096 tokens in FP32 (KV cache
plus delta-rule state). Full table, every set: `r0b-2026-12-23/r0b_results.md`.

| Arm | layout | seeds | kv1 | MQAR-16 | final loss | tok/s | 4K state | keep (2026-12-22 rule) |
|---|---|---|---:|---:|---:|---:|---:|---|
| B0 | GQA x 4 | 3 | 51.7 ± 5.9 | 5.2 ± 0.1 | 1.764 | 58,669 | 8 MiB | reference |
| A2 | GQA x 2 | 3 | 63.8 ± 4.9 | 5.4 ± 0.1 | 1.745 | 78,684 | 4 MiB | keep (control) |
| H2 | 3:1, gate | 3 | 1.2 ± 0.5 | 0.6 ± 0.0 | 3.575 | 23,301 | 2.0 MiB | drop |
| H2r21 | 2:1, gate | 3 | 0.8 ± 0.2 | 0.7 ± 0.1 | 3.607 | 17,781 | 4.1 MiB | drop |
| H2r11 | 1:1, gate | 3 | 7.1 ± 0.1 | 4.5 ± 0.0 | 1.841 | 29,208 | 4.0 MiB | drop |
| H1r11 | 1:1 MLA | 3 | 4.1 ± 3.0 | 2.2 ± 1.6 | 3.541 | 14,316 | 2.0 MiB | drop |
| H2n | 3:1, no gate | 3 | 0.6 ± 0.2 | 0.7 ± 0.1 | 3.352 | 22,493 | 2.0 MiB | drop |
| H2nr21 | 2:1, no gate | 3 | 7.4 ± 0.3 | 4.4 ± 0.2 | 1.847 | 18,771 | 4.1 MiB | drop |
| H2nr11 | 1:1, no gate | 3 | 7.3 ± 0.2 | 4.4 ± 0.2 | 1.840 | 28,425 | 4.0 MiB | drop |

Learning rate 1e-3 on seed 101 changed no hybrid's result (H2 0.7, H2r21 0.8, H2r11 7.5, H1r11 1.7% kv1).

- **No ratio passes.** No hybrid meets the 2026-12-22 keep rule or the proposal's R0b gate (kv1 at least 0.9x B0's,
  MQAR-16 within 5 points). The best are the 1:1 and ungated 2:1 GQA hybrids at about 7% kv1, 44 points behind B0.
- **Two attention layers are the floor.** Every layout with one attention layer (3:1, with or without the gate)
  fails to fit even the training stream (final loss 3.3-3.6, ordered recall 10-15%). Every GQA layout with two
  (1:1; 2:1 without the gate) fits it like B0 (loss 1.84, ordered recall 100%) but recalls about 7%.
- **The delta-rule layers cost the recall.** The 1:1 hybrid's two GQA layers alone (A2) reach 63.8% kv1, above B0,
  at the same parameter count and the same 4 MiB state. Putting a GDN-2 layer before each of them takes kv1 to
  7.3%. At this size and budget the hybrids' state saving comes from having fewer attention layers, and A2 gets the
  same saving without losing recall, at 2.7x the hybrid's speed.
- **The G1 gate stops the 2:1 hybrid.** Without the gate, 2:1 matches 1:1 (7.4% against 7.3%); with it, 2:1 stays
  at chance (0.8%), also with the gate started near 1 (1.1%, seed 101). In the 1:1 hybrid the gate changes nothing
  (7.1% gated, 7.3% ungated, 6.9% started near 1). MLA in place of GQA (H1r11) is worse and varies by seed (1.9 to
  7.6%).

**The B1 check.** Seed 101 unless noted.

| B1 variant | kv1 |
|---|---:|
| B1 (gate + QK-norm), 3 seeds | 22.7 ± 3.2 |
| QK-norm only (B1q), 3 seeds | 56.9 ± 5.7 |
| gate only (B1g), 3 seeds | 25.6 ± 4.4 |
| B1 at peak 2.5e-4 / 1e-3 / 2e-3 | 14.9 / 1.7 / 1.3 |
| gate only, gate bias started at 3 (sigmoid 0.95), seeds 101 and 202 | 56.1 ± 3.4 |
| B1, gate bias started at 3 | 63.8 |

- **The cause is the G1 output gate's starting value, not QK-norm or the learning rate.** The gate bias starts at
  0 (sigmoid 0.5) and does not move in one pass: after training, every gate bias in B1 and B1g is within 0.05 of where it
  started, at either start (`r0b-2026-12-23/b1_diag.jsonl`). So the gate scales each head's output by about 0.5,
  varied per token by its untrained weights, for the whole run. Started at 0.95, B1 recalls 63.8% and gate-only
  56.1%, level with B0.
- **QK-norm is not the problem.** Its gains stay at 0.97-0.99, which caps a logit at about 6, and B1q still
  matches B0 (56.9 against 51.7%).

**What this means for the R0 keep rule.** Under the rule adopted on 2026-12-22, R0 still keeps B0 alone among the
bake-off arms: every hybrid is about 44 points or more behind on kv1, and B1 as defined is 29 points behind. A
B1 whose gate bias starts at 3 would be kept (kv1 12 points above B0's mean on seed 101, MQAR-16 1.1 points
below), so B1's place as the attention control depends on that one initial value. A2 and the gated-B1 variants are
diagnostics here and are not counted as the day's best attention arm; if A2 were, the reference would rise to 63.8%.

Not run here: R1-lite (run on 2026-12-24, next section), and a check of why GDN-2 layers block recall in this engine. The 3:1
result agrees with #852's Haswell engine (OPT-H1 6.2%, HYBRID-H1-UC 6.5%), though its recall task is shorter and
the two scales cannot be ranked against each other.

### R1-lite on the no-Wikipedia mix (2026-12-24)

Code: this branch's `tools/models/bakeoff_r1/` (`r1_run.py`, `r1_aggregate.py`) and the engine's new fixed
input rows (`bcir_ext_set_input_features`). Summary and per-run records: `tools/models/bakeoff_r1/r1-lite-2026-12-24/`.
Data records and the Stage 0 rerun: Modular-AI `BCIR Model Training/bcir-bakeoff-data/results/r1-lite-2026-12-24/`.
Host: 4-vCPU Xeon @ 2.10 GHz, family 6 model 207, AVX-512 and AMX BF16, 15 GiB, gcc 13.3, Python 3.13.

R1-lite is R1 cut down to what this host can build without Hugging Face: about 4.4M non-embedding parameters
(d 256, 6 layers, 4 heads / 2 KV heads, ff 704, vocabulary 8,192 untied, 8.62M in all), batch 8 x 512, one pass of
20M tokens. Learning rates are chosen on seed 101, then the chosen rate runs on seeds 202 and 303.

**Data (Modular-AI `src/build_r1_nowiki.py`).** The curated corpus only: BCIR docs and specs plus the GPT Data
transcripts, already split by document. A BPE-8192 is fitted on curated train alone (`bpe_train.c`, 7,935 merges).
The 28 held-out documents are cut into a frozen dev set (470,762 tokens: BCIR docs 26,570, GPT Data 444,192) and a
locked test set (460,926: 52,763 and 408,163) before any windowing. The training stream is every one of the 623
training documents once, in a fixed shuffled order (24,244,226 tokens), so a 20M-token run reads no window twice.
Dev chose the learning rates; test was read only for the table at the chosen rate. Dev and test hold different
documents (dev's GPT Data is mostly two long transcripts), so their absolute BPB differ; compare arms within a split.

**Arms.** B0 (GQA x 6), A2 (GQA x 2, ff 2,624, non-embedding count within 0.1% of B0's: R0b's two-attention-layer
arm at this size), B1 (GQA x 6 with the G1 gate and QK-norm, every gate bias started at 3, as R0b found), and the
UC-8b pair: B1 plus fixed UC-8b input rows (B1uc) and B1 plus the same rows shuffled among tokens of similar
frequency (B1sh). The delta-rule hybrids are left out: none passed R0b's recall rule.

**UC-8b rows (Modular-AI `src/build_uc8b_rows.py`).** #853's feature table: a 192-bit code per token from
UC-8b generation `g-10d1b427d12456d1` (six 24-bit hashes: category, script or MIXED, block, worst IDNA status,
first identifier status, (max combining class, scalar count); plus the first scalar's UCA primary and confusable
class), each bit +-0.006, added to the token's embedding before the first layer. The rows are constant: no
gradient, no optimizer state, the classifier still reads `lm_head`. Rebuilding the generation reads unicode.org,
which this host cannot reach, so the 2,285 per-scalar codes are read back from #853's archive (Modular-AI
`bcir-uc8b-b1-slm1-study`, whose `data.npz` and `tokenizer.json` match its `SHA256SUMS`); the reduction then
reproduces all 5,748 multi-scalar rows of #853's own table bit for bit. Two rules are added for a byte-level
tokenizer: a token that is not whole UTF-8 scalars, or holds a scalar outside the 2,285, gets a zero row (194 and 33
tokens); leading spaces are dropped before the reduction (#853's pre-tokenizer splits them off). 7,964 of 8,192
tokens get a row, covering 99.0% of training tokens. The rows fill 192 of 256 dimensions. The shuffle is #853's:
whole rows permuted within groups of 256 tokens sorted by training frequency, one permutation for every seed.
The feature arms reuse B1's learning rate, as #853's protocol does.

Recipe: AdamW, betas 0.9/0.95, weight decay 0.1, clip 1.0, 2% warmup then cosine to 10% of the peak, AMX policy,
FP64 guard off, 4 threads. Non-finite events: 0 in every run.

#### Stage 0 rerun on this data

The 2026-12-16 gate's harness (`parity.c`, `dd.c`), unchanged, on `train_nowiki.bin`: 8.62M parameters, 1,000
steps, lr 1e-3, weight decay 0, from the same weights (step-0 loss 9.0479158 in both engines).

| pair | last-50 train loss gap (nats) | held-out gap at 1,000 | speed vs dense |
|---|---:|---:|---:|
| ext (AMX, guard off) vs `bcir_decoder_train` | +0.0130 | +0.019 | 0.939 (12,801 vs 13,640 tok/s) |
| noise floor: dense BF16 vs dense FP32 | -0.0104 | -0.007 | — |

Speed passes (94%). The loss gap is 0.0026 nats larger than the dense trainer's own BF16/FP32 gap that day, so it
misses the limit adopted on 2026-12-22 as written. Both gaps sit inside the per-100-step swing of 0.02-0.03 nats
that every pair shows, dense against itself included, and the sign flips between the two days (-0.008 on the
2026-12-16 stand-in data). One more seed of both pairs would show whether the difference is more than noise.

#### Learning-rate sweep (seed 101, pooled dev BPB)

Peaks of 1e-3 (Stage 0's rate) and 2e-3 first; 2e-3 won for every arm, so the third peak was 4e-3 instead of 5e-4.

| arm | 1e-3 | 2e-3 | 4e-3 |
|---|---:|---:|---:|
| B0 | 1.4595 | **1.4272** | 1.4324 |
| A2 | 1.5034 | **1.4787** | 1.4979 |
| B1 | 1.4773 | **1.4428** | 1.4526 |

#### At peak 2e-3, seeds 101, 202 and 303

BPB is raw-byte bits per byte (total next-token NLL / ln 2 / bytes of the scored targets), mean ± sd over seeds,
pooled over both sources. Speed comes from a separate pass (each arm alone on 4 threads, three rounds in rotating
order, median), because the same arm's speed moved by up to 30% between its full runs (B1: 10,268 to 13,332
tok/s). 4K state is one sequence's KV cache at 4,096 tokens in FP32. B=1 forward is one 512-token sequence on 4
threads; the engine has no cached single-token decode, so this is prefill speed, not decode speed.

| arm | dev BPB | test BPB | test BCIR docs | test GPT Data | train tok/s | B=1 forward tok/s | 4K state |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | **1.4231 ± 0.0037** | **1.7928 ± 0.0058** | **1.8755** | **1.7835** | 12,440 | 11,036 | 24 MiB |
| A2 | 1.4794 ± 0.0010 | 1.9248 ± 0.0071 | 1.9601 | 1.9209 | **14,983** | **12,990** | **8 MiB** |
| B1 | 1.4423 ± 0.0021 | 1.8424 ± 0.0123 | 1.9065 | 1.8352 | 11,590 | 10,418 | 24 MiB |
| B1uc | 1.4307 ± 0.0049 | 1.8293 ± 0.0167 | 1.8947 | 1.8219 | 11,597 | 10,855 | 24 MiB |
| B1sh | 1.4308 ± 0.0089 | 1.8145 ± 0.0208 | 1.8890 | 1.8061 | (as B1uc) | (as B1uc) | 24 MiB |

**Equal time.** A2 needs 1,335 s of training for 20M tokens at its speed-pass rate. At that budget (dev-slice BPB,
64 dev windows, interpolated), B0 reaches 1.805-1.808 on the three seeds and A2 1.838-1.844, so B0 stays ahead by
about 0.034 even when A2's 20% speed advantage is spent on extra tokens. B1 reaches 1.843-1.849.

**UC-8b pair (test BPB, per-seed differences, 95% paired t interval).**

| comparison | mean | 95% CI | BCIR docs | GPT Data |
|---|---:|---|---:|---:|
| B1uc − B1sh (real rows against shuffled) | +0.0148 | -0.0064 to +0.0359 | +0.0057 | +0.0158 |
| B1uc − B1 (real rows against none) | -0.0131 | -0.0731 to +0.0469 | -0.0119 | -0.0133 |
| B1sh − B1 (shuffled rows against none) | -0.0279 | -0.0874 to +0.0316 | -0.0175 | -0.0290 |

#### Fixed-row checks (seed 101, 2026-12-24)

Two runs to find what the fixed rows' gain comes from, at peak 2e-3 on seed 101, beside the same seed's B1 arms.
B1rnd gives the same 7,964 tokens rows at the same scale with all 192 signs drawn at random (no Unicode content,
no structure shared between tokens; Modular-AI `src/build_uc8b_rows.py`, `uc8b_random_rows.f32`). B1nwe is plain
B1 with AdamW's weight decay switched off for the input embedding only (`bcir_ext_set_tensor_weight_decay`), since
the fixed rows are the one part of a token's input that never decays.

| arm (seed 101) | dev BPB | change vs B1 | test BPB | change vs B1 |
|---|---:|---:|---:|---:|
| B1 | 1.4429 | | 1.8283 | |
| B1 + UC-8b rows | 1.4349 | -0.0080 | 1.8376 | +0.0093 |
| B1 + shuffled rows | 1.4347 | -0.0082 | 1.8156 | -0.0127 |
| B1 + random rows | 1.4371 | -0.0058 | 1.8398 | +0.0115 |
| B1, no embedding decay | 1.4438 | +0.0010 | 1.8263 | -0.0020 |

- **Weight decay is not the cause.** Turning decay off on the embedding leaves B1 where it was (+0.001 dev, -0.002 test).
- **Rows with no content give most of the gain.** On dev, where B1's seed-to-seed sd is 0.002, random rows recover
  0.006 of the 0.008 that the UC-8b and shuffled rows give. So the gain comes mostly from adding a fixed per-token
  offset at all, and at most about 0.002 of it from the rows' shared structure (which one seed can't settle).
- **Seed 101's test set can't rank these.** Its differences (-0.013 to +0.012) are inside B1's seed-to-seed sd on test
  (0.012); seed 101 is also the one seed where the UC-8b rows did not beat plain B1 on test.

#### What R1-lite says

- **B0 is the attention control at this size on AMX.** It has the lowest dev and test BPB on every seed, at equal
  exposure and at equal time. B1, with its gate start fixed, trails B0 by 0.050 test BPB and trains 7% slower.
  R0b's recall rescue does not carry over into language modelling here.
- **A2 is the low-state, fast option, not the best model.** Two attention layers with a wide FFN train 20% faster
  than B0 and keep a third of its 4K state (8 against 24 MiB), but lose 0.13 test BPB at equal exposure and 0.034
  dev-slice BPB at equal time. A2's recall lead in R0b (63.8% against 51.7% kv1) does not become a language-model lead.
- **The UC-8b rows' gain is not from their Unicode content.** Fixed rows help B1 by 0.013 (real) to 0.028
  (shuffled) test BPB on average, but neither interval excludes zero, and the shuffled rows beat the real ones on
  test on all three seeds and in both sources on average (on dev they split two to one). #853's paired rule (real rows better than both
  plain and shuffled) is not met here. The fixed-row checks above point the same way: random rows recover
  most of the gain on dev, and switching off the embedding's weight decay recovers none of it.
- **The sweep favours a higher rate than Stage 0 used.** 2e-3 beats 1e-3 by 0.025-0.035 dev BPB for all three
  arms; R1 proper should start its sweep at 1e-3, 2e-3 and 4e-3.

Not run: seeds 202 and 303 of the two fixed-row checks, the recall sets at this size (the curated-only tokenizer lacks enough whole-word tokens for
`rcl_to_bpe.py`'s one-to-one map), the fact probe (it needs Wikipedia), R1 at 100M tokens, and a second Stage 0 seed.

## Running the bake-off on this engine

The bake-off's frozen data is built by the scripts in Modular-AI `BCIR Model Training/bcir-bakeoff-data/` (one command, `bash src/build_all.sh DATA_DIR`; see its README). The engine reads it through two stdlib readers in `bcir/hosted/models/mixer_ext.py`:

- `BakeoffStream(train_mix.bin, order_s<seed>.u32, time=512)` reads the shared training stream in one seed's window order. Window `w` is tokens `[512w, 512w + 512]`, and step `s` of a batch-`B` run reads windows `order[sB : (s + 1)B]`. `buffers(first_step, steps, batch)` returns the token and target buffers that `train_steps` takes, so every arm with the same seed sees the same data in the same order, and a resumed run picks up at its step. With `order=None` it reads a held-out shard's windows in file order, for `evaluate`.
- `NativeMixerExt.set_input_features(rows)` (C: `bcir_ext_set_input_features`) adds a fixed vocab x width FP32 row to each input token's embedding before the first layer, with no gradient and no optimizer state; R1-lite's UC-8b arms use it. `None` switches it off.
- `NativeMixerExt.set_tensor_weight_decay(idx, enable)` (C: `bcir_ext_set_tensor_weight_decay`) turns AdamW's decoupled weight decay on or off for one tensor of `tensor_layout()`; by default every tensor but the norm gains decays.
- `read_recall_set(path)` reads a recall set (`.rcl`) into `evaluate` buffers; unscored positions get `EXT_IGNORE`, so `evaluate`'s accuracy is the set's per-token recall accuracy. R0 uses the synthetic-vocabulary sets (vocab 512); R1 and up use the `.bpe.rcl` copies in `recall/bpe/`, in the BPE vocabulary.

The data uses a BPE vocabulary of 8,192 with `<|endoftext|>` at id 8191 and context 512, so a spec for R1 and up sets `vocab=8192, time=512, batch=8`.

Run order (from the bake-off plan):

1. Stage 0: pass the gates (finite-difference gradients for every arm, 1 vs 4 threads bit-identical, the GQA arm within the dense trainer's own BF16-against-FP32 gap of `bcir_decoder_train` after 1,000 steps on the same data, at least 90% of its speed with the FP64 guard off; see "Limits adopted on 2026-12-22"). The GQA arm passes; building G1, R3 and W1 is the open part.
2. Build the data and check `manifest.json` (all checks pass, nothing listed as missing).
3. Re-measure each arm's tok/s on the host of the day and write the host record.
4. R0: about 1M parameters, 5M synthetic tokens (`recall/r0_train/r0_train_T256_s<seed>.rcl`, context 256), 10 arms x seeds 101, 202 and 303, scored on `recall/eval/`, with the keep rule in "Limits adopted on 2026-12-22".
5. R1 learning-rate sweep (0.5x, 1x and 2x, 20M tokens, seed 101), then R1: about 8M parameters, 100M tokens of `train_mix.bin`, seeds 101, 202 and 303.
6. R2: about 34M parameters, 200M tokens, 2 seeds. R3: about 98M parameters, 500M tokens, 1 seed, with the baseline rerun on that seed.

Each run scores both held-out sets (`shards/wiki_heldout.bin`, `shards/curated_heldout.bin`), WikiText-103 test (`shards/wikitext103_test.bin`), the recall sets and the fact probe at every 5% of its tokens.

Bench and check sources (extbench, extcheck, poldiag, cdmicro, hashrun) are kept outside the repo alongside the Modular-AI study notes.
