# MIXER-EXT on AMX: the ABI 6 architecture engine on the bf16 contract

**Date:** 2026-12-14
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
3. **The FP64 guard.** With its guard on, the engine runs 15-30% slower at 34M. The guard's cost and value under the AMX policy deserve their own measurement.
4. **Not ported yet:** SWA and online-softmax attention (stay on REF), scalar DeltaNet.
5. **Bake-off Stage 0 gate** (GQA arm within 1e-3 nats of `bcir_decoder_train` after 1,000 steps): not run here.

## Running the bake-off on this engine

The bake-off's frozen data is built by the scripts in Modular-AI `BCIR Model Training/bcir-bakeoff-data/` (one command, `bash src/build_all.sh DATA_DIR`; see its README). The engine reads it through two stdlib readers in `bcir/hosted/models/mixer_ext.py`:

- `BakeoffStream(train_mix.bin, order_s<seed>.u32, time=512)` reads the shared training stream in one seed's window order. Window `w` is tokens `[512w, 512w + 512]`, and step `s` of a batch-`B` run reads windows `order[sB : (s + 1)B]`. `buffers(first_step, steps, batch)` returns the token and target buffers that `train_steps` takes, so every arm with the same seed sees the same data in the same order, and a resumed run picks up at its step. With `order=None` it reads a held-out shard's windows in file order, for `evaluate`.
- `read_recall_set(path)` reads a recall set (`.rcl`) into `evaluate` buffers; unscored positions get `EXT_IGNORE`, so `evaluate`'s accuracy is the set's per-token recall accuracy. R0 uses the synthetic-vocabulary sets (vocab 512); R1 and up use the `.bpe.rcl` copies in `recall/bpe/`, in the BPE vocabulary.

The data uses a BPE vocabulary of 8,192 with `<|endoftext|>` at id 8191 and context 512, so a spec for R1 and up sets `vocab=8192, time=512, batch=8`.

Run order (from the bake-off plan):

1. Stage 0: pass the gates (finite-difference gradients for every arm, 1 vs 4 threads bit-identical, the GQA arm within 1e-3 nats of `bcir_decoder_train` after 1,000 steps on the same data, at least 90% of its speed). Item 5 above is the open one.
2. Build the data and check `manifest.json` (all checks pass, nothing listed as missing).
3. Re-measure each arm's tok/s on the host of the day and write the host record.
4. R0: about 1M parameters, 5M synthetic tokens (`recall/r0_train/r0_train_T256_s<seed>.rcl`, context 256), 10 arms x seeds 101, 202 and 303, scored on `recall/eval/`.
5. R1 learning-rate sweep (0.5x, 1x and 2x, 20M tokens, seed 101), then R1: about 8M parameters, 100M tokens of `train_mix.bin`, seeds 101, 202 and 303.
6. R2: about 34M parameters, 200M tokens, 2 seeds. R3: about 98M parameters, 500M tokens, 1 seed, with the baseline rerun on that seed.

Each run scores both held-out sets (`shards/wiki_heldout.bin`, `shards/curated_heldout.bin`), WikiText-103 test (`shards/wikitext103_test.bin`), the recall sets and the fact probe at every 5% of its tokens.

Bench and check sources (extbench, extcheck, poldiag, cdmicro, hashrun) are kept outside the repo alongside the Modular-AI study notes.
