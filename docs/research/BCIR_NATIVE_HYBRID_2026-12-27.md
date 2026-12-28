# MPK and the wedge on native BCIR: MWMG trained fully native (2026-12-27)

Status: experimental, measured on one cloud host on 2026-12-27 and 28. Follows
[BCIR_VS_PYTORCH_CEILING_2026-12-26.md](BCIR_VS_PYTORCH_CEILING_2026-12-26.md) and changes none of its numbers. Code
in `runtime/c/bcir_decoder_train.{c,h}`, `runtime/c/bcir_decoder_pack.c`, `bcir/hosted/models/native*.py` and
`tools/models/bcir_vs_pytorch/`; raw results in Modular-AI `BCIR Model Training/bcir-native-hybrid-2026-12-27/`.

## Question

The 2026-12-26 report left two things open. The fully native GEM/StreamPack path (`NativeDecoder` -> training pack ->
StreamPack -> `run_program`) built only dense GQA/SwiGLU decoders, so the research mix MWMG (layers MPK, wedge, MPK,
GQA, MPK, wedge) could only train in MIXER-EXT. And native B0 ended 0.053 test BPB behind the same B0 in MIXER-EXT on
every seed, which the report traced to the optimizer. This study:

1. checks how native training differs from MIXER-EXT and closes the B0 gap if it is a settings mismatch;
2. ports the MPK slot mixer and the wedge head (with the October gate) to the native path;
3. trains MWMG fully native and compares it with PyTorch BF16 and MIXER-EXT, with enough seeds to say whether a gap
   is real.

## Headline

- **MWMG now trains fully native**, MPK and wedge layers included, on the same GEM/StreamPack path as dense
  decoders: 224 claims, 164 phases and a 46 KB StreamPack per step. At MIXER-EXT's init the native step matches
  MIXER-EXT to 2.5e-8 in loss and 2.6e-6 in gradients in FP32, and a fresh build of the final code reproduces the first
  30 training steps bit for bit.
- **Accuracy: no measurable gap.** Over 5 matched seeds, test BPB is 2.2349 ± 0.0030 native, 2.2339 ± 0.0060 PyTorch
  BF16 and 2.2355 ± 0.0040 MIXER-EXT. Native minus PyTorch is +0.0010 ± 0.0045 (95% interval -0.0045 to +0.0066);
  native wins on two seeds and loses on three.
- **The native B0 gap was the optimizer, and it is closed.** Native had one learning rate and decayed every tensor;
  MIXER-EXT halves the rate on layer matrices and skips decay on norm gains and four MPK roles. With MIXER-EXT's
  groups, native B0 reaches 2.2097 test BPB over 3 seeds, against 2.2654 before (0.056 better on every seed) and 2.2124
  for MIXER-EXT.
- **Speed: native MWMG takes 401 ms per step**, 5.2x faster than PyTorch BF16 (2,101 ms) and 5.5% slower than
  MIXER-EXT (380 ms), with its dispatch not yet measured. The per-group update costs nothing measurable.

## The host

| Item | Value |
|---|---|
| CPU as reported | "Intel Xeon Processor @ 2.10GHz", 4 vCPUs (KVM guest), CPUID family 6 model 207 |
| ISA | AVX-512 F/BW/VL/BF16/FP16/VNNI, AMX tile/BF16/INT8 |
| Memory | 15 GiB |

This is not the 2026-12-26 host (model 167). The host check below retrains one MIXER-EXT MWMG seed here.

## Step 1: native B0's 0.053 BPB was the optimizer

`NativeDecoder` ran one learning rate and decayed every tensor. MIXER-EXT (`mup_v1`) does three things it did not:

| Tensor role (MIXER-EXT) | Learning rate | Weight decay |
|---|---|---|
| Layer matrices (LINEAR_IN / LINEAR_OUT: q, k, v, o, MLP, MPK and wedge projections) | x 128 / 256 = 0.5 | yes |
| Norm gains (NORM) | x 1 | no |
| MPK transition logits and read bias (ZERO_NOWD), MPK query norm and initial state (CONST_NOWD) | x 1 | no |
| Embedding, LM head | x 1 | yes |

Everything else matches: AdamW constants, warmup and cosine, gradient clipping (MIXER-EXT divides by `norm`, native by
`norm + 1e-6`), AdaGC off. MIXER-EXT also uses its double moment estimates unrounded in the step while native rounds
them to float first; that moves the loss by less than 1e-6 per step.

The fix is a parameter-group table on the native trainer state (state ABI 6, `bcir_decoder_group`: offset, count,
learning-rate scale, decay on or off). The update checks every group's bounds first, then commits each group with its
own rate and decay; without a table the update is the old one, bit for bit. `NativeDecoder.mixer_ext_groups()` builds
the table from MIXER-EXT's roles (27 groups for B0, adjacent equal groups merged).

Over the first 30 steps from the same init and data (seed 101), native B0 with the table stays within 8e-5 loss of
MIXER-EXT at every step; with the old optimizer it drifts to +0.42 by step 28.

Trained to the end (5M tokens, 3 seeds), native B0 with MIXER-EXT's table reaches **2.2097 test BPB**, against 2.2654
with the old optimizer and 2.2124 for MIXER-EXT B0 (2026-12-26). The 0.053 BPB gap is gone: native is now 0.0027
better on average, inside the seed spread (table under Accuracy). This B0 is also 0.049 BPB better than the PyTorch B0
runs of the 2026-12-26 report, which copied the old native optimizer.

## Step 2 and 3: MPK and the wedge on the native path

What was added:

- **Kernels** (`bcir_decoder_train.c`): the MPK slot filter forward and backward (FP64, chunked replay with 16-step
  chunks, 16 slot states), the wedge head forward and backward (Plücker coordinates, rank 22, 231 pairs) and the
  October gate forward and backward, ported line for line from `bcir_mixer_ext.c` so both engines do the same
  arithmetic in the same order. Parameter gradients are reduced in task order, as MIXER-EXT does, so a step is
  bit-identical at any thread count.
- **Six program records** (kinds 25 to 30: MPK, MPK_VJP, WEDGE, WEDGE_VJP, GATE, GATE_VJP) that `run_program` checks
  (every dimension against the state, every slot's space and size) and runs; the hybrid state refuses the fixed
  step, so hybrids train only through programs.
- **Lowering** (`bcir_decoder_pack.c`): the six records plus a per-head RMS norm (`train.rms.head*`, the MPK output
  norm over heads x head width), so a hybrid training pack lowers to the same words as the program.
- **Python** (`native.py`, `native_program.py`, `native_launch.py`, `native_pack.py`): a `Hybrid` description
  (mixer per layer, states, rank, chunk), the native parameter layout per layer, the MPK and wedge caches and
  scratch, the forward and backward launch plans (the linear algebra around the filters runs on the same GEMM and
  pair-VJP jobs as GQA layers), and the pack vocabulary.
- **Layout**: the native MPK layer stores q, k, v as one (3d, d) tensor and the five small MPK tensors as one block,
  because the C lowering takes one tensor per operand slot. `mixer_ext_names()` maps every native tensor to its
  MIXER-EXT tensors, so training starts from MIXER-EXT's own init and the scorer reads the trained weights back.

### Does native compute the same function as MIXER-EXT?

MWMG (8.6M parameters), batch 2 x 64 tokens, at MIXER-EXT's init:

| Contract | Loss difference | Gradients, relative L2 (worst tensor) |
|---|---|---|
| FP32 (native `v1` vs MIXER-EXT FP32 policy) | 2.5e-8 | 2.6e-6 (L0 MPK initial state 4.7e-6) |
| BF16 AMX (`bf16+reduce+attnbf16` vs MIXER-EXT AMX policy) | -1.1e-6 | 4.8e-2, all from the MPK output norm gains (0.83 to 0.92); every other tensor at most 5e-3 |

The output norm gains are the same BF16 noise at init that the 2026-12-26 report saw between MIXER-EXT and PyTorch:
their true gradient is tiny and BF16 rounding of the inputs is larger. Over the first 30 training steps (seed 101,
full batch) native and MIXER-EXT losses stay within 2.4e-4 of each other at every step.

The training pack for MWMG: 224 claims, 164 phases, a 46 KB StreamPack, 5.63M floats of transient arena and an
8.45 MB BF16 workspace.

## Accuracy

Setup as on 2026-12-26: the no-Wikipedia R1 stream (rebuilt here, all 26 files match the manifest), 5M tokens
(1,220 steps of 8 x 512), AdamW (0.9, 0.95, eps 1e-8, weight decay 0.1, clip 1.0), peak LR 2e-3, 2% warmup, cosine
to 10%, the same data order and the same initial weights in every stack, MIXER-EXT's optimizer settings everywhere.
Native runs use the `bf16+reduce+attnbf16` contract (BF16 AMX GEMMs and attention, FP32 reductions), PyTorch 2.16.0
BF16 autocast. Every model is scored by MIXER-EXT's evaluator under its FP32 policy (`rescore.py`), and each run's
own score (native and PyTorch runs print one) agreed with the rescore within 0.00001.

Seeds 404 and 505 are new for every stack, and MIXER-EXT seed 101 was retrained here as a host check; the PyTorch and
MIXER-EXT values for seeds 202 and 303 (and PyTorch 101) are the 2026-12-26 report's, scored by the same code.

**The host check:** MIXER-EXT MWMG seed 101 trained here ends at final loss 5.00303, dev 1.80654 and test 2.23448,
the same as on the 2026-12-26 host to every printed digit, so the two hosts' results can be pooled.

### MWMG, test BPB per seed

| Stack | s101 | s202 | s303 | s404 | s505 | Test mean ± sd | Dev mean ± sd |
|---|---|---|---|---|---|---|---|
| BCIR native (GEM/StreamPack program) | 2.2389 | 2.2343 | 2.2324 | 2.2371 | 2.2319 | **2.2349 ± 0.0030** | 1.7989 ± 0.0057 |
| BCIR MIXER-EXT | 2.2345 | 2.2412 | 2.2314 | 2.2378 | 2.2328 | 2.2355 ± 0.0040 | 1.8009 ± 0.0063 |
| PyTorch BF16 | 2.2342 | 2.2347 | 2.2293 | 2.2433 | 2.2279 | 2.2339 ± 0.0060 | 1.7991 ± 0.0078 |

### Matched-seed differences (first minus second, test BPB)

| Difference | Seeds | Per seed | Mean ± sd | 95% interval of the mean |
|---|---|---|---|---|
| native MWMG minus PyTorch BF16 MWMG | 5 | +0.0046, -0.0004, +0.0031, -0.0062, +0.0040 | +0.0010 ± 0.0045 | -0.0045 to +0.0066 |
| native MWMG minus MIXER-EXT MWMG | 5 | +0.0044, -0.0069, +0.0010, -0.0007, -0.0009 | -0.0006 ± 0.0041 | -0.0057 to +0.0045 |
| MIXER-EXT MWMG minus PyTorch BF16 MWMG | 5 | +0.0002, +0.0065, +0.0021, -0.0055, +0.0049 | +0.0016 ± 0.0047 | -0.0042 to +0.0075 |
| native B0 (MIXER-EXT optimizer) minus MIXER-EXT B0 | 3 | -0.0036, -0.0053, +0.0008 | -0.0027 ± 0.0032 | -0.0106 to +0.0052 |
| native B0 (MIXER-EXT optimizer) minus native B0 (old optimizer) | 3 | -0.0553, -0.0555, -0.0563 | -0.0557 ± 0.0005 | -0.0570 to -0.0544 |

Native and PyTorch MWMG change places from seed to seed (native is behind on three seeds, ahead on two), and the
difference of the means is a quarter of the per-seed spread. With 5 seeds the interval rules out a native deficit
larger than about 0.007 BPB. There is no measurable gap between the three stacks on MWMG.

### B0, test BPB per seed

| Stack | s101 | s202 | s303 | Test mean ± sd | Dev mean ± sd |
|---|---|---|---|---|---|
| BCIR native, MIXER-EXT optimizer (this study) | 2.1990 | 2.2131 | 2.2171 | **2.2097 ± 0.0095** | 1.7736 ± 0.0086 |
| BCIR native, old optimizer (2026-12-26) | 2.2542 | 2.2686 | 2.2734 | 2.2654 ± 0.0100 | 1.8306 ± 0.0085 |
| BCIR MIXER-EXT (2026-12-26) | 2.2026 | 2.2184 | 2.2163 | 2.2124 ± 0.0086 | 1.7754 ± 0.0109 |
| PyTorch BF16, old native optimizer (2026-12-26) | 2.2494 | 2.2530 | 2.2738 | 2.2587 ± 0.0132 | 1.8224 ± 0.0075 |

The optimizer change is worth 0.056 BPB on every seed, almost exactly the gap the 2026-12-26 report measured. Under
one optimizer, plain B0 is still 0.025 BPB better than MWMG at this size (2.2097 vs 2.2349), as the 2026-12-26 report
found with MIXER-EXT (0.023).

## Speed

Median step time over 3 rounds in rotated order, each configuration alone on the machine, 4 threads, 8 x 512 tokens
per step, the one-thread FMA probe before each run (`timing_hybrid.sh`, `analyze_timing.py`). The probe read 112 to
250 GFLOP/s (median 211), so the cores were shared with other tenants as on 2026-12-26.

| Model | Stack | ms per step, rounds 1 to 3 | Median | Tokens per second |
|---|---|---|---|---|
| MWMG | BCIR native (GEM/StreamPack program) | 400.7, 399.8, 402.2 | **401** | 10,222 |
| MWMG | BCIR MIXER-EXT | 371.2, 379.5, 384.5 | 380 | 10,792 |
| MWMG | PyTorch BF16 autocast | 2,101.0, 2,116.7, 2,100.5 | 2,101 | 1,950 |
| B0 | BCIR native, MIXER-EXT optimizer | 346.4, 352.1, 340.6 | 346 | 11,824 |
| B0 | BCIR MIXER-EXT | 300.7, 299.2, 302.6 | 301 | 13,619 |

- **Native MWMG trains 5.2x faster than PyTorch** and 5.5% slower than MIXER-EXT. PyTorch still runs the MPK filter
  as a Python time loop, as the 2026-12-26 report found.
- **The parameter groups cost nothing measurable:** native B0 with the old single-rate update takes 344 ms, with the
  27-group update 346 ms.
- **Native B0 is 15% slower than MIXER-EXT B0 on this host** (346 vs 301 ms), where both took 418 ms on the
  2026-12-26 host. Re-measuring the dispatch table on the idle machine gives the same 343 ms, so it is not a stale
  table and not this change. The difference is between the two engines' kernels on this CPU model; this study
  did not trace it further. The native hybrid's 21 ms behind MIXER-EXT
  is smaller than B0's 45 ms, even though the hybrid's dispatch was not measured (see What is left).
- Absolute times are not comparable with the 2026-12-26 report's: MIXER-EXT MWMG takes 380 ms here and took 521 ms
  there.

## What is left

- **Dispatch for hybrids is the default, not measured.** `measure` -> `ChoiceTable` times the fixed step, and hybrid
  states refuse the fixed step, so the hybrid runs used the dispatch defaults. Measuring needs the timing harness to
  run programs.
- **The MPK filter is still scalar FP64** in both engines. The AVX-512 version from the 2026-12-26 report (3.1x to
  3.3x faster, bit-identical) can now go into one place that both engines could share.
- **Hybrids train without recompute or providers** (both refused with a hybrid), and the native inference forward
  (`bcir_decoder_forward`) refuses hybrid states; scoring reads the weights back into MIXER-EXT's evaluator through
  `mixer_ext_names()`.
- **R0 recall was not run natively.** MWMG learned no recall in either stack on 2026-12-26.
- **The C harness test's UBSan leg runs past its 300 s limit on this host** (676 s on the unchanged code, 641 s with
  this change; all 48 checks pass and UBSan reports nothing). The limit suits a faster host; CI decides.

## Files

| Path | What |
|---|---|
| `runtime/c/bcir_decoder_train.{c,h}` | State ABI 6 (parameter groups, hybrid description), the MPK, wedge and gate kernels, the six program records |
| `runtime/c/bcir_decoder_pack.c` | Lowering of the six records and the per-head RMS norm |
| `bcir/hosted/models/native.py` | `Hybrid`, native layout per layer, `mixer_ext_names()`, `set_groups()`, `mixer_ext_groups()` |
| `bcir/hosted/models/native_program.py`, `native_launch.py`, `native_pack.py` | Hybrid buffers, launch plans and pack vocabulary |
| `bcir/tests/test_native_hybrid.py` | Native vs MIXER-EXT loss and gradients, thread-count invariance, groups, pack vs program |
| `tools/models/bcir_vs_pytorch/bcir_native_hybrid.py` | Fully native hybrid training (`train`), parity (`parity`) and step-by-step comparison (`follow`) |
| `tools/models/bcir_vs_pytorch/bcir_native_b0.py` | `--opt mixer-ext` for native B0 |
| `tools/models/bcir_vs_pytorch/queue_hybrid.sh`, `timing_hybrid.sh`, `hybrid_tables.py` | This study's accuracy runs, timing and tables |
| `tools/testing/faults/rope-table-px.json` | RTX10's anchor moved to the lowering's new vocabulary line (still caught) |
