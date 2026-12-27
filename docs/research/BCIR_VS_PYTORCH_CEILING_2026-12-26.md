# Native BCIR training vs PyTorch, measured against the CPU's ceiling (2026-12-26)

Status: experimental, measured on one cloud host on 2026-12-26 (accuracy runs finished 2026-12-27 01:00 UTC).
Changes no earlier result. Code in
`tools/models/bcir_vs_pytorch/`; raw results in Modular-AI `BCIR Model Training/bcir-vs-pytorch-ceiling-2026-12-26/`.

## Question

Train the same model on the same data three ways: fully native BCIR (GEM/StreamPack program, dispatch measured on this
host), BCIR's MIXER-EXT engine, and PyTorch. Compare accuracy and speed, then go below both: how close does each
stack's machine code get to what this CPU can do, and where do the math and the code lose speed and accuracy?

## Headline

- **Accuracy**: with the same optimizer settings, BCIR and PyTorch train to the same model. On MWMG, MIXER-EXT and
  PyTorch BF16 end 0.003 test BPB apart on average over 3 matched seeds (2.2357 vs 2.2328), inside the seed spread.
  On B0, native BCIR ends 0.007 to 0.009 BPB behind PyTorch BF16 and FP32 (2.2654 vs 2.2587 and 2.2566), about one
  seed standard deviation. The large accuracy difference is inside BCIR: the same B0 trained by MIXER-EXT reaches
  2.2124, **0.053 BPB better than the fully native GEM/StreamPack run on every seed**, because MIXER-EXT halves the
  learning rate on layer matrices and skips weight decay on norm gains, and `NativeDecoder` has neither. BF16 itself
  costs nothing measurable: scoring with BF16 GEMMs moves BPB by at most 0.00003, and BF16 vs FP32 training differ by less
  than the seed spread. Under one optimizer the research mix MWMG trails plain B0 by 0.023 BPB on all 3 seeds at
  this size, and neither stack's MWMG learns R0 recall (all recall sets at chance).
- **Speed**: on the dense model (B0) native BCIR and MIXER-EXT both run a training step in 418 ms; PyTorch takes 589 ms
  with BF16 autocast and 1,017 ms in FP32. On the research mix (MWMG: MPK + wedge + GQA) MIXER-EXT takes 521 ms and
  PyTorch 2,089 to 2,458 ms (4.0x to 4.7x slower), because PyTorch runs the MPK filter as a Python time loop.
- **Ceiling**: every stack uses at most 3.4% of the CPU's measured AMX BF16 peak (12.9 TFLOP/s on 4 cores). The work
  model's compute floor is 14.0 ms per B0 step; counting memory traffic at the measured bandwidth the floor is
  about 36 ms. Native BCIR sits 12x above that floor, PyTorch BF16 16x, PyTorch on MWMG 56x to 66x.
- **Where it goes**: in BCIR the matrix multiplies are not the problem (they are 89% to 97% of the arithmetic and 25%
  of the time). The loss (FP64 `exp` per logit, 26% of a native step), the FP32-to-BF16 repacking before every AMX call
  (about 20%), the SwiGLU and norm passes as separate sweeps (about 22%), attention that runs at a tenth of oneDNN's
  speed on the same CPU (19% with its backward) and, in MWMG, the MPK filter in scalar FP64
  (23% of the step for 0.9% of the arithmetic) take the time. Two of these were rewritten here as demonstrations:
  an AVX-512 loss is 10x faster with a 4e-10 loss difference, and an AVX-512 MPK filter is 3.1x to 3.3x faster with
  bit-identical output. In PyTorch the largest single cost is OpenMP threads spinning between small operators
  (152 ms of a 589 ms B0 step, 1,374 ms of a 2,250 ms MWMG step).

## How the ask was read

- **"Fully native BCIR training"**: the GEM/StreamPack path (PX-2b PACK): `NativeDecoder` with the
  `bf16+reduce+attnbf16` contract, measured dispatch (`measure` -> `ChoiceTable` -> `choose_dispatch` ->
  `measured_prices` on this host), `training_pack` -> `place_by_lifetime` -> `pack_artifacts` (K_BCIR optimize,
  GEM hydrate, StreamPack, ExecutionPlanV1) -> `lower_pack` -> `run_program`, one program run per training step.
- **"Optimized mathematical architecture based on all our training research"**: the research mix that the size ladder
  (PR 861) and K1 point to, MWMG = layers [MPK, wedge, MPK, GQA, MPK, wedge] at the L1 shape (d 256, 4 heads, 2 KV
  groups, MPK 16 slots, wedge rank 22, vocab 8,192, 8.6M parameters). **The GEM/StreamPack path only builds dense
  GQA/SwiGLU decoders**, so MPK and wedge layers can only train in MIXER-EXT today. The fully native run is therefore
  B0 (6 GQA layers, the same shape otherwise), and MWMG is compared on MIXER-EXT against PyTorch. Closing this gap is
  the first item under "What is left".
- **"Full registry ID schema on the hardware"**: the 7-layer Registry ID Schema (PR 863's report) filled in for this
  host by `registry.py` from the native run's own artifacts: L1 396 resource IDs, 226 claims, 147 phases; L2 the
  normative enums; L3 the K_BCIR cost and target profile (`TargetProfile.x86_avx512()` plus measured prices); L4 the
  assembly edges; L5 the StreamPack wire (BSPK v4, 46,216 bytes, 226 segments, 219 prefetches, 396 generations);
  L6 the kernel registry (GEMM and attention families: portable, AVX-512, AMX); L7 the register and tile schema
  (`bf16_amx_blocks`: tmm0-3 accumulators, tmm4-5 A, tmm6-7 B, 4 `tdpbf16ps` per K step). Written to
  `host_registry.json`.

## The host

| Item | Value |
|---|---|
| CPU as reported | "Intel Xeon Processor @ 2.30GHz", 4 vCPUs (KVM/Firecracker guest), CPUID family 6 model 167 |
| ISA | AVX-512 F/BW/VL/BF16/FP16/VNNI, AMX tile/BF16/INT8 (Granite Rapids class, Xeon 6) |
| Caches | L1d 48 KiB and L2 2 MiB per core, L3 504 MiB shared; 15.7 GiB RAM; no PMU (no perf counters) |
| Clock | about 3.8 GHz under load (one thread of scalar FMA runs 15.3 GFLOP/s = 4 FLOP per cycle at 3.83 GHz); the 2.30 GHz label is the virtual CPU's nominal |

| Unit | Datasheet rate per core per cycle | Datasheet at 3.8 GHz, 4 cores | Measured, 4 threads | Measured / datasheet |
|---|---|---|---|---|
| AMX BF16 (`tdpbf16ps`) | 1,024 FLOP | 15.6 TFLOP/s | 12.89 TFLOP/s (1 thread 3.24) | 83% |
| AVX-512 FP32 FMA (2 ports) | 64 FLOP | 973 GFLOP/s | 896 GFLOP/s (1 thread 225) | 92% |
| AVX-512 FP64 FMA | 32 FLOP | 486 GFLOP/s | 449 GFLOP/s | 92% |
| Scalar FP64 | 4 FLOP (2 FMA ports) | 61 GFLOP/s | 52 GFLOP/s | 86% |
| Read bandwidth | | | 1 thread: L1 ~300 GB/s, L2 ~173, 3 to 64 MiB ~29, RAM ~15; 4 threads: 32 MiB ~90 to 110, 1 GiB ~53 | |

The AMX gap to the datasheet (83%) is the measured kernel's 2x2 tile blocking with tile loads in the loop; the
FMA units reach 92%. The cores are shared with other tenants: a one-thread FMA probe run before every timing
round read 149 to 225 GFLOP/s (median 222), so single numbers below carry about 10% noise; we report medians of 3.

`clang -march=native` picks **rocketlake** on this guest, because the hypervisor reports a CPUID model that is not a
Granite Rapids model. Anything that tunes from CPUID alone on this host tunes for the wrong chip.

## Setup

- Data: the no-Wikipedia R1 stream (curated mix, BPE 8,192, 24.2M train tokens), rebuilt here; all 26 files match
  PR 248's manifest hashes. Scored on dev and the locked test set, raw-byte BPB, per source and pooled.
- Training: 5M tokens (1,220 steps of 8 x 512), AdamW (0.9, 0.95, eps 1e-8, weight decay 0.1, clip 1.0), peak LR
  2e-3, 2% warmup, cosine to 10%, seeds 101, 202, 303, the same data order and **the same initial weights** in all
  three stacks (PyTorch loads BCIR's init tensor by tensor).
- PyTorch 2.16.0 (CPU wheel from PyPI, MKL and oneDNN 3.14.1). The PyTorch twin (`torch_mixer.py`) keeps BCIR's
  tensor names and [out, in] layout, half-split RoPE, SDPA with grouped KV, the MPK Kalman-slot filter and the wedge
  head written out in tensor ops.
- BCIR's two engines do not run the same optimizer, and the twin has to copy whichever it is compared with.
  MIXER-EXT (mup_v1 init) multiplies the learning rate of every layer matrix by mup_d_base / width = 128 / 256 = 0.5
  and skips weight decay on norm gains and two scalar roles; `NativeDecoder` uses one learning rate and decays every
  tensor. PyTorch B0 runs copy the native optimizer (`--wd-all`); PyTorch MWMG runs copy MIXER-EXT (`no_decay()` and the
  0.5 multiplier). The first PyTorch MWMG runs lacked the multiplier and finished 0.055 test BPB behind BCIR; an FP32
  PyTorch run without it was just as far behind at step 244, so the gap was the optimizer, not BF16. With the
  multiplier the seed 101 PyTorch run ends within 0.001 BPB of BCIR on dev and test. Those first runs are kept apart
  (`accuracy/nomup/`) and are not in the tables.
- One scorer: every model's final weights are rescored by MIXER-EXT's evaluator under its FP32 policy
  (`rescore.py`), so a BPB from any stack is read by the same code. Recall models are scored under the bake-off's AMX
  policy and under FP32.

### Does the PyTorch twin compute the same function?

Forward loss and gradients at BCIR's initial weights on one batch (`parity.py`):

| Model, precision | Loss difference | Logits, relative | Gradients, relative (worst tensor) |
|---|---|---|---|
| B0, FP32 both | -5.2e-9 | 1.0e-6 | 1.6e-6 |
| MWMG, FP32 both | 9.7e-9 | 1.0e-6 | 1.55e-6 (2.6e-6) |
| B0, BCIR AMX policy vs PyTorch FP32 | 1.5e-4 | 1.1e-2 | 1.55e-2 (L3.wq 2.4e-2) |
| MWMG, BCIR AMX policy vs PyTorch FP32 | 2.5e-4 | 9.2e-3 | 5.0e-2 (L2.o_norm 6.4) |

In FP32 the two stacks agree to rounding. With BF16 GEMMs the logits move by about 1%, and one tensor's gradient
(the MPK layer's output norm gain at init) is pure BF16 noise: the true gradient there is tiny and BF16 rounding of
the inputs is larger than it. That is the first place where the math meets the hardware's number format.

## Accuracy

Every final model scored by MIXER-EXT's evaluator under its FP32 policy (`rescore.py`); the last column scores the
same weights with BF16 GEMMs (the AMX policy). 5M tokens, peak LR 2e-3, seeds 101, 202, 303.

| Model | Stack | Optimizer copied | Seeds | Test BPB (mean +- sd) | Dev BPB | Test BPB per seed (101, 202, 303) | Test BPB, scored with BF16 GEMMs |
|---|---|---|---|---|---|---|---|
| B0 | BCIR native GEM/StreamPack | native | 3 | 2.2654 +- 0.0100 | 1.8306 +- 0.0085 | 2.2542, 2.2686, 2.2734 | 2.2654 +- 0.0100 |
| B0 | PyTorch bf16 | native | 3 | 2.2587 +- 0.0132 | 1.8224 +- 0.0075 | 2.2494, 2.2530, 2.2738 | 2.2587 +- 0.0132 |
| B0 | PyTorch fp32 | native | 3 | 2.2566 +- 0.0052 | 1.8255 +- 0.0039 | 2.2512, 2.2570, 2.2616 | 2.2566 +- 0.0052 |
| B0 | BCIR MIXER-EXT | MIXER-EXT | 3 | 2.2124 +- 0.0086 | 1.7754 +- 0.0109 | 2.2026, 2.2184, 2.2163 | 2.2124 +- 0.0086 |
| MWMG | BCIR MIXER-EXT | MIXER-EXT | 3 | 2.2357 +- 0.0050 | 1.8017 +- 0.0078 | 2.2345, 2.2412, 2.2314 | 2.2357 +- 0.0050 |
| MWMG | PyTorch bf16 | MIXER-EXT | 3 | 2.2328 +- 0.0030 | 1.7988 +- 0.0087 | 2.2342, 2.2347, 2.2293 | 2.2328 +- 0.0030 |
| MWMG | PyTorch fp32 | MIXER-EXT | 1 | 2.2392 (1 seed) | 1.8072 (1 seed) | 2.2392 | 2.2392 (1 seed) |

Matched-seed differences in test BPB (first minus second):

- BCIR native GEM/StreamPack B0 minus PyTorch bf16 B0: +0.0049, +0.0156, -0.0004 (mean +0.0067, 3 seeds)
- BCIR native GEM/StreamPack B0 minus PyTorch fp32 B0: +0.0030, +0.0116, +0.0117 (mean +0.0088, 3 seeds)
- PyTorch bf16 B0 minus PyTorch fp32 B0: -0.0019, -0.0040, +0.0122 (mean +0.0021, 3 seeds)
- BCIR native GEM/StreamPack B0 minus BCIR MIXER-EXT B0: +0.0516, +0.0502, +0.0571 (mean +0.0530, 3 seeds)
- BCIR MIXER-EXT MWMG minus PyTorch bf16 MWMG: +0.0002, +0.0065, +0.0021 (mean +0.0030, 3 seeds)
- PyTorch bf16 MWMG minus PyTorch fp32 MWMG: -0.0050 (mean -0.0050, 1 seeds)
- BCIR MIXER-EXT MWMG minus BCIR MIXER-EXT B0: +0.0319, +0.0228, +0.0152 (mean +0.0233, 3 seeds)

| R0 recall (MWMG, R0 shape), AMX scoring | Stack | kv1 T256 | kv2 T256 | mqar16 T256 | ordered T256 | passkey T256 | final train loss |
|---|---|---|---|---|---|---|---|
| seed 101 | BCIR MIXER-EXT | 0.6% | 0.5% | 0.5% | 6.3% | 10.2% | 3.59558 |
| seed 202 | BCIR MIXER-EXT | 0.5% | 0.8% | 0.5% | 6.4% | 10.1% | 3.06364 |
| seed 303 | BCIR MIXER-EXT | 0.6% | 1.0% | 0.6% | 6.2% | 9.9% | 3.66024 |
| seed 101 | PyTorch bf16 | 1.0% | 0.9% | 0.6% | 6.3% | 10.8% | 3.58648 |
| seed 202 | PyTorch bf16 | 0.4% | 0.7% | 0.5% | 6.3% | 10.2% | 2.90253 |
| seed 303 | PyTorch bf16 | 0.2% | 0.5% | 0.4% | 13.1% | 9.9% | 3.61879 |

What the numbers say:

- **The two stacks compute the same training.** With the optimizer copied exactly, MIXER-EXT and PyTorch MWMG runs
  from the same init and data order stay within 0.001 BPB of each other on the dev slice (seed 101, checked at steps
  122, 244 and 854) and end 0.0002 to 0.0065 apart in test BPB. B0 native vs PyTorch differ by 0.007 to 0.009 on average, about one seed standard deviation
  (0.005 to 0.013), with native BCIR behind on 5 of 6 pairings. That residual is the size of the BF16 effect on a
  trajectory (PyTorch BF16 vs FP32 differ by -0.004 to +0.012 on matched seeds); native BCIR also runs attention in
  BF16 (the `attnbf16` contract). We did not isolate it further.
- **BF16 does not cost accuracy here.** Scoring any model with BF16 GEMMs changes test BPB by at most 0.00003.
  Training in BF16 moves individual runs by up to 0.012 in either direction and does not shift the 3-seed means
  beyond their spread.
- **The optimizer does.** BCIR's two training paths give the same architecture different optimizers: MIXER-EXT
  (mup_v1) uses learning rate x 0.5 on every layer matrix and no weight decay on norms; `NativeDecoder` uses one rate
  and decays every tensor. That difference is worth 0.050 to 0.057 test BPB on B0, on every seed, far more than any
  precision or kernel effect measured here. The first PyTorch MWMG runs missed the multiplier and lost 0.055 BPB the
  same way (kept in `accuracy/nomup/`).
- **Architecture at this rung.** Under MIXER-EXT's optimizer, plain B0 (6 GQA layers) beats MWMG by 0.015 to 0.032
  test BPB on all 3 seeds, the same direction as the size ladder's language results for MPK layers. At the R0 recall
  shape neither stack's MWMG learns any recall task (key-value 0.2% to 1.0%, passkey 10% = chance), as the bake-off
  found for MPK hybrids; their final training losses differ by 0.009 to 0.161 between stacks, PyTorch lower on all 3
  seeds, which we did not chase further because recall is at chance in both.


## Speed

Clean timing (`timing.sh`): each stack alone on the 4 cores, 4 threads, 20 to 25 training steps per run (12 for
PyTorch MWMG), median step of each run, 3 rounds in rotated order, median of the 3 rounds. "Work" counts the model's useful FLOPs (`flops.py`: 180.3 GFLOP per B0 step, 165.0
per MWMG step); % of peak is against the measured 12.9 TFLOP/s AMX peak.

| Stack | Model | Step (ms), median [rounds] | Tokens/s | Work TFLOP/s | % of AMX peak |
|---|---|---|---|---|---|
| BCIR native GEM/StreamPack | B0 | 418.0 [508, 418, 360] | 9,799 | 0.431 | 3.35% |
| BCIR MIXER-EXT | B0 | 418.4 [410, 427, 418] | 9,790 | 0.431 | 3.34% |
| PyTorch BF16 autocast (oneDNN AMX) | B0 | 589.0 [451, 660, 589] | 6,954 | 0.306 | 2.37% |
| PyTorch FP32 (MKL) | B0 | 1,016.7 [793, 1057, 1017] | 4,029 | 0.177 | 1.38% |
| BCIR MIXER-EXT | MWMG | 520.9 [497, 537, 521] | 7,864 | 0.317 | 2.46% |
| BCIR MIXER-EXT, `-march=graniterapids` | MWMG | 466.9 [526, 467, 426] | 8,772 | 0.353 | 2.74% |
| PyTorch BF16, FP32 recurrences | MWMG | 2,088.6 | 1,961 | 0.079 | 0.61% |
| PyTorch BF16 autocast | MWMG | 2,247.8 | 1,822 | 0.073 | 0.57% |
| PyTorch FP32 | MWMG | 2,457.9 | 1,666 | 0.067 | 0.52% |

- Native GEM/StreamPack and MIXER-EXT tie on B0. They call the same AMX block kernel; StreamPack's lifetime placement
  and prefetch plan neither help nor hurt here: most of the step is spent in kernels the plan does not change (the loss, BF16 packing,
  elementwise loops).
- Native BCIR's measured dispatch table chose the defaults everywhere: AMX with 4 threads won every operation (the
  portable kernel was about 700x slower on `down.fwd`, AVX-512 about 9x).
- `-march=graniterapids` gives the same loss bit for bit (7.868116671094477 after the test steps) and a 10% median gain
  that is inside the round-to-round spread (21%). The hot loops are either AMX intrinsics already or scalar FP64 code
  that the compiler does not vectorise at any `-march`.
- `torch.compile` on MWMG did not finish: 40 minutes compiling the unrolled MPK time loop, 12.1 GB resident, killed.

## Against the ceiling

### Two floors

| Floor per training step | B0 | MWMG |
|---|---|---|
| Compute only, all FLOPs at the measured AMX peak | 14.0 ms | 12.8 ms |
| Roofline: each operation a separate pass over memory (110 GB/s for activations and weights, 55 GB/s for the optimizer's state), its FLOPs at its unit's peak | 36.0 ms | 37.1 ms |
| Best measured step | 418 ms (native BCIR) | 467 to 521 ms (MIXER-EXT) |

At this model size the matrix multiplies sit below the ridge point (87.5 FLOP per byte against a ridge of about
117 for AMX at 110 GB/s), so even perfect AMX code would be half bandwidth-bound unless operations were fused so that
activations stay in L2. Elementwise work, the loss and the optimizer are bandwidth-bound by far.

### Native BCIR B0, per job (job clock, one step, 4 threads)

| Job | ms | Share | GFLOP | Achieved | % of its unit's peak |
|---|---|---|---|---|---|
| loss (softmax cross-entropy and its gradient) | 92.5 | 26.1% | 0.13 | 1.5 GFLOP/s | 0.2% of AVX-512 |
| attention forward | 40.1 | 11.3% | 6.46 | 161 GFLOP/s | 1.3% of AMX |
| SwiGLU backward panels | 38.3 | 10.8% | 0.14 | 3.6 GFLOP/s | 0.4% of AVX-512 |
| LM head backward | 31.9 | 9.0% | 34.4 | 1.08 TFLOP/s | 8.4% |
| attention backward | 28.0 | 7.9% | 12.9 | 462 GFLOP/s | 3.6% |
| SiLU-multiply panels | 27.8 | 7.8% | 0.07 | 2.5 GFLOP/s | 0.3% of AVX-512 |
| gate/up backward | 13.1 | 3.7% | 35.4 | 2.71 TFLOP/s | 21.0% |
| RMSNorm backward | 11.3 | 3.2% | | | |
| QKV backward | 9.9 | 2.8% | 12.9 | 1.30 TFLOP/s | 10.1% |
| down backward | 9.4 | 2.7% | 17.7 | 1.89 TFLOP/s | 14.7% |
| AdamW update | 8.0 | 2.3% | | | |
| LM head forward | 7.4 | 2.1% | 17.2 | 2.33 TFLOP/s | 18.1% |
| gate/up forward | 6.5 | 1.8% | 17.7 | 2.73 TFLOP/s | 21.2% |
| down forward (best GEMM) | 2.9 | 0.8% | 8.9 | 3.06 TFLOP/s | 23.7% |
| all GEMMs together | 93.8 | 26.5% | 160.2 | 1.71 TFLOP/s | 13.3% |

Sum of jobs 354 ms against a 378 ms wall step on this run; the rest is the run loop and thread hand-offs.

### Where the time goes, by code family (sampled machine code, ms per step)

A SIGPROF sampler (`sampler.c`, per-thread CPU time, LD_PRELOAD) symbolised to functions and grouped by family. CPU ms
summed over 4 threads, divided by 4 to compare with wall time.

| Family | MIXER-EXT B0 | MIXER-EXT MWMG | PyTorch B0 BF16 | PyTorch B0 FP32 | PyTorch MWMG BF16 |
|---|---|---|---|---|---|
| Loss, softmax and `exp` | 117 | 128 | 102 | 83 | 98 |
| AMX GEMM tiles | 102 | 89 | 137 (oneDNN JIT) | | 146 (oneDNN JIT) |
| FP32 GEMM, AVX-512 (MKL) | | | | 632 | 38 |
| FP32 to BF16 packing and casts | 93 | 68 | 93 | 9 | 132 |
| Elementwise and norms | 39 | 44 | 58 | 83 | 159 |
| MPK recurrence | | 120 | | | (in "other" and threading) |
| Wedge head | | 11 | | | |
| Threading runtime (pool, OpenMP spin) | 13 | 26 | 152 | 157 | 1,374 |
| Optimizer | 12 | 13 | | | |

### What the machine code shows (static instruction mix of the hot functions, `insmix.py`)

- `bf16_amx_blocks` (the AMX kernel both BCIR paths use): 2x2 output tiles, 4 `tileloadd` and 4 `tdpbf16ps` per K
  step, accumulators reloaded from the stack between K blocks; at K = 256 (d_model) a block runs only 8 K steps, so
  tile configuration, loads and stores are a large part of each call. This is why the best GEMM reaches 24% of AMX peak
  and the small ones 8% to 12%.
- Before each AMX call the FP32 operands are converted with `vcvtne2ps2bf16` into packed BF16 panels (`bfne_pack`).
  The weights are converted again every step and every call, forward and backward: about 70 to 95 ms per step.
- `ce_worker` (the loss): 142 instructions on xmm (128-bit, scalar SSE2), 10 calls to libm `exp` and one to `log`
  per row; FP64 throughout. 33.5M `exp` calls per step for 8,192 logits x 4,096 tokens, twice (forward and adjoint).
- MPK and wedge workers: all xmm scalar SSE2 FP64, with calls to `exp`, `log1p` and `expf`, compiled at baseline
  x86-64. Not one 512-bit instruction in either.
- PyTorch BF16: oneDNN's `brg_matmul:avx10_1_512_amx` kernels for matmuls (good kernels), SDPA through brgemm
  micro-kernels, which printed 620,928 "scratchpad is not cache-line aligned" warnings in one short verbose-logged run; FP32 matmuls go
  to MKL's AVX-512 `sgemm`, not oneDNN.

### The same GEMMs in oneDNN (PyTorch BF16, from oneDNN's verbose log)

Per-call times as oneDNN logs them, 4 threads (logging slows small calls, so these are lower bounds on speed):

| Shape (M x K : K x N) | What it is | oneDNN | BCIR native (job clock) |
|---|---|---|---|
| 4096x256 : 256x8192 | LM head forward | 1.01 TFLOP/s | 2.33 TFLOP/s |
| 4096x256 : 256x704 | gate and up forward | 2.06 TFLOP/s | 2.73 TFLOP/s |
| 4096x704 : 704x256 | down forward | 2.28 TFLOP/s | 3.06 TFLOP/s |
| 4096x256 : 256x256 and 256x128 | Q, O and K, V forward | 1.73 to 1.75 TFLOP/s | 1.36 to 1.60 TFLOP/s |
| SDPA brgemm micro-kernels, 64x64 tiles | attention | 0.56 to 0.69 TFLOP/s per thread (about 2.2 to 2.7 on 4) | 161 GFLOP/s forward, 462 backward |

The two stacks' matrix kernels land in the same band (8% to 24% of AMX peak); neither is the reason for the gap to
the ceiling. BCIR's attention is the exception: oneDNN's fused attention micro-kernels are roughly 10x faster than
BCIR's attention forward; attention forward and backward are 19% of a native step for 10.7% of its FLOPs.

### Two fixes, measured

| Kernel | As BCIR runs it | Rewritten | Speed-up | Accuracy change |
|---|---|---|---|---|
| Softmax cross-entropy and gradient, 4,096 x 8,192, 4 threads (`loss_bench.c`) | FP64, libm `exp`: 70.0 ms | AVX-512: FP32 `exp`, FP64 sums: 7.0 ms | 10.0x | loss 4.0e-10 relative; gradient 1.8e-9 relative L2, worst element 3.4e-7 |
| MPK filter forward, one layer, 32 tasks x 512 steps, 2 threads (`mpk_bench.c`; the engine's `mpk_step`/`mpk_read` loops, without the history it stores for backward) | FP64 scalar SSE2: 7.23 ms (4 threads), 28.9 ms (1 thread) | FP64 AVX-512 (slots in 2 zmm, readout over d_head): 2.31 ms, 8.87 ms | 3.1x to 3.3x | none: FP32 output bit-identical |

Medians of 3 on the quiet machine after the accuracy runs (one-thread FMA probe 224 to 225 GFLOP/s before and after).
The engine's loss job takes 92.5 ms where this bench's copy of its loop takes 70 ms (the engine also buffers the
logits), so the fix would take a native B0 step from about 418 ms to roughly 335 to 355 ms.

## Where the math loses performance and accuracy to the hardware

1. **The loss is computed in the slowest unit for the job.** Exactness in FP64 costs 26% of a step; FP32 `exp` with
   FP64 accumulation costs 2e-10 in the loss. A precision choice made for safety, not because the math needs it.
2. **Weights are re-encoded for the matrix unit on every call.** BF16 packing is done per GEMM call rather than once
   per step after the optimizer update (or kept in a BF16 master copy). This is the cost of keeping FP32 as the only
   stored format: about 20% of the step, in BCIR and in PyTorch alike.
3. **Unfused elementwise passes.** SwiGLU, SiLU-multiply and RMSNorm each sweep 4 MB activations from L3 with scalar
   or 128-bit code. At 0.4 FLOP per byte they are bandwidth-bound at about 10 ms per step in total; they take about 80.
4. **Attention is not blocked for the tiles.** BCIR's attention forward runs at 161 GFLOP/s (1.3% of AMX peak) where
   oneDNN's SDPA micro-kernels reach about 2 TFLOP/s on the same CPU.
5. **Short K for AMX.** With d_model 256, AMX GEMMs run 8 K steps per block, so setup and tile loads dominate. Larger
   blocks along M and N (4x2 tiles), keeping accumulators in tiles across the whole K, or fusing the QKV and gate/up
   GEMMs into one call each would raise the 8% to 24% range.
6. **Sequential recurrences on a vector machine.** The MPK filter is a 512-step serial loop per (batch, head) with
   16 slots and 64 channels: a natural 16 x 64 vector shape that the code runs one double at a time. 0.9% of the
   FLOPs, 23% of the step. A chunked parallel scan would remove most of the serial part; even the plain AVX-512 rewrite
   gains 3x to 4x with the same numbers.
7. **BF16 rounding at small gradients.** Tensors whose true gradient is below BF16's resolution of the inputs (the MPK
   output norm gain at init) get gradients that are mostly rounding noise. Over whole training runs this washes out: scored BPB moves by at most 0.00003 and 3-seed means by
   less than their spread.
8. **PyTorch's per-operator model.** Every tensor op is a separate dispatch with its own thread team; OpenMP threads
   spin-wait between ops (`GOMP_SPINCOUNT` default). On B0 this is 26% of the step; on MWMG's 512-step Python loop it is
   61%. Graph capture (`torch.compile`) could not compile the MPK loop in 40 minutes.
9. **CPUID-based tuning picks the wrong chip** on this guest (`-march=native` = Rocket Lake). BCIR's measured dispatch
   does not depend on CPUID model numbers, which is the right design for rented hosts.

## What is left

- Port MPK and the wedge head into `NativeDecoder` / GEM StreamPack (two new layer kinds with VJPs and contracts), so
  the research mix can train fully native. Until then MWMG's "native" number is MIXER-EXT's.
- Give `NativeDecoder` MIXER-EXT's per-tensor learning-rate multipliers and no-decay roles (the largest accuracy
  item found: 0.05 BPB on B0), or make the two engines' optimizer settings one shared, recorded contract.
- Land the two kernel fixes (AVX-512 loss; vectorised MPK filter and its backward) behind contracts and re-run parity.
- Pack weights to BF16 once per step; fuse SwiGLU/SiLU/RMSNorm passes; widen AMX blocking; re-block attention for
  AMX tiles (oneDNN's SDPA shows about 10x is available). The roofline says about
  36 ms per step is reachable in principle on this host, 12x under today's best.
- A host with performance counters (bare metal) to replace the sampler with cycle and cache-miss counts.

## Files

`tools/models/bcir_vs_pytorch/`: `torch_mixer.py` (PyTorch twin), `parity.py`, `pt_train.py`, `pt_r0.py`,
`bcir_native_b0.py` (native GEM/StreamPack driver), `speed_ext.py`, `timing.sh`, `analyze_timing.py`, `flops.py`,
`peak.c`, `probe.c`, `sampler.c`, `sym.py`, `insmix.py`, `analyze_kernels.py`, `registry.py`, `loss_bench.c`,
`mpk_bench.c`, `rescore.py`, `acc_tables.py`, `queue.sh` (plus Modular-AI's `build_r1_nowiki.py` for the data).
Results and logs: Modular-AI study folder.
